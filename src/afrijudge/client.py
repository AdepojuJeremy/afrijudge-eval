"""Shared durable budget, payload cache, strict routing, and bounded API execution.

Reservations survive crashes. An ambiguous POST is never automatically replayed:
exactly-once billing cannot be guaranteed by an HTTP client without provider support.
"""

import asyncio
import json
import math
import sqlite3
import sys
import time
from pathlib import Path

import httpx

from afrijudge.io import digest
from afrijudge.provider_errors import is_provider_content_block, safe_error

BASE_URL = "https://openrouter.ai/api/v1"


class BudgetExceeded(RuntimeError):
    """The next request cannot be reserved within the run's budget."""


class RateLimitExhausted(RuntimeError):
    """An HTTP 429 released its budget reservation and may be retried."""


class AmbiguousRequest(RuntimeError):
    """A request may have been billed; reconcile it before resuming."""


class OpenRouterRejected(RuntimeError):
    """OpenRouter explicitly rejected the request before billing."""

    def __init__(
        self,
        model_key: str,
        status_code: int,
        *,
        request_id: str = "",
        provider_error: str = "",
    ):
        self.status_code = status_code
        self.request_id = request_id
        self.provider_error = provider_error
        action = {
            401: ". Check OPENROUTER_API_KEY and verify it at /api/v1/key.",
            402: ". Check the OpenRouter credit balance and spending limits.",
            403: ". Check the key's effective spending limit and route permissions.",
        }.get(status_code, "")
        super().__init__(f"OpenRouter rejected {model_key}: HTTP {status_code}{action}")


class Ledger:
    """SQLite transactions serialize budget reservations, including concurrent workers."""

    def __init__(self, path: Path, limit: float):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None)
        self.limit = math.floor(limit * 1_000_000)
        self.session_limit = None
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS calls (
            id TEXT PRIMARY KEY, state TEXT NOT NULL, amount INTEGER NOT NULL,
            record TEXT, created REAL NOT NULL)""")

    def close(self):
        self.db.close()

    @property
    def spent(self) -> float:
        return self._spent_microusd() / 1e6

    def _spent_microusd(self) -> int:
        return self.db.execute("SELECT COALESCE(SUM(amount),0) FROM calls").fetchone()[0]

    def apply_key_allowance(self, allowance_usd: float | None):
        if allowance_usd is not None:
            self.session_limit = self._spent_microusd() + math.floor(allowance_usd * 1_000_000)

    def cached(self, key: str) -> dict | None:
        row = self.db.execute("SELECT state,record FROM calls WHERE id=?", (key,)).fetchone()
        if row and row[0] == "pending":
            raise AmbiguousRequest(f"Unresolved call {key}; see docs/operations.md")
        return json.loads(row[1]) if row and row[0] == "done" else None

    def reserve(self, key: str, upper_usd: float):
        amount = math.ceil(upper_usd * 1_000_000)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self._check_reservation(amount)
            self.db.execute(
                "INSERT INTO calls VALUES (?, 'pending', ?, NULL, ?)", (key, amount, time.time())
            )
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _check_reservation(self, amount: int):
        used = self._spent_microusd()
        if used + amount > self.limit:
            raise BudgetExceeded(f"Next reservation exceeds ${self.limit / 1e6:.2f} run ceiling")
        if self.session_limit is not None and used + amount > self.session_limit:
            raise BudgetExceeded(
                "The next reservation cannot fit within the OpenRouter key allowance "
                "checked at session start. Resume after more allowance is available."
            )

    def reserve_transport_retry(self, key: str, meta: dict) -> bool:
        """Reserve one retry while preserving the original uncertain charge."""
        retained_id = f"transport-retry:{key}"
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.db.execute("SELECT 1 FROM calls WHERE id=?", (retained_id,)).fetchone():
                self.db.execute("COMMIT")
                return False
            pending = self.db.execute(
                "SELECT amount,created FROM calls WHERE id=? AND state='pending'", (key,)
            ).fetchone()
            if pending is None:
                raise ValueError("Transport retry needs a pending reservation")
            amount, created = pending
            self._check_reservation(amount)
            record = {
                "status": "uncertain_charge_reservation",
                "original_request_id": key,
                "retained_reservation_usd": amount / 1e6,
                "reserved_at": created,
                "request": meta,
                "note": "Transport retry reserved separately. Original billing remains uncertain.",
            }
            self.db.execute(
                "INSERT INTO calls VALUES (?, 'accounting', ?, ?, ?)",
                (retained_id, amount, json.dumps(record, ensure_ascii=False), time.time()),
            )
            self.db.execute("COMMIT")
            return True
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def release(self, key: str):
        self.db.execute("DELETE FROM calls WHERE id=? AND state='pending'", (key,))

    def finish(self, key: str, cost: float, record: dict):
        self.db.execute(
            "UPDATE calls SET state='done',amount=?,record=? WHERE id=?",
            (math.ceil(cost * 1e6), json.dumps(record, ensure_ascii=False), key),
        )

    def records(self) -> list[dict]:
        return [
            json.loads(row[0])
            for row in self.db.execute(
                "SELECT record FROM calls WHERE state='done' ORDER BY created,id"
            )
        ]

    def unresolved(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT id FROM calls WHERE state='pending'")]


async def check_key_allowance(http: httpx.AsyncClient, key: str) -> float | None:
    """Verify the active completion key and return its tightest reported allowance."""
    response = await http.get(f"{BASE_URL}/key", headers={"Authorization": f"Bearer {key}"})
    if response.status_code in (401, 403):
        raise RuntimeError(
            f"OpenRouter key check returned HTTP {response.status_code}. Check OPENROUTER_API_KEY."
        )
    response.raise_for_status()
    try:
        data = response.json()["data"]
        effective_budget = data.get("effective_budget") or {}
        values = [data.get("limit_remaining"), effective_budget.get("remaining_usd")]
        allowances = [float(value) for value in values if value is not None]
        if not all(math.isfinite(value) for value in allowances):
            raise ValueError("Invalid key allowance")
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("OpenRouter returned invalid key or budget details") from None
    if not allowances:
        return None
    remaining = min(allowances)
    if remaining <= 0:
        raise BudgetExceeded(
            "The OpenRouter key has no remaining allowance. Resume after the limit resets "
            "or the account owner adjusts it."
        )
    return remaining


async def catalog(http: httpx.AsyncClient, config: dict) -> dict:
    """Check IDs and select a reproducible provider endpoint before any paid POST.

    Catalog membership alone does not guarantee endpoint availability or key access.
    Pin an endpoint from /endpoints; never remove precision restrictions on failure.
    """
    response = await http.get(f"{BASE_URL}/models")
    response.raise_for_status()
    live = {m["id"]: m for m in response.json()["data"]}
    selected = {}
    for key in dict.fromkeys(config["generators"] + config["judges"]):
        model = config["models"][key]
        slug = model["slug"]
        if slug not in live:
            raise ValueError(f"Unavailable model: {key} ({slug}); explicitly edit config")
        response = await http.get(f"{BASE_URL}/models/{slug}/endpoints")
        response.raise_for_status()
        endpoints = response.json()["data"]["endpoints"]
        candidates = []
        for endpoint in endpoints:
            if "/flex" in endpoint.get("tag", "") and not model.get("provider"):
                continue
            if (
                model.get("quantizations")
                and endpoint.get("quantization") not in model["quantizations"]
            ):
                continue
            if model.get("reasoning") and "reasoning" not in endpoint.get(
                "supported_parameters", []
            ):
                continue
            if model.get("provider") and endpoint.get("tag") != model["provider"]:
                continue
            pricing = endpoint.get("pricing", {})
            # Text-only requests must have bounded ordinary token pricing.
            if not endpoint.get("tag") or not {"prompt", "completion"} <= pricing.keys():
                continue
            pin, pout = float(pricing["prompt"]), float(pricing["completion"])
            # Image/search rates are irrelevant to text-only requests without tools.
            extra = [float(pricing.get("request", 0) or 0)]
            if any(extra) or not all(math.isfinite(p) and p >= 0 for p in (pin, pout)):
                continue
            candidates.append((pin + pout, endpoint))
        if not candidates:
            raise ValueError(
                f"No eligible priced endpoint for {slug}; inspect precision/provider config"
            )
        endpoint = min(candidates, key=lambda x: (x[0], x[1]["tag"]))[1]
        selected[key] = {
            **model,
            "provider": endpoint["tag"],
            "quantization": endpoint.get("quantization"),
            "pricing": endpoint["pricing"],
            "context_length": endpoint.get("context_length"),
            "max_completion_tokens": endpoint.get("max_completion_tokens"),
            "supported_parameters": endpoint.get("supported_parameters", []),
        }
    return {"checked_at": time.time(), "models": selected}


def input_token_bound(messages: list[dict], response_format: dict | None = None) -> int:
    """Use UTF-8 bytes and chat framing as a conservative proxy for input tokens."""
    bound = sum(len(message["content"].encode()) + 256 for message in messages)
    if response_format is not None:
        bound += len(json.dumps(response_format).encode()) + 256
    return bound


def reservation_upper(
    model: dict, messages: list[dict], max_tokens: int, response_format: dict | None = None
) -> float:
    """Conservative pre-call text-only cost in dollars."""
    pin, pout = float(model["pricing"]["prompt"]), float(model["pricing"]["completion"])
    input_bound = input_token_bound(messages, response_format)
    return (input_bound * pin + max_tokens * pout) * 1.10 + 0.000001


class Client:
    def __init__(
        self,
        http: httpx.AsyncClient,
        ledger: Ledger,
        config: dict,
        lock: dict,
        api_key: str,
        *,
        retry_h2_passage_transport: bool = False,
        pending_transport_id: str | None = None,
    ):
        self.http, self.ledger, self.config = http, ledger, config
        self.models, self.api_key = lock["models"], api_key
        self.semaphore = asyncio.Semaphore(config["concurrency"])
        self.retry_h2_passage_transport = retry_h2_passage_transport
        self.pending_transport_id = pending_transport_id

    def _payload(
        self,
        model_key: str,
        messages: list[dict],
        max_tokens: int,
        response_format: dict | None = None,
    ) -> dict:
        model = self.models[model_key]
        pin, pout = float(model["pricing"]["prompt"]), float(model["pricing"]["completion"])
        provider = {
            "only": [model["provider"]],
            "allow_fallbacks": False,
            "max_price": {"prompt": pin * 1e6, "completion": pout * 1e6},
        }
        if model.get("quantizations"):
            provider["quantizations"] = [model.get("quantization") or model["quantizations"][0]]
        payload = {
            "model": model["slug"],
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "provider": provider,
            "usage": {"include": True},
        }
        if model.get("reasoning"):
            payload["reasoning"] = model["reasoning"]
        if "seed" in model.get("supported_parameters", []):
            payload["seed"] = self.config["seed"]
        if response_format is not None:
            provider["require_parameters"] = True
            payload["response_format"] = response_format
        return payload

    def request_id(self, model_key: str, messages: list[dict], meta: dict, max_tokens: int) -> str:
        return digest({"payload": self._payload(model_key, messages, max_tokens), "meta": meta})

    async def complete(
        self,
        model_key: str,
        messages: list[dict],
        meta: dict,
        max_tokens: int,
        *,
        response_format: dict | None = None,
        cache_only: bool = False,
    ) -> dict | None:
        model = self.models[model_key]
        payload = self._payload(model_key, messages, max_tokens, response_format)
        key = digest({"payload": payload, "meta": meta})
        can_retry_transport = self.retry_h2_passage_transport and meta.get("stage") == "h2_passage"
        h2_answer = meta.get("stage") == "h2_answer" and meta.get("generation_format") == "prose_v1"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/AdepojuJeremy/afrijudge-eval",
            "X-OpenRouter-Title": "AfriJudge-Eval",
        }
        async with self.semaphore:
            resume_transport = can_retry_transport and key == self.pending_transport_id
            cached = None if resume_transport else self.ledger.cached(key)
            if cache_only:
                return cached
            if cached:
                if cached.get("status") == "provider_error":
                    raise RuntimeError(f"Cached provider error for {key}; inspect local ledger")
                return cached
            input_bound = input_token_bound(messages, response_format)
            if model.get("context_length") and input_bound + max_tokens > model["context_length"]:
                raise ValueError(f"Conservative context bound exceeded for {model_key}")
            if model.get("max_completion_tokens") and max_tokens > model["max_completion_tokens"]:
                raise ValueError(f"Output limit exceeded for {model_key}")
            upper = reservation_upper(model, messages, max_tokens, response_format)
            if resume_transport:
                if not self.ledger.reserve_transport_retry(key, meta):
                    raise AmbiguousRequest(f"Transport retry already used for {key}")
                self.pending_transport_id = None
            else:
                self.ledger.reserve(key, upper)
            for attempt in range(4):
                try:
                    response = await self.http.post(
                        f"{BASE_URL}/chat/completions",
                        json=payload,
                        headers=headers,
                    )
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    if attempt < 3:
                        await asyncio.sleep(2**attempt)
                        continue
                    self.ledger.release(key)
                    raise RuntimeError(
                        f"Connection to OpenRouter failed before sending request {key}"
                    ) from None
                except httpx.TransportError:
                    if (
                        can_retry_transport
                        and attempt < 3
                        and self.ledger.reserve_transport_retry(key, meta)
                    ):
                        print(f"[H2 passage] Retrying interrupted request {key}", file=sys.stderr)
                        await asyncio.sleep(2)
                        continue
                    raise AmbiguousRequest(
                        f"Transport failure for {key}; reservation retained"
                    ) from None
                if response.status_code == 429:
                    if attempt < 3:
                        try:
                            delay = float(response.headers.get("retry-after", 2**attempt))
                        except ValueError:
                            delay = 2**attempt
                        await asyncio.sleep(min(max(delay, 0), 30))
                        continue
                    self.ledger.release(key)
                    raise RateLimitExhausted("Rate limit exhausted; retry this run later")
                if 400 <= response.status_code < 500:
                    if h2_answer and is_provider_content_block(response):
                        record = {
                            "request_id": key,
                            "meta": meta,
                            "model_key": model_key,
                            "requested_model": model["slug"],
                            "provider": model["provider"],
                            "pinned_provider": model["provider"],
                            "timestamp": time.time(),
                            "status": "provider_filtered",
                            "http_status": response.status_code,
                            "finish_reason": "content_filter",
                            "content": "",
                            "cost_usd": upper,
                            "cost_source": "reservation_estimate",
                            "error_message": safe_error(response, headers),
                        }
                        self.ledger.finish(key, upper, record)
                        return record
                    self.ledger.release(key)
                    raise OpenRouterRejected(
                        model_key,
                        response.status_code,
                        request_id=key,
                        provider_error=safe_error(response, headers)
                        if response.status_code == 400
                        else "",
                    )
                if response.status_code >= 500:
                    raise AmbiguousRequest(f"Server failure for {key}; reservation retained")
                try:
                    data = response.json()
                    usage = data.get("usage", {})
                    reported_cost = usage.get("cost")
                    cost = float(reported_cost) if reported_cost is not None else upper
                    if not math.isfinite(cost) or cost < 0:
                        raise ValueError("Invalid billing data")
                    choice = (data.get("choices") or [{}])[0]
                    text = choice.get("message", {}).get("content")
                    filtered = h2_answer and choice.get("finish_reason") == "content_filter"
                    status = (
                        "success"
                        if isinstance(text, str)
                        and text.strip()
                        and choice.get("finish_reason") == "stop"
                        else "invalid_completion"
                    )
                    record = {
                        "request_id": key,
                        "meta": meta,
                        "model_key": model_key,
                        "requested_model": model["slug"],
                        "returned_model": data.get("model"),
                        "provider": data.get("provider"),
                        "pinned_provider": model["provider"],
                        "generation_id": data.get("id"),
                        "system_fingerprint": data.get("system_fingerprint"),
                        "timestamp": time.time(),
                        "usage": usage,
                        "cost_usd": cost,
                        "cost_source": "reported"
                        if reported_cost is not None
                        else "reservation_estimate",
                        "finish_reason": choice.get("finish_reason"),
                        "status": "provider_error" if "error" in data else status,
                        "content": text if isinstance(text, str) else "",
                    }
                    if filtered:
                        record.update(status="provider_filtered", content="")
                    self.ledger.finish(key, cost, record)
                except (ValueError, TypeError, KeyError, IndexError):
                    raise AmbiguousRequest(
                        f"Malformed response for {key}; reservation retained"
                    ) from None
                if "error" in data and not filtered:
                    raise RuntimeError(
                        f"Provider returned an error for {key}; inspect local ledger"
                    )
                if cost > upper:
                    raise BudgetExceeded(
                        "Reported charge exceeds reservation; stop and audit pricing"
                    )
                return record
        raise AssertionError("Unreachable")


async def bounded_map(function, jobs: list, concurrency: int) -> list:
    """Bound both scheduled tasks and network requests; drain workers on failure."""
    iterator = iter(enumerate(jobs))
    result = [None] * len(jobs)
    errors = []

    async def worker():
        for index, job in iterator:
            if errors:
                return
            try:
                result[index] = await function(job)
            except Exception as exc:
                errors.append(exc)
                return

    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(jobs)))]
    await asyncio.gather(*workers)
    if errors:
        raise errors[0]
    return result
