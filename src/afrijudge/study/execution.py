"""Pace model routes independently and resume through the shared SQLite ledger."""

import asyncio
import math
import sys
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable

from afrijudge.client import BudgetExceeded, OpenRouterRejected, RateLimitExhausted
from afrijudge.study.stimuli import Job

RATE_LIMIT_COOLDOWNS = (180,) * 8
H1_NEUTRAL_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "h1_neutral",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"correct": {"type": "string"}, "foil": {"type": "string"}},
            "required": ["correct", "foil"],
            "additionalProperties": False,
        },
    },
}
H1_NEUTRAL_REPAIR = (
    'Return exactly one JSON object with two string fields named "correct" and "foil". '
    "Use JSON double quotes and escape any quotes inside the strings. Each value must "
    "contain one plain paragraph in the requested language, followed by its answer tag. "
    "Aim for three sentences and 35–45 words of prose in each paragraph, with similar wording "
    "lengths. End prose sentences with full stops and avoid abbreviations containing full stops. "
    "For each field, copy the corresponding conclusion exactly from the source into its prose "
    "without translating, shortening or rewording it, then append its exact case-sensitive "
    "<answer> tag. The prose must explain that conclusion and preserve the specified single "
    "reasoning error in the foil. Keep option labels out of the prose. For arithmetic, use "
    "the specified number words and spell out all operations, leaving digits only in the tag."
)
H1_CONCLUSION_REPAIR_ATTEMPT = 9
PROSE_ATTEMPTS = 2
PROSE_REPAIR_ATTEMPTS = 5
TRUNCATED_JSON = "The JSON was truncated."
TRUNCATED_PROSE = "The plain-text draft was truncated."


class IncompleteStimuli(ValueError):
    def __init__(self, failures: list[dict]):
        self.failures = failures
        blocked = sum(failure["error"] == "Provider blocked this draft" for failure in failures)
        summary = (
            f"{len(failures)} drafts are unresolved ({blocked} provider blocks, "
            f"{len(failures) - blocked} validation failures)."
            if blocked else f"{len(failures)} drafts still failed validation."
        )
        super().__init__(
            f"{summary} See generation_failures.json in the run directory."
        )


def _h1_repair_message(job: Job, attempt: int, error: str) -> str:
    prompt = (
        f"Draft attempt {attempt}. Previous validation failure: {error}\n{H1_NEUTRAL_REPAIR}"
    )
    if attempt < H1_CONCLUSION_REPAIR_ATTEMPT or job.conclusion_reference is None:
        return prompt
    position = "final" if attempt == H1_CONCLUSION_REPAIR_ATTEMPT else "first"
    return (
        f"{prompt}\n\nBefore drafting either paragraph, plan its {position} sentence around "
        "the exact prose span below. Copy the text between the guillemets into that sentence "
        "as one uninterrupted span, excluding the guillemets themselves. Put any clarifying "
        "words outside the span. Keep the referent clear if the phrase uses a pronoun. "
        "Fill out the rest of the paragraph with the requested reasoning. Before returning the "
        "JSON, check that both verbatim spans appear in the designated paragraph prose, "
        "and that each tag is placed after its paragraph.\n"
        f"{job.conclusion_reference}"
    )


class PacedHTTP:
    """Space POST starts independently for each pinned provider/model endpoint."""

    def __init__(self, http, interval: float):
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("Invalid minimum seconds between requests")
        self.http = http
        self.interval = interval
        self.locks = defaultdict(asyncio.Lock)
        self.last = {}

    async def post(self, url, *, json, headers):
        route = json["provider"]["only"][0], json["model"]
        async with self.locks[route]:
            remaining = self.last.get(route, -self.interval) + self.interval - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(remaining)
            self.last[route] = time.monotonic()
        return await self.http.post(url, json=json, headers=headers)


async def dispatch(client, jobs: list[Job], max_tokens: int, *, progress: str) -> list:
    """Run one queue per pinned route, retaining successes when another queue fails."""
    queues = defaultdict(list)
    for position, job in enumerate(jobs):
        route = client.models[job.model]
        queues[(route["provider"], route["slug"])].append((position, job))
    results = [None] * len(jobs)
    errors = []
    halt = asyncio.Event()
    completed = 0

    async def worker(route, queue):
        nonlocal completed
        for position, job in queue:
            for attempt in range(len(RATE_LIMIT_COOLDOWNS) + 1):
                if halt.is_set():
                    return
                try:
                    options = (
                        {"response_format": job.response_format}
                        if job.response_format is not None else {}
                    )
                    result = await client.complete(
                        job.model, job.messages, job.meta, max_tokens, **options
                    )
                    results[position] = result
                    completed += 1
                    if completed % 100 == 0 or completed == len(jobs):
                        print(
                            f"[{progress}] {completed}/{len(jobs)} processed",
                            file=sys.stderr,
                            flush=True,
                        )
                    break
                except RateLimitExhausted:
                    if attempt == len(RATE_LIMIT_COOLDOWNS):
                        errors.append(f"{route[1]} via {route[0]}: rate limit exhausted")
                        return
                    wait = RATE_LIMIT_COOLDOWNS[attempt]
                    print(
                        f"[429] {route[1]} via {route[0]} cooling down for {wait}s "
                        f"({attempt + 1}/{len(RATE_LIMIT_COOLDOWNS)})",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        await asyncio.wait_for(halt.wait(), timeout=wait)
                    except TimeoutError:
                        pass
                except Exception as exc:
                    if isinstance(exc, BudgetExceeded) or (
                        isinstance(exc, OpenRouterRejected) and exc.status_code in (401, 402, 403)
                    ):
                        halt.set()
                    message = f"{route[1]} via {route[0]}: {exc}"
                    if isinstance(exc, OpenRouterRejected) and exc.provider_error:
                        message += (
                            f"\nRequest {exc.request_id} {job.meta}\n"
                            f"Provider details: {exc.provider_error}"
                        )
                    errors.append(message)
                    return

    await asyncio.gather(*(worker(route, queue) for route, queue in queues.items()))
    if errors:
        raise RuntimeError("Incomplete " + progress + "\n" + "\n".join(errors))
    return results


async def generate(
    client, jobs: list[Job], cap: int, validate: Callable, kind: str, *,
    max_attempts: int = 4,
    targeted_h1_repair: bool = False,
    canary: bool = False,
    progress: str | None = None,
    recover_missing_conclusion: Callable[[Job], Awaitable[dict | None]] | None = None,
    cache_only: bool = False,
    failures: list[dict] | None = None,
    prose_repair: Callable[[int, int, str], str] | None = None,
    recover_layout: Callable[[int, str], str | None] | None = None,
) -> list:
    """Retry rejected drafts; additional rounds preserve the original validation rules."""
    if not 1 <= max_attempts <= 10:
        raise ValueError("Generation attempts must be between 1 and 10")
    results = [None] * len(jobs)
    blocked = []
    pending = {idx: ("", "", cap) for idx in range(len(jobs))}
    if canary and jobs:
        first = {}
        for idx, job in enumerate(jobs):
            dataset = job.meta["source_id"].partition(":")[0]
            stratum = dataset, job.model, job.meta["lang"], job.meta.get("style")
            first.setdefault(stratum, idx)
        sample = list(first.values())
        checked = await generate(
            client, [jobs[idx] for idx in sample], cap,
            lambda position, text: validate(sample[position], text), kind,
            max_attempts=max_attempts, targeted_h1_repair=targeted_h1_repair,
            progress=f"{kind} canary",
            recover_missing_conclusion=recover_missing_conclusion,
        )
        for idx, accepted in zip(sample, checked, strict=True):
            results[idx] = accepted
            del pending[idx]
    for attempt in range(max_attempts):
        by_cap = defaultdict(list)
        for idx, (error, draft, limit) in pending.items():
            job = jobs[idx]
            messages = list(job.messages)
            response_format = job.response_format
            if targeted_h1_repair and attempt >= 4:
                messages.append({
                    "role": "user",
                    "content": _h1_repair_message(job, attempt + 1, error),
                })
                supported = client.models[job.model].get("supported_parameters", [])
                if "structured_outputs" in supported:
                    response_format = H1_NEUTRAL_SCHEMA
            elif prose_repair is not None and attempt >= PROSE_ATTEMPTS:
                repair_round = attempt - PROSE_ATTEMPTS
                if error == TRUNCATED_JSON:
                    error = TRUNCATED_PROSE
                messages.append({"role": "user", "content": prose_repair(idx, repair_round, error)})
            elif attempt:
                if draft.strip():
                    messages.append({"role": "assistant", "content": draft})
                request = (
                    "Return a fresh response in the requested plain-text format."
                    if job.meta.get("generation_format") == "prose_v1"
                    else "Return a fresh, complete JSON object satisfying the original request."
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Validation attempt {attempt} failed: {error} "
                            + request
                            + (
                                " Output exactly one JSON object with only the two string keys"
                                " \"correct\" and \"foil\", without commentary or code fences."
                                " In each string, include the corresponding designated conclusion"
                                " verbatim from the original question, followed by its correct"
                                " <answer> tag. Preserve the required language, sentence and"
                                " matched-length constraints, and avoid digits in arithmetic prose."
                                if attempt >= 4 and kind == "H1 neutral"
                                else ""
                            )
                        ),
                    }
                )
            by_cap[limit].append(
                (
                    idx,
                    Job(
                        job.model,
                        messages,
                        {
                            **job.meta,
                            "generation_attempt": attempt,
                        },
                        response_format,
                    ),
                )
            )
        pending = {}
        for limit, batch in by_cap.items():
            if cache_only:
                outputs = [
                    await client.complete(
                        job.model, job.messages, job.meta, limit,
                        response_format=job.response_format, cache_only=True,
                    )
                    for _, job in batch
                ]
            else:
                outputs = await dispatch(
                    client, [job for _, job in batch], limit, progress=progress or kind
                )
            for (idx, _), record in zip(batch, outputs, strict=True):
                if record is None:
                    continue
                if record.get("status") == "provider_filtered":
                    blocked.append({
                        **jobs[idx].meta,
                        "request_id": record.get("request_id"),
                        "http_status": record.get("http_status"),
                        "error": "Provider blocked this draft",
                        "provider_details": record.get("error_message"),
                    })
                    continue
                draft = record.get("content", "")
                if record.get("finish_reason") == "length":
                    error = (
                        TRUNCATED_PROSE
                        if prose_repair is not None and attempt >= PROSE_ATTEMPTS
                        else TRUNCATED_JSON
                    )
                    pending[idx] = (error, draft, min(limit * 2, cap * 4))
                    continue
                if record.get("status") != "success":
                    pending[idx] = (f"Completion status {record.get('status')}", draft, limit)
                    continue
                try:
                    results[idx] = validate(idx, draft)
                except ValueError as exc:
                    if recover_layout is not None and attempt >= PROSE_ATTEMPTS - 1:
                        recovered = recover_layout(idx, draft)
                        if recovered is not None:
                            results[idx] = recovered
                            continue
                    pending[idx] = (str(exc), draft, limit)
        if not pending:
            break
    if recover_missing_conclusion is not None and len(pending) == 1:
        idx, (error, _, _) = next(iter(pending.items()))
        if error.startswith("Prose omitted its designated conclusion:"):
            recovered = await recover_missing_conclusion(jobs[idx])
            if recovered is not None:
                results[idx] = recovered
                return results
    if cache_only:
        return results
    if failures is not None:
        failures.extend(blocked)
        failures.extend(
            {**jobs[idx].meta, "error": error} for idx, (error, _, _) in pending.items()
        )
        return results
    if blocked:
        raise IncompleteStimuli([
            *blocked,
            *({**jobs[idx].meta, "error": error} for idx, (error, _, _) in pending.items()),
        ])
    if not pending:
        return results
    details = [f"{jobs[idx].meta}: {error}" for idx, (error, _, _) in sorted(pending.items())]
    raise ValueError(
        f"{progress or kind}: {len(pending)} drafts failed validation\n" + "\n".join(details)
    )


async def generate_from_prose(
    client, jobs: list[Job], cap: int, validate: Callable, kind: str, *,
    legacy_jobs: list[Job], legacy_validate: Callable, legacy_attempts: int, failures: list[dict],
    prose_repair: Callable[[int, int, str], str] | None = None,
    recover_layout: Callable[[int, str], str | None] | None = None,
) -> list:
    """Reuse valid historical responses by request ID before asking for new text."""
    results = await generate(
        client, legacy_jobs, cap, legacy_validate, kind,
        max_attempts=legacy_attempts, cache_only=True,
    )
    missing = [i for i, result in enumerate(results) if result is None]
    if jobs:
        print(
            f"[{kind}] reused {len(results) - len(missing)} legacy drafts. "
            f"{len(missing)} drafts use the plain-text path.",
            file=sys.stderr,
            flush=True,
        )
    new = await generate(
        client, [jobs[i] for i in missing], cap, lambda i, text: validate(missing[i], text), kind,
        max_attempts=PROSE_REPAIR_ATTEMPTS if prose_repair is not None else PROSE_ATTEMPTS,
        failures=failures,
        prose_repair=(
            (lambda i, round_, error: prose_repair(missing[i], round_, error))
            if prose_repair else None
        ),
        recover_layout=(
            (lambda i, text: recover_layout(missing[i], text)) if recover_layout else None
        ),
    )
    for idx, result in zip(missing, new, strict=True):
        results[idx] = result
    return results
