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
                    errors.append(f"{route[1]} via {route[0]}: {exc}")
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
) -> list:
    """Retry rejected drafts; additional rounds preserve the original validation rules."""
    if not 4 <= max_attempts <= 10:
        raise ValueError("Generation attempts must be between 4 and 10")
    results = [None] * len(jobs)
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
            elif attempt:
                if draft.strip():
                    messages.append({"role": "assistant", "content": draft})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Validation attempt {attempt} failed: {error} "
                            "Return a fresh, complete JSON object satisfying the original request."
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
            outputs = await dispatch(
                client, [job for _, job in batch], limit, progress=progress or kind
            )
            for (idx, _), record in zip(batch, outputs, strict=True):
                draft = record.get("content", "")
                if record.get("finish_reason") == "length":
                    pending[idx] = ("The JSON was truncated.", draft, min(limit * 2, cap * 4))
                    continue
                try:
                    if record.get("status") != "success":
                        raise ValueError(f"Completion status {record.get('status')}")
                    results[idx] = validate(idx, draft)
                except ValueError as exc:
                    pending[idx] = (str(exc), draft, limit)
        if not pending:
            return results
    if recover_missing_conclusion is not None and len(pending) == 1:
        idx, (error, _, _) = next(iter(pending.items()))
        if error.startswith("Prose omitted its designated conclusion:"):
            recovered = await recover_missing_conclusion(jobs[idx])
            if recovered is not None:
                results[idx] = recovered
                return results
    failures = [f"{jobs[idx].meta}: {error}" for idx, (error, _, _) in sorted(pending.items())]
    raise ValueError(
        f"{progress or kind}: {len(pending)} drafts failed validation\n" + "\n".join(failures)
    )
