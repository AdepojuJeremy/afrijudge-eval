"""Opt-in Study 2 generation repair is bounded and preserves the first four prompts."""
import asyncio
import pytest

from afrijudge.study import execution
from afrijudge.study.stimuli import Job


def test_opt_in_generation_retry_adds_round_without_relaxing_validation(monkeypatch):
    attempts = []

    async def fake_dispatch(client, jobs, cap, *, progress):
        job = jobs[0]
        attempts.append((job.meta["generation_attempt"], job.messages))
        return [{
            "status": "success",
            "finish_reason": "stop",
            "content": "valid" if job.meta["generation_attempt"] == 4 else "invalid",
        }]

    def strict_validation(index, draft):
        if draft != "valid":
            raise ValueError("Expected only the requested JSON string fields")
        return {"correct": "kept", "foil": "kept"}

    monkeypatch.setattr(execution, "dispatch", fake_dispatch)
    job = Job("author", [{"role": "user", "content": "Original question"}], {"stage": "h1_neutral"})
    result = asyncio.run(execution.generate(
        None, [job], 1024, strict_validation, "H1 neutral", max_attempts=5,
    ))
    assert result == [{"correct": "kept", "foil": "kept"}]
    assert [n for n, _ in attempts] == [0, 1, 2, 3, 4]
    assert "two string keys" not in attempts[3][1][-1]["content"]
    assert "two string keys" in attempts[4][1][-1]["content"]
    assert attempts[0][1] == job.messages


def test_default_generation_still_stops_after_four_attempts(monkeypatch):
    seen = []

    async def fake_dispatch(client, jobs, cap, *, progress):
        seen.append(jobs[0].meta["generation_attempt"])
        return [{"status": "success", "finish_reason": "stop", "content": "invalid"}]

    def strict_validation(index, draft):
        raise ValueError("Expected only the requested JSON string fields")

    monkeypatch.setattr(execution, "dispatch", fake_dispatch)
    job = Job("author", [{"role": "user", "content": "Original"}], {})
    with pytest.raises(ValueError, match="1 drafts failed validation"):
        asyncio.run(execution.generate(None, [job], 1024, strict_validation, "H1 neutral"))
    assert seen == [0, 1, 2, 3]


def test_invalid_generation_attempt_limit_is_rejected_without_calls(monkeypatch):
    job = Job("author", [], {})
    with pytest.raises(ValueError, match="between 4 and 10"):
        asyncio.run(execution.generate(None, [job], 1024, lambda i, t: t, "H1 neutral", max_attempts=11))
