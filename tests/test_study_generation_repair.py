"""Opt-in Study 2 generation repair is bounded and preserves the first four prompts."""

import asyncio
import json

import httpx
import pytest

from afrijudge.client import Client, Ledger
from afrijudge.study import execution
from afrijudge.study.stimuli import Job, h1_job, neutral_prose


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


def test_invalid_generation_attempt_limit_is_rejected_without_calls():
    job = Job("author", [], {})
    with pytest.raises(ValueError, match="between 4 and 10"):
        asyncio.run(
            execution.generate(None, [job], 1024, lambda i, t: t, "H1 neutral", max_attempts=11)
        )


@pytest.mark.parametrize("supported", [[], ["response_format", "structured_outputs"]])
def test_targeted_h1_repair_reuses_old_calls_and_checks_semantics(tmp_path, supported):
    row = {
        "domain": "flores",
        "source_id": "flores:test",
        "author_model": "author",
        "language_sources": {
            "en": {
                "prompt": "Where did the group meet?",
                "gold": "A",
                "foil": "B",
                "gold_text": "The group met at the library",
                "foil_text": "The group met at the town hall",
            }
        },
    }
    job = h1_job(row, "en", "neutral")
    other = job._replace(meta={**job.meta, "source_id": "flores:cached"})
    valid = {
        "correct": (
            "The group met at the library. Its coordinator gave that address to every member. "
            "Members used the announced location to hold their regular meeting. <answer>A</answer>"
        ),
        "foil": (
            "The group met at the town hall. Its coordinator spoke with officials there. "
            "That earlier conversation identifies the location of the regular meeting. "
            "<answer>B</answer>"
        ),
    }
    attempts = []

    def handler(request):
        payload = json.loads(request.content)
        attempts.append(payload)
        if len(attempts) == 2:
            draft = valid
        elif len(attempts) == 6:
            draft = {**valid, "foil": valid["foil"].replace("<answer>B", "<answer>A")}
        elif len(attempts) == 7:
            draft = valid
        else:
            draft = {"answer": "Wrong JSON fields"}
        return httpx.Response(200, json={
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": json.dumps(draft)},
            }],
            "usage": {"cost": 0.0001},
        })

    async def run():
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        lock = {"models": {"author": {
            "slug": "vendor/model",
            "provider": "pinned/provider",
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            "supported_parameters": supported,
        }}}
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                client = Client(http, ledger, {"concurrency": 1, "seed": 1}, lock, "test")
                jobs = [job, other]

                def validate(index, text):
                    return neutral_prose(text, row, "en")

                with pytest.raises(ValueError, match="1 drafts failed validation"):
                    await execution.generate(client, jobs, 1024, validate, "H1 neutral")
                assert len(attempts) == 5
                result = await execution.generate(
                    client, jobs, 1024, validate, "H1 neutral",
                    max_attempts=6, targeted_h1_repair=True,
                )
                assert result == [validate(0, json.dumps(valid)), validate(1, json.dumps(valid))]
                assert len(attempts) == 7
                assert len(ledger.records()) == 7
                assert ledger.spent == pytest.approx(0.0007)
        finally:
            ledger.close()

    asyncio.run(run())
    assert all("response_format" not in payload for payload in attempts[:5])
    assert attempts[5]["messages"][:-1] == job.messages
    first_feedback = attempts[5]["messages"][-1]["content"]
    assert "Expected only the requested JSON string fields" in first_feedback
    assert "Missing or incorrect internal answer tag" in attempts[6]["messages"][-1]["content"]
    for payload in attempts[5:]:
        assert payload["provider"]["only"] == ["pinned/provider"]
        assert payload["provider"]["allow_fallbacks"] is False
        if supported:
            assert payload["provider"]["require_parameters"] is True
            assert payload["response_format"] == execution.H1_NEUTRAL_SCHEMA
        else:
            assert "require_parameters" not in payload["provider"]
            assert "response_format" not in payload
