"""Check that Study 2 stops before bulk requests and safely resumes interrupted work."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from afrijudge.client import BudgetExceeded, Client, Ledger, OpenRouterRejected, check_key_allowance
from afrijudge.study import cli, execution
from afrijudge.study.stimuli import Job, h2_passage_job


@pytest.mark.parametrize(
    ("status", "data", "allowance", "error"),
    [
        (401, {}, None, "HTTP 401"),
        (200, {"limit_remaining": 0}, None, "no remaining allowance"),
        (200, {"limit_remaining": 15, "effective_budget": {"remaining_usd": 3}}, 3, None),
        (200, {"limit_remaining": None}, None, None),
    ],
)
def test_key_probe_uses_reported_limit(status, data, allowance, error):
    def handler(request):
        assert request.method == "GET"
        assert request.url.path == "/api/v1/key"
        assert request.headers["Authorization"] == "Bearer test"
        return httpx.Response(status, json={"data": data})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            if error:
                with pytest.raises(RuntimeError, match=error):
                    await check_key_allowance(http, "test")
            else:
                assert await check_key_allowance(http, "test") == allowance

    asyncio.run(run())


def test_session_allowance_counts_new_reservations_and_preserves_the_run_ceiling(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite", 3)
    try:
        ledger.reserve("old", 2)
        ledger.finish("old", 2, {"content": "cached"})
        ledger.apply_key_allowance(0.25)
        ledger.reserve("next", 0.125)
        with pytest.raises(BudgetExceeded, match="OpenRouter key allowance"):
            ledger.reserve("above-allowance", 0.25)
        with pytest.raises(BudgetExceeded, match="run ceiling"):
            ledger.reserve("above-ceiling", 1)
        assert ledger.cached("old") == {"content": "cached"}
        assert ledger.unresolved() == ["next"]
        assert ledger.spent == 2.125
    finally:
        ledger.close()


def test_pending_request_pauses_before_network_access(tmp_path, monkeypatch):
    ledger = Ledger(tmp_path / "ledger.sqlite", 1)
    ledger.reserve("unconfirmed", 0.25)
    ledger.close()

    async def fail_if_called(*args):
        pytest.fail("The key was checked before an ambiguous request was reconciled")

    monkeypatch.setattr(cli, "check_key_allowance", fail_if_called)
    args = SimpleNamespace(
        command="generate-all-stimuli", gen_max_tokens=1024, judge_max_tokens=256
    )
    with pytest.raises(RuntimeError, match="paused for potentially billed requests"):
        asyncio.run(
            cli._locked_paid(
                args, tmp_path, {"sha256": "test"}, {}, cli.plan(75, 6, 1024, 256), 1, "test"
            )
        )
    ledger = Ledger(tmp_path / "ledger.sqlite", 1)
    try:
        assert ledger.spent == 0.25
        assert ledger.unresolved() == ["unconfirmed"]
    finally:
        ledger.close()


@pytest.mark.parametrize("matches", [True, False])
def test_h2_transport_resume_checks_frozen_request(tmp_path, monkeypatch, matches):
    cfg = {"timeout_seconds": 1, "concurrency": 1}
    lock = {
        "models": {
            "claude_sonnet": {
                "provider": "fixed",
                "slug": "author",
                "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            }
        }
    }
    row = {"source_id": "afriqa:1", "h2": {"passage": "Original evidence"}}
    job = h2_passage_job(row, "yo", plain=True)
    ledger = Ledger(tmp_path / "ledger.sqlite", 1)
    client = Client(None, ledger, cfg, lock, "test")
    cap = 1024 if matches else 2048
    pending = client.request_id(job.model, job.messages, {**job.meta, "generation_attempt": 0}, cap)
    ledger.reserve(pending, 0.01)
    ledger.close()
    (tmp_path / "models.lock.json").write_text(json.dumps(lock))

    async def check(*args):
        return None

    async def assemble(client, *args, **kwargs):
        assert client.pending_transport_id == pending
        assert client.retry_h2_passage_transport
        raise ValueError("Verified request was passed to generation")

    monkeypatch.setattr(cli, "check_key_allowance", check)
    monkeypatch.setattr(cli, "_assemble", assemble)
    args = SimpleNamespace(
        command="generate-all-stimuli",
        gen_max_tokens=1024,
        judge_max_tokens=256,
        interval_seconds=0,
        retry_h2_passage_transport=pending,
    )
    expected = "passed to generation" if matches else "does not match a first-round H2 passage"
    with pytest.raises(ValueError, match=expected):
        asyncio.run(
            cli._locked_paid(
                args,
                tmp_path,
                {"sha256": "test", "sources": [row]},
                cfg,
                cli.plan(75, 6, 1024, 256),
                1,
                "test",
            )
        )


def test_h2_generation_records_confirmed_blocks_without_retrying_them(monkeypatch):
    jobs = [
        Job("author", [], {"source_id": sid, "stage": "h2_answer"})
        for sid in ("blocked", "valid", "needs-repair")
    ]
    attempts = []

    async def dispatch(client, batch, cap, *, progress):
        records = []
        for job in batch:
            sid = job.meta["source_id"]
            attempt = job.meta["generation_attempt"]
            attempts.append((sid, attempt))
            if sid == "blocked":
                records.append(
                    {
                        "status": "provider_filtered",
                        "request_id": "blocked-request",
                        "http_status": 400,
                        "error_message": "content_filter",
                    }
                )
            else:
                records.append(
                    {
                        "status": "success",
                        "content": "" if (sid == "needs-repair" and attempt == 0) else sid,
                    }
                )
        return records

    def validate(index, content):
        if not content:
            raise ValueError("Empty answer")
        return content

    failures = []
    monkeypatch.setattr(execution, "dispatch", dispatch)
    results = asyncio.run(
        execution.generate(
            None,
            jobs,
            1024,
            validate,
            "H2 candidates",
            max_attempts=2,
            failures=failures,
        )
    )
    assert results == [None, "valid", "needs-repair"]
    assert attempts == [
        ("blocked", 0),
        ("valid", 0),
        ("needs-repair", 0),
        ("needs-repair", 1),
    ]
    assert failures == [
        {
            **jobs[0].meta,
            "request_id": "blocked-request",
            "http_status": 400,
            "error": "Provider blocked this draft",
            "provider_details": "content_filter",
        }
    ]


@pytest.mark.parametrize("invalid_canary", [False, True])
def test_canary_gates_bulk_generation_and_retains_order(invalid_canary, monkeypatch):
    jobs = [
        Job("a", [], {"source_id": "mmlu:1", "lang": "en"}),
        Job("a", [], {"source_id": "mmlu:2", "lang": "en"}),
        Job("a", [], {"source_id": "mmlu:3", "lang": "ha"}),
        Job("b", [], {"source_id": "mmlu:4", "lang": "en"}),
        Job("a", [], {"source_id": "flores:5", "lang": "en"}),
    ]
    started = []

    async def dispatch(client, batch, cap, *, progress):
        sources = [job.meta["source_id"] for job in batch]
        started.append((progress, sources))
        return [{"status": "success", "content": source} for source in sources]

    def validate(position, source):
        assert source == jobs[position].meta["source_id"]
        if invalid_canary and source == "mmlu:1":
            raise ValueError("Malformed draft")
        return source

    monkeypatch.setattr(execution, "dispatch", dispatch)
    run = execution.generate(None, jobs, 1024, validate, "H1 neutral", canary=True)
    assert_batch = ("H1 neutral canary", ["mmlu:1", "mmlu:3", "mmlu:4", "flores:5"])
    if invalid_canary:
        with pytest.raises(ValueError, match="H1 neutral canary: 1 drafts failed validation"):
            asyncio.run(run)
        assert started == [assert_batch, *[("H1 neutral canary", ["mmlu:1"])] * 3]
    else:
        assert asyncio.run(run) == [job.meta["source_id"] for job in jobs]
        assert started == [assert_batch, ("H1 neutral", ["mmlu:2"])]


def test_account_rejection_halts_other_routes_after_in_flight_calls():
    calls = []

    async def run():
        other_started = asyncio.Event()

        class Client:
            models = {
                "first": {"provider": "one", "slug": "first"},
                "second": {"provider": "two", "slug": "second"},
            }

            async def complete(self, model, messages, meta, max_tokens):
                calls.append(model)
                if model == "first":
                    await other_started.wait()
                    raise OpenRouterRejected(model, 403)
                other_started.set()
                await asyncio.sleep(0)
                return "completed"

        jobs = [Job(model, [], {}) for model in ["first", "second", "second"]]
        with pytest.raises(RuntimeError, match="HTTP 403"):
            await execution.dispatch(Client(), jobs, 1024, progress="test")

    asyncio.run(run())
    assert calls == ["first", "second"]
