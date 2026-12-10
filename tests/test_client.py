import asyncio
import copy
import json

import httpx
import pytest

from afrijudge.client import (
    AmbiguousRequest,
    BudgetExceeded,
    Client,
    Ledger,
    OpenRouterRejected,
    bounded_map,
    catalog,
)


def settings():
    return {"concurrency": 2, "seed": 42}


def model_lock():
    return {
        "models": {
            "m": {
                "slug": "vendor/model",
                "family": "vendor",
                "provider": "provider/tag",
                "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                "quantizations": ["bf16"],
                "supported_parameters": ["seed"],
            }
        }
    }


def response(content="OK", cost=0.0001):
    return {
        "id": "gen-id",
        "provider": "provider",
        "model": "vendor/model",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"cost": cost, "prompt_tokens": 10, "completion_tokens": 10},
    }


def test_cache_full_payload_and_no_secret_in_ledger(tmp_path):
    seen = []

    async def case():
        def handler(request):
            payload = json.loads(request.content)
            seen.append(payload)
            assert payload["provider"]["allow_fallbacks"] is False
            assert payload["provider"]["quantizations"] == ["bf16"]
            return httpx.Response(200, json=response())

        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = Client(http, ledger, settings(), model_lock(), "secret-test-value")
            for message in ("one", "one", "two"):
                await client.complete(
                    "m", [{"role": "user", "content": message}], {"same": "metadata"}, 20
                )
        assert len(seen) == 2
        assert len(ledger.records()) == 2
        assert "secret-test-value" not in json.dumps(ledger.records())
        ledger.close()

    asyncio.run(case())


def test_budget_reservations_persist_and_share_stages(tmp_path):
    path = tmp_path / "ledger.sqlite"
    ledger = Ledger(path, 0.01)
    ledger.reserve("generation", 0.008)
    with pytest.raises(BudgetExceeded):
        ledger.reserve("judge", 0.003)
    ledger.close()
    recovered = Ledger(path, 0.01)
    assert recovered.spent == 0.008
    with pytest.raises(AmbiguousRequest):
        recovered.cached("generation")
    recovered.close()


def test_transport_failure_never_blindly_replayed(tmp_path):
    calls = []

    async def case():
        def handler(request):
            calls.append(1)
            raise httpx.ReadTimeout("timeout")

        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = Client(http, ledger, settings(), model_lock(), "key")
            for _ in range(2):
                with pytest.raises(AmbiguousRequest):
                    await client.complete("m", [{"role": "user", "content": "x"}], {}, 20)
        assert len(calls) == 1
        assert len(ledger.unresolved()) == 1
        ledger.close()

    asyncio.run(case())


@pytest.mark.parametrize("resume_pending", [False, True])
def test_h2_transport_retry_preserves_original_charge_and_cache(
    tmp_path,
    monkeypatch,
    resume_pending,
):
    attempts = []

    async def skip_sleep(seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", skip_sleep)

    def handler(request):
        attempts.append(request.content)
        if not resume_pending and len(attempts) == 1:
            raise httpx.ReadTimeout("connection dropped")
        return httpx.Response(200, json=response())

    async def case():
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        messages = [{"role": "user", "content": "Translate this passage"}]
        meta = {"stage": "h2_passage", "generation_attempt": 0}
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                client = Client(
                    http,
                    ledger,
                    settings(),
                    model_lock(),
                    "test",
                    retry_h2_passage_transport=True,
                )
                request_id = client.request_id("m", messages, meta, 20)
                if resume_pending:
                    ledger.reserve(request_id, 0.01)
                    client.pending_transport_id = request_id
                record = await client.complete("m", messages, meta, 20)
                assert record["request_id"] == request_id
                assert await client.complete("m", messages, meta, 20) == record
                assert ledger.records() == [record]
                assert ledger.unresolved() == []
                charge = ledger.db.execute(
                    "SELECT amount FROM calls WHERE state='accounting'"
                ).fetchone()[0]
                assert charge > 0
                if resume_pending:
                    assert charge == 10_000
                assert ledger.spent == pytest.approx((charge + 100) / 1e6)
        finally:
            ledger.close()

    asyncio.run(case())
    assert len(attempts) == (1 if resume_pending else 2)
    assert len(set(attempts)) == 1


def test_h2_transport_retry_stops_after_second_disconnect(tmp_path, monkeypatch):
    attempts = []

    async def skip_sleep(seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", skip_sleep)

    def handler(request):
        attempts.append(request.content)
        raise httpx.ReadTimeout("connection dropped")

    async def case():
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        messages = [{"role": "user", "content": "Translate this passage"}]
        meta = {"stage": "h2_passage"}
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                client = Client(
                    http,
                    ledger,
                    settings(),
                    model_lock(),
                    "test",
                    retry_h2_passage_transport=True,
                )
                with pytest.raises(AmbiguousRequest, match="Transport failure"):
                    await client.complete("m", messages, meta, 20)
                assert len(attempts) == 2
                client.pending_transport_id = ledger.unresolved()[0]
                with pytest.raises(AmbiguousRequest, match="already used"):
                    await client.complete("m", messages, meta, 20)
                rows = ledger.db.execute("SELECT state,amount FROM calls ORDER BY state").fetchall()
                assert [state for state, _ in rows] == ["accounting", "pending"]
                assert rows[0][1] == rows[1][1]
        finally:
            ledger.close()

    asyncio.run(case())
    assert len(attempts) == 2


def test_transport_retry_respects_budget_cap(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite", 1)
    try:
        ledger.reserve("request", 0.6)
        with pytest.raises(BudgetExceeded, match="run ceiling"):
            ledger.reserve_transport_retry("request", {"stage": "h2_passage"})
        assert ledger.spent == 0.6
        assert ledger.unresolved() == ["request"]
    finally:
        ledger.close()


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"error": {"metadata": {"raw": '{"error":{"code":"content_filter"}}'}}}),
        (403, {"error": {"metadata": {"error_type": "content_policy_violation"}}}),
        (
            200,
            {"choices": [{"finish_reason": "content_filter", "message": {"content": "partial"}}]},
        ),
    ],
)
def test_confirmed_h2_filter_is_cached_without_candidate_text(tmp_path, status, body):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, json=body)

    async def case():
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                client = Client(http, ledger, settings(), model_lock(), "test")
                messages = [{"role": "user", "content": "Generate an H2 candidate"}]
                meta = {"stage": "h2_answer", "generation_format": "prose_v1"}
                record = await client.complete("m", messages, meta, 20)
                assert record["status"] == "provider_filtered"
                assert record["content"] == ""
                assert ledger.spent > 0
                assert ledger.unresolved() == []
                assert await client.complete("m", messages, meta, 20) == record
        finally:
            ledger.close()

    asyncio.run(case())
    assert len(calls) == 1


def test_other_h2_bad_request_exposes_redacted_reason_and_releases_reservation(tmp_path):
    secret = "synthetic-authorization-value"
    response = httpx.Response(
        400,
        json={
            "error": {
                "message": "Provider returned an error",
                "metadata": {
                    "error_type": "invalid_request",
                    "raw": {
                        "error": {
                            "code": "invalid_parameter",
                            "message": f"Bad parameter for {secret}",
                        }
                    },
                },
            },
        },
    )

    async def case():
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as http:
                client = Client(http, ledger, settings(), model_lock(), secret)
                messages = [{"role": "user", "content": "Generate an H2 candidate"}]
                meta = {"stage": "h2_answer", "generation_format": "prose_v1"}
                with pytest.raises(OpenRouterRejected, match="HTTP 400") as exc:
                    await client.complete("m", messages, meta, 20)
                assert exc.value.request_id == client.request_id("m", messages, meta, 20)
                assert "invalid_parameter" in exc.value.provider_error
                assert secret not in exc.value.provider_error
                assert ledger.spent == 0
                assert ledger.records() == []
        finally:
            ledger.close()

    asyncio.run(case())


@pytest.mark.parametrize("recover", [True, False])
def test_connection_errors_before_send_can_retry_without_a_second_reservation(
    tmp_path,
    monkeypatch,
    recover,
):
    attempts = []

    async def skip_backoff(seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", skip_backoff)

    async def run():
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)

        def handler(request):
            attempts.append(request.content)
            assert len(ledger.unresolved()) == 1
            if len(attempts) < 2 or not recover:
                raise httpx.ConnectTimeout("connection timed out")
            return httpx.Response(200, json=response())

        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                client = Client(http, ledger, settings(), model_lock(), "test")
                messages = [{"role": "user", "content": "Original request"}]
                if recover:
                    result = await client.complete("m", messages, {}, 20)
                    assert result["status"] == "success"
                    assert ledger.spent == pytest.approx(0.0001)
                    assert await client.complete("m", messages, {}, 20) == result
                else:
                    with pytest.raises(RuntimeError, match="failed before sending request"):
                        await client.complete("m", messages, {}, 20)
                    assert ledger.spent == 0
            assert ledger.unresolved() == []
        finally:
            ledger.close()

    asyncio.run(run())
    assert len(attempts) == (2 if recover else 4)
    assert len(set(attempts)) == 1


def test_clear_rejection_releases_reservation(tmp_path):
    async def case():
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(404))
        ) as http:
            client = Client(http, ledger, settings(), model_lock(), "key")
            with pytest.raises(RuntimeError, match="HTTP 404"):
                await client.complete("m", [{"role": "user", "content": "x"}], {}, 20)
        assert ledger.spent == 0
        ledger.close()

    asyncio.run(case())


def test_length_truncation_is_cached_but_invalid(tmp_path):
    async def case():
        payload = response()
        payload["choices"][0]["finish_reason"] = "length"
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))
        ) as http:
            client = Client(http, ledger, settings(), model_lock(), "key")
            record = await client.complete("m", [{"role": "user", "content": "x"}], {}, 20)
        assert record["status"] == "invalid_completion"
        assert ledger.spent > 0
        ledger.close()

    asyncio.run(case())


def test_catalog_does_not_drop_precision_filter():
    async def case():
        def handler(request):
            if request.url.path.endswith("/endpoints"):
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "endpoints": [
                                {
                                    "tag": "bad",
                                    "quantization": "int4",
                                    "pricing": {"prompt": "0", "completion": "0"},
                                }
                            ]
                        }
                    },
                )
            return httpx.Response(200, json={"data": [{"id": "vendor/model"}]})

        config = {
            "generators": ["m"],
            "judges": ["m"],
            "models": {"m": model_lock()["models"]["m"]},
        }
        config["models"]["m"].pop("provider")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            with pytest.raises(ValueError, match="No eligible"):
                await catalog(http, config)

    asyncio.run(case())


def test_bounded_workers_drain_inflight_on_failure():
    async def case():
        completed = []

        async def job(i):
            if i == 1:
                raise ValueError("stop")
            await asyncio.sleep(0.01)
            completed.append(i)
            return i

        with pytest.raises(ValueError):
            await bounded_map(job, list(range(50)), 2)
        assert completed == [0]

    asyncio.run(case())


def test_catalog_rejects_missing_model():
    async def case():
        config = {
            "generators": ["m"],
            "judges": ["m"],
            "models": copy.deepcopy(model_lock()["models"]),
        }
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": []}))
        ) as http:
            with pytest.raises(ValueError, match="Unavailable model"):
                await catalog(http, config)

    asyncio.run(case())


def test_embedded_provider_error_cannot_be_silently_reused(tmp_path):
    async def case():
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(
                200, json={"error": {"message": "upstream failure"}, "usage": {"cost": 0.0001}}
            )

        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = Client(http, ledger, settings(), model_lock(), "key")
            for _ in range(2):
                with pytest.raises(RuntimeError, match="[Pp]rovider error|Provider returned"):
                    await client.complete("m", [{"role": "user", "content": "x"}], {}, 20)
        assert len(calls) == 1
        assert ledger.records()[0]["status"] == "provider_error"
        assert ledger.spent > 0
        ledger.close()

    asyncio.run(case())
