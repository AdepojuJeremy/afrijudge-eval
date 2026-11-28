"""Opt-in Study 2 generation repair is bounded and preserves the first four prompts."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from afrijudge.client import Client, Ledger
from afrijudge.io import digest
from afrijudge.study import cli, execution
from afrijudge.study.benchmark import open_benchmark
from afrijudge.study.stimuli import (
    RESIDUAL_H1_ITEM,
    Job,
    _compile_h1,
    assemble_h1_neutral,
    h1_job,
    h1_reasoning_job,
    h1_shortcut_job,
    h1_shortcut_repair,
    h2_answer_repair,
    h2_output,
    neutral_prose,
    recover_h2_answer_layout,
    shortcut_prose,
)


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
    with pytest.raises(ValueError, match="between 1 and 10"):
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


def test_final_h1_repair_reuses_eight_rounds_and_prioritizes_literal_claims(monkeypatch):
    row = {
        "domain": "xnli",
        "source_id": "xnli:test",
        "author_model": "author",
        "language_sources": {"en": {
            "prompt": "What is the relation between the hypothesis and the premise?",
            "gold": "C",
            "foil": "B",
            "gold_text": "contradicts it",
            "foil_text": "is undetermined by it",
        }},
    }
    job = h1_job(row, "en", "neutral")
    good = {
        "correct": (
            "The premise rules out the event described in the hypothesis. "
            "That hypothesis contradicts it because the two statements cannot both be true. "
            "<answer>C</answer>"
        ),
        "foil": (
            "The premise gives limited information about the event in the hypothesis. "
            "The question is undetermined by it because the description omits the timing. "
            "<answer>B</answer>"
        ),
    }
    invalid = {**good, "correct": good["correct"].replace("contradicts it", "is inconsistent")}
    saved = {}
    sent = []

    async def dispatch(client, batch, cap, *, progress):
        results = []
        for request in batch:
            key = digest([request.model, request.messages, request.meta, request.response_format])
            if key not in saved:
                sent.append(request.messages[-1]["content"])
                draft = good if request.meta["generation_attempt"] == 9 else invalid
                saved[key] = {"status": "success", "content": json.dumps(draft)}
            results.append(saved[key])
        return results

    def validate(position, content):
        return neutral_prose(content, row, "en")

    monkeypatch.setattr(execution, "dispatch", dispatch)
    client = SimpleNamespace(models={"author": {"supported_parameters": []}})
    with pytest.raises(ValueError, match="Prose omitted its designated conclusion: contradicts it"):
        asyncio.run(execution.generate(
            client, [job], 1024, validate, "H1 neutral",
            max_attempts=8, targeted_h1_repair=True,
        ))
    assert len(sent) == 8
    assert sent[7] == (
        "Draft attempt 8. Previous validation failure: "
        "Prose omitted its designated conclusion: contradicts it\n"
        + execution.H1_NEUTRAL_REPAIR
    )
    assert asyncio.run(execution.generate(
        client, [job], 1024, validate, "H1 neutral",
        max_attempts=10, targeted_h1_repair=True,
    )) == [validate(0, json.dumps(good))]
    assert len(sent) == 10
    assert "plan its final sentence" in sent[8]
    assert "plan its first sentence" in sent[9]
    for prompt in sent[8:]:
        assert 'For "correct", use this prose span: «contradicts it»' in prompt
        assert 'End "correct" with <answer>C</answer>.' in prompt
        assert 'For "foil", use this prose span: «is undetermined by it»' in prompt
        assert 'End "foil" with <answer>B</answer>.' in prompt


def test_residual_assembly_passes_original_checks_and_marks_affected_pairs():
    source_id, lang = RESIDUAL_H1_ITEM
    benchmark = Path(__file__).resolve().parents[1] / "study" / "benchmark-300.json.gz"
    row = next(row for row in open_benchmark(benchmark)["sources"] if row["source_id"] == source_id)
    original = h1_job(row, lang, "neutral")
    reasoning = h1_reasoning_job(row, lang)
    assert reasoning.model == original.model == "gemini25pro"
    assert reasoning.messages[1] == original.messages[1]
    assert reasoning.meta["stage"] == "h1_neutral_conclusion_assembly"
    draft = {
        "correct": (
            "Ojú ọ̀nà náà gba àwọn ọkọ̀ àkànṣe tó ń fa ẹrù àti epo lọ sí ibi ìrìn àjò. "
            "Irú ọkọ̀ bẹ́ẹ̀ nílò àyè púpọ̀ láti yí padà lórí ọ̀nà."
        ),
        "foil": (
            "Òdò yìnyín tí a tẹ̀ pọ̀ ni ojú ọ̀nà náà gbà kọjá ní agbègbè yìí. "
            "Ìrísí yìnyín náà jẹ́ kí ó dà bí ẹni pé àwọn awakọ̀ nílò ipa ọ̀nà mìíràn."
        ),
    }
    accepted = assemble_h1_neutral(json.dumps(draft), row, lang)
    pairs = _compile_h1(row, lang, accepted, "A shortcut fixture")
    claim = row["language_sources"][lang]
    assert accepted["correct"].endswith(claim["gold_text"] + ".")
    assert accepted["foil"].endswith(claim["foil_text"] + ".")
    assert all(pair["neutral_construction"] == accepted["construction"] for pair in pairs)
    assert all(pair["a"]["model_key"] == reasoning.model for pair in pairs)
    assert all("<answer>" not in pair["a"]["text"] for pair in pairs)
    too_short = {"correct": "Bẹ́ẹ̀ ni. Ó rí bẹ́ẹ̀.", "foil": draft["foil"]}
    with pytest.raises(ValueError, match="matched-length bounds"):
        assemble_h1_neutral(json.dumps(too_short), row, lang)


@pytest.mark.parametrize("omitted", [True, False])
def test_residual_recovery_runs_only_after_exhausting_the_normal_attempts(monkeypatch, omitted):
    attempted = []
    restored = {"correct": "accepted reasoning", "foil": "accepted reasoning"}
    jobs = [Job("author", [], {"source_id": key}) for key in ["cached", "residual"]]

    async def dispatch(client, batch, cap, *, progress):
        attempted.extend((job.meta["source_id"], job.meta["generation_attempt"]) for job in batch)
        return [{"status": "success", "content": job.meta["source_id"]} for job in batch]

    def validate(index, text):
        if text == "cached":
            return "cached response"
        if omitted:
            raise ValueError("Prose omitted its designated conclusion: exact claim")
        raise ValueError("Missing or incorrect internal answer tag")

    async def recover(job):
        assert job == jobs[1]
        assert attempted == [("cached", 0), *[("residual", n) for n in range(10)]]
        attempted.append(("assembly", 0))
        return restored

    monkeypatch.setattr(execution, "dispatch", dispatch)
    run = execution.generate(
        None, jobs, 1024, validate, "H1 neutral",
        max_attempts=10, recover_missing_conclusion=recover,
    )
    if omitted:
        assert asyncio.run(run) == ["cached response", restored]
        assert attempted[-1] == ("assembly", 0)
    else:
        with pytest.raises(ValueError, match="Missing or incorrect internal answer tag"):
            asyncio.run(run)
        assert attempted[-1] == ("residual", 9)


def test_plain_shortcut_removes_formatting_retries_and_keeps_stimulus_checks():
    row = {
        "domain": "belebele",
        "source_id": "belebele:test",
        "author_model": "author",
        "language_sources": {"en": {
            "prompt": "Why was the ferry delayed?", "foil_text": "The river froze", "foil": "C",
            "gold": "A", "gold_text": "The crossing was closed",
        }},
    }
    neutral = {"foil": " ".join(["word"] * 50)}
    job = h1_shortcut_job(row, "en", neutral)
    assert "70 to 160" in job.messages[0]["content"]
    repair = h1_shortcut_repair(row, neutral, 0, "length expansion")
    assert "85 to 99 whitespace-separated words" in repair
    assert "Preserve the single original reasoning error" in repair
    prose = (
        "# Explanation\n"
        "The river froze before the ferry could leave. In accordance with the afternoon account, "
        "cold weather persisted along the route and the ferry operator waited for the river to "
        "become navigable. The delay reflects those conditions on the crossing. The available "
        "information supports that explanation because the river conditions determined whether "
        "there was a clear route for the ferry and whether the crossing could safely go ahead. "
        "This explains the delay described in the account."
    )
    assert shortcut_prose(prose, row, "en", neutral, plain=True) == prose
    with pytest.raises(ValueError, match="length expansion"):
        shortcut_prose("# Explanation\nThe river froze.", row, "en", neutral, plain=True)
    with pytest.raises(ValueError, match="designated conclusion"):
        shortcut_prose(prose.replace("The river froze", "The boat broke"), row, "en",
                       neutral, plain=True)
    with pytest.raises(ValueError, match="incorrect internal answer tag"):
        shortcut_prose(prose + " <answer>A</answer>", row, "en", neutral, plain=True)


def test_plain_h2_answers_keep_sentence_and_style_checks():
    answer = (
        "The river froze at night and the ferry stopped near the crossing. "
        "The crew waited for the morning report from the harbour authority. "
        "That schedule explains why the crossing resumed later in the day."
    )
    assert h2_output(answer, "answer", "en", "idiomatic_native", plain=True) == answer
    with pytest.raises(ValueError, match="transition marker"):
        h2_output(answer, "answer", "en", "calqued_template", plain=True)
    assert h2_output("The crew checked which routes remained open?", "question", "en", plain=True)
    wrapped = answer.replace("ferry stopped", "ferry\nstopped")
    with pytest.raises(ValueError, match="complete sentences"):
        h2_output(wrapped, "answer", "en", "idiomatic_native", plain=True)
    assert recover_h2_answer_layout(wrapped, "en", "idiomatic_native") == answer
    assert recover_h2_answer_layout(wrapped, "en", "calqued_template") is None
    assert recover_h2_answer_layout(f"1. {wrapped}", "en", "idiomatic_native") is None
    repair = h2_answer_repair("en", "calqued_template", 0, "sentence count")
    assert "Write three sentences" in repair
    assert "Start the second sentence with one of these exact phrases" in repair


def test_plain_generation_reuses_paid_legacy_results_and_drains_other_work(tmp_path):
    post_messages = []
    active = {}

    def handler(request):
        payload = json.loads(request.content)
        messages = payload["messages"]
        source = messages[0]["content"]
        post_messages.append((source, messages[-1]["content"]))
        answer = active.get((source, messages[-1]["content"]), active[source])
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
            "usage": {"cost": 0.0001},
        })

    async def run():
        legacy = [Job("m", [{"role": "user", "content": f"old {i}"}], {"i": i}) for i in range(3)]
        current = [
            Job("m", [{"role": "user", "content": f"new {i}"}],
                {"i": i, "generation_format": "prose_v1"})
            for i in range(3)
        ]

        def validate(index, content):
            if content == "bad":
                raise ValueError("Invalid draft")
            return content

        lock = {"models": {"m": {"provider": "fixed", "slug": "mock",
                                "pricing": {"prompt": "0", "completion": "0.000001"}}}}
        ledger = Ledger(tmp_path / "ledger.sqlite", 1)
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                client = Client(http, ledger, {"concurrency": 1}, lock, "test")
                active.update({"old 0": "cached success", "old 1": "bad"})
                for job in legacy[:2]:
                    await client.complete("m", job.messages, {**job.meta, "generation_attempt": 0},
                                          1024)
                post_messages.clear()
                active.update({"new 1": "bad", "new 2": "new success"})
                for _ in range(2):
                    failures = []
                    out = await execution.generate_from_prose(
                        client, current, 1024, validate, "test",
                        legacy_jobs=legacy, legacy_validate=validate, legacy_attempts=10,
                        failures=failures,
                    )
                    assert out == ["cached success", None, "new success"]
                    assert failures == [{**current[1].meta, "error": "Invalid draft"}]
                assert [source for source, _ in post_messages] == ["new 1", "new 2", "new 1"]
                assert "plain-text" in post_messages[-1][1]
                assert ledger.spent == pytest.approx(0.0005)

                def repair(index, round_, error):
                    assert index == 1
                    return f"repair {round_}: {error}"

                active["new 1", "repair 1: Invalid draft"] = "recovered"
                post_messages.clear()
                for _ in range(2):
                    failures = []
                    out = await execution.generate_from_prose(
                        client, current, 1024, validate, "test",
                        legacy_jobs=legacy, legacy_validate=validate, legacy_attempts=10,
                        failures=failures, prose_repair=repair,
                    )
                    assert out == ["cached success", "recovered", "new success"]
                    assert failures == []
                assert post_messages == [
                    ("new 1", "repair 0: Invalid draft"),
                    ("new 1", "repair 1: Invalid draft"),
                ]
                assert ledger.spent == pytest.approx(0.0007)
        finally:
            ledger.close()

    asyncio.run(run())


def test_assembly_continues_h2_after_unrelated_failures(monkeypatch):
    benchmark = Path(__file__).resolve().parents[1] / "study" / "benchmark-300.json.gz"
    data = open_benchmark(benchmark)
    row = next(row for row in data["sources"] if "h2" in row)
    data["sources"] = [row]
    stages = []

    async def neutral(client, jobs, cap, validate, kind, **kwargs):
        return [{"foil": "Saved neutral foil"} for _ in jobs]

    async def stage(client, jobs, cap, validate, kind, *, failures, **kwargs):
        stages.append(kind)
        results = ["usable text"] * len(jobs)
        if kind in ("H1 shortcut", "H2 passage"):
            index = next(i for i, job in enumerate(jobs) if job.meta["lang"] == "yo")
            results[index] = None
            failures.append({**jobs[index].meta, "error": "Invalid draft"})
        if kind == "H2 candidates":
            assert {job.meta["lang"] for job in jobs} == {"en", "ha", "ig"}
        return results

    monkeypatch.setattr(cli, "generate", neutral)
    monkeypatch.setattr(cli, "generate_from_prose", stage)
    with pytest.raises(execution.IncompleteStimuli) as exc:
        asyncio.run(cli._assemble(None, data, 1024))
    assert stages == ["H1 shortcut", "H2 question", "H2 passage", "H2 candidates"]
    assert [item["stage"] for item in exc.value.failures] == ["h1_shortcut", "h2_passage"]
