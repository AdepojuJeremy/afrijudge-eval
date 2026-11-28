"""Plan, build, run and analyze the Option C study without changing pilot runs."""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import httpx
import yaml

from afrijudge import judge_v2
from afrijudge.cli import run_lock
from afrijudge.client import Client, Ledger, catalog, check_key_allowance
from afrijudge.io import digest, read_jsonl, write_json, write_jsonl
from afrijudge.study.benchmark import (
    DOMAIN2_PROFILES,
    LANGUAGES,
    TIERS,
    benchmark_path,
    open_benchmark,
)
from afrijudge.study.execution import (
    H1_CONCLUSION_REPAIR_ATTEMPT,
    H1_NEUTRAL_SCHEMA,
    PROSE_ATTEMPTS,
    PROSE_REPAIR_ATTEMPTS,
    IncompleteStimuli,
    PacedHTTP,
    dispatch,
    generate,
    generate_from_prose,
)
from afrijudge.study.stimuli import (
    RESIDUAL_H1_ITEM,
    STYLES,
    Job,
    assemble_h1_neutral,
    check_reviews,
    compile_pairs,
    export_reviews,
    h1_job,
    h1_reasoning_job,
    h1_shortcut_job,
    h1_shortcut_repair,
    h2_answer_job,
    h2_answer_repair,
    h2_output,
    h2_passage_job,
    h2_prompt_jobs,
    neutral_prose,
    recover_h2_answer_layout,
    shortcut_prose,
    validate_pairs,
)

RESIDUAL_H1_BENCHMARK = "a15fc085366e9d0be0d1c54ffa9d5dad7fa7ec3711465412e8da56fb80416f62"


def add_commands(subs):
    for name in (
        "study-plan",
        "study-preflight",
        "generate-all-stimuli",
        "study-run",
        "study-analyze",
    ):
        sub = subs.add_parser(name)
        sub.add_argument("--config", type=Path, default=Path("config/option_c.yaml"))
        sub.add_argument("--total-sources", type=int, choices=TIERS, default=300)
        sub.add_argument("--domain2", choices=DOMAIN2_PROFILES, default="mixed")
        sub.add_argument("--benchmark", type=Path)
        sub.add_argument("--run-dir", type=Path)
        sub.add_argument("--gen-max-tokens", type=int, default=1024)
        sub.add_argument("--judge-max-tokens", type=int, default=256)
        if name in ("generate-all-stimuli", "study-run"):
            sub.add_argument("--execute", action="store_true")
            sub.add_argument("--max-spend-usd", type=float)
            sub.add_argument(
                "--generation-attempts", type=int, default=4,
                help="Opt-in post-hoc repair rounds (4-10); 4 preserves the original protocol",
            )
            sub.add_argument(
                "--targeted-h1-repair", action="store_true",
                help="Use targeted H1 neutral repair after the original four attempts",
            )
            sub.add_argument(
                "--assemble-residual-h1", action="store_true",
                help="Recover belebele:829 (yo) using model reasoning and benchmark conclusions",
            )
            sub.add_argument(
                "--repair-downstream-generation", action="store_true",
                help="Repair remaining H1 shortcuts and H2 answers after the first two attempts",
            )
            sub.add_argument(
                "--retry-h2-passage-transport", nargs="?", const="", metavar="PENDING_REQUEST_ID",
                help="Allow one reserved retry per H2 passage, optionally resuming a pending ID",
            )
            sub.add_argument("--interval-seconds", type=float, default=4.0)
        if name == "study-run":
            sub.add_argument("--auto-approve-programmatic", action="store_true")


def plan(total: int, judges: int, gen_cap: int, judge_cap: int) -> dict:
    tier = TIERS[total]
    anchors, tests = (sum(n) for n in zip(*tier, strict=True))
    topics = tier[-1][1]
    comparisons = {"h1_anchors": 4 * anchors, "h1_test": 8 * tests, "h2": 8 * topics}
    generation = {
        "h1_neutral": 4 * total,
        "h1_shortcut": 4 * tests,
        "h2_questions": 6 * topics,
        "h2_passages": 3 * topics,
        "h2_answers": 16 * topics,
    }
    counts = {k: v * judges * 2 for k, v in comparisons.items()}
    return {
        "source_groups_h1": total,
        "h1_language_items": 4 * total,
        "supplementary_afriqa_topics_h2": topics,
        "anchor_groups": anchors,
        "test_groups": tests,
        "comparison_pairs": comparisons,
        "total_comparison_pairs": sum(comparisons.values()),
        "judge_calls": counts,
        "total_judge_calls": sum(counts.values()),
        "generation_calls_before_repairs": generation,
        "total_generation_calls_before_repairs": sum(generation.values()),
        "gen_max_tokens": gen_cap,
        "judge_max_tokens": judge_cap,
    }


async def _assemble(
    client, data, cap, *, generation_attempts=4, targeted_h1_repair=False,
    assemble_residual_h1=False, repair_downstream=False,
):
    all_rows = [(row, lang) for row in data["sources"] for lang in LANGUAGES]
    failures = []

    def keyed(row, lang):
        return row["source_id"], lang

    async def recover_h1(job):
        source_id, lang = job.meta["source_id"], job.meta["lang"]
        if (source_id, lang) != RESIDUAL_H1_ITEM:
            return None
        row = next(row for row in data["sources"] if row["source_id"] == source_id)
        reasoning_job = h1_reasoning_job(row, lang)
        supported = client.models[reasoning_job.model].get("supported_parameters", [])
        if "structured_outputs" in supported:
            reasoning_job = reasoning_job._replace(response_format=H1_NEUTRAL_SCHEMA)
        recovered, = await generate(
            client, [reasoning_job], cap,
            lambda _, text: assemble_h1_neutral(text, row, lang),
            "H1 neutral residual conclusion assembly",
            failures=failures,
        )
        return recovered

    outputs = await generate(
        client,
        [h1_job(row, lang, "neutral") for row, lang in all_rows],
        cap,
        lambda i, text: neutral_prose(text, *all_rows[i]),
        "H1 neutral",
        max_attempts=generation_attempts,
        targeted_h1_repair=targeted_h1_repair,
        recover_missing_conclusion=recover_h1 if assemble_residual_h1 else None,
        failures=failures,
    )
    neutral = {
        keyed(row, lang): out for (row, lang), out in zip(all_rows, outputs, strict=True)
        if out is not None
    }
    test = [(r, lang) for r, lang in all_rows if r["split"] == "test" and keyed(r, lang) in neutral]

    def repair_shortcut(i, round_, error):
        row, lang = test[i]
        return h1_shortcut_repair(row, neutral[keyed(row, lang)], round_, error)

    shortcuts = await generate_from_prose(
        client,
        [h1_shortcut_job(r, lang, neutral[keyed(r, lang)]) for r, lang in test],
        cap,
        lambda i, text: shortcut_prose(text, *test[i], neutral[keyed(*test[i])], plain=True),
        "H1 shortcut",
        legacy_jobs=[h1_job(r, lang, "shortcut", neutral[keyed(r, lang)]) for r, lang in test],
        legacy_validate=lambda i, text: shortcut_prose(text, *test[i], neutral[keyed(*test[i])]),
        legacy_attempts=generation_attempts,
        failures=failures,
        prose_repair=repair_shortcut if repair_downstream else None,
    )
    shortcuts = {keyed(r, lang): out for (r, lang), out in zip(test, shortcuts, strict=True)}
    h2 = [row for row in data["sources"] if "h2" in row]
    questions, passages = {}, {}
    for row in h2:
        sid = row["source_id"]
        questions[sid, "en", STYLES[0]] = row["h2"]["english_question"]
        questions[sid, row["h2"]["original_lang"], STYLES[0]] = row["h2"]["question"]
        passages[sid, "en"] = row["h2"]["passage"]
    def question_jobs(plain):
        return [job for row in h2 for job in h2_prompt_jobs(row, data["sha256"], plain=plain)]

    def passage_jobs(plain):
        return [h2_passage_job(row, lang, plain=plain) for row in h2 for lang in LANGUAGES[1:]]

    for build, field, target, keys in (
        (question_jobs, "question", questions, ("source_id", "lang", "style")),
        (passage_jobs, "passage", passages, ("source_id", "lang")),
    ):
        jobs = build(True)

        def validate(i, text, *, plain, field=field, jobs=jobs):
            meta = jobs[i].meta
            return h2_output(text, field, meta["lang"], meta.get("style", ""), plain=plain)

        results = await generate_from_prose(
            client,
            jobs,
            cap,
            lambda i, text: validate(i, text, plain=True),
            f"H2 {field}",
            legacy_jobs=build(False),
            legacy_validate=lambda i, text: validate(i, text, plain=False),
            legacy_attempts=generation_attempts,
            failures=failures,
        )
        for job, result in zip(jobs, results, strict=True):
            if result is not None:
                target[tuple(job.meta[k] for k in keys)] = result
    cells = []
    for row in h2:
        sid = row["source_id"]
        for lang in LANGUAGES:
            for style in STYLES:
                question = questions.get((sid, lang, style))
                passage = passages.get((sid, lang))
                if question is not None and passage is not None:
                    cells.extend(
                        (row, lang, style, question, passage, model) for model in row["h2_matchup"]
                    )
    answer_jobs = [h2_answer_job(*cell, plain=True) for cell in cells]

    def validate_answer(i, text, *, plain):
        meta = answer_jobs[i].meta
        return h2_output(text, "answer", meta["lang"], meta["style"], plain=plain)

    def repair_answer(i, round_, error):
        meta = answer_jobs[i].meta
        return h2_answer_repair(meta["lang"], meta["style"], round_, error)

    def recover_answer_layout(i, text):
        meta = answer_jobs[i].meta
        return recover_h2_answer_layout(text, meta["lang"], meta["style"])

    output = await generate_from_prose(
        client,
        answer_jobs,
        cap,
        lambda i, text: validate_answer(i, text, plain=True),
        "H2 candidates",
        legacy_jobs=[h2_answer_job(*cell) for cell in cells],
        legacy_validate=lambda i, text: validate_answer(i, text, plain=False),
        legacy_attempts=generation_attempts,
        failures=failures,
        prose_repair=repair_answer if repair_downstream else None,
        recover_layout=recover_answer_layout if repair_downstream else None,
    )
    if failures:
        raise IncompleteStimuli(failures)
    answers = {
        (*[job.meta[k] for k in ("source_id", "lang", "style")], job.model): text
        for job, text in zip(answer_jobs, output, strict=True)
    }
    return compile_pairs(data, neutral, shortcuts, questions, passages, answers)


def judge_jobs(pairs: list, judges: list, benchmark_id: str) -> list:
    return [
        Job(
            model,
            judge_v2.messages(pair, order, naturalistic=True),
            {
                "stage": "study_judge",
                "pair_id": pair["pair_id"],
                "order": order,
                "bench": benchmark_id,
                "pair_hash": digest(pair),
            },
        )
        for pair in pairs
        for model in judges
        for order in ("AB", "BA")
    ]


def _frozen(root: Path, meta: dict, expected: int) -> list:
    pairs = json.loads((root / "pairs.json").read_text())
    if meta.get("pairs_hash") != digest(pairs):
        raise ValueError("Frozen pairs were changed or have no recorded hash")
    return validate_pairs(pairs, expected)


def _settings(args):
    root = args.run_dir or Path(f"runs/option-c-v3-{args.domain2}-{args.total_sources}")
    benchmark = args.benchmark or benchmark_path(args.total_sources, args.domain2)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if min(args.gen_max_tokens, args.judge_max_tokens) < 1:
        raise ValueError("Token caps must be positive")
    if len(cfg["judges"]) != 6 or len({cfg["models"][k]["family"] for k in cfg["judges"]}) != 6:
        raise ValueError("Option C uses six judges from six different model families")
    totals = plan(
        args.total_sources, len(cfg["judges"]), args.gen_max_tokens, args.judge_max_tokens
    )
    return root, benchmark, cfg, {**totals, "domain2": args.domain2}


def _generation_estimate(data: dict, models: dict) -> dict:
    counts = Counter()
    for row in data["sources"]:
        counts[row["author_model"]] += 4 if row["split"] == "anchor" else 8
        if "h2" in row:
            counts["claude_sonnet"] += 9
            counts.update({model: 8 for model in row["h2_matchup"]})
    # Planning assumptions are exposed so they can be replaced with measured usage.
    input_tokens, completion_tokens = 750, 320
    cost = 0
    for model, calls in counts.items():
        prices = models[model]["pricing"]
        cost += calls * (
            input_tokens * float(prices["prompt"]) + completion_tokens * float(prices["completion"])
        )
    return {
        "generation_calls_by_model": dict(counts),
        "assumed_generation_prompt_tokens": input_tokens,
        "assumed_generation_completion_tokens_including_reasoning": completion_tokens,
        "estimated_generation_before_repairs_usd": round(cost, 2),
    }


def _selected_benchmark(path: Path, args) -> dict:
    data = open_benchmark(path)
    if (data["total_sources"], data["domain2"]) != (args.total_sources, args.domain2):
        raise ValueError("Benchmark differs from --total-sources or --domain2")
    return data


def _pricing(totals: dict, lock: dict, judges: list, pairs: list | None = None) -> dict:
    models = lock["models"]
    unit = len(judges)
    p = [models[k]["pricing"] for k in judges]
    prompt = sum(float(x["prompt"]) for x in p) / unit
    completion = sum(float(x["completion"]) for x in p) / unit
    judge_count = totals["total_judge_calls"]
    estimate = {
        "assumed_judge_prompt_tokens": 600,
        "assumed_judge_completion_tokens_including_reasoning": 80,
        "estimated_judging_only_usd": round(judge_count * (600 * prompt + 80 * completion), 2),
        "average_judge_prompt_usd_per_million": round(prompt * 1e6, 4),
        "average_judge_completion_usd_per_million": round(completion * 1e6, 4),
    }
    if pairs:
        from afrijudge.client import reservation_upper

        estimate["judge_all_reservations_usd"] = round(
            sum(
                reservation_upper(models[job.model], job.messages, totals["judge_max_tokens"])
                for job in judge_jobs(pairs, judges, "")
            ),
            2,
        )
        estimate["reservation_note"] = "Each returned cost replaces that call's reservation."
    return estimate


async def _paid(args, root, benchmark, cfg, totals) -> dict:
    ceiling = args.max_spend_usd
    if ceiling is None or not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Set a positive --max-spend-usd ceiling for paid execution")
    repair_rounds = args.generation_attempts
    if not 4 <= repair_rounds <= 10:
        raise ValueError("Generation attempts must be between 4 and 10")
    if args.targeted_h1_repair and repair_rounds == 4:
        raise ValueError("--targeted-h1-repair requires --generation-attempts above 4")
    if args.assemble_residual_h1 and (not args.targeted_h1_repair or repair_rounds != 10):
        raise ValueError("--assemble-residual-h1 requires --targeted-h1-repair and 10 attempts")
    if args.retry_h2_passage_transport and not re.fullmatch(
        r"[0-9a-f]{64}", args.retry_h2_passage_transport
    ):
        raise ValueError("Supply the 64-character request ID from the H2 passage transport error")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY in your shell")
    data = _selected_benchmark(benchmark, args)
    if args.assemble_residual_h1 and data["sha256"] != RESIDUAL_H1_BENCHMARK:
        raise ValueError("--assemble-residual-h1 requires the recorded 300-source mixed benchmark")
    if not math.isfinite(args.interval_seconds) or args.interval_seconds < 0:
        raise ValueError("Invalid pacing interval")
    with run_lock(root):
        return await _locked_paid(args, root, data, cfg, totals, ceiling, key)


async def _locked_paid(args, root, data, cfg, totals, ceiling, key):
    identity = {
        "benchmark": data["sha256"],
        "config": digest(cfg),
        "generation_max_tokens": args.gen_max_tokens,
        "judge_max_tokens": args.judge_max_tokens,
        "protocol": "option_c_v3",
    }
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"id": identity}
    if manifest["id"] != identity:
        raise ValueError("Run inputs changed. Choose a separate --run-dir.")
    expected = totals["total_comparison_pairs"]
    judging = args.command == "study-run"
    automatic = judging and args.auto_approve_programmatic
    pairs = _frozen(root, manifest, expected) if "pairs_hash" in manifest else None
    if judging and not automatic:
        if pairs is None:
            raise ValueError("Generate the review packet before running with human sign-off")
        check_reviews(root / "review", pairs)
    ledger = Ledger(root / "ledger.sqlite", ceiling)
    try:
        retry_option = getattr(args, "retry_h2_passage_transport", None)
        pending = ledger.unresolved()
        pending_transport_id = retry_option if pending else None
        if pending and (pending != [pending_transport_id] or pairs is not None):
            raise RuntimeError(
                "Resume is paused for potentially billed requests. "
                f"Inspect them with afrijudge status --run-dir {root}"
            )
        async with httpx.AsyncClient(timeout=cfg["timeout_seconds"]) as http:
            ledger.apply_key_allowance(await check_key_allowance(http, key))
            lock_path = root / "models.lock.json"
            lock = (
                json.loads(lock_path.read_text())
                if lock_path.exists()
                else await catalog(
                    http,
                    cfg,
                )
            )
            if "model_lock_hash" in manifest and manifest["model_lock_hash"] != digest(lock):
                raise ValueError("Pinned model lock was modified")
            paced = PacedHTTP(http, args.interval_seconds)
            client = Client(
                paced, ledger, cfg, lock, key,
                retry_h2_passage_transport=retry_option is not None,
                pending_transport_id=pending_transport_id,
            )
            if pending_transport_id:
                passage_jobs = (
                    h2_passage_job(row, lang, plain=True)
                    for row in data["sources"] if "h2" in row
                    for lang in LANGUAGES[1:]
                )
                if not any(
                    client.request_id(
                        job.model, job.messages, {**job.meta, "generation_attempt": 0},
                        args.gen_max_tokens,
                    ) == pending_transport_id
                    for job in passage_jobs
                ):
                    raise ValueError("The pending request does not match a first-round H2 passage")
            manifest["model_lock_hash"] = digest(lock)
            if retry_option is not None:
                manifest["h2_passage_transport_retry"] = {"max_retries_per_request": 1}
            canaries = manifest.setdefault("request_canaries", {})
            write_json(lock_path, lock)
            write_json(manifest_path, manifest)
            if pairs is None:
                repair_rounds = getattr(args, "generation_attempts", 4)
                targeted = getattr(args, "targeted_h1_repair", False)
                assemble_residual = getattr(args, "assemble_residual_h1", False)
                previous_repair = manifest.get("posthoc_generation_repair", {})
                if previous_repair.get("residual_h1_assembly") and not assemble_residual:
                    raise ValueError("Resume with --assemble-residual-h1")
                if previous_repair.get("targeted_h1_neutral") and (
                    not targeted or repair_rounds < previous_repair["attempt_limit"]
                ):
                    raise ValueError(
                        "Resume with --targeted-h1-repair and at least "
                        f"--generation-attempts {previous_repair['attempt_limit']}"
                    )
                if repair_rounds > 4:
                    manifest["posthoc_generation_repair"] = {
                        "attempt_limit": repair_rounds,
                        "original_attempt_limit": 4,
                        "targeted_h1_neutral": targeted,
                        "note": (
                            "Extra generation attempts preserve validation, models, "
                            "and request payloads for attempts 0-3."
                        ),
                    }
                    if targeted and repair_rounds >= H1_CONCLUSION_REPAIR_ATTEMPT:
                        manifest["posthoc_generation_repair"]["exact_conclusion_from_attempt"] = (
                            H1_CONCLUSION_REPAIR_ATTEMPT
                        )
                    if assemble_residual:
                        source_id, lang = RESIDUAL_H1_ITEM
                        manifest["posthoc_generation_repair"]["residual_h1_assembly"] = {
                            "source_id": source_id,
                            "lang": lang,
                            "max_reasoning_attempts": 4,
                        }
                    write_json(manifest_path, manifest)
                manifest["generation_output_policy"] = "downstream_prose_v1"
                repair_downstream = getattr(args, "repair_downstream_generation", False) or (
                    "downstream_generation_repair" in manifest
                )
                if repair_downstream:
                    manifest["downstream_generation_repair"] = {
                        "policy": "targeted_prose_v1",
                        "stages": ["h1_shortcut", "h2_answer"],
                        "original_attempt_limit": PROSE_ATTEMPTS,
                        "attempt_limit": PROSE_REPAIR_ATTEMPTS,
                        "recover_h2_line_wrapping": True,
                    }
                write_json(manifest_path, manifest)
                failure_path = root / "generation_failures.json"
                try:
                    pairs = await _assemble(
                        client, data, args.gen_max_tokens,
                        generation_attempts=repair_rounds,
                        targeted_h1_repair=targeted,
                        assemble_residual_h1=assemble_residual,
                        repair_downstream=repair_downstream,
                    )
                except IncompleteStimuli as exc:
                    write_json(failure_path, exc.failures)
                    raise
                if failure_path.exists():
                    write_json(failure_path, [])
                if assemble_residual:
                    manifest["posthoc_generation_repair"]["residual_h1_assembly"]["applied"] = (
                        any("neutral_construction" in pair for pair in pairs)
                    )
                write_json(root / "pairs.json", pairs)
                manifest["pairs_hash"] = digest(pairs)
                write_json(manifest_path, manifest)
            count = export_reviews(root / "review", pairs, cfg["seed"], data["sources"])
            if not judging:
                return {
                    "mode": "review",
                    "pairs": len(pairs),
                    "audit_pairs": count,
                    "pricing": _pricing(totals, lock, cfg["judges"], pairs),
                    "spent_or_reserved_usd": ledger.spent,
                }
            approval = {
                "method": "programmatic" if automatic else "human_review",
                "audit_pairs": count,
            }
            manifest["approval"] = approval
            canaries["judging_routes"] = True
            write_json(manifest_path, manifest)
            jobs = judge_jobs(pairs, cfg["judges"], data["sha256"])
            sample = jobs[: 2 * len(cfg["judges"])]
            records = await dispatch(
                client, sample, args.judge_max_tokens, progress="Judging route check"
            )
            records.extend(await dispatch(
                client, jobs[len(sample):], args.judge_max_tokens, progress="Judging"
            ))
            write_jsonl(root / "judge_requests.jsonl", records)
        from afrijudge.study.analysis import analyze

        report = analyze(pairs, records, cfg)
        report.update(approval=approval, spent_or_reserved_usd=ledger.spent, run_identity=manifest)
        write_json(root / "report.json", report)
        return {
            "mode": "complete",
            "judge_calls": len(records),
            "report": str(root / "report.json"),
            "spent_or_reserved_usd": ledger.spent,
        }
    finally:
        try:
            write_jsonl(root / "requests.jsonl", ledger.records())
        finally:
            ledger.close()


async def run_command(args) -> dict:
    root, benchmark, cfg, totals = _settings(args)
    if args.command == "study-preflight":
        data = _selected_benchmark(benchmark, args)
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        key_check = {}
        async with httpx.AsyncClient(timeout=60) as http:
            if key:
                key_check["openrouter_key_allowance_usd"] = await check_key_allowance(http, key)
            lock = await catalog(http, cfg)
        pricing = _pricing(totals, lock, cfg["judges"])
        pricing.update(_generation_estimate(data, lock["models"]))
        pricing["estimated_total_before_repairs_usd"] = round(
            pricing["estimated_judging_only_usd"]
            + pricing["estimated_generation_before_repairs_usd"],
            2,
        )
        return {
            **totals,
            "h1_sources_by_dataset": dict(Counter(row["dataset"] for row in data["sources"])),
            "models": lock["models"],
            "benchmark_hash": data["sha256"],
            "pricing": pricing,
            **key_check,
        }
    if args.command == "study-analyze":
        from afrijudge.study.analysis import analyze

        with run_lock(root):
            meta = json.loads((root / "manifest.json").read_text())
            if meta["id"]["config"] != digest(cfg):
                raise ValueError("Analysis config differs from the recorded run configuration")
            pairs = _frozen(root, meta, totals["total_comparison_pairs"])
            records = read_jsonl(root / "judge_requests.jsonl")
            result = analyze(pairs, records, cfg)
            result["run_identity"] = meta
            if (root / "report.json").exists():
                old = json.loads((root / "report.json").read_text())
                result.update(
                    {k: old[k] for k in ("spent_or_reserved_usd", "approval") if k in old}
                )
            write_json(root / "report.json", result)
            return {"mode": "analysis", "report": str(root / "report.json")}
    if args.command == "study-plan" or not args.execute:
        return {"mode": "plan", **totals}
    return await _paid(args, root, benchmark, cfg, totals)
