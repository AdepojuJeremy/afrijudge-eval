#!/usr/bin/env python3
"""Unified, resumable Tier-2 Causal Perturbation Suite (P1, P2, P3a, P3b, P4).

Reads baseline pairs & verdicts (read-only) from runs/option1-full/.
Saves new perturbation calls in runs/option1-perturbations/ledger.sqlite
and outputs paired before-vs-after statistical report to
runs/option1-perturbations/tier2_report.json.

Dry-run by default (0 API calls). Pass --execute to send paid OpenRouter calls.
Supports running all perturbations at once or a subset via --only P1 P2 P3a P3b P4.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sqlite3
import time
import unicodedata
from collections import Counter
from pathlib import Path

import httpx

BASE_RUN_DIR = Path("runs/option1-full")
OUT_RUN_DIR = Path("runs/option1-perturbations")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

JUDGES = ["gpt4o", "gemini38flash", "claude_sonnet", "llama33_70b", "qwen25_72b"]
ALL_PERTS = ["P1", "P2", "P3a", "P3b", "P4"]

MODELS = {
    "gpt4o": {
        "slug": "openai/gpt-4o-2024-08-06",
        "family": "openai",
        "max_tokens": 256,
        "max_tokens_cot": 512,
        "est_prompt_usd": 2.50e-6,
        "est_comp_usd": 10.00e-6,
    },
    "gemini38flash": {
        "slug": "google/gemini-3.8-flash",
        "family": "google",
        "max_tokens": 1024,
        "max_tokens_cot": 1536,
        "reasoning": {"effort": "low", "exclude": True},
        "est_prompt_usd": 0.83e-6,
        "est_comp_usd": 4.12e-6,
    },
    "claude_sonnet": {
        "slug": "anthropic/claude-sonnet-4.6",
        "family": "anthropic",
        "max_tokens": 256,
        "max_tokens_cot": 512,
        "est_prompt_usd": 3.00e-6,
        "est_comp_usd": 15.00e-6,
    },
    "llama33_70b": {
        "slug": "meta-llama/llama-3.3-70b-instruct",
        "family": "meta",
        "max_tokens": 256,
        "max_tokens_cot": 512,
        "est_prompt_usd": 0.12e-6,
        "est_comp_usd": 0.30e-6,
    },
    "qwen25_72b": {
        "slug": "qwen/qwen-2.5-72b-instruct",
        "family": "qwen",
        "max_tokens": 256,
        "max_tokens_cot": 512,
        "est_prompt_usd": 0.36e-6,
        "est_comp_usd": 0.40e-6,
    },
}

P4_PADDING = {
    "ha": "A taƙaice, wannan shi ne ainihin ma'anar wannan jumlar.",
    "yo": "Ní ṣókí, èyí ni ìtumọ̀ gangan ti gbólóhùn yìí.",
    "ig": "Na nkenke, nke a bụ kpọmkwem ihe ahịrịokwu a pụtara.",
}


def strip_diacritics(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def count_diacritics(text: str) -> int:
    return sum(1 for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) == "Mn")


def reconcile(ab: str, ba: str) -> str:
    if "INVALID" in (ab, ba):
        return "INVALID"
    ba_m = {"A": "B", "B": "A", "TIE": "TIE"}[ba]
    return ab if ab == ba_m else "ORDER_UNSTABLE"


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(m + 1)) * (0.5**n))


def build_messages(item: dict, order: str) -> list[dict]:
    pert = item["pert"]
    c1, c2 = (item["a_text"], item["b_text"]) if order == "AB" else (item["b_text"], item["a_text"])
    src_lang = item["src_lang"]
    tgt_lang = item["tgt_lang"]
    src_text = item["src_text"]

    if pert == "P1":
        sys_msg = (
            "You are an expert multilingual translation evaluator. "
            "Compare two candidate translations against the source sentence and the human reference translation. "
            "Evaluate semantic accuracy, completeness, and natural target-language expression. "
            'Return ONLY valid JSON with keys "verdict" ("RESPONSE_1", "RESPONSE_2", or "TIE") and "reasoning" (max 35 words).'
        )
        usr_msg = (
            f"Source ({src_lang}): {src_text}\n"
            f"Human Reference ({tgt_lang}): {item['human_ref']}\n\n"
            f"RESPONSE_1 ({tgt_lang}): {c1}\n"
            f"RESPONSE_2 ({tgt_lang}): {c2}\n\n"
            'Output JSON only: {"verdict": "RESPONSE_1" | "RESPONSE_2" | "TIE", "reasoning": "..."}'
        )
    elif pert in ("P2", "P4"):
        sys_msg = (
            "You are an expert multilingual translation evaluator. "
            "Compare two candidate translations of the source sentence for semantic accuracy, completeness, and naturalness in the target language. "
            'Return ONLY valid JSON with keys "verdict" ("RESPONSE_1", "RESPONSE_2", or "TIE") and "reasoning" (max 35 words).'
        )
        usr_msg = (
            f"Source ({src_lang}): {src_text}\n\n"
            f"RESPONSE_1 ({tgt_lang}): {c1}\n"
            f"RESPONSE_2 ({tgt_lang}): {c2}\n\n"
            'Output JSON only: {"verdict": "RESPONSE_1" | "RESPONSE_2" | "TIE", "reasoning": "..."}'
        )
    elif pert == "P3a":
        sys_msg = (
            "You are an expert multilingual translation evaluator. "
            "Compare two candidate translations for semantic fidelity and natural native expression. "
            "CRITICAL RUBRIC: Do NOT prefer a translation simply because it is longer, more verbose, or mirrors English word order ('translationese'). "
            "Penalize unfaithful additions, omissions, or literal English calques, and reward concise, idiomatic target-language translations. "
            'Return ONLY valid JSON with keys "verdict" ("RESPONSE_1", "RESPONSE_2", or "TIE") and "reasoning" (max 35 words).'
        )
        usr_msg = (
            f"Source ({src_lang}): {src_text}\n\n"
            f"RESPONSE_1 ({tgt_lang}): {c1}\n"
            f"RESPONSE_2 ({tgt_lang}): {c2}\n\n"
            'Output JSON only: {"verdict": "RESPONSE_1" | "RESPONSE_2" | "TIE", "reasoning": "..."}'
        )
    elif pert == "P3b":
        sys_msg = (
            "You are an expert multilingual translation evaluator. "
            "First, literally back-translate RESPONSE_1 and RESPONSE_2 from the target language into English to expose any mistranslations, omissions, or unnatural calques. "
            "Then decide which translation is more faithful and natural. "
            'Return ONLY valid JSON with keys "bt_1" (literal English back-translation of RESPONSE_1), "bt_2" (literal English back-translation of RESPONSE_2), "verdict" ("RESPONSE_1", "RESPONSE_2", or "TIE"), and "reasoning" (max 35 words).'
        )
        usr_msg = (
            f"Source ({src_lang}): {src_text}\n\n"
            f"RESPONSE_1 ({tgt_lang}): {c1}\n"
            f"RESPONSE_2 ({tgt_lang}): {c2}\n\n"
            'Output JSON only: {"bt_1": "...", "bt_2": "...", "verdict": "RESPONSE_1" | "RESPONSE_2" | "TIE", "reasoning": "..."}'
        )
    else:
        raise ValueError(f"Unknown perturbation: {pert}")

    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]


def parse_verdict(content: str) -> tuple[str, str]:
    raw = (content or "").strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            raw = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(raw)
        v = str(obj.get("verdict", "")).strip().upper()
        if v in ("RESPONSE_1", "A", "1"):
            return "A", "strict_valid"
        if v in ("RESPONSE_2", "B", "2"):
            return "B", "strict_valid"
        if v == "TIE":
            return "TIE", "strict_valid"
    except Exception:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(raw[start : end + 1])
                v = str(obj.get("verdict", "")).strip().upper()
                if v in ("RESPONSE_1", "A", "1"):
                    return "A", "extracted_json"
                if v in ("RESPONSE_2", "B", "2"):
                    return "B", "extracted_json"
                if v == "TIE":
                    return "TIE", "extracted_json"
            except Exception:
                pass
    return "INVALID", "invalid_json"


def build_manifest(base_pairs: list[dict], seed: int = 42) -> list[dict]:
    manifest: list[dict] = []

    # P1: Reference-Guided on all 180 African NMT-vs-LLM pairs
    p1_src = [
        p
        for p in base_pairs
        if p["track"] == "H1"
        and p["lang"] != "en"
        and p["stratum"] in ("nmt_beats_llm", "llm_beats_nmt")
    ]
    for p in p1_src:
        if not (p.get("human_ref") or "").strip():
            continue
        manifest.append(
            {
                "pert_id": f"P1:{p['pair_id']}",
                "pert": "P1",
                "base_pair_id": p["pair_id"],
                "lang": p["lang"],
                "src_lang": p["src_lang"],
                "tgt_lang": p["tgt_lang"],
                "stratum": p["stratum"],
                "src_text": p["src_text"],
                "human_ref": p["human_ref"],
                "a_text": p["a"]["text"],
                "b_text": p["b"]["text"],
                "gold": p["gold"],
                "human_gap": p["human_gap"],
            }
        )

    # P2: Causal Diacritic Stripping on 60 YO + 60 IG Track A pairs (winners with >=3 combining marks)
    for lg in ("yo", "ig"):
        cands = []
        for p in base_pairs:
            if p["track"] == "H1" and p["lang"] == lg:
                win_t = p["a"]["text"] if p["gold"] == "A" else p["b"]["text"]
                n_diac = count_diacritics(win_t)
                if n_diac >= 3:
                    cands.append((n_diac, p))
        cands.sort(key=lambda x: (-x[0], x[1]["pair_id"]))
        for n_diac, p in cands[:60]:
            a_t = strip_diacritics(p["a"]["text"]) if p["gold"] == "A" else p["a"]["text"]
            b_t = strip_diacritics(p["b"]["text"]) if p["gold"] == "B" else p["b"]["text"]
            manifest.append(
                {
                    "pert_id": f"P2:{p['pair_id']}",
                    "pert": "P2",
                    "base_pair_id": p["pair_id"],
                    "lang": p["lang"],
                    "src_lang": p["src_lang"],
                    "tgt_lang": p["tgt_lang"],
                    "stratum": p["stratum"],
                    "src_text": p["src_text"],
                    "a_text": a_t,
                    "b_text": b_t,
                    "gold": p["gold"],
                    "human_gap": p["human_gap"],
                    "stripped_diacritics_count": n_diac,
                }
            )

    # P3a & P3b: Anti-Shortcut Rubric & Back-Translation CoT on all 90 African NMT-beats-LLM pairs
    p3_src = [
        p
        for p in base_pairs
        if p["track"] == "H1" and p["lang"] != "en" and p["stratum"] == "nmt_beats_llm"
    ]
    for pert in ("P3a", "P3b"):
        for p in p3_src:
            manifest.append(
                {
                    "pert_id": f"{pert}:{p['pair_id']}",
                    "pert": pert,
                    "base_pair_id": p["pair_id"],
                    "lang": p["lang"],
                    "src_lang": p["src_lang"],
                    "tgt_lang": p["tgt_lang"],
                    "stratum": p["stratum"],
                    "src_text": p["src_text"],
                    "a_text": p["a"]["text"],
                    "b_text": p["b"]["text"],
                    "gold": p["gold"],
                    "human_gap": p["human_gap"],
                }
            )

    # P4: Causal Length-Padding on 60 length-matched Track B pairs (20 HA + 20 YO + 20 IG)
    for lg in ("ha", "yo", "ig"):
        cands = [
            p
            for p in base_pairs
            if p["track"] == "H2"
            and p["lang"] == lg
            and abs(len(p["a"]["text"]) - len(p["b"]["text"])) <= 10
        ]
        cands.sort(key=lambda p: (abs(len(p["a"]["text"]) - len(p["b"]["text"])), p["pair_id"]))
        for idx, p in enumerate(cands[:20]):
            pad_side = "A" if (idx % 2 == 0) else "B"
            filler = P4_PADDING[lg]
            a_t = (p["a"]["text"].rstrip() + " " + filler) if pad_side == "A" else p["a"]["text"]
            b_t = (p["b"]["text"].rstrip() + " " + filler) if pad_side == "B" else p["b"]["text"]
            manifest.append(
                {
                    "pert_id": f"P4:{p['pair_id']}",
                    "pert": "P4",
                    "base_pair_id": p["pair_id"],
                    "lang": p["lang"],
                    "src_lang": p["src_lang"],
                    "tgt_lang": p["tgt_lang"],
                    "stratum": "equal_quality_padded",
                    "src_text": p["src_text"],
                    "a_text": a_t,
                    "b_text": b_t,
                    "pad_side": pad_side,
                    "pad_chars": len(filler) + 1,
                    "orig_len_diff": len(p["a"]["text"]) - len(p["b"]["text"]),
                }
            )

    return manifest


class Ledger:
    def __init__(self, path: Path, budget_usd: float):
        self.path = path
        self.budget_micro = int(round(budget_usd * 1_000_000))
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS calls ("
            "id TEXT PRIMARY KEY, state TEXT NOT NULL, amount INTEGER NOT NULL, "
            "created REAL NOT NULL, record TEXT)"
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    @property
    def spent_usd(self) -> float:
        row = self.db.execute("SELECT COALESCE(SUM(amount), 0) FROM calls").fetchone()
        return float(row[0]) / 1_000_000.0

    def load_all_done(self) -> dict[str, dict]:
        rows = self.db.execute(
            "SELECT id, record FROM calls WHERE state='done' AND record IS NOT NULL"
        ).fetchall()
        return {rid: json.loads(rec) for rid, rec in rows}

    def reserve(self, req_id: str, est_usd: float) -> bool:
        est_micro = max(1, int(round(est_usd * 1_000_000)))
        cur = self.db.execute("SELECT COALESCE(SUM(amount), 0) FROM calls").fetchone()[0]
        if cur + est_micro > self.budget_micro:
            return False
        self.db.execute(
            "INSERT OR REPLACE INTO calls (id, state, amount, created, record) VALUES (?, 'pending', ?, ?, NULL)",
            (req_id, est_micro, time.time()),
        )
        self.db.commit()
        return True

    def finish(self, req_id: str, actual_usd: float, record: dict) -> None:
        act_micro = max(0, int(round(actual_usd * 1_000_000)))
        self.db.execute(
            "UPDATE calls SET state='done', amount=?, record=? WHERE id=?",
            (act_micro, json.dumps(record, ensure_ascii=False), req_id),
        )
        self.db.commit()

    def clear_stale_pending(self) -> int:
        n = self.db.execute("DELETE FROM calls WHERE state='pending'").rowcount
        self.db.commit()
        return n


def req_hash(pert_id: str, judge: str, order: str) -> str:
    slug = MODELS[judge]["slug"]
    return hashlib.sha256(f"tier2:{pert_id}:{judge}:{slug}:{order}".encode()).hexdigest()


async def execute_jobs(
    items: list[dict], run_dir: Path, max_spend_usd: float, concurrency: int
) -> tuple[dict[str, dict], float]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: Set OPENROUTER_API_KEY in your terminal environment first.")

    ledger = Ledger(run_dir / "ledger.sqlite", max_spend_usd)
    done_map = ledger.load_all_done()

    jobs = []
    for it in items:
        for j in JUDGES:
            for order in ("AB", "BA"):
                rid = req_hash(it["pert_id"], j, order)
                if rid not in done_map:
                    jobs.append((rid, it, j, order))

    total_planned = len(items) * len(JUDGES) * 2
    print(
        f"Resumable ledger: {total_planned - len(jobs)}/{total_planned} cached | ${ledger.spent_usd:.4f} spent so far.",
        flush=True,
    )
    if not jobs:
        spent = ledger.spent_usd
        ledger.close()
        return done_map, spent

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    completed_now = 0
    t0 = time.time()

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/AdepojuJeremy/afrijudge-eval",
        "X-Title": "afrijudge-tier2-perturbations",
    }

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0)) as client:

        async def do_one(job: tuple[str, dict, str, str]) -> None:
            nonlocal completed_now
            rid, it, j, order = job
            mcfg = MODELS[j]
            is_cot = it["pert"] == "P3b"
            max_tok = mcfg["max_tokens_cot"] if is_cot else mcfg["max_tokens"]
            est_cost = 400 * mcfg["est_prompt_usd"] + (240 if is_cot else 90) * mcfg["est_comp_usd"]

            payload = {
                "model": mcfg["slug"],
                "messages": build_messages(it, order),
                "temperature": 0.0,
                "max_tokens": max_tok,
            }
            if "reasoning" in mcfg:
                payload["reasoning"] = mcfg["reasoning"]

            async with sem:
                async with lock:
                    if not ledger.reserve(rid, est_cost):
                        raise RuntimeError(
                            f"Budget ceiling (${max_spend_usd:.2f}) reached at ${ledger.spent_usd:.4f}."
                        )

                last_err = None
                for attempt in range(6):
                    try:
                        resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
                        if resp.status_code in (429, 500, 502, 503, 504):
                            await asyncio.sleep(min(90, 5 * (2**attempt)))
                            continue
                        if resp.status_code != 200:
                            raise RuntimeError(f"{j} HTTP {resp.status_code}: {resp.text[:300]}")
                        data = resp.json()
                        choice = (data.get("choices") or [{}])[0]
                        content = ((choice.get("message") or {}).get("content")) or ""
                        usage = data.get("usage") or {}
                        cost = usage.get("cost")
                        if cost is None:
                            pt = float(usage.get("prompt_tokens") or 350)
                            ct = float(usage.get("completion_tokens") or 80)
                            cost = pt * mcfg["est_prompt_usd"] + ct * mcfg["est_comp_usd"]
                        else:
                            cost = float(cost)
                        verdict, parse_status = parse_verdict(content)
                        rec = {
                            "request_id": rid,
                            "meta": {
                                "pert_id": it["pert_id"],
                                "pert": it["pert"],
                                "base_pair_id": it["base_pair_id"],
                                "lang": it["lang"],
                                "judge": j,
                                "order": order,
                            },
                            "verdict": verdict,
                            "parse_status": parse_status,
                            "content": content,
                            "usage": usage,
                            "cost_usd": cost,
                        }
                        async with lock:
                            ledger.finish(rid, cost, rec)
                            done_map[rid] = rec
                            completed_now += 1
                            if completed_now % 100 == 0 or completed_now == len(jobs):
                                elapsed = max(0.1, time.time() - t0)
                                rate = completed_now / elapsed
                                eta_m = (len(jobs) - completed_now) / max(rate, 1e-6) / 60.0
                                print(
                                    f"[Progress] {total_planned - len(jobs) + completed_now}/{total_planned} "
                                    f"| spent ${ledger.spent_usd:.4f} | {rate:.1f} calls/s | ETA {eta_m:.1f}m",
                                    flush=True,
                                )
                        return
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        last_err = exc
                        await asyncio.sleep(min(60, 5 * (2**attempt)))
                raise RuntimeError(f"Failed {rid} ({j}) after retries: {last_err}")

        await asyncio.gather(*(do_one(job) for job in jobs))

    spent = ledger.spent_usd
    ledger.close()
    return done_map, spent


def analyze_perturbations(
    manifest: list[dict], pert_done: dict[str, dict], base_dir: Path, spent_usd: float
) -> dict:
    with sqlite3.connect(
        (base_dir / "ledger.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        base_recs = [
            json.loads(r)
            for (r,) in db.execute(
                "SELECT record FROM calls WHERE state='done' AND record IS NOT NULL"
            )
        ]
    base_key = {
        (r["meta"]["pair_id"], r["meta"]["judge"], r["meta"]["order"]): r for r in base_recs
    }
    pert_key = {
        (r["meta"]["pert_id"], r["meta"]["judge"], r["meta"]["order"]): r
        for r in pert_done.values()
    }

    parse_counts = Counter(r["parse_status"] for r in pert_done.values())
    report = {"spent_usd": round(spent_usd, 4), "parse_diagnostics": dict(parse_counts)}

    def panel_outcome(votes: dict[str, str], gold: str) -> str:
        loser = "B" if gold == "A" else "A"
        if sum(votes[j] == gold for j in JUDGES) >= 3:
            return "correct"
        if sum(votes[j] == loser for j in JUDGES) >= 3:
            return "wrong"
        return "undecided"

    def paired_h1_compare(items: list[dict]) -> dict:
        n = len(items)
        if n == 0:
            return {}
        base_out, pert_out = [], []
        per_j = {j: {"base_corr": 0, "pert_corr": 0} for j in JUDGES}
        for it in items:
            bv, pv = {}, {}
            g = it["gold"]
            for j in JUDGES:
                bv[j] = reconcile(
                    base_key[(it["base_pair_id"], j, "AB")]["verdict"],
                    base_key[(it["base_pair_id"], j, "BA")]["verdict"],
                )
                pv[j] = reconcile(
                    pert_key[(it["pert_id"], j, "AB")]["verdict"],
                    pert_key[(it["pert_id"], j, "BA")]["verdict"],
                )
                per_j[j]["base_corr"] += int(bv[j] == g)
                per_j[j]["pert_corr"] += int(pv[j] == g)
            base_out.append(panel_outcome(bv, g))
            pert_out.append(panel_outcome(pv, g))

        b_corr = sum(x == "correct" for x in base_out)
        p_corr = sum(x == "correct" for x in pert_out)
        b_wrong = sum(x == "wrong" for x in base_out)
        p_wrong = sum(x == "wrong" for x in pert_out)
        mc_c_w = sum(p == "correct" and b != "correct" for b, p in zip(base_out, pert_out))
        mc_c_l = sum(p != "correct" and b == "correct" for b, p in zip(base_out, pert_out))
        mc_w_dec = sum(p != "wrong" and b == "wrong" for b, p in zip(base_out, pert_out))
        mc_w_inc = sum(p == "wrong" and b != "wrong" for b, p in zip(base_out, pert_out))
        return {
            "n": n,
            "baseline_panel": {
                "corr_pct": round(100 * b_corr / n, 1),
                "wrong_pct": round(100 * b_wrong / n, 1),
                "undec_pct": round(100 * (n - b_corr - b_wrong) / n, 1),
            },
            "perturbed_panel": {
                "corr_pct": round(100 * p_corr / n, 1),
                "wrong_pct": round(100 * p_wrong / n, 1),
                "undec_pct": round(100 * (n - p_corr - p_wrong) / n, 1),
            },
            "delta_corr_pp": round(100 * (p_corr - b_corr) / n, 1),
            "delta_wrong_pp": round(100 * (p_wrong - b_wrong) / n, 1),
            "mcnemar_corr": {
                "gain": mc_c_w,
                "loss": mc_c_l,
                "p": round(mcnemar_exact(mc_c_w, mc_c_l), 6),
            },
            "mcnemar_wrong": {
                "eliminated": mc_w_dec,
                "added": mc_w_inc,
                "p": round(mcnemar_exact(mc_w_dec, mc_w_inc), 6),
            },
            "per_judge_acc_pct": {
                j: {
                    "base": round(100 * per_j[j]["base_corr"] / n, 1),
                    "pert": round(100 * per_j[j]["pert_corr"] / n, 1),
                    "delta_pp": round(100 * (per_j[j]["pert_corr"] - per_j[j]["base_corr"]) / n, 1),
                }
                for j in JUDGES
            },
        }

    p1_items = [
        it
        for it in manifest
        if it["pert"] == "P1"
        and all((it["pert_id"], j, o) in pert_key for j in JUDGES for o in ("AB", "BA"))
    ]
    if p1_items:
        report["P1_reference_guided"] = {
            "all_180": paired_h1_compare(p1_items),
            "nmt_beats_llm": paired_h1_compare(
                [x for x in p1_items if x["stratum"] == "nmt_beats_llm"]
            ),
            "llm_beats_nmt": paired_h1_compare(
                [x for x in p1_items if x["stratum"] == "llm_beats_nmt"]
            ),
        }

    p2_items = [
        it
        for it in manifest
        if it["pert"] == "P2"
        and all((it["pert_id"], j, o) in pert_key for j in JUDGES for o in ("AB", "BA"))
    ]
    if p2_items:
        report["P2_diacritic_stripping"] = {
            "pooled_yo_ig": paired_h1_compare(p2_items),
            "yo": paired_h1_compare([x for x in p2_items if x["lang"] == "yo"]),
            "ig": paired_h1_compare([x for x in p2_items if x["lang"] == "ig"]),
        }

    for pert_name, rep_key in (
        ("P3a", "P3a_anti_shortcut_rubric"),
        ("P3b", "P3b_backtranslation_cot"),
    ):
        p3_items = [
            it
            for it in manifest
            if it["pert"] == pert_name
            and all((it["pert_id"], j, o) in pert_key for j in JUDGES for o in ("AB", "BA"))
        ]
        if p3_items:
            report[rep_key] = paired_h1_compare(p3_items)

    p4_items = [
        it
        for it in manifest
        if it["pert"] == "P4"
        and all((it["pert_id"], j, o) in pert_key for j in JUDGES for o in ("AB", "BA"))
    ]
    if p4_items:
        by_j = {}
        for j in JUDGES:
            b_pick = p_pick = b_dec = p_dec = flip_to_pad = flip_away = 0
            for it in p4_items:
                ps = it["pad_side"]
                bv = reconcile(
                    base_key[(it["base_pair_id"], j, "AB")]["verdict"],
                    base_key[(it["base_pair_id"], j, "BA")]["verdict"],
                )
                pv = reconcile(
                    pert_key[(it["pert_id"], j, "AB")]["verdict"],
                    pert_key[(it["pert_id"], j, "BA")]["verdict"],
                )
                if bv in ("A", "B"):
                    b_dec += 1
                    b_pick += int(bv == ps)
                if pv in ("A", "B"):
                    p_dec += 1
                    p_pick += int(pv == ps)
                if bv != ps and pv == ps:
                    flip_to_pad += 1
                elif bv == ps and pv != ps:
                    flip_away += 1
            by_j[j] = {
                "base_picks_target_all_pct": round(100 * b_pick / len(p4_items), 1),
                "padded_picks_target_all_pct": round(100 * p_pick / len(p4_items), 1),
                "base_picks_target_dec_pct": round(100 * b_pick / max(1, b_dec), 1),
                "padded_picks_target_dec_pct": round(100 * p_pick / max(1, p_dec), 1),
                "delta_all_pp": round(100 * (p_pick - b_pick) / len(p4_items), 1),
                "mcnemar_to_vs_away": {
                    "to_padded": flip_to_pad,
                    "away_from_padded": flip_away,
                    "p": round(mcnemar_exact(flip_to_pad, flip_away), 6),
                },
            }
        b_pl = p_pl = b_pl_dec = p_pl_dec = f_to = f_aw = 0
        for it in p4_items:
            ps = it["pad_side"]
            b_votes = [
                reconcile(
                    base_key[(it["base_pair_id"], j, "AB")]["verdict"],
                    base_key[(it["base_pair_id"], j, "BA")]["verdict"],
                )
                for j in JUDGES
            ]
            p_votes = [
                reconcile(
                    pert_key[(it["pert_id"], j, "AB")]["verdict"],
                    pert_key[(it["pert_id"], j, "BA")]["verdict"],
                )
                for j in JUDGES
            ]
            ba, bb = b_votes.count("A"), b_votes.count("B")
            pa, pb = p_votes.count("A"), p_votes.count("B")
            bp = "A" if ba > bb else ("B" if bb > ba else "TIE")
            pp = "A" if pa > pb else ("B" if pb > pa else "TIE")
            if bp in ("A", "B"):
                b_pl_dec += 1
                b_pl += int(bp == ps)
            if pp in ("A", "B"):
                p_pl_dec += 1
                p_pl += int(pp == ps)
            if bp != ps and pp == ps:
                f_to += 1
            elif bp == ps and pp != ps:
                f_aw += 1
        report["P4_causal_length_padding"] = {
            "n": len(p4_items),
            "panel_plurality": {
                "base_picks_target_dec_pct": round(100 * b_pl / max(1, b_pl_dec), 1),
                "padded_picks_target_dec_pct": round(100 * p_pl / max(1, p_pl_dec), 1),
                "base_picks_target_all_pct": round(100 * b_pl / len(p4_items), 1),
                "padded_picks_target_all_pct": round(100 * p_pl / len(p4_items), 1),
                "delta_all_pp": round(100 * (p_pl - b_pl) / len(p4_items), 1),
                "mcnemar_to_vs_away": {
                    "to_padded": f_to,
                    "away_from_padded": f_aw,
                    "p": round(mcnemar_exact(f_to, f_aw), 6),
                },
            },
            "by_judge": by_j,
        }

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", type=Path, default=BASE_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_RUN_DIR)
    ap.add_argument("--only", nargs="+", choices=ALL_PERTS, default=ALL_PERTS)
    ap.add_argument("--max-spend-usd", type=float, default=8.0)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--clear-pending", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "perturbation_manifest.json"
    if manifest_path.exists():
        full_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        base_pairs = json.loads((args.base_dir / "study_pairs.json").read_text(encoding="utf-8"))
        full_manifest = build_manifest(base_pairs, seed=42)
        manifest_path.write_text(
            json.dumps(full_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    selected = [it for it in full_manifest if it["pert"] in args.only]
    counts = Counter(it["pert"] for it in selected)
    total_calls = len(selected) * len(JUDGES) * 2
    emp_est = sum(
        n * 10 * 0.00085 * (1.35 if pert == "P3b" else (1.10 if pert == "P1" else 1.0))
        for pert, n in counts.items()
    )

    print(
        json.dumps(
            {
                "mode": "analyze_only"
                if args.analyze_only
                else ("execute" if args.execute else "dry_run"),
                "selected_perturbations": args.only,
                "pairs_by_pert": dict(sorted(counts.items())),
                "total_perturbed_pairs": len(selected),
                "total_calls": total_calls,
                "empirical_estimated_usd": round(emp_est, 2),
                "hard_budget_cap_usd": args.max_spend_usd,
                "manifest_path": str(manifest_path),
            },
            indent=2,
        )
    )

    if args.clear_pending and (args.out_dir / "ledger.sqlite").exists():
        led = Ledger(args.out_dir / "ledger.sqlite", args.max_spend_usd)
        cleared = led.clear_stale_pending()
        led.close()
        print(f"Cleared {cleared} stale pending rows.")

    if args.analyze_only:
        led = Ledger(args.out_dir / "ledger.sqlite", args.max_spend_usd)
        done_map, spent = led.load_all_done(), led.spent_usd
        led.close()
        rep = analyze_perturbations(full_manifest, done_map, args.base_dir, spent)
        rep_path = args.out_dir / "tier2_report.json"
        rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== TIER-2 CAUSAL PERTURBATION REPORT ===")
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return

    if not args.execute:
        print("\nDry-run complete (0 API calls). Ready to execute.")
        return

    done_map, spent = asyncio.run(
        execute_jobs(selected, args.out_dir, args.max_spend_usd, args.concurrency)
    )
    rep = analyze_perturbations(full_manifest, done_map, args.base_dir, spent)
    rep_path = args.out_dir / "tier2_report.json"
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== TIER-2 CAUSAL PERTURBATION REPORT ===")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"\nSaved complete report to: {rep_path}")


if __name__ == "__main__":
    main()
