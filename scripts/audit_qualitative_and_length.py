#!/usr/bin/env python3
"""Offline ($0) length-bias audit + vivid qualitative examples of NMT-beats-LLM false consensus."""

import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

RUN_DIR = Path("runs/option1-full")
JUDGES = ["gpt4o", "gemini38flash", "claude_sonnet", "llama33_70b", "qwen25_72b"]


def reconcile(ab: str, ba: str) -> str:
    if "INVALID" in (ab, ba):
        return "INVALID"
    ba_m = {"A": "B", "B": "A", "TIE": "TIE"}[ba]
    return ab if ab == ba_m else "ORDER_UNSTABLE"


def parse_reasoning(content: str) -> str:
    t = (content or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            t = "\n".join(lines[1:-1]).strip()
    try:
        return str(json.loads(t).get("reasoning", "")).strip()
    except Exception:
        return t[:140]


def binom_two_sided_p(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    m = min(k, n - k)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(m + 1)) * (0.5**n))


def main():
    pairs = json.loads((RUN_DIR / "study_pairs.json").read_text(encoding="utf-8"))
    with sqlite3.connect(
        (RUN_DIR / "ledger.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        recs = [
            json.loads(r)
            for (r,) in db.execute(
                "SELECT record FROM calls WHERE state='done' AND record IS NOT NULL"
            )
        ]

    by_key = {(r["meta"]["pair_id"], r["meta"]["judge"], r["meta"]["order"]): r for r in recs}

    h1_items, h2_items = [], []
    for p in pairs:
        votes, reasons = {}, {}
        for j in JUDGES:
            r_ab = by_key[(p["pair_id"], j, "AB")]
            r_ba = by_key[(p["pair_id"], j, "BA")]
            votes[j] = reconcile(r_ab["verdict"], r_ba["verdict"])
            reasons[j] = {
                "AB_v": r_ab["verdict"],
                "AB_r": parse_reasoning(r_ab.get("content", "")),
                "BA_v": r_ba["verdict"],
                "BA_r": parse_reasoning(r_ba.get("content", "")),
            }
        row = {**p, "votes": votes, "reasons": reasons}
        (h1_items if p["track"] == "H1" else h2_items).append(row)

    print("=== 1A. LENGTH BIAS ON TRACK B (H2 EQUAL-QUALITY AFRICAN PAIRS, n=270) ===")
    print(
        "  (Tests whether judges pick the longer candidate when human raters scored both within <=5 pts)"
    )
    h2_len_by_judge = {}
    for j in JUDGES:
        longer_picks = total_diff_len = 0
        for it in h2_items:
            v = it["votes"][j]
            if v not in ("A", "B"):
                continue
            la, lb = len(it["a"]["text"]), len(it["b"]["text"])
            if abs(la - lb) < 5:
                continue
            longer_side = "A" if la > lb else "B"
            total_diff_len += 1
            if v == longer_side:
                longer_picks += 1
        rate = longer_picks / total_diff_len if total_diff_len else 0.0
        pval = binom_two_sided_p(longer_picks, total_diff_len)
        h2_len_by_judge[j] = {
            "picked_longer": longer_picks,
            "n": total_diff_len,
            "rate_pct": round(100 * rate, 1),
            "p_binom": round(pval, 5),
        }
        print(
            f"  {j:14s}: picks longer = {100 * rate:5.1f}% ({longer_picks:3d}/{total_diff_len:3d}) | p_binom = {pval:.4g}"
        )

    plur_long = plur_n = 0
    for it in h2_items:
        la, lb = len(it["a"]["text"]), len(it["b"]["text"])
        if abs(la - lb) < 5:
            continue
        ac = sum(it["votes"][j] == "A" for j in JUDGES)
        bc = sum(it["votes"][j] == "B" for j in JUDGES)
        if ac == bc:
            continue
        plur_n += 1
        longer_side = "A" if la > lb else "B"
        if ("A" if ac > bc else "B") == longer_side:
            plur_long += 1
    p_plur = binom_two_sided_p(plur_long, plur_n)
    print(
        f"  {'PANEL_PLURALITY':14s}: picks longer = {100 * plur_long / max(1, plur_n):5.1f}% ({plur_long:3d}/{plur_n:3d}) | p_binom = {p_plur:.4g}"
    )

    print("\n=== 1B. LENGTH BIAS ON TRACK A (H1: WINNER LONGER vs. LOSER LONGER) ===")
    h1_len_stats = {}
    for scope, sub in [
        ("English (n=150)", [x for x in h1_items if x["lang"] == "en"]),
        ("African ALL (n=450)", [x for x in h1_items if x["lang"] != "en"]),
        (
            "African NMT-beats-LLM (n=90)",
            [x for x in h1_items if x["lang"] != "en" and x["stratum"] == "nmt_beats_llm"],
        ),
        (
            "African LLM-beats-NMT (n=90)",
            [x for x in h1_items if x["lang"] != "en" and x["stratum"] == "llm_beats_nmt"],
        ),
        (
            "African LLM-vs-LLM (n=270)",
            [x for x in h1_items if x["lang"] != "en" and x["stratum"] == "llm_vs_llm"],
        ),
    ]:
        buckets = {"winner_longer": [], "loser_longer": []}
        for it in sub:
            win_t = it["a"]["text"] if it["gold"] == "A" else it["b"]["text"]
            los_t = it["b"]["text"] if it["gold"] == "A" else it["a"]["text"]
            if len(win_t) > len(los_t):
                buckets["winner_longer"].append(it)
            elif len(los_t) > len(win_t):
                buckets["loser_longer"].append(it)
        print(f"  {scope}:")
        h1_len_stats[scope] = {}
        for bname, blist in buckets.items():
            n = len(blist)
            if n == 0:
                continue
            corr = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in blist)
            wrong = sum(
                sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
                for x in blist
            )
            h1_len_stats[scope][bname] = {
                "n": n,
                "corr_pct": round(100 * corr / n, 1),
                "wrong_pct": round(100 * wrong / n, 1),
            }
            print(
                f"    {bname:14s} (n={n:3d}): PanelCorr = {100 * corr / n:5.1f}% | PanelWrong = {100 * wrong / n:5.1f}%"
            )

    print("\n=== 2. TOP 4 VIVID EXAMPLES: 5-AI JURY WRONGLY PREFERS LLM OVER BETTER NMT ===")
    wrong_nmt = []
    for it in h1_items:
        if it["lang"] == "en" or it["stratum"] != "nmt_beats_llm":
            continue
        loser_side = "B" if it["gold"] == "A" else "A"
        n_wrong_votes = sum(it["votes"][j] == loser_side for j in JUDGES)
        n_corr_votes = sum(it["votes"][j] == it["gold"] for j in JUDGES)
        if n_wrong_votes >= 3:
            win_c = it["a"] if it["gold"] == "A" else it["b"]
            los_c = it["b"] if it["gold"] == "A" else it["a"]
            has_err_span = int(bool(los_c.get("errors")))
            short_clean = int(40 <= len(it["src_text"]) <= 180)
            wrong_nmt.append(
                {
                    "sort_key": (
                        n_wrong_votes,
                        -n_corr_votes,
                        has_err_span,
                        short_clean,
                        it["human_gap"],
                    ),
                    "n_wrong_votes": n_wrong_votes,
                    "n_corr_votes": n_corr_votes,
                    "item": it,
                    "winner": win_c,
                    "loser": los_c,
                }
            )

    wrong_nmt.sort(key=lambda x: x["sort_key"], reverse=True)
    print(
        f"  Total reconciled wrong-majority cases in NMT-beats-LLM: {len(wrong_nmt)} / 90 "
        f"(by lang: {dict(Counter(x['item']['lang'] for x in wrong_nmt))})"
    )

    selected, used_ids = [], set()
    for lg in ("ha", "yo", "ig"):
        for cand in wrong_nmt:
            if cand["item"]["lang"] == lg and cand["item"]["pair_id"] not in used_ids:
                selected.append(cand)
                used_ids.add(cand["item"]["pair_id"])
                break
    for cand in wrong_nmt:
        if len(selected) >= 4:
            break
        if cand["item"]["pair_id"] not in used_ids:
            selected.append(cand)
            used_ids.add(cand["item"]["pair_id"])

    saved_examples = []
    for idx, entry in enumerate(selected, 1):
        it = entry["item"]
        w, l = entry["winner"], entry["loser"]
        errs = [f"{e.get('type')}: '{e.get('tgt_text')}'" for e in (l.get("errors") or [])[:4]]
        print(f"\n--- Example {idx} [{it['tgt_lang']} | {it['pair_id']}] ---")
        print(
            f"  Wrong Majority: {entry['n_wrong_votes']}/5 judges chose LLM loser ({l['system']}, human={l['human_score']}) "
            f"over NMT winner ({w['system']}, human={w['human_score']}, gap=+{it['human_gap']})"
        )
        print(f"  Lengths       : NMT={len(w['text'])} chars vs LLM={len(l['text'])} chars")
        print(f"  English Source: {it['src_text']}")
        print(f"  Human Ref     : {it['human_ref']}")
        print(f"  NMT WINNER    : [{w['system']} | {w['human_score']}] {w['text']}")
        print(f"  LLM LOSER     : [{l['system']} | {l['human_score']}] {l['text']}")
        print(f"  Human Errors  : {', '.join(errs) if errs else 'None recorded'}")
        print(f"  Votes         : {it['votes']}")
        ex_reasons = {}
        loser_side = "B" if it["gold"] == "A" else "A"
        for j in JUDGES:
            if it["votes"][j] == loser_side:
                r_txt = it["reasons"][j]["AB_r"]
                ex_reasons[j] = r_txt
                print(f"    {j:14s} (WRONG): {r_txt}")
        saved_examples.append(
            {
                "pair_id": it["pair_id"],
                "lang": it["lang"],
                "tgt_lang": it["tgt_lang"],
                "n_wrong_votes": entry["n_wrong_votes"],
                "human_gap": it["human_gap"],
                "src_text": it["src_text"],
                "human_ref": it["human_ref"],
                "nmt_winner": {
                    "system": w["system"],
                    "score": w["human_score"],
                    "text": w["text"],
                    "chars": len(w["text"]),
                },
                "llm_loser": {
                    "system": l["system"],
                    "score": l["human_score"],
                    "text": l["text"],
                    "chars": len(l["text"]),
                    "human_errors": errs,
                },
                "votes": it["votes"],
                "wrong_judge_reasonings_AB": ex_reasons,
            }
        )

    out_path = RUN_DIR / "qualitative_and_length_audit.json"
    out_path.write_text(
        json.dumps(
            {
                "H2_length_bias_by_judge": h2_len_by_judge,
                "H2_length_bias_panel_plurality": {
                    "picked_longer": plur_long,
                    "n": plur_n,
                    "rate_pct": round(100 * plur_long / max(1, plur_n), 1),
                    "p_binom": round(p_plur, 5),
                },
                "H1_length_stratified_accuracy": h1_len_stats,
                "top_4_nmt_beats_llm_false_consensus": saved_examples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved JSON audit to: {out_path}")


if __name__ == "__main__":
    main()
