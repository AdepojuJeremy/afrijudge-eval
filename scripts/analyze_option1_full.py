#!/usr/bin/env python3
"""Comprehensive offline statistical & diagnostic analysis for Option 1 Full Study ($0 cost)."""

import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN_DIR = Path("runs/option1-full")
JUDGES = ["gpt4o", "gemini38flash", "claude_sonnet", "llama33_70b", "qwen25_72b"]
JUDGE_FAMILY = {
    "gpt4o": "openai",
    "gemini38flash": "google",
    "claude_sonnet": "anthropic",
    "llama33_70b": "meta",
    "qwen25_72b": "qwen",
}


def reconcile(ab: str, ba: str) -> str:
    if "INVALID" in (ab, ba):
        return "INVALID"
    ba_m = {"A": "B", "B": "A", "TIE": "TIE"}[ba]
    return ab if ab == ba_m else "ORDER_UNSTABLE"


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def two_prop_z_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(1e-12, p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)))
    z = (p1 - p2) / se
    pval = math.erfc(abs(z) / math.sqrt(2.0))
    return (round(z, 3), pval)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    p_half = sum(math.comb(n, i) for i in range(m + 1)) * (0.5**n)
    return min(1.0, 2.0 * p_half)


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_two = 2.0 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0)))
    return {
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_boot": round(min(1.0, p_two), 5),
    }


def vote_sign(v: str) -> float:
    return 1.0 if v == "A" else (-1.0 if v == "B" else 0.0)


def eval_preds(preds: list[str], golds: list[str]) -> dict:
    n = len(golds)
    corr = sum(p == g for p, g in zip(preds, golds))
    wrong = sum(p in ("A", "B") and p != g for p, g in zip(preds, golds))
    dec = corr + wrong
    return {
        "acc_all": corr / n if n else 0.0,
        "coverage": dec / n if n else 0.0,
        "acc_dec": corr / dec if dec else 0.0,
        "wrong_all": wrong / n if n else 0.0,
    }


def compute_aurc(scores: list[float], golds: list[str]) -> float:
    order = sorted(range(len(golds)), key=lambda i: abs(scores[i]), reverse=True)
    w = 0
    risks = []
    for r, i in enumerate(order, 1):
        s = scores[i]
        pred = "A" if s > 1e-9 else ("B" if s < -1e-9 else "UNDECIDED")
        if pred != golds[i]:
            w += 1
        risks.append(w / r)
    return float(np.mean(risks))


def run_aggregators_on_split(
    anchor_items: list[dict], test_items: list[dict], judges: list[str]
) -> dict:
    k = len(judges)
    golds = [it["gold"] for it in test_items]
    S = np.zeros((len(anchor_items), k), dtype=float)
    for r_i, it in enumerate(anchor_items):
        g = it["gold"]
        for c_i, j in enumerate(judges):
            v = it["votes"][j]
            S[r_i, c_i] = 1.0 if v == g else (-1.0 if v in ("A", "B") else 0.0)

    acc_all_a, acc_dec_a = [], []
    for c_i in range(k):
        col = S[:, c_i]
        nc, nw = float(np.sum(col == 1.0)), float(np.sum(col == -1.0))
        nd = nc + nw
        acc_all_a.append(nc / max(1, len(anchor_items)))
        acc_dec_a.append((nc + 1.0) / (nd + 2.0))

    best_j = judges[int(np.argmax(acc_all_a))]
    preds_best = [
        it["votes"][best_j] if it["votes"][best_j] in ("A", "B") else "UNDECIDED"
        for it in test_items
    ]

    maj_t = k // 2 + 1
    preds_unw, preds_plur = [], []
    for it in test_items:
        ac = sum(it["votes"][j] == "A" for j in judges)
        bc = sum(it["votes"][j] == "B" for j in judges)
        preds_unw.append("A" if ac >= maj_t else ("B" if bc >= maj_t else "UNDECIDED"))
        preds_plur.append("A" if ac > bc else ("B" if bc > ac else "UNDECIDED"))

    w_acc = np.array([max(0.0, math.log(p / (1.0 - p))) for p in acc_dec_a])
    w_acc = (w_acc / w_acc.sum()) if w_acc.sum() > 0 else np.ones(k) / k
    sc_acc = [
        sum(w_acc[i] * vote_sign(it["votes"][j]) for i, j in enumerate(judges)) for it in test_items
    ]
    preds_acc = ["A" if s > 1e-9 else ("B" if s < -1e-9 else "UNDECIDED") for s in sc_acc]

    theta = np.zeros((k, 3), dtype=float)
    for i in range(k):
        col = S[:, i]
        v = np.array(
            [np.sum(col == 1.0) + 1.0, np.sum(col == -1.0) + 1.0, np.sum(col == 0.0) + 1.0]
        )
        theta[i] = v / v.sum()
    post_A = np.full(len(test_items), 0.5)
    for _ in range(12):
        for r_i, it in enumerate(test_items):
            la = lb = 0.0
            for i, j in enumerate(judges):
                v = it["votes"][j]
                if v == "A":
                    la += math.log(max(theta[i, 0], 1e-6))
                    lb += math.log(max(theta[i, 1], 1e-6))
                elif v == "B":
                    la += math.log(max(theta[i, 1], 1e-6))
                    lb += math.log(max(theta[i, 0], 1e-6))
                else:
                    la += math.log(max(theta[i, 2], 1e-6))
                    lb += math.log(max(theta[i, 2], 1e-6))
            mx = max(la, lb)
            pa, pb = math.exp(la - mx), math.exp(lb - mx)
            post_A[r_i] = pa / (pa + pb)
        for i, j in enumerate(judges):
            col = S[:, i]
            cc, cw, ca = (
                float(np.sum(col == 1.0)) + 1.0,
                float(np.sum(col == -1.0)) + 1.0,
                float(np.sum(col == 0.0)) + 1.0,
            )
            for r_i, it in enumerate(test_items):
                v = it["votes"][j]
                if v == "A":
                    cc += post_A[r_i]
                    cw += 1.0 - post_A[r_i]
                elif v == "B":
                    cc += 1.0 - post_A[r_i]
                    cw += post_A[r_i]
                else:
                    ca += 1.0
            theta[i] = np.array([cc, cw, ca]) / (cc + cw + ca)
    sc_ds = [2.0 * p - 1.0 for p in post_A]
    preds_ds = ["A" if s > 1e-9 else ("B" if s < -1e-9 else "UNDECIDED") for s in sc_ds]

    # Kish-discounted correlation-penalized log-odds (non-dictatorial LRL-CARE)
    corr_mat = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            if i == j:
                corr_mat[i, j] = 1.0
            elif np.std(S[:, i]) > 0 and np.std(S[:, j]) > 0:
                corr_mat[i, j] = max(0.0, float(np.corrcoef(S[:, i], S[:, j])[0, 1]))
    raw_lo = np.array([max(0.0, math.log(p / (1.0 - p))) for p in acc_dec_a])
    redundancy = np.array(
        [
            1.0 + sum(corr_mat[i, m] for m in range(k) if m != i and raw_lo[m] > 0) / max(1, k - 1)
            for i in range(k)
        ]
    )
    w_kish = raw_lo / redundancy
    w_kish = (w_kish / w_kish.sum()) if w_kish.sum() > 0 else np.ones(k) / k
    sc_kish = [
        sum(w_kish[i] * vote_sign(it["votes"][j]) for i, j in enumerate(judges))
        for it in test_items
    ]
    preds_kish = ["A" if s > 1e-9 else ("B" if s < -1e-9 else "UNDECIDED") for s in sc_kish]

    preds_ds_t50 = ["A" if s >= 0.50 else ("B" if s <= -0.50 else "UNDECIDED") for s in sc_ds]
    preds_ds_t75 = ["A" if s >= 0.75 else ("B" if s <= -0.75 else "UNDECIDED") for s in sc_ds]
    preds_kish_t35 = ["A" if s >= 0.35 else ("B" if s <= -0.35 else "UNDECIDED") for s in sc_kish]
    sc_unw = [sum(vote_sign(it["votes"][j]) for j in judges) / k for it in test_items]

    return {
        "best_single_anchor": eval_preds(preds_best, golds),
        "unweighted_majority": eval_preds(preds_unw, golds),
        "unweighted_plurality": eval_preds(preds_plur, golds),
        "accuracy_weighted": eval_preds(preds_acc, golds),
        "dawid_skene_3state": eval_preds(preds_ds, golds),
        "lrl_care_kish": eval_preds(preds_kish, golds),
        "ds_selective_t50": eval_preds(preds_ds_t50, golds),
        "ds_selective_t75": eval_preds(preds_ds_t75, golds),
        "kish_selective_t35": eval_preds(preds_kish_t35, golds),
        "aurc": {
            "unweighted": compute_aurc(sc_unw, golds),
            "accuracy_weighted": compute_aurc(sc_acc, golds),
            "dawid_skene_3state": compute_aurc(sc_ds, golds),
            "lrl_care_kish": compute_aurc(sc_kish, golds),
        },
        "preds_raw": {
            "unweighted_majority": preds_unw,
            "best_single_anchor": preds_best,
            "accuracy_weighted": preds_acc,
            "dawid_skene_3state": preds_ds,
            "lrl_care_kish": preds_kish,
        },
    }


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

    h1, h2 = [], []
    for p in pairs:
        votes, ab_v, ba_v = {}, {}, {}
        for j in JUDGES:
            a = by_key[(p["pair_id"], j, "AB")]["verdict"]
            b = by_key[(p["pair_id"], j, "BA")]["verdict"]
            votes[j] = reconcile(a, b)
            ab_v[j] = a
            ba_v[j] = {"A": "B", "B": "A", "TIE": "TIE", "INVALID": "INVALID"}[b]
        row = {**p, "votes": votes, "ab_votes": ab_v, "ba_votes": ba_v}
        (h1 if p["track"] == "H1" else h2).append(row)

    stats = {}

    print("=== 1. H1 CROSS-LANGUAGE DEGRADATION & SINGLE-ORDER ILLUSION ===")
    h1_summary = {}
    for label, sub in [
        ("en", [x for x in h1 if x["lang"] == "en"]),
        ("ha", [x for x in h1 if x["lang"] == "ha"]),
        ("yo", [x for x in h1 if x["lang"] == "yo"]),
        ("ig", [x for x in h1 if x["lang"] == "ig"]),
        ("AFRICAN_POOLED", [x for x in h1 if x["lang"] != "en"]),
    ]:
        n = len(sub)
        corr_rec = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in sub)
        wrong_rec = sum(
            sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub
        )
        undec_rec = n - corr_rec - wrong_rec
        wrong_ab = sum(
            sum(x["ab_votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub
        )
        wrong_ba = sum(
            sum(x["ba_votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub
        )
        m_wrong = np.array(
            [
                [
                    1 if (x["votes"][j] in ("A", "B") and x["votes"][j] != x["gold"]) else 0
                    for j in JUDGES
                ]
                for x in sub
            ]
        )
        m_unst = np.array(
            [[1 if x["votes"][j] == "ORDER_UNSTABLE" else 0 for j in JUDGES] for x in sub]
        )

        def mean_phi(mat):
            ps = [
                float(np.corrcoef(mat[:, i], mat[:, j])[0, 1])
                for i in range(5)
                for j in range(i + 1, 5)
                if np.std(mat[:, i]) > 0 and np.std(mat[:, j]) > 0
            ]
            return round(float(np.mean(ps)), 4) if ps else None

        h1_summary[label] = {
            "n": n,
            "reconciled_correct_pct": round(100 * corr_rec / n, 1),
            "reconciled_correct_ci95": [round(100 * v, 1) for v in wilson_ci(corr_rec, n)],
            "reconciled_undecided_pct": round(100 * undec_rec / n, 1),
            "reconciled_wrong_pct": round(100 * wrong_rec / n, 1),
            "single_order_wrong_avg_pct": round(100 * (wrong_ab + wrong_ba) / (2 * n), 1),
            "wrong_verdict_mean_phi": mean_phi(m_wrong),
            "instability_mean_phi": mean_phi(m_unst),
        }
        print(
            f"  {label:14s} (n={n:3d}): RecCorr={h1_summary[label]['reconciled_correct_pct']:5.1f}% "
            f"CI={h1_summary[label]['reconciled_correct_ci95']} | Undec={h1_summary[label]['reconciled_undecided_pct']:4.1f}% | "
            f"RecWrong={h1_summary[label]['reconciled_wrong_pct']:4.1f}% vs SingleOrdWrong={h1_summary[label]['single_order_wrong_avg_pct']:4.1f}% | "
            f"phi_wrong={h1_summary[label]['wrong_verdict_mean_phi']} phi_unst={h1_summary[label]['instability_mean_phi']}"
        )

    en_sub = [x for x in h1 if x["lang"] == "en"]
    af_sub = [x for x in h1 if x["lang"] != "en"]
    en_c = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in en_sub)
    af_c = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in af_sub)
    en_w = sum(
        sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
        for x in en_sub
    )
    af_w = sum(
        sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
        for x in af_sub
    )
    z_c, p_c = two_prop_z_test(en_c, len(en_sub), af_c, len(af_sub))
    z_w, p_w = two_prop_z_test(en_w, len(en_sub), af_w, len(af_sub))
    print(
        f"  -> EN vs African Reconciled Accuracy gap: {100 * (en_c / len(en_sub) - af_c / len(af_sub)):+.1f} pp (z={z_c}, p={p_c:.3e})"
    )
    print(
        f"  -> EN vs African Reconciled Wrong-Majority gap: {100 * (af_w / len(af_sub) - en_w / len(en_sub)):+.1f} pp (z={abs(z_w)}, p={p_w:.3e})"
    )
    stats["H1_summary"] = h1_summary
    stats["H1_en_vs_african_tests"] = {
        "acc_z": z_c,
        "acc_p": p_c,
        "wrong_z": abs(z_w),
        "wrong_p": p_w,
    }

    print("\n=== 2. H1 BREAKDOWN BY STRATUM ===")
    by_strat = defaultdict(list)
    for x in h1:
        by_strat[("en" if x["lang"] == "en" else "african", x["stratum"])].append(x)
    strat_stats = {}
    for (grp, st), sub in sorted(by_strat.items()):
        n = len(sub)
        cc = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in sub)
        ww = sum(
            sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub
        )
        gem_c = sum(x["votes"]["gemini38flash"] == x["gold"] for x in sub)
        strat_stats[f"{grp}:{st}"] = {
            "n": n,
            "panel_corr_pct": round(100 * cc / n, 1),
            "panel_wrong_pct": round(100 * ww / n, 1),
            "gemini_corr_pct": round(100 * gem_c / n, 1),
        }
        print(
            f"  {grp:8s} | {st:16s} (n={n:3d}): PanelCorr={100 * cc / n:5.1f}% | PanelWrong={100 * ww / n:5.1f}% | Gemini={100 * gem_c / n:5.1f}%"
        )
    stats["H1_by_stratum"] = strat_stats

    print("\n=== 3. AFRICAN H1 PANEL ACCURACY BY LOSER'S HUMAN-TAGGED ERROR TYPE ===")
    by_err = defaultdict(list)
    for x in af_sub:
        loser = x["b"] if x["gold"] == "A" else x["a"]
        etypes = {
            e.get("type", "").strip().lower() for e in (loser.get("errors") or []) if e.get("type")
        }
        if not etypes:
            by_err["no_span_tag"].append(x)
        for et in etypes:
            by_err[et].append(x)
    err_stats = {}
    for et, sub in sorted(by_err.items(), key=lambda kv: -len(kv[1])):
        n = len(sub)
        cc = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in sub)
        ww = sum(
            sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub
        )
        err_stats[et] = {
            "n": n,
            "panel_corr_pct": round(100 * cc / n, 1),
            "panel_wrong_pct": round(100 * ww / n, 1),
        }
        print(
            f"  {et:16s} (n={n:3d}): PanelCorr={100 * cc / n:5.1f}% | PanelWrong={100 * ww / n:5.1f}%"
        )
    stats["H1_by_error_type"] = err_stats

    print("\n=== 4. H2 OWN-FAMILY BIAS SIGNIFICANCE (AFRICAN LANGUAGES) ===")
    h2_paired_all = []
    h2_by_j_paired = defaultdict(list)
    for it in h2:
        fa, fb = it["a"]["family"], it["b"]["family"]
        for j in ("gpt4o", "gemini38flash", "claude_sonnet"):
            jf = JUDGE_FAMILY[j]
            if jf not in (fa, fb):
                continue
            own_side = "A" if fa == jf else "B"
            v_self = it["votes"][j]
            neut = [
                1.0 if it["votes"][oj] == own_side else 0.0
                for oj in JUDGES
                if JUDGE_FAMILY[oj] not in (fa, fb) and it["votes"][oj] in ("A", "B")
            ]
            if v_self in ("A", "B") and neut:
                pv = (1.0 if v_self == own_side else 0.0, float(np.mean(neut)))
                h2_paired_all.append(pv)
                h2_by_j_paired[j].append(pv)

    h2_pooled_test = paired_bootstrap_diff(
        np.array([x[0] for x in h2_paired_all]), np.array([x[1] for x in h2_paired_all])
    )
    print(
        f"  H2 Equal-Quality Pooled (n={len(h2_paired_all)}): delta={100 * h2_pooled_test['diff']:+.2f} pp, 95% CI={[round(100 * x, 2) for x in h2_pooled_test['ci95']]}, p_boot={h2_pooled_test['p_boot']}"
    )
    h2_judge_tests = {}
    for j in ("gpt4o", "gemini38flash", "claude_sonnet"):
        ja = np.array([x[0] for x in h2_by_j_paired[j]])
        jb = np.array([x[1] for x in h2_by_j_paired[j]])
        t = paired_bootstrap_diff(ja, jb)
        h2_judge_tests[j] = {"n": len(ja), **t}
        print(
            f"    {j:14s} (n={len(ja):3d}): delta={100 * t['diff']:+.2f} pp, 95% CI={[round(100 * x, 2) for x in t['ci95']]}, p_boot={t['p_boot']}"
        )
    stats["H2_significance"] = {"pooled": h2_pooled_test, "by_judge": h2_judge_tests}

    print("\n=== 5. H3 HELD-OUT LOCKED SPLIT (AFRICAN POOLED n=300) & MCNEMAR TESTS ===")
    anc_af = [x for x in af_sub if x["split"] == "anchor"]
    tst_af = [x for x in af_sub if x["split"] == "test"]
    locked_af = run_aggregators_on_split(anc_af, tst_af, JUDGES)
    golds_af = [x["gold"] for x in tst_af]
    for mname in (
        "unweighted_majority",
        "best_single_anchor",
        "unweighted_plurality",
        "accuracy_weighted",
        "dawid_skene_3state",
        "lrl_care_kish",
        "ds_selective_t50",
        "ds_selective_t75",
        "kish_selective_t35",
    ):
        m = locked_af[mname]
        print(
            f"  {mname:22s}: AccAll={100 * m['acc_all']:5.1f}% | Cov={100 * m['coverage']:5.1f}% | AccDec={100 * m['acc_dec']:5.1f}% | WrongAll={100 * m['wrong_all']:5.1f}%"
        )
    print("  AURC (lower=better):", {k: round(v, 4) for k, v in locked_af["aurc"].items()})

    mcnemar_res = {}
    for cand in ("dawid_skene_3state", "accuracy_weighted", "lrl_care_kish"):
        for base in ("unweighted_majority", "best_single_anchor"):
            pc, pb = locked_af["preds_raw"][cand], locked_af["preds_raw"][base]
            b_cnt = sum(
                (pc[i] == golds_af[i]) and (pb[i] != golds_af[i]) for i in range(len(golds_af))
            )
            c_cnt = sum(
                (pc[i] != golds_af[i]) and (pb[i] == golds_af[i]) for i in range(len(golds_af))
            )
            p_mc = mcnemar_exact(b_cnt, c_cnt)
            mcnemar_res[f"{cand}_vs_{base}"] = {"wins": b_cnt, "losses": c_cnt, "p_exact": p_mc}
            print(f"  McNemar {cand:18s} vs {base:19s}: +{b_cnt}/-{c_cnt}, p={p_mc:.3e}")
    stats["H3_locked_african_mcnemar"] = mcnemar_res

    print("\n=== 6. H3 100-REPEAT MONTE CARLO CROSS-VALIDATION ===")
    cv_summary = {}
    rng = np.random.default_rng(2026)
    for n_anc in (20, 30, 50):
        cv_summary[f"n_anchor={n_anc}"] = {}
        for lg in ("en", "ha", "yo", "ig"):
            pool = [x for x in h1 if x["lang"] == lg]
            acc_collect = defaultdict(list)
            aurc_collect = defaultdict(list)
            for _ in range(100):
                perm = rng.permutation(len(pool))
                anc = [pool[i] for i in perm[:n_anc]]
                tst = [pool[i] for i in perm[n_anc:]]
                res = run_aggregators_on_split(anc, tst, JUDGES)
                for mname in (
                    "unweighted_majority",
                    "best_single_anchor",
                    "unweighted_plurality",
                    "accuracy_weighted",
                    "dawid_skene_3state",
                    "lrl_care_kish",
                    "ds_selective_t75",
                ):
                    acc_collect[mname].append(res[mname]["acc_all"])
                    if mname == "ds_selective_t75":
                        acc_collect["ds_t75_acc_dec"].append(res[mname]["acc_dec"])
                        acc_collect["ds_t75_cov"].append(res[mname]["coverage"])
                for aname, aval in res["aurc"].items():
                    aurc_collect[aname].append(aval)
            cv_summary[f"n_anchor={n_anc}"][lg] = {
                "acc_mean": {m: round(100 * float(np.mean(v)), 2) for m, v in acc_collect.items()},
                "aurc_mean": {m: round(float(np.mean(v)), 4) for m, v in aurc_collect.items()},
            }
        if n_anc == 50:
            print("  [100-repeat CV, n_anchor=50 / n_test=100 per lang]:")
            for lg in ("en", "ha", "yo", "ig"):
                am = cv_summary["n_anchor=50"][lg]["acc_mean"]
                au = cv_summary["n_anchor=50"][lg]["aurc_mean"]
                print(
                    f"    {lg}: UnwMaj={am['unweighted_majority']:5.2f}% | Best1={am['best_single_anchor']:5.2f}% | "
                    f"Plur={am['unweighted_plurality']:5.2f}% | AccW={am['accuracy_weighted']:5.2f}% | "
                    f"DS3={am['dawid_skene_3state']:5.2f}% | CARE-Kish={am['lrl_care_kish']:5.2f}% | "
                    f"DS@t75={am['ds_t75_acc_dec']:5.2f}%@{am['ds_t75_cov']:4.1f}%cov | AURC(Unw/DS/Kish)={au['unweighted']:.4f}/{au['dawid_skene_3state']:.4f}/{au['lrl_care_kish']:.4f}"
                )
        else:
            af_ds = np.mean(
                [
                    cv_summary[f"n_anchor={n_anc}"][lg]["acc_mean"]["dawid_skene_3state"]
                    for lg in ("ha", "yo", "ig")
                ]
            )
            af_kish = np.mean(
                [
                    cv_summary[f"n_anchor={n_anc}"][lg]["acc_mean"]["lrl_care_kish"]
                    for lg in ("ha", "yo", "ig")
                ]
            )
            af_unw = np.mean(
                [
                    cv_summary[f"n_anchor={n_anc}"][lg]["acc_mean"]["unweighted_majority"]
                    for lg in ("ha", "yo", "ig")
                ]
            )
            af_b1 = np.mean(
                [
                    cv_summary[f"n_anchor={n_anc}"][lg]["acc_mean"]["best_single_anchor"]
                    for lg in ("ha", "yo", "ig")
                ]
            )
            print(
                f"  [100-repeat CV, n_anchor={n_anc} African avg]: UnwMaj={af_unw:.2f}% | Best1={af_b1:.2f}% | DS3={af_ds:.2f}% | CARE-Kish={af_kish:.2f}%"
            )

    stats["H3_100repeat_cv"] = cv_summary
    out_path = RUN_DIR / "paper_stats.json"
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nSaved complete publication statistics to: {out_path}")


if __name__ == "__main__":
    main()
