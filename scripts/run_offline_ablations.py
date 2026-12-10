#!/usr/bin/env python3
"""Run all 6 zero-cost ($0) offline ablations on runs/option1-full/ (read-only).

Ablations:
  A1: Frontier-only 3-judge jury (>=2/3) & Leave-One-Judge-Out (LOJO)
  A2: H3 architecture ablation (2-State DS vs. Unsupervised 3-State DS vs. Supervised 3-State DS)
  A3: Cross-lingual calibration transfer (EN -> HA/YO/IG and African-to-African transfer)
  A4: Multivariate logistic regression (IRLS in pure NumPy) disentangling is_LLM, length, diacritics,
      source lexical overlap, own-family, and human score gap
  A5: H2 robustness (Frontier-only neutral baseline & length-matched pairs |len_A - len_B| <= 10)
  A6: Human-noise & split sanity checks (H1 gap quantiles 20-30 / 30-40 / 40+ & Igbo dev+test vs train)
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN_DIR = Path("runs/option1-full")
RAW_DIR = Path("data/option1_raw")
JUDGES = ["gpt4o", "gemini38flash", "claude_sonnet", "llama33_70b", "qwen25_72b"]
FRONTIER = ["gpt4o", "gemini38flash", "claude_sonnet"]
JUDGE_FAMILY = {
    "gpt4o": "openai",
    "gemini38flash": "google",
    "claude_sonnet": "anthropic",
    "llama33_70b": "meta",
    "qwen25_72b": "qwen",
}
LLM_FAMILIES = {"openai", "google", "anthropic"}


def reconcile(ab: str, ba: str) -> str:
    if "INVALID" in (ab, ba):
        return "INVALID"
    ba_m = {"A": "B", "B": "A", "TIE": "TIE"}[ba]
    return ab if ab == ba_m else "ORDER_UNSTABLE"


def vote_sign(v: str) -> float:
    return 1.0 if v == "A" else (-1.0 if v == "B" else 0.0)


def eval_preds(preds: list[str], golds: list[str]) -> dict:
    n = len(golds)
    corr = sum(p == g for p, g in zip(preds, golds))
    wrong = sum(p in ("A", "B") and p != g for p, g in zip(preds, golds))
    dec = corr + wrong
    return {
        "n": n,
        "acc_all": round(100 * corr / n, 2) if n else 0.0,
        "coverage": round(100 * dec / n, 2) if n else 0.0,
        "acc_dec": round(100 * corr / dec, 2) if dec else 0.0,
        "wrong_all": round(100 * wrong / n, 2) if n else 0.0,
    }


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(m + 1)) * (0.5**n))


def fit_ds(
    anchor_items: list[dict], test_items: list[dict], judges: list[str], mode: str = "3state_sup"
) -> tuple[list[str], list[float]]:
    k = len(judges)
    n_test = len(test_items)
    if mode == "3state_unsup":
        post_A = np.array(
            [
                0.75
                if sum(it["votes"][j] == "A" for j in judges)
                > sum(it["votes"][j] == "B" for j in judges)
                else (
                    0.25
                    if sum(it["votes"][j] == "B" for j in judges)
                    > sum(it["votes"][j] == "A" for j in judges)
                    else 0.5
                )
                for it in test_items
            ],
            dtype=float,
        )
        theta = np.full((k, 3), [0.65, 0.20, 0.15], dtype=float)
        S = np.zeros((0, k), dtype=float)
    else:
        S = np.zeros((len(anchor_items), k), dtype=float)
        for r_i, it in enumerate(anchor_items):
            g = it["gold"]
            for c_i, j in enumerate(judges):
                v = it["votes"][j]
                S[r_i, c_i] = 1.0 if v == g else (-1.0 if v in ("A", "B") else 0.0)
        theta = np.zeros((k, 3), dtype=float)
        for i in range(k):
            col = S[:, i]
            if mode == "2state_sup":
                v = np.array([np.sum(col == 1.0) + 1.0, np.sum(col == -1.0) + 1.0, 0.0])
                theta[i, :2] = v[:2] / v[:2].sum()
                theta[i, 2] = 1.0
            else:
                v = np.array(
                    [np.sum(col == 1.0) + 1.0, np.sum(col == -1.0) + 1.0, np.sum(col == 0.0) + 1.0]
                )
                theta[i] = v / v.sum()
        post_A = np.full(n_test, 0.5)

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
                elif mode != "2state_sup":
                    la += math.log(max(theta[i, 2], 1e-6))
                    lb += math.log(max(theta[i, 2], 1e-6))
            mx = max(la, lb)
            pa, pb = math.exp(la - mx), math.exp(lb - mx)
            post_A[r_i] = pa / (pa + pb)
        for i, j in enumerate(judges):
            col = S[:, i] if len(S) else np.array([])
            cc = float(np.sum(col == 1.0)) + 1.0
            cw = float(np.sum(col == -1.0)) + 1.0
            ca = float(np.sum(col == 0.0)) + 1.0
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
            if mode == "2state_sup":
                theta[i, :2] = np.array([cc, cw]) / (cc + cw)
                theta[i, 2] = 1.0
            else:
                theta[i] = np.array([cc, cw, ca]) / (cc + cw + ca)

    sc = [2.0 * float(p) - 1.0 for p in post_A]
    preds = ["A" if s > 1e-9 else ("B" if s < -1e-9 else "UNDECIDED") for s in sc]
    return preds, sc


def fit_care_kish(
    anchor_items: list[dict], test_items: list[dict], judges: list[str]
) -> tuple[list[str], list[float], dict]:
    k = len(judges)
    S = np.zeros((len(anchor_items), k), dtype=float)
    for r_i, it in enumerate(anchor_items):
        g = it["gold"]
        for c_i, j in enumerate(judges):
            v = it["votes"][j]
            S[r_i, c_i] = 1.0 if v == g else (-1.0 if v in ("A", "B") else 0.0)

    acc_dec = []
    for c_i in range(k):
        col = S[:, c_i]
        nc, nw = float(np.sum(col == 1.0)), float(np.sum(col == -1.0))
        acc_dec.append((nc + 1.0) / (nc + nw + 2.0))

    corr_mat = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            if i == j:
                corr_mat[i, j] = 1.0
            elif np.std(S[:, i]) > 0 and np.std(S[:, j]) > 0:
                corr_mat[i, j] = max(0.0, float(np.corrcoef(S[:, i], S[:, j])[0, 1]))

    raw_lo = np.array([max(0.0, math.log(p / (1.0 - p))) for p in acc_dec])
    red = np.array(
        [
            1.0 + sum(corr_mat[i, m] for m in range(k) if m != i and raw_lo[m] > 0) / max(1, k - 1)
            for i in range(k)
        ]
    )
    w = raw_lo / red
    w = (w / w.sum()) if w.sum() > 0 else np.ones(k) / k
    sc = [sum(w[i] * vote_sign(it["votes"][j]) for i, j in enumerate(judges)) for it in test_items]
    preds = ["A" if s > 1e-9 else ("B" if s < -1e-9 else "UNDECIDED") for s in sc]
    return preds, sc, {j: round(float(w[i]), 3) for i, j in enumerate(judges)}


def majority_preds(items: list[dict], judges: list[str]) -> list[str]:
    thr = len(judges) // 2 + 1
    out = []
    for it in items:
        ac = sum(it["votes"][j] == "A" for j in judges)
        bc = sum(it["votes"][j] == "B" for j in judges)
        out.append("A" if ac >= thr else ("B" if bc >= thr else "UNDECIDED"))
    return out


def diacritic_rate(text: str) -> float:
    nfd = unicodedata.normalize("NFD", text)
    letters = sum(1 for ch in nfd if unicodedata.category(ch).startswith("L"))
    marks = sum(1 for ch in nfd if unicodedata.category(ch) == "Mn")
    return marks / max(1, letters)


def src_overlap(src: str, tgt: str) -> float:
    sw = set(re.findall(r"[a-zA-Z]{3,}", src.lower()))
    tw = set(re.findall(r"[a-zA-Z]{3,}", tgt.lower()))
    return len(sw & tw) / max(1, len(sw))


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, names: list[str], l2: float = 1e-4) -> dict:
    n, d = X.shape
    beta = np.zeros(d, dtype=float)
    for _ in range(30):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-9)
        H = (X.T * w) @ X + l2 * np.eye(d)
        g = X.T @ (y - p) - l2 * beta
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-9)
    cov = np.linalg.inv((X.T * w) @ X + l2 * np.eye(d))
    se = np.sqrt(np.diag(cov))
    out = {}
    for i, name in enumerate(names):
        z = float(beta[i] / se[i])
        pval = math.erfc(abs(z) / math.sqrt(2.0))
        out[name] = {
            "coef": round(float(beta[i]), 4),
            "se": round(float(se[i]), 4),
            "odds_ratio": round(float(math.exp(beta[i])), 3),
            "z": round(z, 3),
            "p": float(f"{pval:.3e}") if pval < 1e-3 else round(pval, 4),
        }
    return out


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_two = 2.0 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0)))
    return {
        "n": int(n),
        "diff_pp": round(100 * float(diff.mean()), 2),
        "ci95_pp": [round(100 * float(lo), 2), round(100 * float(hi), 2)],
        "p_boot": round(min(1.0, p_two), 5),
    }


def main() -> None:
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
        votes = {
            j: reconcile(
                by_key[(p["pair_id"], j, "AB")]["verdict"],
                by_key[(p["pair_id"], j, "BA")]["verdict"],
            )
            for j in JUDGES
        }
        row = {**p, "votes": votes}
        (h1 if p["track"] == "H1" else h2).append(row)

    af_h1 = [x for x in h1 if x["lang"] != "en"]
    af_anc = [x for x in af_h1 if x["split"] == "anchor"]
    af_tst = [x for x in af_h1 if x["split"] == "test"]
    golds_af = [x["gold"] for x in af_tst]

    results = {}

    print(
        "=== A1. FRONTIER-ONLY 3-JUDGE JURY & LEAVE-ONE-JUDGE-OUT (AFRICAN LOCKED TEST, n=300) ==="
    )
    a1 = {}
    p_unw5 = majority_preds(af_tst, JUDGES)
    p_front3 = majority_preds(af_tst, FRONTIER)
    p_ds3_5, _ = fit_ds(af_anc, af_tst, JUDGES, "3state_sup")
    p_ds3_3, _ = fit_ds(af_anc, af_tst, FRONTIER, "3state_sup")
    p_kish_5, _, _ = fit_care_kish(af_anc, af_tst, JUDGES)

    for lbl, pr in [
        ("5-judge Unweighted Maj (>=3/5)", p_unw5),
        ("3-Frontier Unweighted Maj (>=2/3)", p_front3),
        ("3-Frontier 3-State DS", p_ds3_3),
        ("5-judge 3-State DS", p_ds3_5),
        ("5-judge CARE-Kish", p_kish_5),
    ]:
        ev = eval_preds(pr, golds_af)
        a1[lbl] = ev
        print(
            f"  {lbl:36s}: AccAll={ev['acc_all']:5.2f}% | Cov={ev['coverage']:5.2f}% | AccDec={ev['acc_dec']:5.2f}% | WrongAll={ev['wrong_all']:5.2f}%"
        )

    b_mc = sum(
        (p_ds3_5[i] == golds_af[i]) and (p_front3[i] != golds_af[i]) for i in range(len(golds_af))
    )
    c_mc = sum(
        (p_ds3_5[i] != golds_af[i]) and (p_front3[i] == golds_af[i]) for i in range(len(golds_af))
    )
    p_mc = mcnemar_exact(b_mc, c_mc)
    a1["mcnemar_ds3_5_vs_frontier3_unw"] = {"wins": b_mc, "losses": c_mc, "p_exact": p_mc}
    print(f"  -> McNemar 5-judge DS3 vs 3-Frontier UnwMaj: +{b_mc}/-{c_mc}, p={p_mc:.3e}")

    print("  Leave-One-Judge-Out (4-judge subsets, African locked test n=300):")
    lojo = {}
    for drop_j in JUDGES:
        sub_j = [j for j in JUDGES if j != drop_j]
        p_ds, _ = fit_ds(af_anc, af_tst, sub_j, "3state_sup")
        p_ki, _, _ = fit_care_kish(af_anc, af_tst, sub_j)
        p_mj = majority_preds(af_tst, sub_j)
        lojo[f"drop_{drop_j}"] = {
            "unw_maj": eval_preds(p_mj, golds_af)["acc_all"],
            "ds3": eval_preds(p_ds, golds_af)["acc_all"],
            "care_kish": eval_preds(p_ki, golds_af)["acc_all"],
        }
        print(
            f"    Drop {drop_j:14s}: UnwMaj={lojo[f'drop_{drop_j}']['unw_maj']:5.2f}% | DS3={lojo[f'drop_{drop_j}']['ds3']:5.2f}% | CARE-Kish={lojo[f'drop_{drop_j}']['care_kish']:5.2f}%"
        )
    a1["lojo"] = lojo
    results["A1_frontier_and_lojo"] = a1

    print(
        "\n=== A2. H3 ARCHITECTURE ABLATION (100-REPEAT CV, n_anchor=50, PER-LANG & AFRICAN AVG) ==="
    )
    rng = np.random.default_rng(2026)
    a2 = {}
    for lg in ("en", "ha", "yo", "ig"):
        pool = [x for x in h1 if x["lang"] == lg]
        acc_m = defaultdict(list)
        for _ in range(100):
            perm = rng.permutation(len(pool))
            anc = [pool[i] for i in perm[:50]]
            tst = [pool[i] for i in perm[50:]]
            g = [x["gold"] for x in tst]
            for m in ("2state_sup", "3state_unsup", "3state_sup"):
                pr, _ = fit_ds(anc, tst, JUDGES, m)
                acc_m[m].append(eval_preds(pr, g)["acc_all"])
            pr_f3 = majority_preds(tst, FRONTIER)
            acc_m["frontier3_unw"].append(eval_preds(pr_f3, g)["acc_all"])
        a2[lg] = {m: round(float(np.mean(v)), 2) for m, v in acc_m.items()}
        print(
            f"  {lg:4s}: Frontier3-Unw={a2[lg]['frontier3_unw']:5.2f}% | 2-State DS={a2[lg]['2state_sup']:5.2f}% | Unsup 3-State DS={a2[lg]['3state_unsup']:5.2f}% | Sup 3-State DS={a2[lg]['3state_sup']:5.2f}%"
        )
    a2["african_avg"] = {
        m: round(float(np.mean([a2[l][m] for l in ("ha", "yo", "ig")])), 2)
        for m in ("frontier3_unw", "2state_sup", "3state_unsup", "3state_sup")
    }
    print(
        f"  Afr : Frontier3-Unw={a2['african_avg']['frontier3_unw']:5.2f}% | 2-State DS={a2['african_avg']['2state_sup']:5.2f}% | Unsup 3-State DS={a2['african_avg']['3state_unsup']:5.2f}% | Sup 3-State DS={a2['african_avg']['3state_sup']:5.2f}%"
    )
    results["A2_ds_architecture_ablation"] = a2

    print(
        "\n=== A3. CROSS-LINGUAL CALIBRATION TRANSFER (50 SOURCE ANCHORS -> 100 TARGET TEST PAIRS) ==="
    )
    a3 = {}
    anc_by_l = {
        l: [x for x in h1 if x["lang"] == l and x["split"] == "anchor"]
        for l in ("en", "ha", "yo", "ig")
    }
    tst_by_l = {
        l: [x for x in h1 if x["lang"] == l and x["split"] == "test"]
        for l in ("en", "ha", "yo", "ig")
    }
    for tgt_l in ("ha", "yo", "ig"):
        g = [x["gold"] for x in tst_by_l[tgt_l]]
        a3[tgt_l] = {}
        row_str = []
        for src_l in ("en", "ha", "yo", "ig"):
            pr_ds, _ = fit_ds(anc_by_l[src_l], tst_by_l[tgt_l], JUDGES, "3state_sup")
            pr_ki, _, _ = fit_care_kish(anc_by_l[src_l], tst_by_l[tgt_l], JUDGES)
            a3[tgt_l][f"from_{src_l}"] = {
                "ds3": eval_preds(pr_ds, g)["acc_all"],
                "care_kish": eval_preds(pr_ki, g)["acc_all"],
            }
            tag = f"{src_l.upper()}->{tgt_l.upper()}"
            row_str.append(
                f"{tag}: DS3={a3[tgt_l][f'from_{src_l}']['ds3']:.1f}%/Kish={a3[tgt_l][f'from_{src_l}']['care_kish']:.1f}%"
            )
        print("  " + " | ".join(row_str))
    results["A3_cross_lingual_transfer"] = a3

    print(
        "\n=== A4. MULTIVARIATE LOGISTIC REGRESSION: PREDICTING JUDGE CHOICE (A vs B) ON AFRICAN PAIRS ==="
    )
    X_rows, y_rows = [], []
    for it in af_h1 + h2:
        ca, cb = it["a"], it["b"]
        is_llm_diff = (1.0 if ca["family"] in LLM_FAMILIES else 0.0) - (
            1.0 if cb["family"] in LLM_FAMILIES else 0.0
        )
        len_diff = (len(ca["text"]) - len(cb["text"])) / 50.0
        diac_diff = (diacritic_rate(ca["text"]) - diacritic_rate(cb["text"])) * 10.0
        ovlp_diff = (
            src_overlap(it["src_text"], ca["text"]) - src_overlap(it["src_text"], cb["text"])
        ) * 10.0
        hscore_diff = (float(ca["human_score"]) - float(cb["human_score"])) / 20.0
        for j in JUDGES:
            v = it["votes"][j]
            if v not in ("A", "B"):
                continue
            jf = JUDGE_FAMILY[j]
            own_diff = (1.0 if ca["family"] == jf else 0.0) - (1.0 if cb["family"] == jf else 0.0)
            X_rows.append([1.0, hscore_diff, is_llm_diff, len_diff, own_diff, diac_diff, ovlp_diff])
            y_rows.append(1.0 if v == "A" else 0.0)
    feat_names = [
        "intercept",
        "human_score_diff_per20",
        "is_LLM_candidate",
        "char_len_diff_per50",
        "own_family_judge",
        "diacritic_rate_diff_per0.1",
        "src_overlap_diff_per0.1",
    ]
    a4 = fit_logistic_irls(np.array(X_rows), np.array(y_rows), feat_names)
    print(f"  Fitted on n={len(y_rows)} decisive African judge-pair votes (Track A + Track B):")
    for fname, d in a4.items():
        print(
            f"    {fname:26s}: coef={d['coef']:+.4f} (SE={d['se']:.4f}) | OR={d['odds_ratio']:.3f} | z={d['z']:+.2f} | p={d['p']}"
        )
    results["A4_multivariate_shortcut_regression"] = {"n_votes": len(y_rows), "features": a4}

    print("\n=== A5. H2 OWN-FAMILY BIAS ROBUSTNESS (TRACK B AFRICAN EQUAL-QUALITY, n=270) ===")
    a5 = {}
    for label, neutral_pool, max_len_diff in [
        ("Frontier-only neutral baseline (excludes Llama/Qwen)", FRONTIER, None),
        ("All neutral judges, length-matched (|lenA-lenB|<=10)", JUDGES, 10),
        ("Frontier-only neutral, length-matched (|lenA-lenB|<=10)", FRONTIER, 10),
    ]:
        p_all = []
        p_by_j = defaultdict(list)
        for it in h2:
            if (
                max_len_diff is not None
                and abs(len(it["a"]["text"]) - len(it["b"]["text"])) > max_len_diff
            ):
                continue
            fa, fb = it["a"]["family"], it["b"]["family"]
            for j in FRONTIER:
                jf = JUDGE_FAMILY[j]
                if jf not in (fa, fb):
                    continue
                own_side = "A" if fa == jf else "B"
                v_self = it["votes"][j]
                neut = [
                    1.0 if it["votes"][oj] == own_side else 0.0
                    for oj in neutral_pool
                    if JUDGE_FAMILY[oj] not in (fa, fb) and it["votes"][oj] in ("A", "B")
                ]
                if v_self in ("A", "B") and neut:
                    pv = (1.0 if v_self == own_side else 0.0, float(np.mean(neut)))
                    p_all.append(pv)
                    p_by_j[j].append(pv)
        res_all = paired_bootstrap_diff(
            np.array([x[0] for x in p_all]), np.array([x[1] for x in p_all])
        )
        a5[label] = {
            "pooled": res_all,
            "by_judge": {
                j: paired_bootstrap_diff(
                    np.array([x[0] for x in p_by_j[j]]), np.array([x[1] for x in p_by_j[j]])
                )
                for j in FRONTIER
                if p_by_j[j]
            },
        }
        print(f"  {label}:")
        print(
            f"    Pooled (n={res_all['n']}): delta={res_all['diff_pp']:+.2f} pp, 95% CI={res_all['ci95_pp']}, p={res_all['p_boot']}"
        )
        for j in FRONTIER:
            if j in a5[label]["by_judge"]:
                dj = a5[label]["by_judge"][j]
                print(
                    f"      {j:14s} (n={dj['n']:3d}): delta={dj['diff_pp']:+.2f} pp, CI={dj['ci95_pp']}, p={dj['p_boot']}"
                )
    results["A5_h2_robustness"] = a5

    print("\n=== A6. HUMAN-NOISE GAP QUANTILES & IGBO SPLIT SANITY CHECK ===")
    a6 = {"gap_bins": {}, "igbo_split_check": {}}
    for bname, lo, hi in [
        ("gap_20_to_30", 20, 30),
        ("gap_30_to_40", 30, 40),
        ("gap_40_plus", 40, 101),
    ]:
        sub = [x for x in af_h1 if lo <= x["human_gap"] < hi]
        n = len(sub)
        corr = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in sub)
        wrong = sum(
            sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub
        )
        sub_nmt = [x for x in sub if x["stratum"] == "nmt_beats_llm"]
        nmt_w = sum(
            sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub_nmt
        )
        a6["gap_bins"][bname] = {
            "n": n,
            "panel_corr_pct": round(100 * corr / max(1, n), 1),
            "panel_wrong_pct": round(100 * wrong / max(1, n), 1),
            "nmt_beats_llm_n": len(sub_nmt),
            "nmt_beats_llm_wrong_pct": round(100 * nmt_w / max(1, len(sub_nmt)), 1),
        }
        print(
            f"  {bname:14s} (n={n:3d}): PanelCorr={a6['gap_bins'][bname]['panel_corr_pct']:5.1f}% | PanelWrong={a6['gap_bins'][bname]['panel_wrong_pct']:4.1f}% | NMT>LLM Wrong={a6['gap_bins'][bname]['nmt_beats_llm_wrong_pct']:4.1f}% (n={len(sub_nmt)})"
        )

    devtest_ig_ids = set()
    for sp in ("dev", "test"):
        p_ig = RAW_DIR / f"ssamte_{sp}_Igbo.json"
        if p_ig.exists():
            for ln in p_ig.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    devtest_ig_ids.add(str(json.loads(ln).get("input_id", "")).strip())
    ig_h1 = [x for x in af_h1 if x["lang"] == "ig"]
    for sname, pred_fn in [
        ("dev_or_test", lambda x: x["input_id"] in devtest_ig_ids),
        ("train_only", lambda x: x["input_id"] not in devtest_ig_ids),
    ]:
        sub = [x for x in ig_h1 if pred_fn(x)]
        n = len(sub)
        corr = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in sub)
        wrong = sum(
            sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub
        )
        a6["igbo_split_check"][sname] = {
            "n": n,
            "panel_corr_pct": round(100 * corr / max(1, n), 1),
            "panel_wrong_pct": round(100 * wrong / max(1, n), 1),
        }
        print(
            f"  Igbo H1 [{sname:11s}] (n={n:3d}): PanelCorr={a6['igbo_split_check'][sname]['panel_corr_pct']:5.1f}% | PanelWrong={a6['igbo_split_check'][sname]['panel_wrong_pct']:4.1f}%"
        )

    results["A6_noise_and_split_checks"] = a6

    out_path = RUN_DIR / "offline_ablations.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved all 6 offline ablations to: {out_path}")


if __name__ == "__main__":
    main()
