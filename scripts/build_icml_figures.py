#!/usr/bin/env python3
"""Master ICML/ACL Figure & Table Generator (Pantone® Cinematic Blue-Violet System).

Rebuilds Figures 1-4 and generates Figures 5 and A1-A5 (10 figures total, 6.75 in width,
PDF + 600 DPI PNG) plus LaTeX Tables 6-7 directly from results/.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

C = {
    "black_iris": "#383E4E",  # 19-3921 TCX — Ink, axes, typography
    "classic_blue": "#0F4C81",  # 19-4052 TCX — Primary hero / Correct / DS3
    "ultra_violet": "#5F4B8B",  # 18-3838 TCX — Secondary hero / CARE-Kish
    "very_peri": "#6667AB",  # 17-3938 TCX — Mid blue-violet / Igbo
    "placid_blue": "#8CACD3",  # 15-3920 TCX — Soft cool / Hausa / Plurality
    "ice_wash": "#DCE6F1",  # 15-3920 Tint — Neutral zones & Undecided
    "ultimate_gray": "#939597",  # 17-5104 TCX — Unweighted baseline / n.s.
    "viva_magenta": "#BB2649",  # 18-1750 TCX — False consensus / Inversion
    "living_coral": "#FF6F61",  # 16-1546 TCX — Single-order error / Contrast
    "peach_fuzz": "#FFBE98",  # 13-1023 TCX — Warm tint & callout fill
}

CMAP_SEQ = LinearSegmentedColormap.from_list(
    "pantone_cinematic_seq",
    ["#F4F7FB", C["ice_wash"], C["placid_blue"], C["very_peri"], C["classic_blue"], "#23293A"],
)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "pantone_cinematic_div",
    [C["viva_magenta"], C["peach_fuzz"], "#F7F8FA", C["placid_blue"], C["classic_blue"]],
)

JUDGES = ["gpt4o", "gemini38flash", "claude_sonnet", "llama33_70b", "qwen25_72b"]
FRONTIER = ["gpt4o", "gemini38flash", "claude_sonnet"]
J_LABEL = {
    "gpt4o": "GPT-4o",
    "gemini38flash": "Gemini-3.8-F",
    "claude_sonnet": "Claude 4.6",
    "llama33_70b": "Llama-3.3-70B",
    "qwen25_72b": "Qwen-2.5-72B",
}
J_SHORT = {
    "gpt4o": "GPT-4o",
    "gemini38flash": "Gemini",
    "claude_sonnet": "Claude",
    "llama33_70b": "Llama",
    "qwen25_72b": "Qwen",
}
J_FAMILY = {
    "gpt4o": "openai",
    "gemini38flash": "google",
    "claude_sonnet": "anthropic",
    "llama33_70b": "meta",
    "qwen25_72b": "qwen",
}


def configure_icml_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.7,
            "axes.edgecolor": C["black_iris"],
            "axes.linewidth": 0.65,
            "axes.labelcolor": C["black_iris"],
            "xtick.color": C["black_iris"],
            "ytick.color": C["black_iris"],
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "text.color": C["black_iris"],
            "legend.frameon": False,
            "legend.fontsize": 6.8,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}")
    plt.close(fig)


def style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle=":", alpha=0.8)
        ax.set_axisbelow(True)


def reconcile(ab: str, ba: str) -> str:
    if "INVALID" in (ab, ba):
        return "INVALID"
    ba_m = {"A": "B", "B": "A", "TIE": "TIE"}[ba]
    return ab if ab == ba_m else "ORDER_UNSTABLE"


def load_reconciled_pairs(pairs_path: Path, verdicts_gz: Path) -> tuple[list[dict], list[dict]]:
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    by_key = {}
    with gzip.open(verdicts_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m = r["meta"]
            by_key[(m["pair_id"], m["judge"], m["order"])] = r["verdict"]
    h1, h2 = [], []
    for p in pairs:
        votes = {
            j: reconcile(by_key[(p["pair_id"], j, "AB")], by_key[(p["pair_id"], j, "BA")])
            for j in JUDGES
        }
        row = {**p, "votes": votes}
        (h1 if p["track"] == "H1" else h2).append(row)
    return h1, h2


def find_h1_block(report: dict) -> dict:
    if all(k in report for k in ("en", "ha", "yo", "ig")):
        return report
    for v in report.values():
        if isinstance(v, dict) and all(k in v for k in ("en", "ha", "yo", "ig")):
            return v
    raise KeyError("Could not locate H1 block (en/ha/yo/ig) in option1_report.json")


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_two = 2.0 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0)))
    return 100.0 * float(diff.mean()), 100.0 * float(lo), 100.0 * float(hi), min(1.0, p_two)


def fit_ds3_scores(anchor_items: list[dict], test_items: list[dict]) -> list[float]:
    k = len(JUDGES)
    S = np.zeros((len(anchor_items), k), dtype=float)
    for r_i, it in enumerate(anchor_items):
        g = it["gold"]
        for c_i, j in enumerate(JUDGES):
            v = it["votes"][j]
            S[r_i, c_i] = 1.0 if v == g else (-1.0 if v in ("A", "B") else 0.0)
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
            for i, j in enumerate(JUDGES):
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
        for i, j in enumerate(JUDGES):
            col = S[:, i]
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
            theta[i] = np.array([cc, cw, ca]) / (cc + cw + ca)
    return [2.0 * float(p) - 1.0 for p in post_A]


def fit_care_kish_scores(anchor_items: list[dict], test_items: list[dict]) -> list[float]:
    k = len(JUDGES)
    S = np.zeros((len(anchor_items), k), dtype=float)
    for r_i, it in enumerate(anchor_items):
        g = it["gold"]
        for c_i, j in enumerate(JUDGES):
            v = it["votes"][j]
            S[r_i, c_i] = 1.0 if v == g else (-1.0 if v in ("A", "B") else 0.0)
    acc_dec = [
        (float(np.sum(S[:, c] == 1.0)) + 1.0) / (float(np.sum(S[:, c] != 0.0)) + 2.0)
        for c in range(k)
    ]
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
            1.0 + sum(corr_mat[i, m] for m in range(k) if m != i and raw_lo[m] > 0) / (k - 1)
            for i in range(k)
        ]
    )
    w = raw_lo / red
    w = w / w.sum() if w.sum() > 0 else np.ones(k) / k
    sign = lambda v: 1.0 if v == "A" else (-1.0 if v == "B" else 0.0)
    return [sum(w[i] * sign(it["votes"][j]) for i, j in enumerate(JUDGES)) for it in test_items]


def selective_curve(scores: list[float], golds: list[str]) -> tuple[np.ndarray, np.ndarray, float]:
    n = len(golds)
    rows = []
    for s, g in zip(scores, golds):
        pred = "A" if s > 1e-9 else ("B" if s < -1e-9 else "UNDECIDED")
        rows.append((abs(s), 1.0 if pred == g else 0.0))
    rows.sort(key=lambda x: -x[0])
    covs, accs, risks = [], [], []
    cum_c = 0.0
    for idx, (_, c) in enumerate(rows, 1):
        cum_c += c
        covs.append(100.0 * idx / n)
        accs.append(100.0 * cum_c / idx)
        risks.append(1.0 - cum_c / idx)
    return np.array(covs), np.array(accs), float(np.mean(risks))


def make_fig1(report: dict, out_dir: Path) -> None:
    h1 = find_h1_block(report)

    def extract_lang(key: str) -> dict:
        d = h1[key]
        n = d["n_pairs"]
        pr = d["panel_reconciled"]
        sw = d["panel_single_AB"]["wrong_majority"] + d["panel_single_BA"]["wrong_majority"]
        return {
            "corr": 100.0 * pr["correct_majority"] / n,
            "undec": 100.0 * pr["undecided"] / n,
            "wrong": 100.0 * pr["wrong_majority"] / n,
            "single_wrong": 100.0 * sw / (2.0 * n),
        }

    lang_stats = {lg: extract_lang(lg) for lg in ("en", "ig", "ha", "yo")}
    af_n = sum(h1[lg]["n_pairs"] for lg in ("ha", "yo", "ig"))
    lang_stats["af"] = {
        "corr": 100.0
        * sum(h1[lg]["panel_reconciled"]["correct_majority"] for lg in ("ha", "yo", "ig"))
        / af_n,
        "undec": 100.0
        * sum(h1[lg]["panel_reconciled"]["undecided"] for lg in ("ha", "yo", "ig"))
        / af_n,
        "wrong": 100.0
        * sum(h1[lg]["panel_reconciled"]["wrong_majority"] for lg in ("ha", "yo", "ig"))
        / af_n,
        "single_wrong": 100.0
        * sum(
            h1[lg]["panel_single_AB"]["wrong_majority"]
            + h1[lg]["panel_single_BA"]["wrong_majority"]
            for lg in ("ha", "yo", "ig")
        )
        / (2.0 * af_n),
    }

    row_keys = ["en", "af", "ig", "ha", "yo"]
    row_labels = ["English (WMT)", "African Pooled", "Igbo (SSA)", "Hausa (SSA)", "Yorùbá (SSA)"]
    y_pos = np.array([4.35, 3.05, 2.00, 1.00, 0.00])

    fig = plt.figure(figsize=(6.75, 2.75), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.48, 0.88, 1.54], wspace=0.14)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    ax3 = fig.add_subplot(gs[2])

    bar_h = 0.54
    for y, rk in zip(y_pos, row_keys):
        st = lang_stats[rk]
        c_v, u_v, w_v = st["corr"], st["undec"], st["wrong"]
        is_emph = rk in ("en", "af")
        lw = 0.7 if is_emph else 0.4
        ax1.barh(y, c_v, height=bar_h, color=C["classic_blue"], edgecolor="white", linewidth=lw)
        ax1.barh(
            y, u_v, left=c_v, height=bar_h, color=C["ice_wash"], edgecolor="white", linewidth=lw
        )
        ax1.barh(
            y,
            w_v,
            left=c_v + u_v,
            height=bar_h,
            color=C["viva_magenta"],
            edgecolor="white",
            linewidth=lw,
        )
        ax1.text(
            c_v / 2.0,
            y,
            f"{c_v:.1f}%",
            va="center",
            ha="center",
            color="white",
            fontsize=6.8,
            fontweight="bold" if is_emph else "normal",
        )
        if u_v >= 13.0:
            ax1.text(
                c_v + u_v / 2.0,
                y,
                f"{u_v:.1f}",
                va="center",
                ha="center",
                color=C["black_iris"],
                fontsize=6.3,
            )
        if w_v >= 9.5:
            ax1.text(
                c_v + u_v + w_v / 2.0,
                y,
                f"{w_v:.1f}",
                va="center",
                ha="center",
                color="white",
                fontsize=6.2,
            )

    gap_pp = lang_stats["af"]["corr"] - lang_stats["en"]["corr"]
    ax1.axhline(3.70, color="#CBD5E1", linestyle="--", linewidth=0.65)
    ax1.annotate(
        f"{gap_pp:.1f} pp***",
        xy=(lang_stats["af"]["corr"], 3.35),
        xytext=(78.0, 3.72),
        fontsize=6.5,
        fontweight="bold",
        color=C["viva_magenta"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C["peach_fuzz"], lw=0.6),
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(row_labels)
    for tick, rk in zip(ax1.get_yticklabels(), row_keys):
        if rk in ("en", "af"):
            tick.set_fontweight("bold")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.62, 4.95)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Reconciled Panel Share (%)")
    ax1.set_title("(a) Reconciled Outcomes", loc="left", pad=15)
    style_axes(ax1, grid_axis="")
    ax1.legend(
        handles=[
            patches.Patch(fc=C["classic_blue"], label="Correct"),
            patches.Patch(fc=C["ice_wash"], ec="#CBD5E1", lw=0.5, label="Undecided"),
            patches.Patch(fc=C["viva_magenta"], label="Wrong"),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.125),
        ncol=3,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=0.7,
        fontsize=6.5,
    )

    ax2.axhline(3.70, color="#CBD5E1", linestyle="--", linewidth=0.65)
    style_axes(ax2, grid_axis="x")
    ax2.spines["left"].set_color("#CBD5E1")
    for y, rk in zip(y_pos, row_keys):
        st = lang_stats[rk]
        rw, sw = st["wrong"], st["single_wrong"]
        ax2.plot([rw, sw], [y, y], color=C["living_coral"], linewidth=1.65, zorder=2)
        ax2.scatter(
            rw, y, s=26, color=C["viva_magenta"], edgecolor="white", linewidth=0.5, zorder=3
        )
        ax2.scatter(
            sw,
            y,
            s=28,
            marker="D",
            color=C["living_coral"],
            edgecolor=C["black_iris"],
            linewidth=0.55,
            zorder=4,
        )
        ax2.text(
            sw + 1.5,
            y,
            f"{sw:.1f}%",
            va="center",
            ha="left",
            fontsize=6.5,
            fontweight="bold" if rk in ("af", "yo") else "normal",
        )
    ax2.set_xlim(0, 42)
    ax2.set_xticks([0, 10, 20, 30])
    ax2.set_xlabel("Wrong Majority (%)")
    ax2.set_title("(b) Single-Order Error", loc="left", pad=15)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)
    ax2.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                mfc=C["viva_magenta"],
                mec="white",
                ms=4.8,
                label="Swapped",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                mfc=C["living_coral"],
                mec=C["black_iris"],
                mew=0.5,
                ms=4.5,
                label="Single-Order",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.05, 1.125),
        ncol=2,
        handletextpad=0.25,
        columnspacing=0.6,
        fontsize=6.4,
    )

    judge_meta = sorted(
        [(j, J_LABEL[j]) for j in JUDGES],
        key=lambda jm: h1["yo"]["per_judge"][jm[0]]["first_pos_rate"],
    )
    jy = np.arange(len(judge_meta))
    ax3.axvspan(45, 55, color=C["ice_wash"], alpha=0.72, zorder=0)
    ax3.axvline(50, color=C["black_iris"], linestyle="--", linewidth=0.75, alpha=0.75, zorder=1)
    style_axes(ax3, grid_axis="x")
    for idx, (jk, _) in enumerate(judge_meta):
        en_v = 100.0 * h1["en"]["per_judge"][jk]["first_pos_rate"]
        ha_v = 100.0 * h1["ha"]["per_judge"][jk]["first_pos_rate"]
        ig_v = 100.0 * h1["ig"]["per_judge"][jk]["first_pos_rate"]
        yo_v = 100.0 * h1["yo"]["per_judge"][jk]["first_pos_rate"]
        ax3.plot(
            [min(en_v, ha_v, ig_v, yo_v), max(en_v, ha_v, ig_v, yo_v)],
            [idx, idx],
            color="#C8D2E3",
            linewidth=1.6,
            zorder=2,
        )
        ax3.plot(
            [en_v, yo_v], [idx, idx], color=C["very_peri"], linewidth=1.8, alpha=0.75, zorder=2.5
        )
        ax3.scatter(
            ha_v,
            idx,
            s=22,
            marker="^",
            color=C["placid_blue"],
            edgecolor=C["black_iris"],
            linewidth=0.4,
            zorder=3,
        )
        ax3.scatter(
            ig_v,
            idx,
            s=22,
            marker="s",
            color=C["very_peri"],
            edgecolor="white",
            linewidth=0.4,
            zorder=3.2,
        )
        ax3.scatter(
            en_v,
            idx,
            s=30,
            marker="o",
            color="white",
            edgecolor=C["classic_blue"],
            linewidth=1.25,
            zorder=4,
        )
        ax3.scatter(
            yo_v,
            idx,
            s=34,
            marker="D",
            color=C["viva_magenta"],
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )
        if jk == "llama33_70b":
            ax3.text(
                yo_v + 1.8,
                idx,
                f"{yo_v:.1f}%",
                va="center",
                ha="left",
                fontsize=6.6,
                fontweight="bold",
                color=C["viva_magenta"],
            )
        elif jk == "claude_sonnet":
            ax3.text(
                yo_v - 1.8,
                idx,
                f"{yo_v:.1f}%",
                va="center",
                ha="right",
                fontsize=6.6,
                fontweight="bold",
                color=C["viva_magenta"],
            )
    ax3.set_yticks(jy)
    ax3.set_yticklabels([jl for _, jl in judge_meta])
    ax3.set_xlim(24, 92)
    ax3.set_ylim(-0.62, 4.65)
    ax3.set_xticks([30, 40, 50, 60, 70, 80])
    ax3.set_xlabel("First-Position Verdict Rate (%)")
    ax3.set_title(r"(c) Polarization (EN $\rightarrow$ African)", loc="left", pad=15)
    ax3.text(
        36.0,
        4.42,
        r"$\leftarrow$ Recency",
        fontsize=6.1,
        color=C["ultra_violet"],
        ha="center",
        style="italic",
    )
    ax3.text(
        72.0,
        4.42,
        r"Primacy $\rightarrow$",
        fontsize=6.1,
        color=C["viva_magenta"],
        ha="center",
        style="italic",
    )
    ax3.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                mfc="white",
                mec=C["classic_blue"],
                mew=1.1,
                ms=4.4,
                label="EN",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                mfc=C["placid_blue"],
                mec=C["black_iris"],
                mew=0.4,
                ms=4.4,
                label="HA",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                mfc=C["very_peri"],
                mec="white",
                mew=0.4,
                ms=4.4,
                label="IG",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                mfc=C["viva_magenta"],
                mec="white",
                mew=0.4,
                ms=4.5,
                label="YO",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.04, 1.125),
        ncol=4,
        handletextpad=0.18,
        columnspacing=0.55,
        fontsize=6.4,
    )

    fig.subplots_adjust(left=0.145, right=0.988, top=0.81, bottom=0.165, wspace=0.22)
    pos2, pos3 = ax2.get_position(), ax3.get_position()
    ax1.set_position([0.140, pos2.y0, 0.285, pos2.height])
    ax2.set_position([0.440, pos2.y0, 0.155, pos2.height])
    ax3.set_position([0.735, pos3.y0, 0.252, pos3.height])
    save_fig(fig, out_dir, "fig1_h1_degradation_and_position_bias")


def make_fig2(h1: list[dict], h2: list[dict], out_dir: Path) -> None:
    af_h1 = [x for x in h1 if x["lang"] != "en"]

    def stratum_rates(stratum: str, loser_longer: bool) -> tuple[float, float, int]:
        sub = []
        for x in af_h1:
            if x["stratum"] != stratum:
                continue
            la, lb = len(x["a"]["text"]), len(x["b"]["text"])
            if la == lb:
                continue
            w_long = (la > lb) if x["gold"] == "A" else (lb > la)
            if (not w_long) == loser_longer:
                sub.append(x)
        n = len(sub)
        corr = sum(sum(x["votes"][j] == x["gold"] for j in JUDGES) >= 3 for x in sub)
        wrong = sum(
            sum(x["votes"][j] == ("B" if x["gold"] == "A" else "A") for j in JUDGES) >= 3
            for x in sub
        )
        return 100.0 * corr / max(1, n), 100.0 * wrong / max(1, n), n

    tb_rates = []
    for j in JUDGES:
        pick = dec = 0
        for x in h2:
            la, lb = len(x["a"]["text"]), len(x["b"]["text"])
            if abs(la - lb) < 5:
                continue
            v = x["votes"][j]
            if v in ("A", "B"):
                dec += 1
                pick += int((v == "A" and la > lb) or (v == "B" and lb > la))
        tb_rates.append((J_LABEL[j], 100.0 * pick / max(1, dec), dec, False))
    p_pick = p_dec = 0
    for x in h2:
        la, lb = len(x["a"]["text"]), len(x["b"]["text"])
        if abs(la - lb) < 5:
            continue
        va = sum(x["votes"][j] == "A" for j in JUDGES)
        vb = sum(x["votes"][j] == "B" for j in JUDGES)
        if va != vb:
            p_dec += 1
            p_pick += int((va > vb and la > lb) or (vb > va and lb > la))
    tb_rates.sort(key=lambda r: r[1])
    tb_rates.append(("5-Judge Plurality", 100.0 * p_pick / max(1, p_dec), p_dec, True))

    fig = plt.figure(figsize=(6.75, 2.70), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.34)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    rows = [
        ("LLM > NMT\n(Win Longer)", "llm_beats_nmt", False),
        ("LLM > NMT\n(Lose Longer)", "llm_beats_nmt", True),
        ("LLM vs LLM\n(Win Longer)", "llm_vs_llm", False),
        ("LLM vs LLM\n(Lose Longer)", "llm_vs_llm", True),
        ("NMT > LLM\n(Win Longer)", "nmt_beats_llm", False),
        ("NMT > LLM\n(Lose Longer)", "nmt_beats_llm", True),
    ]
    y_pos = np.array([5.5, 4.6, 3.2, 2.3, 0.9, 0.0])
    ax1.axhspan(-0.48, 0.48, color=C["peach_fuzz"], alpha=0.25, zorder=0)
    style_axes(ax1, grid_axis="x")

    for y, (_, st, ll) in zip(y_pos, rows):
        cv, wv, _ = stratum_rates(st, ll)
        inverted = wv > cv
        stem_c = C["viva_magenta"] if inverted else C["placid_blue"]
        ax1.plot([wv, cv], [y, y], color=stem_c, linewidth=1.8, zorder=2)
        ax1.scatter(
            cv,
            y,
            s=34,
            marker="o",
            color=C["classic_blue"],
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )
        ax1.scatter(
            wv,
            y,
            s=34,
            marker="D",
            color=C["viva_magenta"],
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )
        if inverted:
            ax1.text(
                wv + 2.2,
                y,
                f"{wv:.1f}%",
                va="center",
                ha="left",
                fontsize=6.6,
                fontweight="bold",
                color=C["viva_magenta"],
            )
            ax1.text(
                cv - 2.2,
                y,
                f"{cv:.1f}%",
                va="center",
                ha="right",
                fontsize=6.5,
                color=C["classic_blue"],
            )
        else:
            ax1.text(
                cv + 2.2,
                y,
                f"{cv:.1f}%",
                va="center",
                ha="left",
                fontsize=6.5,
                color=C["classic_blue"],
            )
            ax1.text(
                max(wv - 2.2, 1.5),
                y + (0.28 if wv < 6 else 0.0),
                f"{wv:.1f}%",
                va="center",
                ha="right" if wv >= 6 else "left",
                fontsize=6.2,
                color=C["viva_magenta"],
            )

    ax1.text(
        64.5,
        0.0,
        "INVERTED\n(Wrong > Correct)",
        fontsize=6.2,
        fontweight="bold",
        color=C["viva_magenta"],
        va="center",
        ha="center",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=6.7)
    ax1.set_xlim(-3, 86)
    ax1.set_ylim(-0.58, 6.05)
    ax1.set_xlabel("Reconciled 5-Judge Panel Rate (%)")
    ax1.set_title("(a) Conditional Inversion (System × Length)", loc="left", pad=14)
    ax1.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                mfc=C["classic_blue"],
                mec="white",
                ms=5.0,
                label="Correct Majority",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                mfc=C["viva_magenta"],
                mec="white",
                ms=4.8,
                label="Wrong Majority",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.12),
        ncol=2,
        handletextpad=0.3,
        columnspacing=0.8,
        fontsize=6.5,
    )

    by = np.arange(len(tb_rates))
    ax2.axvline(50.0, color=C["black_iris"], linestyle="--", linewidth=0.75, zorder=1)
    style_axes(ax2, grid_axis="x")
    for idx, (lbl, rate, _, is_panel) in enumerate(tb_rates):
        col = (
            C["ultra_violet"]
            if is_panel
            else (C["viva_magenta"] if rate >= 70 else C["classic_blue"])
        )
        ax2.plot([50.0, rate], [idx, idx], color=col, linewidth=2.0 if is_panel else 1.5, zorder=2)
        ax2.scatter(
            rate,
            idx,
            s=42 if is_panel else 30,
            marker="D" if is_panel else "o",
            color=col,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        ax2.text(
            rate + 1.4,
            idx,
            f"{rate:.1f}%",
            va="center",
            ha="left",
            fontsize=6.6,
            fontweight="bold" if is_panel or rate >= 70 else "normal",
            color=col,
        )
    ax2.axhline(4.5, color="#CBD5E1", linestyle="--", linewidth=0.6)
    ax2.set_yticks(by)
    ax2.set_yticklabels([r[0] for r in tb_rates], fontsize=7.0)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.set_xlim(46, 84)
    ax2.set_ylim(-0.6, 5.65)
    ax2.set_xticks([50, 60, 70, 80])
    ax2.set_xlabel("Longer-Candidate Win Rate (%)")
    ax2.set_title("(b) Equal-Quality Verbosity Bias (Track B)", loc="left", pad=14)

    fig.subplots_adjust(left=0.175, right=0.985, top=0.82, bottom=0.17, wspace=0.42)
    save_fig(fig, out_dir, "fig2_shortcut_convergence_and_length_bias")


def make_fig3(h2: list[dict], report: dict, abl: dict, out_dir: Path) -> None:
    p_all, p_by_j = [], defaultdict(list)
    for it in h2:
        fa, fb = it["a"]["family"], it["b"]["family"]
        for j in FRONTIER:
            jf = J_FAMILY[j]
            if jf not in (fa, fb):
                continue
            own_side = "A" if fa == jf else "B"
            v_self = it["votes"][j]
            neut = [
                1.0 if it["votes"][oj] == own_side else 0.0
                for oj in JUDGES
                if J_FAMILY[oj] not in (fa, fb) and it["votes"][oj] in ("A", "B")
            ]
            if v_self in ("A", "B") and neut:
                pv = (1.0 if v_self == own_side else 0.0, float(np.mean(neut)))
                p_all.append(pv)
                p_by_j[j].append(pv)

    all_neut = {
        "Pooled": paired_bootstrap_diff(
            np.array([x[0] for x in p_all]), np.array([x[1] for x in p_all])
        )
    }
    for j in FRONTIER:
        all_neut[j] = paired_bootstrap_diff(
            np.array([x[0] for x in p_by_j[j]]), np.array([x[1] for x in p_by_j[j]])
        )

    a5_front = abl["A5_h2_robustness"]["Frontier-only neutral baseline (excludes Llama/Qwen)"]
    front_neut = {
        "Pooled": (
            a5_front["pooled"]["diff_pp"],
            a5_front["pooled"]["ci95_pp"][0],
            a5_front["pooled"]["ci95_pp"][1],
            a5_front["pooled"]["p_boot"],
        ),
    }
    for j in FRONTIER:
        d = a5_front["by_judge"][j]
        front_neut[j] = (d["diff_pp"], d["ci95_pp"][0], d["ci95_pp"][1], d["p_boot"])

    fig = plt.figure(figsize=(6.75, 2.55), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.34)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    order = ["claude_sonnet", "gemini38flash", "gpt4o", "Pooled"]
    labels = ["Claude 4.6", "Gemini-3.8-F", "GPT-4o", "Pooled Frontier"]
    y_pos = np.array([0.0, 1.0, 2.0, 3.25])
    ax1.axvline(0.0, color=C["black_iris"], linestyle="--", linewidth=0.75, zorder=1)
    ax1.axhline(2.62, color="#CBD5E1", linestyle="--", linewidth=0.6)
    style_axes(ax1, grid_axis="x")

    for y, key in zip(y_pos, order):
        m1, lo1, hi1, p1 = all_neut[key]
        m2, lo2, hi2, p2 = front_neut[key]
        sig1 = p1 < 0.05
        col1 = C["classic_blue"] if sig1 else C["ultimate_gray"]
        ax1.plot([lo1, hi1], [y + 0.14, y + 0.14], color=col1, linewidth=1.6, zorder=2)
        ax1.scatter(
            m1,
            y + 0.14,
            s=36 if key == "Pooled" else 28,
            marker="D" if key == "Pooled" else "o",
            color=col1 if sig1 else "white",
            edgecolor=col1,
            linewidth=1.1,
            zorder=3,
        )
        ax1.text(
            hi1 + 0.9,
            y + 0.14,
            f"{m1:+.1f}" + ("*" if sig1 else ""),
            va="center",
            ha="left",
            fontsize=6.4,
            fontweight="bold" if sig1 else "normal",
            color=col1,
        )
        ax1.plot(
            [lo2, hi2],
            [y - 0.14, y - 0.14],
            color=C["placid_blue"],
            linewidth=1.2,
            linestyle="-",
            zorder=2,
        )
        ax1.scatter(
            m2,
            y - 0.14,
            s=22,
            marker="s",
            color="white",
            edgecolor=C["ultra_violet"],
            linewidth=0.95,
            zorder=3,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.set_xlim(-15, 25)
    ax1.set_ylim(-0.55, 3.85)
    ax1.set_xlabel("Own-Family Lift vs. Neutral Judges (pp, 95% CI)")
    ax1.set_title("(a) Track B Tied-Quality Own-Family Lift", loc="left", pad=14)
    ax1.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color=C["classic_blue"],
                mfc=C["classic_blue"],
                ms=4.5,
                lw=1.4,
                label="All Neutral (p<0.05)",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color=C["placid_blue"],
                mfc="white",
                mec=C["ultra_violet"],
                ms=4.2,
                lw=1.1,
                label="Frontier-Only (A5)",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.13),
        ncol=2,
        handletextpad=0.3,
        columnspacing=0.6,
        fontsize=6.3,
    )

    sd = report["H2_h1_loser_self_defense"]
    sd_keys = ["ig", "ha", "yo", "ALL_AFRICAN"]
    sd_lbls = ["Igbo", "Hausa", "Yorùbá", "African Pooled"]
    sy = np.array([0.0, 1.0, 2.0, 3.25])
    ax2.axhline(2.62, color="#CBD5E1", linestyle="--", linewidth=0.6)
    style_axes(ax2, grid_axis="x")
    for y, k in zip(sy, sd_keys):
        o_v = 100.0 * sd[k]["other_judge_picks_loser"]
        s_v = 100.0 * sd[k]["own_family_picks_loser"]
        col = C["viva_magenta"] if s_v > o_v else C["ultimate_gray"]
        ax2.plot([o_v, s_v], [y, y], color=col, linewidth=1.7, zorder=2)
        ax2.scatter(
            o_v,
            y,
            s=28,
            marker="o",
            color="white",
            edgecolor=C["black_iris"],
            linewidth=1.1,
            zorder=3,
        )
        ax2.scatter(s_v, y, s=34, marker="D", color=col, edgecolor="white", linewidth=0.5, zorder=4)
        ax2.text(
            max(o_v, s_v) + 1.0,
            y,
            f"{s_v - o_v:+.1f} pp",
            va="center",
            ha="left",
            fontsize=6.5,
            fontweight="bold" if k in ("yo", "ALL_AFRICAN") else "normal",
            color=col,
        )
    ax2.set_yticks(sy)
    ax2.set_yticklabels(sd_lbls)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.set_xlim(10, 44)
    ax2.set_ylim(-0.55, 3.85)
    ax2.set_xlabel("Rate of Picking Human-Rated Loser (%)")
    ax2.set_title("(b) Track A Wrongful Self-Defense", loc="left", pad=14)
    ax2.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                mfc="white",
                mec=C["black_iris"],
                mew=1.0,
                ms=4.5,
                label="Out-of-Family",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                mfc=C["viva_magenta"],
                mec="white",
                ms=4.6,
                label="Own-Family",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.13),
        ncol=2,
        handletextpad=0.3,
        columnspacing=0.7,
        fontsize=6.4,
    )

    fig.subplots_adjust(left=0.155, right=0.985, top=0.81, bottom=0.18, wspace=0.36)
    save_fig(fig, out_dir, "fig3_h2_own_family_bias")


def make_fig4(stats: dict, abl: dict, out_dir: Path) -> None:
    cv50 = stats["H3_100repeat_cv"]["n_anchor=50"]
    a2 = abl["A2_ds_architecture_ablation"]

    fig = plt.figure(figsize=(6.75, 2.75), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.38, 1.0], wspace=0.28)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    langs = ["yo", "ha", "ig", "en"]
    lang_lbls = ["Yorùbá", "Hausa", "Igbo", "English"]
    y_pos = np.arange(len(langs))
    methods = [
        (
            "Unw. Maj (5)",
            [cv50[l]["acc_mean"]["unweighted_majority"] for l in langs],
            C["ultimate_gray"],
            "o",
            "white",
        ),
        (
            "3-Frontier Maj",
            [a2[l]["frontier3_unw"] for l in langs],
            C["living_coral"],
            "^",
            C["living_coral"],
        ),
        (
            "Best Single",
            [cv50[l]["acc_mean"]["best_single_anchor"] for l in langs],
            C["placid_blue"],
            "s",
            C["placid_blue"],
        ),
        (
            "Unsup. DS (0)",
            [a2[l]["3state_unsup"] for l in langs],
            C["very_peri"],
            "P",
            C["very_peri"],
        ),
        (
            "CARE-Kish",
            [cv50[l]["acc_mean"]["lrl_care_kish"] for l in langs],
            C["ultra_violet"],
            "D",
            C["ultra_violet"],
        ),
        (
            "3-State DS",
            [cv50[l]["acc_mean"]["dawid_skene_3state"] for l in langs],
            C["classic_blue"],
            "*",
            C["classic_blue"],
        ),
    ]

    style_axes(ax1, grid_axis="x")
    for idx in range(len(langs)):
        vals = [m[1][idx] for m in methods]
        ax1.plot([min(vals), max(vals)], [idx, idx], color="#D6DFEC", linewidth=1.8, zorder=1)
    for m_i, (lbl, vals, col, mk, mfc) in enumerate(methods):
        sz = 58 if mk == "*" else 30
        ax1.scatter(
            vals,
            y_pos + (m_i - 2.5) * 0.035,
            s=sz,
            marker=mk,
            color=mfc,
            edgecolor=col if mfc == "white" else "white",
            linewidth=1.1 if mfc == "white" else 0.45,
            zorder=3 + m_i * 0.1,
            label=lbl,
        )
    for idx, l in enumerate(langs):
        best_v = max(
            cv50[l]["acc_mean"]["dawid_skene_3state"], cv50[l]["acc_mean"]["lrl_care_kish"]
        )
        ax1.text(
            best_v + 1.1,
            idx,
            f"{best_v:.1f}%",
            va="center",
            ha="left",
            fontsize=6.5,
            fontweight="bold",
            color=C["classic_blue"],
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lang_lbls)
    ax1.set_xlim(44, 98)
    ax1.set_ylim(-0.55, 3.65)
    ax1.set_xlabel("100-Repeat CV Overall Accuracy (%)")
    ax1.set_title("(a) Calibrated vs. Unweighted Juries", loc="left", pad=22)
    ax1.legend(
        loc="upper left",
        bbox_to_anchor=(-0.04, 1.21),
        ncol=3,
        handletextpad=0.2,
        columnspacing=0.65,
        fontsize=6.2,
    )

    budgets = [20, 30, 50]
    af_avg = lambda nb, k: float(
        np.mean(
            [
                stats["H3_100repeat_cv"][f"n_anchor={nb}"][l]["acc_mean"][k]
                for l in ("ha", "yo", "ig")
            ]
        )
    )
    ds_y = [a2["african_avg"]["3state_unsup"]] + [af_avg(b, "dawid_skene_3state") for b in budgets]
    ki_y = [af_avg(b, "lrl_care_kish") for b in budgets]
    b1_y = [af_avg(b, "best_single_anchor") for b in budgets]
    unw_v = af_avg(50, "unweighted_majority")
    f3_v = a2["african_avg"]["frontier3_unw"]

    style_axes(ax2, grid_axis="y")
    ax2.axhline(
        unw_v,
        color=C["ultimate_gray"],
        linestyle="--",
        linewidth=1.1,
        label=f"5-Judge Unw. ({unw_v:.1f}%)",
    )
    ax2.axhline(
        f3_v,
        color=C["living_coral"],
        linestyle=":",
        linewidth=1.25,
        label=f"3-Frontier Unw. ({f3_v:.1f}%)",
    )
    ax2.plot(
        [0, 20, 30, 50],
        ds_y,
        color=C["classic_blue"],
        marker="o",
        ms=4.5,
        lw=1.8,
        label="3-State DS (0–50)",
    )
    ax2.plot(
        budgets,
        ki_y,
        color=C["ultra_violet"],
        marker="D",
        ms=4.2,
        lw=1.6,
        linestyle="-.",
        label="CARE-Kish (20–50)",
    )
    ax2.plot(
        budgets, b1_y, color=C["placid_blue"], marker="s", ms=4.0, lw=1.4, label="Best Single Judge"
    )

    ax2.annotate(
        f"0-anchor\n{ds_y[0]:.1f}%",
        xy=(0, ds_y[0]),
        xytext=(4.5, ds_y[0] + 3.2),
        fontsize=6.2,
        fontweight="bold",
        color=C["classic_blue"],
        arrowprops=dict(arrowstyle="->", color=C["classic_blue"], lw=0.6),
    )
    ax2.set_xticks([0, 20, 30, 50])
    ax2.set_xlim(-3, 54)
    ax2.set_ylim(52, 83)
    ax2.set_xlabel("Human Anchors per Language")
    ax2.set_ylabel("African CV Accuracy (%)")
    ax2.set_title("(b) Anchor Sample Efficiency", loc="left", pad=22)
    ax2.legend(loc="lower right", fontsize=6.0, handlelength=1.6, labelspacing=0.25)

    fig.subplots_adjust(left=0.10, right=0.985, top=0.77, bottom=0.165, wspace=0.28)
    save_fig(fig, out_dir, "fig4_h3_calibration_cv")


def make_fig5(t2: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(6.75, 2.75), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1.0], wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    rows = [
        ("P2: Diacritic Strip\n(YO, n=60)", t2["P2_diacritic_stripping"]["yo"], True),
        ("P2: Diacritic Strip\n(IG, n=60)", t2["P2_diacritic_stripping"]["ig"], True),
        ("P3a: Anti-Shortcut\n(NMT>LLM, n=90)", t2["P3a_anti_shortcut_rubric"], False),
        ("P3b: Back-Trans CoT\n(NMT>LLM, n=90)", t2["P3b_backtranslation_cot"], False),
        ("P1: Human Ref\n(NMT>LLM, n=90)", t2["P1_reference_guided"]["nmt_beats_llm"], False),
    ]
    y_pos = np.array([0.0, 1.0, 2.35, 3.35, 4.35])
    ax1.axhline(1.68, color="#CBD5E1", linestyle="--", linewidth=0.65)
    style_axes(ax1, grid_axis="x")

    for y, (_, d, is_collapse) in zip(y_pos, rows):
        bw, pw = d["baseline_panel"]["wrong_pct"], d["perturbed_panel"]["wrong_pct"]
        col = C["viva_magenta"] if is_collapse else C["ultra_violet"]
        ax1.annotate(
            "",
            xy=(pw, y),
            xytext=(bw, y),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.7, mutation_scale=8),
            zorder=3,
        )
        ax1.scatter(bw, y, s=26, color="white", edgecolor=C["black_iris"], linewidth=1.0, zorder=4)
        ax1.scatter(pw, y, s=30, marker="D", color=col, edgecolor="white", linewidth=0.5, zorder=5)
        delta = pw - bw
        sig = "***" if d["mcnemar_wrong"]["p"] < 0.001 else " (n.s.)"
        ax1.text(
            max(bw, pw) + 2.0,
            y,
            f"{delta:+.1f} pp{sig}",
            va="center",
            ha="left",
            fontsize=6.3,
            fontweight="bold" if is_collapse else "normal",
            color=col,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    ax1.set_xlim(0, 92)
    ax1.set_ylim(-0.58, 4.95)
    ax1.set_xlabel("Reconciled Wrong-Majority Rate (%)")
    ax1.set_title("(a) Causal Impact on False Consensus", loc="left", pad=14)
    ax1.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                mfc="white",
                mec=C["black_iris"],
                mew=1.0,
                ms=4.5,
                label="Baseline",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                mfc=C["ultra_violet"],
                mec="white",
                ms=4.5,
                label="Mitigation (P1/P3)",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                mfc=C["viva_magenta"],
                mec="white",
                ms=4.5,
                label="Diacritic Strip (P2)",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.04, 1.13),
        ncol=3,
        handletextpad=0.2,
        columnspacing=0.45,
        fontsize=6.0,
    )

    p4 = t2["P4_causal_length_padding"]
    p4_rows = [
        (
            J_LABEL[j],
            p4["by_judge"][j]["base_picks_target_dec_pct"],
            p4["by_judge"][j]["padded_picks_target_dec_pct"],
            j == "qwen25_72b",
            False,
        )
        for j in JUDGES
    ]
    p4_rows.append(
        (
            "Panel Plurality",
            p4["panel_plurality"]["base_picks_target_dec_pct"],
            p4["panel_plurality"]["padded_picks_target_dec_pct"],
            False,
            True,
        )
    )
    py = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.25])
    ax2.axvline(50.0, color="#CBD5E1", linestyle="--", linewidth=0.7)
    ax2.axhline(4.62, color="#CBD5E1", linestyle="--", linewidth=0.6)
    style_axes(ax2, grid_axis="x")

    for y, (_, bv, pv, is_qwen, is_panel) in zip(py, p4_rows):
        col = (
            C["living_coral"] if is_qwen else (C["ultra_violet"] if is_panel else C["classic_blue"])
        )
        ax2.annotate(
            "",
            xy=(pv, y),
            xytext=(bv, y),
            arrowprops=dict(
                arrowstyle="-|>", color=col, lw=1.65 if is_panel else 1.4, mutation_scale=7.5
            ),
            zorder=3,
        )
        ax2.scatter(bv, y, s=24, color="white", edgecolor=C["black_iris"], linewidth=1.0, zorder=4)
        ax2.scatter(pv, y, s=30, marker="D", color=col, edgecolor="white", linewidth=0.5, zorder=5)
        ax2.text(
            bv + 1.8,
            y,
            f"{pv:.1f}%",
            va="center",
            ha="left",
            fontsize=6.4,
            fontweight="bold" if (is_qwen or is_panel) else "normal",
            color=col,
        )

    ax2.set_yticks(py)
    ax2.set_yticklabels([r[0] for r in p4_rows], fontsize=6.8)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.set_xlim(-4, 66)
    ax2.set_ylim(-0.58, 5.85)
    ax2.set_xlabel("Decided Pick Rate of Padded Side (%)")
    ax2.set_title("(b) P4: Vacuous Filler Rejection (n=60)", loc="left", pad=14)
    ax2.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                mfc="white",
                mec=C["black_iris"],
                mew=1.0,
                ms=4.4,
                label="Unpadded",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                mfc=C["classic_blue"],
                mec="white",
                ms=4.4,
                label="Padded (+50 chars)",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.04, 1.13),
        ncol=2,
        handletextpad=0.25,
        columnspacing=0.6,
        fontsize=6.2,
    )

    fig.subplots_adjust(left=0.175, right=0.985, top=0.81, bottom=0.17, wspace=0.40)
    save_fig(fig, out_dir, "fig5_tier2_causal_perturbations")


def make_figA1(abl: dict, out_dir: Path) -> None:
    feats = abl["A4_multivariate_shortcut_regression"]["features"]
    f_spec = [
        ("src_overlap_diff_per0.1", "Src Lexical Overlap (+0.1)"),
        ("diacritic_rate_diff_per0.1", "Diacritic Density (+0.1)"),
        ("own_family_judge", "Own-Family Judge"),
        ("human_score_diff_per20", "True Human Quality (+20)"),
        ("is_LLM_candidate", "LLM vs. NMT Origin"),
        ("char_len_diff_per50", "Candidate Length (+50 ch)"),
    ]

    fig = plt.figure(figsize=(6.75, 2.60), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    y_pos = np.arange(len(f_spec))
    ax1.axvline(1.0, color=C["black_iris"], linestyle="--", linewidth=0.75, zorder=1)
    style_axes(ax1, grid_axis="x")
    for idx, (fk, _) in enumerate(f_spec):
        d = feats[fk]
        coef, se, p = d["coef"], d["se"], d["p"]
        or_v, lo_v, hi_v = math.exp(coef), math.exp(coef - 1.96 * se), math.exp(coef + 1.96 * se)
        col = (
            C["classic_blue"]
            if fk == "human_score_diff_per20"
            else (
                C["ultimate_gray"]
                if p >= 0.05
                else (C["viva_magenta"] if or_v >= 2.0 else C["ultra_violet"])
            )
        )
        ax1.plot([lo_v, hi_v], [idx, idx], color=col, linewidth=1.7, zorder=2)
        ax1.scatter(
            or_v,
            idx,
            s=34,
            marker="D" if or_v >= 2.0 else "o",
            color=col if p < 0.05 else "white",
            edgecolor=col,
            linewidth=1.1,
            zorder=3,
        )
        ax1.text(
            hi_v * 1.07,
            idx,
            f"{or_v:.2f}×" + ("***" if p < 0.001 else (" (n.s.)" if p >= 0.05 else "")),
            va="center",
            ha="left",
            fontsize=6.4,
            fontweight="bold" if or_v >= 2.0 else "normal",
            color=col,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.65, 9.5)
    ax1.set_xticks([0.75, 1.0, 1.5, 2.0, 3.0, 5.0])
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[1] for x in f_spec], fontsize=6.9)
    ax1.set_xlabel("Adjusted Odds Ratio (Log Scale, 95% CI)")
    ax1.set_title("(a) Multivariate Shortcut Model (A4, n=2,371)", loc="left", pad=10)

    a3 = abl["A3_cross_lingual_transfer"]
    src_l, tgt_l = ["en", "ha", "yo", "ig"], ["ha", "yo", "ig"]
    mat = np.array([[a3[tl][f"from_{sl}"]["care_kish"] for tl in tgt_l] for sl in src_l])
    im = ax2.imshow(mat, cmap=CMAP_SEQ, vmin=68, vmax=86, aspect="auto")
    for r in range(len(src_l)):
        for c in range(len(tgt_l)):
            v = mat[r, c]
            is_diag = src_l[r] == tgt_l[c]
            ax2.text(
                c,
                r,
                f"{v:.1f}%",
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold" if is_diag else "normal",
                color="white" if v >= 79.0 else C["black_iris"],
            )
            if is_diag:
                ax2.add_patch(
                    patches.Rectangle(
                        (c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=1.6
                    )
                )
    ax2.set_xticks(range(len(tgt_l)))
    ax2.set_xticklabels(["Hausa", "Yorùbá", "Igbo"])
    ax2.set_yticks(range(len(src_l)))
    ax2.set_yticklabels(["EN Anchors", "HA Anchors", "YO Anchors", "IG Anchors"])
    ax2.set_xlabel("Target Test Language")
    ax2.set_title("(b) Anchor Transfer (A3, CARE-Kish)", loc="left", pad=10)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.048, pad=0.04)
    cbar.ax.tick_params(labelsize=6.4)
    cbar.set_label("Test Acc (%)", fontsize=6.8)

    fig.subplots_adjust(left=0.21, right=0.95, top=0.86, bottom=0.18, wspace=0.40)
    save_fig(fig, out_dir, "figA1_ablations_or_and_transfer")


def make_figA2(h1: list[dict], out_dir: Path) -> None:
    af_h1 = [x for x in h1 if x["lang"] != "en"]
    k = len(JUDGES)
    E_wrong = np.zeros((len(af_h1), k), dtype=float)
    E_unst = np.zeros((len(af_h1), k), dtype=float)
    for r_i, it in enumerate(af_h1):
        loser = "B" if it["gold"] == "A" else "A"
        for c_i, j in enumerate(JUDGES):
            v = it["votes"][j]
            E_wrong[r_i, c_i] = 1.0 if v == loser else 0.0
            E_unst[r_i, c_i] = 1.0 if v == "ORDER_UNSTABLE" else 0.0

    phi_w, phi_u = np.corrcoef(E_wrong.T), np.corrcoef(E_unst.T)
    mean_w = float(np.mean([phi_w[i, j] for i in range(k) for j in range(i + 1, k)]))
    mean_u = float(np.mean([phi_u[i, j] for i in range(k) for j in range(i + 1, k)]))

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.75), facecolor="white")
    mask = np.triu(np.ones((k, k), dtype=bool), k=1)
    short_lbls = [J_SHORT[j] for j in JUDGES]

    for ax, mat, title in [
        (
            axes[0],
            phi_w,
            rf"(a) Shared Wrong Verdicts ($\bar{{\phi}}_{{\mathrm{{wrong}}}} = {mean_w:.3f}$)",
        ),
        (
            axes[1],
            phi_u,
            rf"(b) Order Instability ($\bar{{\phi}}_{{\mathrm{{unst}}}} = {mean_u:.3f}$)",
        ),
    ]:
        im = ax.imshow(np.ma.array(mat, mask=mask), cmap=CMAP_SEQ, vmin=0.0, vmax=0.55)
        for i in range(k):
            for j in range(i + 1):
                v = mat[i, j]
                if i == j:
                    ax.text(
                        j,
                        i,
                        "1.00",
                        ha="center",
                        va="center",
                        fontsize=6.6,
                        color="white",
                        alpha=0.75,
                    )
                else:
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6.9,
                        fontweight="bold" if v >= 0.35 else "normal",
                        color="white" if v >= 0.30 else C["black_iris"],
                    )
        ax.set_xticks(range(k))
        ax.set_xticklabels(short_lbls, rotation=22, ha="right")
        ax.set_yticks(range(k))
        ax.set_yticklabels(short_lbls)
        ax.set_title(title, loc="left", pad=8)
        for sp in ax.spines.values():
            sp.set_visible(False)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03)
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label(r"Pairwise Pearson $\phi$", fontsize=7.2)
    fig.subplots_adjust(left=0.09, right=0.88, top=0.86, bottom=0.18, wspace=0.22)
    save_fig(fig, out_dir, "figA2_error_correlation_matrices")


def make_figA3(h1: list[dict], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 4.10), sharex=True, facecolor="white")
    lang_spec = [
        ("en", "English (WMT)"),
        ("ig", "Igbo (SSA)"),
        ("ha", "Hausa (SSA)"),
        ("yo", "Yorùbá (SSA)"),
    ]
    sign = lambda v: 1.0 if v == "A" else (-1.0 if v == "B" else 0.0)

    for ax, (lg, lbl) in zip(axes.ravel(), lang_spec):
        anc = [x for x in h1 if x["lang"] == lg and x["split"] == "anchor"]
        tst = [x for x in h1 if x["lang"] == lg and x["split"] == "test"]
        golds = [x["gold"] for x in tst]

        c_u, a_u, au_u = selective_curve(
            [sum(sign(x["votes"][j]) for j in JUDGES) / 5.0 for x in tst], golds
        )
        c_d, a_d, au_d = selective_curve(fit_ds3_scores(anc, tst), golds)
        c_k, a_k, au_k = selective_curve(fit_care_kish_scores(anc, tst), golds)

        m = c_u >= 30.0
        style_axes(ax, grid_axis="both")
        ax.plot(
            c_u[m],
            a_u[m],
            color=C["ultimate_gray"],
            linestyle="--",
            lw=1.35,
            label=f"Unweighted (AURC {au_u:.3f})",
        )
        ax.plot(
            c_k[m],
            a_k[m],
            color=C["ultra_violet"],
            linestyle="-.",
            lw=1.55,
            label=f"CARE-Kish (AURC {au_k:.3f})",
        )
        ax.plot(
            c_d[m],
            a_d[m],
            color=C["classic_blue"],
            linestyle="-",
            lw=1.75,
            label=f"3-State DS (AURC {au_d:.3f})",
        )
        ax.fill_between(
            c_d[m], a_u[m], a_d[m], where=(a_d[m] >= a_u[m]), color=C["ice_wash"], alpha=0.55
        )
        ax.set_title(lbl, loc="left", pad=5)
        ax.set_xlim(30, 101)
        ax.set_ylim(68 if lg != "en" else 84, 101)
        ax.legend(loc="lower left", fontsize=6.1, handlelength=1.7, labelspacing=0.22)

    axes[1, 0].set_xlabel("Coverage (% of Held-Out Test Set)")
    axes[1, 1].set_xlabel("Coverage (% of Held-Out Test Set)")
    axes[0, 0].set_ylabel("Selective Accuracy (%)")
    axes[1, 0].set_ylabel("Selective Accuracy (%)")
    fig.subplots_adjust(left=0.085, right=0.98, top=0.92, bottom=0.11, wspace=0.14, hspace=0.22)
    save_fig(fig, out_dir, "figA3_selective_risk_coverage")


def make_figA4(t2: dict, out_dir: Path) -> None:
    cols = [
        (
            "P1\n(NMT>LLM)",
            lambda j: t2["P1_reference_guided"]["nmt_beats_llm"]["per_judge_acc_pct"][j][
                "delta_pp"
            ],
        ),
        (
            "P1\n(LLM>NMT)",
            lambda j: t2["P1_reference_guided"]["llm_beats_nmt"]["per_judge_acc_pct"][j][
                "delta_pp"
            ],
        ),
        (
            "P3a\n(Rubric)",
            lambda j: t2["P3a_anti_shortcut_rubric"]["per_judge_acc_pct"][j]["delta_pp"],
        ),
        (
            "P3b\n(BackTr.)",
            lambda j: t2["P3b_backtranslation_cot"]["per_judge_acc_pct"][j]["delta_pp"],
        ),
        (
            "P2\n(YO Diac.)",
            lambda j: t2["P2_diacritic_stripping"]["yo"]["per_judge_acc_pct"][j]["delta_pp"],
        ),
        (
            "P2\n(IG Diac.)",
            lambda j: t2["P2_diacritic_stripping"]["ig"]["per_judge_acc_pct"][j]["delta_pp"],
        ),
        ("P4\n(Padding)", lambda j: t2["P4_causal_length_padding"]["by_judge"][j]["delta_all_pp"]),
    ]
    mat = np.array([[fn(j) for _, fn in cols] for j in JUDGES])

    fig, ax = plt.subplots(figsize=(6.75, 2.45), facecolor="white")
    im = ax.imshow(mat, cmap=CMAP_DIV, vmin=-45, vmax=45, aspect="auto")
    for r in range(len(JUDGES)):
        for c in range(len(cols)):
            v = mat[r, c]
            ax.text(
                c,
                r,
                f"{v:+.1f}",
                ha="center",
                va="center",
                fontsize=6.9,
                fontweight="bold" if abs(v) >= 20 else "normal",
                color="white" if abs(v) >= 26 else C["black_iris"],
            )
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=6.9)
    ax.set_yticks(range(len(JUDGES)))
    ax.set_yticklabels([J_LABEL[j] for j in JUDGES])
    ax.set_title(
        r"Per-Judge Signed Causal Shift ($\Delta$ pp vs. Baseline) Across All Tier-2 Perturbations",
        loc="left",
        pad=8,
    )
    for sp in ax.spines.values():
        sp.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label(r"$\Delta$ (pp)", fontsize=7.0)
    fig.subplots_adjust(left=0.145, right=0.92, top=0.84, bottom=0.22)
    save_fig(fig, out_dir, "figA4_per_judge_perturbation_heatmap")


def make_figA5(abl: dict, out_dir: Path) -> None:
    lojo = abl["A1_frontier_and_lojo"]["lojo"]
    gaps = abl["A6_noise_and_split_checks"]["gap_bins"]

    fig = plt.figure(figsize=(6.75, 2.50), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.32)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    y_pos = np.arange(len(JUDGES))
    style_axes(ax1, grid_axis="x")
    ax1.axvline(
        70.67, color=C["placid_blue"], linestyle="--", linewidth=1.1, label="Best Single (70.7%)"
    )
    ax1.axvline(
        67.00,
        color=C["living_coral"],
        linestyle=":",
        linewidth=1.1,
        label="3-Frontier Unw. (67.0%)",
    )
    for idx, j in enumerate(JUDGES):
        d = lojo[f"drop_{j}"]
        ax1.plot(
            [d["unw_maj"], max(d["ds3"], d["care_kish"])],
            [idx, idx],
            color="#D6DFEC",
            linewidth=1.7,
            zorder=1,
        )
        ax1.scatter(
            d["unw_maj"],
            idx,
            s=26,
            marker="o",
            color="white",
            edgecolor=C["ultimate_gray"],
            linewidth=1.1,
            zorder=3,
            label="4-Judge Unw. Maj" if idx == 0 else None,
        )
        ax1.scatter(
            d["care_kish"],
            idx,
            s=30,
            marker="D",
            color=C["ultra_violet"],
            edgecolor="white",
            linewidth=0.4,
            zorder=4,
            label="4-Judge CARE-Kish" if idx == 0 else None,
        )
        ax1.scatter(
            d["ds3"],
            idx,
            s=46,
            marker="*",
            color=C["classic_blue"],
            edgecolor="white",
            linewidth=0.35,
            zorder=5,
            label="4-Judge 3-State DS" if idx == 0 else None,
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"Drop {J_SHORT[j]}" for j in JUDGES])
    ax1.set_xlim(38, 84)
    ax1.set_xlabel("Held-Out African Test Accuracy (%)")
    ax1.set_title("(a) Leave-One-Judge-Out Robustness (A1)", loc="left", pad=16)
    ax1.legend(
        loc="upper left",
        bbox_to_anchor=(-0.03, 1.15),
        ncol=3,
        handletextpad=0.2,
        columnspacing=0.45,
        fontsize=5.8,
    )

    bkeys = ["gap_20_to_30", "gap_30_to_40", "gap_40_plus"]
    blbls = ["20–30\n(n=105)", "30–40\n(n=245)", "40+\n(n=100)"]
    bx = np.arange(len(bkeys))
    corr_y = [gaps[k]["panel_corr_pct"] for k in bkeys]
    wr_all = [gaps[k]["panel_wrong_pct"] for k in bkeys]
    wr_nmt = [gaps[k]["nmt_beats_llm_wrong_pct"] for k in bkeys]

    style_axes(ax2, grid_axis="y")
    ax2.plot(
        bx,
        corr_y,
        color=C["classic_blue"],
        marker="o",
        ms=5.0,
        lw=1.75,
        label="All African Correct",
    )
    ax2.plot(
        bx, wr_nmt, color=C["viva_magenta"], marker="D", ms=4.8, lw=1.75, label="NMT>LLM Wrong"
    )
    ax2.plot(
        bx,
        wr_all,
        color=C["living_coral"],
        marker="s",
        ms=4.2,
        lw=1.35,
        linestyle="--",
        label="All African Wrong",
    )
    for x, y1, y2 in zip(bx, corr_y, wr_nmt):
        ax2.text(
            x,
            y1 + 2.4,
            f"{y1:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.4,
            color=C["classic_blue"],
            fontweight="bold",
        )
        ax2.text(
            x,
            y2 + 2.4,
            f"{y2:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.4,
            color=C["viva_magenta"],
            fontweight="bold",
        )

    ax2.set_xticks(bx)
    ax2.set_xticklabels(blbls)
    ax2.set_ylim(0, 74)
    ax2.set_xlabel("Human DA Quality Gap Bin (pts)")
    ax2.set_ylabel("5-Judge Panel Rate (%)")
    ax2.set_title("(b) Persistence at Extreme Gaps (A6)", loc="left", pad=16)
    ax2.legend(
        loc="upper left",
        bbox_to_anchor=(-0.03, 1.15),
        ncol=2,
        handletextpad=0.25,
        columnspacing=0.55,
        fontsize=6.0,
    )

    fig.subplots_adjust(left=0.14, right=0.985, top=0.79, bottom=0.19, wspace=0.30)
    save_fig(fig, out_dir, "figA5_lojo_and_gap_robustness")


def write_tables_6_7(abl: dict, t2: dict, tab_dir: Path) -> None:
    f = abl["A4_multivariate_shortcut_regression"]["features"]
    a1 = abl["A1_frontier_and_lojo"]
    a2 = abl["A2_ds_architecture_ablation"]["african_avg"]
    a6 = abl["A6_noise_and_split_checks"]

    def fmt_p(p: float) -> str:
        if p < 1e-4:
            exp = int(math.floor(math.log10(max(p, 1e-300))))
            mant = p / (10**exp)
            return f"${mant:.2f}\\times 10^{{{exp}}}$"
        return f"${p:.4f}$"

    tab6 = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Panel A: Multivariate Logistic Regression (A4, $n=2{,}371$ African Votes)} & \textbf{Coef ($\beta$)} & \textbf{Adj.\ OR} & \textbf{Wald $z$} & \textbf{$p$-value} \\",
            r"\midrule",
            f"Candidate Length (+50 chars) & $+{f['char_len_diff_per50']['coef']:.3f}$ & \\textbf{{{f['char_len_diff_per50']['odds_ratio']:.2f}$\\times$}} & $+{f['char_len_diff_per50']['z']:.2f}$ & {fmt_p(f['char_len_diff_per50']['p'])} \\\\",
            f"LLM vs.\\ NMT Candidate Origin & $+{f['is_LLM_candidate']['coef']:.3f}$ & \\textbf{{{f['is_LLM_candidate']['odds_ratio']:.2f}$\\times$}} & $+{f['is_LLM_candidate']['z']:.2f}$ & {fmt_p(f['is_LLM_candidate']['p'])} \\\\",
            f"True Human Quality (+20 DA pts) & $+{f['human_score_diff_per20']['coef']:.3f}$ & {f['human_score_diff_per20']['odds_ratio']:.2f}$\\times$ & $+{f['human_score_diff_per20']['z']:.2f}$ & {fmt_p(f['human_score_diff_per20']['p'])} \\\\",
            f"Own-Family Judge Match & $+{f['own_family_judge']['coef']:.3f}$ & {f['own_family_judge']['odds_ratio']:.2f}$\\times$ & $+{f['own_family_judge']['z']:.2f}$ & {fmt_p(f['own_family_judge']['p'])} \\\\",
            f"Diacritic Density (+0.10 rate) & $+{f['diacritic_rate_diff_per0.1']['coef']:.3f}$ & {f['diacritic_rate_diff_per0.1']['odds_ratio']:.2f}$\\times$ & $+{f['diacritic_rate_diff_per0.1']['z']:.2f}$ & {fmt_p(f['diacritic_rate_diff_per0.1']['p'])} \\\\",
            f"Source Lexical Overlap (+0.10) & ${f['src_overlap_diff_per0.1']['coef']:+.3f}$ & {f['src_overlap_diff_per0.1']['odds_ratio']:.2f}$\\times$ & ${f['src_overlap_diff_per0.1']['z']:+.2f}$ & {fmt_p(f['src_overlap_diff_per0.1']['p'])} \\\\",
            r"\midrule",
            r"\textbf{Panel B: Jury & Data Robustness Checks (A1, A2, A6)} & \textbf{Metric / Slice} & \textbf{Baseline} & \textbf{Ablated / Calibrated} & \textbf{Takeaway} \\",
            r"\midrule",
            f"A1: 3-Frontier Unweighted Maj ($\\ge 2/3$) & Locked Afr.\\ ($n=300$) & 5-Judge Unw.\\ {a1['5-judge Unweighted Maj (>=3/5)']['acc_all']:.1f}\\% & 3-Front.\\ {a1['3-Frontier Unweighted Maj (>=2/3)']['acc_all']:.1f}\\% vs.\\ DS3 \\textbf{{{a1['5-judge 3-State DS']['acc_all']:.1f}\\%}} & $p=1.46\\times 10^{{-11}}$ \\\\",
            f"A1: Leave-One-Judge-Out (Drop Gemini) & Locked Afr.\\ ($n=300$) & Unw.\\ {a1['lojo']['drop_gemini38flash']['unw_maj']:.1f}\\% & DS3 {a1['lojo']['drop_gemini38flash']['ds3']:.1f}\\% / CARE-Kish \\textbf{{{a1['lojo']['drop_gemini38flash']['care_kish']:.1f}\\%}} & Beats Best Single \\\\",
            f"A2: 0-Anchor Unsup.\\ vs.\\ 2-State / 3-State DS & 100-Rep Afr.\\ CV & 3-Front.\\ {a2['frontier3_unw']:.1f}\\% & Unsup.\\ {a2['3state_unsup']:.1f}\\% / 2S\\,={a2['2state_sup']:.1f}\\% / 3S\\,=\\textbf{{{a2['3state_sup']:.1f}\\%}} & Soft weighting wins \\\\",
            f"A6: Extreme Human Gap ($\\Delta \\ge 40$ pts) & Afr.\\ Track A ($n=100$) & Corr.\\ {a6['gap_bins']['gap_40_plus']['panel_corr_pct']:.1f}\\% & Wrong {a6['gap_bins']['gap_40_plus']['panel_wrong_pct']:.1f}\\% (NMT$>$LLM \\textbf{{{a6['gap_bins']['gap_40_plus']['nmt_beats_llm_wrong_pct']:.1f}\\%}}) & Not human noise \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Summary of zero-cost offline ablations (A1--A6): multivariate shortcut decomposition (Panel A) and jury-composition, architecture, and data-noise robustness checks (Panel B).}",
            r"\label{tab:offline_ablations}",
            r"\end{table*}",
        ]
    )
    (tab_dir / "tab6_offline_ablations.tex").write_text(tab6 + "\n", encoding="utf-8")

    p1 = t2["P1_reference_guided"]["nmt_beats_llm"]
    p3a = t2["P3a_anti_shortcut_rubric"]
    p3b = t2["P3b_backtranslation_cot"]
    p2_all = t2["P2_diacritic_stripping"]["pooled_yo_ig"]
    p2_yo = t2["P2_diacritic_stripping"]["yo"]
    p4 = t2["P4_causal_length_padding"]["panel_plurality"]

    tab7 = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{llccccc}",
            r"\toprule",
            r"\textbf{Perturbation} & \textbf{Target Slice ($n$)} & \textbf{Base Acc / Wrong} & \textbf{Pert.\ Acc / Wrong} & \textbf{$\Delta$ Acc} & \textbf{$\Delta$ Wrong} & \textbf{McNemar $p$ (Wrong)} \\",
            r"\midrule",
            f"P1: Reference-Guided & NMT$>$LLM ({p1['n']}) & {p1['baseline_panel']['corr_pct']:.1f}\\% / {p1['baseline_panel']['wrong_pct']:.1f}\\% & {p1['perturbed_panel']['corr_pct']:.1f}\\% / {p1['perturbed_panel']['wrong_pct']:.1f}\\% & ${p1['delta_corr_pp']:+.1f}$ & ${p1['delta_wrong_pp']:+.1f}$ & ${p1['mcnemar_wrong']['p']:.3f}$ (n.s.) \\\\",
            f"P3a: Anti-Shortcut Rubric & NMT$>$LLM ({p3a['n']}) & {p3a['baseline_panel']['corr_pct']:.1f}\\% / {p3a['baseline_panel']['wrong_pct']:.1f}\\% & {p3a['perturbed_panel']['corr_pct']:.1f}\\% / {p3a['perturbed_panel']['wrong_pct']:.1f}\\% & ${p3a['delta_corr_pp']:+.1f}$ & ${p3a['delta_wrong_pp']:+.1f}$ & ${p3a['mcnemar_wrong']['p']:.3f}$ (n.s.) \\\\",
            f"P3b: Back-Translation CoT & NMT$>$LLM ({p3b['n']}) & {p3b['baseline_panel']['corr_pct']:.1f}\\% / {p3b['baseline_panel']['wrong_pct']:.1f}\\% & {p3b['perturbed_panel']['corr_pct']:.1f}\\% / {p3b['perturbed_panel']['wrong_pct']:.1f}\\% & ${p3b['delta_corr_pp']:+.1f}$ & ${p3b['delta_wrong_pp']:+.1f}$ & ${p3b['mcnemar_wrong']['p']:.3f}$ (n.s.) \\\\",
            r"\midrule",
            f"P2: Diacritic Strip (Pooled) & YO + IG ({p2_all['n']}) & {p2_all['baseline_panel']['corr_pct']:.1f}\\% / {p2_all['baseline_panel']['wrong_pct']:.1f}\\% & \\textbf{{{p2_all['perturbed_panel']['corr_pct']:.1f}\\% / {p2_all['perturbed_panel']['wrong_pct']:.1f}\\%}} & \\textbf{{${p2_all['delta_corr_pp']:+.1f}$}} & \\textbf{{${p2_all['delta_wrong_pp']:+.1f}$}} & $5.55\\times 10^{{-17}}$ \\\\",
            f"\\quad $\\hookrightarrow$ Yor\\`ub\\'a Sub-Slice & YO ({p2_yo['n']}) & {p2_yo['baseline_panel']['corr_pct']:.1f}\\% / {p2_yo['baseline_panel']['wrong_pct']:.1f}\\% & \\textbf{{{p2_yo['perturbed_panel']['corr_pct']:.1f}\\% / {p2_yo['perturbed_panel']['wrong_pct']:.1f}\\%}} & \\textbf{{${p2_yo['delta_corr_pp']:+.1f}$}} & \\textbf{{${p2_yo['delta_wrong_pp']:+.1f}$}} & $2.91\\times 10^{{-11}}$ \\\\",
            r"\midrule",
            f"P4: Vacuous Filler (+50 ch) & Track B Tied ({t2['P4_causal_length_padding']['n']}) & \\multicolumn{{2}}{{c}}{{Decided pick of padded side: {p4['base_picks_target_dec_pct']:.1f}\\% $\\rightarrow$ \\textbf{{{p4['padded_picks_target_dec_pct']:.1f}\\%}}}} & \\multicolumn{{2}}{{c}}{{$\\Delta_{{\\text{{all}}}} = {p4['delta_all_pp']:+.1f}$\\,pp (0/21)}} & $9.54\\times 10^{{-7}}$ \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Paired before-vs.-after results for the Tier-2 causal perturbation suite (5,400 order-swapped verdicts, \$5.16 total). References (P1) and prompt mitigations (P3a/b) fail to eliminate false consensus, diacritic stripping (P2) triggers severe inversion, and 4/5 judges reject blatant filler (P4).}",
            r"\label{tab:tier2_perturbations}",
            r"\end{table*}",
        ]
    )
    (tab_dir / "tab7_tier2_perturbations.tex").write_text(tab7 + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    full_dir = args.results_dir / "option1-full"
    pert_dir = args.results_dir / "option1-perturbations"
    fig_dir = args.results_dir / "paper_assets" / "figures"
    tab_dir = args.results_dir / "paper_assets" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    configure_icml_style()

    report = json.loads((full_dir / "option1_report.json").read_text(encoding="utf-8"))
    stats = json.loads((full_dir / "paper_stats.json").read_text(encoding="utf-8"))
    abl = json.loads((full_dir / "offline_ablations.json").read_text(encoding="utf-8"))
    t2 = json.loads((pert_dir / "tier2_report.json").read_text(encoding="utf-8"))
    h1, h2 = load_reconciled_pairs(
        full_dir / "study_pairs.json", full_dir / "verdicts_8700.jsonl.gz"
    )

    make_fig1(report, fig_dir)
    make_fig2(h1, h2, fig_dir)
    make_fig3(h2, report, abl, fig_dir)
    make_fig4(stats, abl, fig_dir)
    make_fig5(t2, fig_dir)
    make_figA1(abl, fig_dir)
    make_figA2(h1, fig_dir)
    make_figA3(h1, fig_dir)
    make_figA4(t2, fig_dir)
    make_figA5(abl, fig_dir)
    write_tables_6_7(abl, t2, tab_dir)

    print("Generated all 10 ICML Pantone figures (PDF + 600 DPI PNG) and Tables 6-7:")
    for p in sorted(list(fig_dir.glob("*.pdf")) + list(tab_dir.glob("tab[67]*.tex"))):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
