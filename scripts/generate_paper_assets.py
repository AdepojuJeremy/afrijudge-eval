#!/usr/bin/env python3
"""Generate publication-ready matplotlib figures (PDF + PNG) and LaTeX tables
from Option 1 Full Study outputs ($0 cost, read-only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

JUDGES = ["gpt4o", "gemini38flash", "claude_sonnet", "llama33_70b", "qwen25_72b"]
JUDGE_LABEL = {
    "gpt4o": "GPT-4o",
    "gemini38flash": "Gemini-3.8-F",
    "claude_sonnet": "Claude 4.6",
    "llama33_70b": "Llama-3.3-70B",
    "qwen25_72b": "Qwen-2.5-72B",
}
LANG_LABEL = {
    "en": "English",
    "ig": "Igbo",
    "ha": "Hausa",
    "yo": "Yorùbá",
    "AFRICAN_POOLED": "African Pooled",
}

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#999999"
C_DARK = "#222222"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def p_stars(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt_p_tex(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10**exp)
        return f"{mant:.2f} \\times 10^{{{exp}}}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def tex_escape(s: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(rep.get(ch, ch) for ch in str(s))


def make_fig1(report: dict, stats: dict, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )

    langs = ["en", "ig", "ha", "yo"]
    x = np.arange(len(langs))
    corr = [stats["H1_summary"][l]["reconciled_correct_pct"] for l in langs]
    undec = [stats["H1_summary"][l]["reconciled_undecided_pct"] for l in langs]
    wrong = [stats["H1_summary"][l]["reconciled_wrong_pct"] for l in langs]
    single_w = [stats["H1_summary"][l]["single_order_wrong_avg_pct"] for l in langs]

    w = 0.44
    ax1.bar(x - 0.14, corr, width=w, color=C_TEAL, label="Reconciled Correct (≥3/5)")
    ax1.bar(
        x - 0.14,
        undec,
        width=w,
        bottom=corr,
        color="#D9D9D9",
        edgecolor="#777777",
        linewidth=0.5,
        label="Reconciled Undecided",
    )
    ax1.bar(
        x - 0.14,
        wrong,
        width=w,
        bottom=np.array(corr) + np.array(undec),
        color=C_RED,
        label="Reconciled Wrong (≥3/5)",
    )
    ax1.bar(
        x + 0.25,
        single_w,
        width=0.26,
        color="#8C2D04",
        hatch="///",
        edgecolor="white",
        label="Single-Order Wrong (AB/BA avg)",
    )

    for i in range(len(langs)):
        ax1.text(
            x[i] - 0.14,
            corr[i] / 2,
            f"{corr[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
        ax1.text(
            x[i] - 0.14,
            corr[i] + undec[i] + wrong[i] / 2,
            f"{wrong[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=7.8,
        )
        ax1.text(
            x[i] + 0.25,
            single_w[i] + 1.8,
            f"{single_w[i]:.1f}%",
            ha="center",
            va="bottom",
            color="#8C2D04",
            fontweight="bold",
            fontsize=8.0,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{LANG_LABEL[l]}\n(n=150)" for l in langs])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Percentage of Pairs (%)")
    ax1.set_title("(a) 5-Judge Panel Accuracy vs. Single-Order Error")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    ax1.xaxis.grid(False)

    y = np.arange(len(JUDGES))
    h1 = report["H1_by_language"]
    en_fp = [100 * h1["en"]["per_judge"][j]["first_pos_rate"] for j in JUDGES]
    ha_fp = [100 * h1["ha"]["per_judge"][j]["first_pos_rate"] for j in JUDGES]
    ig_fp = [100 * h1["ig"]["per_judge"][j]["first_pos_rate"] for j in JUDGES]
    yo_fp = [100 * h1["yo"]["per_judge"][j]["first_pos_rate"] for j in JUDGES]

    ax2.axvline(50.0, color=C_DARK, linestyle="--", linewidth=1.0, zorder=1)
    ax2.axvspan(45, 55, color="#F0F0F0", alpha=0.8, zorder=0, label="Neutral Band (45–55%)")

    for i in range(len(JUDGES)):
        ax2.plot([en_fp[i], yo_fp[i]], [y[i], y[i]], color="#BBBBBB", linewidth=2.0, zorder=2)

    ax2.scatter(en_fp, y, s=55, color=C_BLUE, marker="o", zorder=4, label="English")
    ax2.scatter(ig_fp, y, s=42, color=C_TEAL, marker="s", zorder=3, alpha=0.85, label="Igbo")
    ax2.scatter(ha_fp, y, s=42, color=C_ORANGE, marker="^", zorder=3, alpha=0.85, label="Hausa")
    ax2.scatter(yo_fp, y, s=68, color=C_RED, marker="D", zorder=5, label="Yorùbá")

    for i, j in enumerate(JUDGES):
        if j == "llama33_70b":
            ax2.text(
                yo_fp[i] + 1.5,
                y[i],
                f"{yo_fp[i]:.1f}% (Primacy)",
                va="center",
                ha="left",
                fontsize=8.0,
                color=C_RED,
                fontweight="bold",
            )
        elif j == "claude_sonnet":
            ax2.text(
                yo_fp[i] - 1.5,
                y[i],
                f"{yo_fp[i]:.1f}% (Recency)",
                va="center",
                ha="right",
                fontsize=8.0,
                color=C_RED,
                fontweight="bold",
            )

    ax2.set_yticks(y)
    ax2.set_yticklabels([JUDGE_LABEL[j] for j in JUDGES])
    ax2.invert_yaxis()
    ax2.set_xlim(22, 95)
    ax2.set_xlabel("Raw First-Position Selection Rate (%)")
    ax2.set_title("(b) Opposing Position Bias Under LRL Uncertainty")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_h1_degradation_and_position_bias")


def make_fig2(qual: dict, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    strata = [
        ("LLM beats NMT\n(Winner Longer)", "African LLM-beats-NMT (n=90)", "winner_longer"),
        ("LLM beats NMT\n(Loser Longer)", "African LLM-beats-NMT (n=90)", "loser_longer"),
        ("LLM vs. LLM\n(Winner Longer)", "African LLM-vs-LLM (n=270)", "winner_longer"),
        ("LLM vs. LLM\n(Loser Longer)", "African LLM-vs-LLM (n=270)", "loser_longer"),
        ("NMT beats LLM\n(Winner Longer)", "African NMT-beats-LLM (n=90)", "winner_longer"),
        ("NMT beats LLM\n(Loser Longer)", "African NMT-beats-LLM (n=90)", "loser_longer"),
    ]
    h1l = qual["H1_length_stratified_accuracy"]
    labels = [s[0] for s in strata]
    corrs = [h1l[s[1]][s[2]]["corr_pct"] for s in strata]
    wrongs = [h1l[s[1]][s[2]]["wrong_pct"] for s in strata]
    ns = [h1l[s[1]][s[2]]["n"] for s in strata]

    x = np.arange(len(strata))
    w = 0.36
    ax1.bar(x - w / 2, corrs, width=w, color=C_TEAL, label="Reconciled Correct Majority")
    ax1.bar(x + w / 2, wrongs, width=w, color=C_RED, label="Reconciled Wrong Majority")

    for i in range(len(strata)):
        ax1.text(
            x[i] - w / 2,
            corrs[i] + 1.2,
            f"{corrs[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#00664B",
            fontweight="bold",
        )
        ax1.text(
            x[i] + w / 2,
            wrongs[i] + 1.2,
            f"{wrongs[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#993300",
            fontweight="bold",
        )

    ax1.axvspan(4.5, 5.5, color="#FDEBD0", alpha=0.55, zorder=0)
    ax1.annotate(
        "Full Inversion:\nWrong > Correct",
        xy=(5 + w / 2, wrongs[-1] + 5.0),
        xytext=(3.7, 63),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
        fontsize=8.2,
        fontweight="bold",
        color=C_RED,
        ha="center",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{lbl}\n(n={n})" for lbl, n in zip(labels, ns)], fontsize=7.6)
    ax1.set_ylim(0, 84)
    ax1.set_ylabel("5-Judge Panel Rate (%)")
    ax1.set_title("(a) Shared Shortcut Convergence: System Type × Length (African H1)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax1.xaxis.grid(False)

    order = [
        "llama33_70b",
        "claude_sonnet",
        "PANEL_PLURALITY",
        "gemini38flash",
        "gpt4o",
        "qwen25_72b",
    ]
    y = np.arange(len(order))
    rates, pvals, ylabels, colors = [], [], [], []
    for key in order:
        if key == "PANEL_PLURALITY":
            d = qual["H2_length_bias_panel_plurality"]
            ylabels.append("5-Judge Plurality")
            colors.append(C_RED)
        else:
            d = qual["H2_length_bias_by_judge"][key]
            ylabels.append(JUDGE_LABEL[key])
            colors.append(C_BLUE)
        rates.append(d["rate_pct"])
        pvals.append(d["p_binom"])

    ax2.axvline(50.0, color=C_DARK, linestyle="--", linewidth=1.0, label="No Length Bias (50%)")
    ax2.barh(y, rates, height=0.55, color=colors, alpha=0.9)
    for i, (r, p) in enumerate(zip(rates, pvals)):
        ax2.text(
            r + 1.0,
            y[i],
            f"{r:.1f}% {p_stars(p)}",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if p < 0.05 else "normal",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(ylabels)
    ax2.invert_yaxis()
    ax2.set_xlim(40, 86)
    ax2.set_xlabel("Rate of Picking Longer Candidate (%)")
    ax2.set_title("(b) Verbosity Bias on Equal-Quality African Pairs (Track B)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")
    ax2.yaxis.grid(False)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_shortcut_convergence_and_length_bias")


def make_fig3(report: dict, stats: dict, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 3.8), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    h2s = stats["H2_significance"]
    rows = [
        ("GPT-4o (n=97)", h2s["by_judge"]["gpt4o"], C_BLUE),
        ("Gemini-3.8-F (n=124)", h2s["by_judge"]["gemini38flash"], C_TEAL),
        ("Claude 4.6 (n=100)", h2s["by_judge"]["claude_sonnet"], C_PURPLE),
        ("Pooled Frontier (n=321)", h2s["pooled"], C_RED),
    ]
    y = np.arange(len(rows))
    ax1.axvline(0.0, color=C_DARK, linestyle="--", linewidth=1.0)
    for i, (lbl, d, col) in enumerate(rows):
        mu = 100 * d["diff"]
        lo, hi = 100 * d["ci95"][0], 100 * d["ci95"][1]
        ax1.errorbar(
            mu,
            y[i],
            xerr=[[mu - lo], [hi - mu]],
            fmt="D" if i == 3 else "o",
            color=col,
            markersize=7.5 if i == 3 else 6.5,
            elinewidth=2.0,
            capsize=4,
            zorder=4,
        )
        stars = p_stars(d["p_boot"])
        ax1.text(
            hi + 0.8,
            y[i],
            f"{mu:+.2f} pp{stars} (p={d['p_boot']:.3f})",
            va="center",
            ha="left",
            fontsize=8.1,
            fontweight="bold" if i == 3 or d["p_boot"] < 0.05 else "normal",
        )

    ax1.axhline(2.5, color="#CCCCCC", linestyle="-", linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.invert_yaxis()
    ax1.set_xlim(-15, 31)
    ax1.set_xlabel("Own-Family Lift Over Neutral Judges (pp, 95% Bootstrap CI)")
    ax1.set_title("(a) Equal-Quality Own-Family Preference (Track B)")
    ax1.yaxis.grid(False)

    sd = report["H2_h1_loser_self_defense"]
    langs = ["ha", "yo", "ig", "ALL_AFRICAN"]
    x = np.arange(len(langs))
    w = 0.34
    own = [100 * sd[l]["own_family_picks_loser"] for l in langs]
    oth = [100 * sd[l]["other_judge_picks_loser"] for l in langs]

    ax2.bar(x - w / 2, own, width=w, color=C_RED, label="Own-Family Judge Picks Loser")
    ax2.bar(x + w / 2, oth, width=w, color=C_GRAY, label="Other Judges Pick Loser")
    for i in range(len(langs)):
        lift = sd[langs[i]]["lift_pp"]
        top = max(own[i], oth[i])
        ax2.text(
            x[i],
            top + 1.2,
            f"{lift:+.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=C_RED if lift > 0 else C_DARK,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Hausa", "Yorùbá", "Igbo", "African\nPooled"])
    ax2.set_ylim(0, 42)
    ax2.set_ylabel("Rate of Picking Human-Rated Loser (%)")
    ax2.set_title("(b) Wrongful Self-Defense on Human Losers (Track A)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")
    ax2.xaxis.grid(False)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_h2_own_family_bias")


def make_fig4(stats: dict, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    cv50 = stats["H3_100repeat_cv"]["n_anchor=50"]
    langs = ["en", "ha", "yo", "ig"]
    methods = [
        ("unweighted_majority", "Unweighted Maj. (≥3/5)", C_GRAY),
        ("best_single_anchor", "Best Single Judge", C_ORANGE),
        ("unweighted_plurality", "Unweighted Plurality", C_SKY),
        ("dawid_skene_3state", "3-State Dawid–Skene", C_BLUE),
        ("lrl_care_kish", "CARE-Kish (Ours)", C_TEAL),
    ]
    x = np.arange(len(langs))
    bw = 0.155
    offsets = np.linspace(-2 * bw, 2 * bw, len(methods))

    for (mkey, mlbl, col), off in zip(methods, offsets):
        vals = [cv50[l]["acc_mean"][mkey] for l in langs]
        ax1.bar(x + off, vals, width=bw, color=col, label=mlbl)

    for i, l in enumerate(langs):
        top_v = max(cv50[l]["acc_mean"]["dawid_skene_3state"], cv50[l]["acc_mean"]["lrl_care_kish"])
        base_v = cv50[l]["acc_mean"]["unweighted_majority"]
        ax1.text(
            x[i] + 1.5 * bw,
            top_v + 1.2,
            f"+{top_v - base_v:.1f}pp",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color=C_BLUE,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([LANG_LABEL[l] for l in langs])
    ax1.set_ylim(40, 100)
    ax1.set_ylabel("Held-Out Overall Accuracy (%, 100-Repeat CV)")
    ax1.set_title("(a) Aggregation Performance Across Languages (50 Anchors)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    ax1.xaxis.grid(False)

    budgets = [20, 30, 50]

    def af_avg(b: int, mkey: str) -> float:
        d = stats["H3_100repeat_cv"][f"n_anchor={b}"]
        return float(np.mean([d[l]["acc_mean"][mkey] for l in ("ha", "yo", "ig")]))

    for mkey, mlbl, col, mk in [
        ("dawid_skene_3state", "3-State Dawid–Skene", C_BLUE, "o"),
        ("lrl_care_kish", "CARE-Kish", C_TEAL, "s"),
        ("best_single_anchor", "Best Single Judge (Anchor)", C_ORANGE, "^"),
        ("unweighted_majority", "Unweighted Majority (≥3/5)", C_GRAY, "x"),
    ]:
        ys = [af_avg(b, mkey) for b in budgets]
        ax2.plot(budgets, ys, marker=mk, linewidth=2.2, markersize=6.5, color=col, label=mlbl)
        ax2.text(
            50.8,
            ys[-1],
            f"{ys[-1]:.1f}%",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )

    ax2.set_xticks(budgets)
    ax2.set_xlim(17, 57.5)
    ax2.set_ylim(52, 81)
    ax2.set_xlabel("Human Anchor Budget per Language ($n_{\\mathrm{anchor}}$)")
    ax2.set_ylabel("Mean African Held-Out Accuracy (%)")
    ax2.set_title("(b) Anchor-Budget Efficiency (African Avg, 100-Repeat CV)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_h3_calibration_cv")


def write_tables(report: dict, stats: dict, qual: dict, tab_dir: Path) -> None:
    h1s = stats["H1_summary"]
    h1r = report["H1_by_language"]
    rows = []
    for key in ("en", "ig", "ha", "yo", "AFRICAN_POOLED"):
        s = h1s[key]
        if key == "AFRICAN_POOLED":
            neff = float(np.mean([h1r[l]["noncorrect_kish_neff"] for l in ("ha", "yo", "ig")]))
            rows.append(r"\midrule")
            lbl = r"\textbf{African Pooled}"
        else:
            neff = h1r[key]["noncorrect_kish_neff"]
            lbl = r"Yor\`ub\'a" if key == "yo" else LANG_LABEL[key]
        ci = s["reconciled_correct_ci95"]
        rows.append(
            f"{lbl} & {s['n']} & {s['reconciled_correct_pct']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] & "
            f"{s['reconciled_undecided_pct']:.1f} & {s['reconciled_wrong_pct']:.1f} & "
            f"{s['single_order_wrong_avg_pct']:.1f} & {s['wrong_verdict_mean_phi']:.3f} & "
            f"{s['instability_mean_phi']:.3f} & {neff:.2f} \\\\"
        )

    en_tst = stats["H1_en_vs_african_tests"]
    tab1 = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"\textbf{Language} & $n$ & \textbf{Rec.\ Acc.\ (\% [95\% CI])} & \textbf{Undec.\ (\%)} & \textbf{Rec.\ Wrong (\%)} & \textbf{1-Ord.\ Wrong (\%)} & $\bar{\phi}_{\text{wrong}}$ & $\bar{\phi}_{\text{unst}}$ & $n_{\text{eff}}$ \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{Cross-language 5-judge panel reliability and validity on Track~A (H1, $n=600$). English vs.\\ African Pooled reconciled accuracy differs by $-23.3$\\,pp ($z={en_tst['acc_z']:.2f}$, $p={fmt_p_tex(en_tst['acc_p'])}$), and reconciled wrong majorities increase $2.8\\times$ ($+8.4$\\,pp, $z={en_tst['wrong_z']:.2f}$, $p={fmt_p_tex(en_tst['wrong_p'])}$). Single-order panels average AB and BA wrong majorities.}}",
            r"\label{tab:h1_cross_language}",
            r"\end{table*}",
        ]
    )
    (tab_dir / "tab1_h1_cross_language.tex").write_text(tab1 + "\n", encoding="utf-8")

    t2_rows = []
    for j in JUDGES:
        cells = [JUDGE_LABEL[j]]
        for lg in ("en", "ha", "yo", "ig"):
            d = h1r[lg]["per_judge"][j]
            cells.append(
                f"{100 * d['acc_all']:.1f} / {100 * d['coverage']:.1f} / {100 * d['first_pos_rate']:.1f}"
            )
        t2_rows.append(" & ".join(cells) + r" \\")

    tab2 = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Judge} & \textbf{English} & \textbf{Hausa} & \textbf{Yor\`ub\'a} & \textbf{Igbo} \\",
            r" & \multicolumn{4}{c}{\textit{Reconciled Acc.\ (\%) / Coverage (\%) / Raw First-Pos.\ Rate (\%)}} \\",
            r"\midrule",
            *t2_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Individual judge performance on Track~A (H1, $n=150$ pairs per language). Judges near-neutral on English diverge into opposing positional priors in Yor\`ub\'a: Llama-3.3-70B shifts to $77.7\%$ primacy while Claude 4.6 shifts to $38.0\%$ first-position ($62.0\%$ recency).}",
            r"\label{tab:per_judge_h1}",
            r"\end{table*}",
        ]
    )
    (tab_dir / "tab2_per_judge_h1.tex").write_text(tab2 + "\n", encoding="utf-8")

    h1l = qual["H1_length_stratified_accuracy"]
    h2s = stats["H2_significance"]
    t3_rows = []
    for label, key in [
        ("English (WMT MQM, $n=150$)", "English (n=150)"),
        ("African Pooled (SSA-MTE, $n=450$)", "African ALL (n=450)"),
        (r"\quad LLM beats NMT ($n=90$)", "African LLM-beats-NMT (n=90)"),
        (r"\quad LLM vs.\ LLM ($n=270$)", "African LLM-vs-LLM (n=270)"),
        (r"\quad \textbf{NMT beats LLM ($n=90$)}", "African NMT-beats-LLM (n=90)"),
    ]:
        wl = h1l[key]["winner_longer"]
        ll = h1l[key]["loser_longer"]
        t3_rows.append(
            f"{label} & {wl['n']} & {wl['corr_pct']:.1f} / {wl['wrong_pct']:.1f} & "
            f"{ll['n']} & {ll['corr_pct']:.1f} / {ll['wrong_pct']:.1f} \\\\"
        )

    tab3 = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Track~A Stratum} & $n_{\text{win}>\text{los}}$ & \textbf{Win.\ Longer: Acc / Wrong (\%)} & $n_{\text{los}>\text{win}}$ & \textbf{Los.\ Longer: Acc / Wrong (\%)} \\",
            r"\midrule",
            *t3_rows,
            r"\midrule",
            r"\multicolumn{5}{l}{\textbf{Track~B Equal-Quality African Pairs ($n=270$): Own-Family Preference ($\Delta$ vs.\ Neutral Judges) \& Length Bias}} \\",
            r"\midrule",
            f"Pooled Frontier ($n=321$ paired) & \\multicolumn{{2}}{{c}}{{$\\Delta = {100 * h2s['pooled']['diff']:+.2f}$\\,pp [{100 * h2s['pooled']['ci95'][0]:+.2f}, {100 * h2s['pooled']['ci95'][1]:+.2f}], $p={h2s['pooled']['p_boot']:.4f}$}} & \\multicolumn{{2}}{{c}}{{Panel Picks Longer: {qual['H2_length_bias_panel_plurality']['rate_pct']:.1f}\\% ($p={fmt_p_tex(qual['H2_length_bias_panel_plurality']['p_binom'])}$)}} \\\\",
            f"GPT-4o / Gemini-3.8-F / Claude 4.6 & \\multicolumn{{4}}{{c}}{{$\\Delta$: GPT-4o ${100 * h2s['by_judge']['gpt4o']['diff']:+.2f}$\\,pp ($p={h2s['by_judge']['gpt4o']['p_boot']:.4f}$), Gemini ${100 * h2s['by_judge']['gemini38flash']['diff']:+.2f}$\\,pp ($p={h2s['by_judge']['gemini38flash']['p_boot']:.4f}$), Claude ${100 * h2s['by_judge']['claude_sonnet']['diff']:+.2f}$\\,pp ($p={h2s['by_judge']['claude_sonnet']['p_boot']:.4f}$)}} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Decomposing cross-family shortcut convergence (system-type $\times$ length) and intra-family self-preference. When NMT beats an LLM and the LLM loser is longer, the 5-judge panel inverts ($41.3\%$ wrong majority vs.\ $30.4\%$ correct).}",
            r"\label{tab:shortcuts_and_h2}",
            r"\end{table*}",
        ]
    )
    (tab_dir / "tab3_shortcuts_and_h2.tex").write_text(tab3 + "\n", encoding="utf-8")

    cv50 = stats["H3_100repeat_cv"]["n_anchor=50"]
    cv20 = stats["H3_100repeat_cv"]["n_anchor=20"]
    mcn = stats["H3_locked_african_mcnemar"]
    method_rows = [
        ("Unweighted Majority ($\\ge 3/5$)", "unweighted_majority", "unweighted"),
        ("Best Single Judge (Anchor)", "best_single_anchor", None),
        ("Unweighted Plurality", "unweighted_plurality", "unweighted"),
        ("Log-Odds Accuracy-Weighted", "accuracy_weighted", "accuracy_weighted"),
        (r"\textbf{3-State Dawid--Skene}", "dawid_skene_3state", "dawid_skene_3state"),
        (r"\textbf{CARE-Kish (Ours)}", "lrl_care_kish", "lrl_care_kish"),
    ]
    t4_lines = []
    for mlbl, mkey, akey in method_rows:
        en_v = cv50["en"]["acc_mean"][mkey]
        ha_v = cv50["ha"]["acc_mean"][mkey]
        yo_v = cv50["yo"]["acc_mean"][mkey]
        ig_v = cv50["ig"]["acc_mean"][mkey]
        af50 = (ha_v + yo_v + ig_v) / 3.0
        af20 = float(np.mean([cv20[l]["acc_mean"][mkey] for l in ("ha", "yo", "ig")]))
        aurc_af = (
            f"{float(np.mean([cv50[l]['aurc_mean'][akey] for l in ('ha', 'yo', 'ig')])):.4f}"
            if akey
            else "---"
        )
        t4_lines.append(
            f"{mlbl} & {en_v:.2f} & {ha_v:.2f} & {yo_v:.2f} & {ig_v:.2f} & {af50:.2f} & {af20:.2f} & {aurc_af} \\\\"
        )

    tab4 = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"\textbf{Aggregation Method} & \textbf{EN} & \textbf{HA} & \textbf{YO} & \textbf{IG} & \textbf{Afr.\ Avg (50)} & \textbf{Afr.\ Avg (20)} & \textbf{Afr.\ AURC $\downarrow$} \\",
            r"\midrule",
            *t4_lines,
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{Held-out overall accuracy (\\%) and selective-risk AURC averaged over 100-repeat Monte Carlo cross-validation ($n_{{\\text{{anchor}}}}=50$ per language, plus $n_{{\\text{{anchor}}}}=20$ African average). On the locked African test split ($n=300$), 3-State Dawid--Skene ($79.3\\%$) and CARE-Kish ($79.0\\%$) outperform unweighted majority ($58.3\\%$, McNemar $+63/-0$, $p={fmt_p_tex(mcn['dawid_skene_3state_vs_unweighted_majority']['p_exact'])}$) and best single judge ($70.7\\%$, McNemar $+36/-10$, $p={fmt_p_tex(mcn['dawid_skene_3state_vs_best_single_anchor']['p_exact'])}$).}}",
            r"\label{tab:h3_calibration}",
            r"\end{table*}",
        ]
    )
    (tab_dir / "tab4_h3_calibration_cv.tex").write_text(tab4 + "\n", encoding="utf-8")

    t5_rows = []
    for ex in qual["top_4_nmt_beats_llm_false_consensus"]:
        w, l = ex["nmt_winner"], ex["llm_loser"]
        w_sys = "Gemini" if w["system"] == "Gemeni-Google" else w["system"]
        l_sys = "Gemini" if l["system"] == "Gemeni-Google" else l["system"]
        r_dict = ex["wrong_judge_reasonings_AB"]
        pref_j = next(
            (j for j in ("claude_sonnet", "gemini38flash", "gpt4o") if j in r_dict),
            next(iter(r_dict)),
        )
        rationale = r_dict[pref_j]
        t5_rows.append(
            f"{tex_escape(ex['tgt_lang'])} ({ex['n_wrong_votes']}/5 wrong) & "
            f"{tex_escape(ex['src_text'])} & "
            f"\\textbf{{{tex_escape(w_sys)} ({w['score']:.0f}):}} {tex_escape(w['text'])} \\newline "
            f"\\textbf{{{tex_escape(l_sys)} ({l['score']:.0f}):}} {tex_escape(l['text'])} & "
            f"\\textit{{{tex_escape(JUDGE_LABEL.get(pref_j, pref_j))}:}} ``{tex_escape(rationale)}'' \\\\"
        )

    tab5 = "\n".join(
        [
            r"% Compile with XeLaTeX or LuaLaTeX to render Hausa/Yoruba/Igbo Unicode diacritics cleanly.",
            r"\begin{table*}[t]",
            r"\centering",
            r"\footnotesize",
            r"\begin{tabular}{p{1.9cm}p{3.4cm}p{5.8cm}p{4.1cm}}",
            r"\toprule",
            r"\textbf{Lang (Vote)} & \textbf{English Source} & \textbf{NMT Human Winner vs.\ LLM Human Loser} & \textbf{Representative Wrong Judge Rationale} \\",
            r"\midrule",
            "\n\\midrule\n".join(t5_rows),
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Qualitative case studies of cross-family false consensus where 4/5 or 5/5 rival judge families voted for a human-rated LLM loser over a higher-scored NMT translation.}",
            r"\label{tab:qualitative_cases}",
            r"\end{table*}",
        ]
    )
    (tab_dir / "tab5_qualitative_false_consensus.tex").write_text(tab5 + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=Path("runs/option1-full"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/option1-full/paper_assets"))
    args = ap.parse_args()

    report = json.loads((args.run_dir / "option1_report.json").read_text(encoding="utf-8"))
    stats = json.loads((args.run_dir / "paper_stats.json").read_text(encoding="utf-8"))
    qual = json.loads(
        (args.run_dir / "qualitative_and_length_audit.json").read_text(encoding="utf-8")
    )

    fig_dir = args.out_dir / "figures"
    tab_dir = args.out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    configure_style()
    make_fig1(report, stats, fig_dir)
    make_fig2(qual, fig_dir)
    make_fig3(report, stats, fig_dir)
    make_fig4(stats, fig_dir)
    write_tables(report, stats, qual, tab_dir)

    print("Generated publication assets:")
    for p in sorted(list(fig_dir.glob("*")) + list(tab_dir.glob("*"))):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
