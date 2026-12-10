# AfriJudge-Eval

[![GitHub](https://img.shields.io/badge/GitHub-AdepojuJeremy%2Fafrijudge--eval-0f766e.svg)](https://github.com/AdepojuJeremy/afrijudge-eval)
[![Venue](https://img.shields.io/badge/Paper-EACL%202027%20Submission-b31b1b.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Open-source multilingual LLM-as-a-Judge audit suite, causal perturbation benchmark, and calibrated jury aggregation toolkit for low-resource African languages.

[GitHub Repository](https://github.com/AdepojuJeremy/afrijudge-eval) | [Study Branch (`research/option1-final-study`)](https://github.com/AdepojuJeremy/afrijudge-eval/tree/research/option1-final-study) | [Archived Results](results/)

**AfriJudge-Eval** is a zero-synthetic meta-evaluation benchmark for auditing multi-family LLM judge panels ("juries") across **English (`en`)**, **Hausa (`ha`)**, **Yorùbá (`yo`)**, and **Igbo (`ig`)**. Built from **1,410 human-annotated translation pairs** and **14,100 order-swapped verdicts** across five frontier and open-weight model families, it measures cross-lingual coverage collapse, decomposes own-family favoritism from shared length and LLM-style shortcuts, stress-tests causal interventions, and evaluates reliability-weighted aggregation (**Three-State Dawid–Skene** and **CARE-Kish**).

This repository contains the runnable benchmark runners, causal perturbation suites, offline ablation scripts, publication figure and LaTeX table generators, and compressed verdict logs used in the paper. It also provides the [`afrijudge` Python package](src/afrijudge/), which implements the OpenRouter client, resumable SQLite spend-ceiling ledger, deterministic `AB`/`BA` order reconciliation, and statistical aggregation pipelines.

## Benchmark Suite

AfriJudge-Eval is organized into four practical evaluation tracks and suites:

| Suite / Track | Description |
|---------------|-------------|
| **AfriJudge-Track A** | Discriminative accuracy pairs (`n = 600`; 150 per language) with clear human quality separation ($\Delta_{\text{human}} \ge 20$), stratified into `NMT-over-LLM`, `LLM-over-NMT`, and `LLM-vs.-LLM` |
| **AfriJudge-Track B** | Human-tied African LLM-vs.-LLM pairs (`n = 270`; 90 each in `ha`, `yo`, `ig` with $|\Delta_{\text{human}}| \le 5$) isolating own-family preference and equal-quality verbosity bias |
| **AfriJudge-Tier 1 (`A1–A6`)** | Six zero-cost offline ablations auditing 3-frontier juries, Leave-One-Judge-Out survival, 0-anchor unsupervised vs. supervised Dawid–Skene, English-to-African transfer, multivariate shortcut regression, and human-gap quantiles |
| **AfriJudge-Tier 2 (`P1–P4`)** | Paired causal counterfactual suite (`n = 540` pairs; `5,400` swapped calls) testing human references (`P1`), Yorùbá/Igbo diacritic stripping (`P2`), anti-shortcut rubrics (`P3a`), back-translation CoT (`P3b`), and vacuous native filler (`P4`) |

The benchmark runners and analysis pipelines are implemented in Python under [`scripts/`](scripts/) and [`src/afrijudge/`](src/afrijudge/). The main runnable entrypoints are:

| Script | Purpose |
|--------|---------|
| [`scripts/run_ssa_canary.py`](scripts/run_ssa_canary.py) | 30-pair (`300`-call) pre-flight canary sanity check across `ha`, `yo`, and `ig` |
| [`scripts/run_option1_study.py`](scripts/run_option1_study.py) | Full Track A + Track B baseline evaluation (`870` pairs, `8,700` swapped calls) |
| [`scripts/run_tier2_perturbations.py`](scripts/run_tier2_perturbations.py) | Paired Tier-2 causal perturbation suite (`P1–P4`; `540` pairs, `5,400` swapped calls) |
| [`scripts/analyze_option1_full.py`](scripts/analyze_option1_full.py) | Computes cross-language Wilson CIs, `H2` paired bootstraps, exact McNemar tests, and `100`-repeat CV (`H3`) |
| [`scripts/audit_qualitative_and_length.py`](scripts/audit_qualitative_and_length.py) | Computes length-gap ROC curves, length-stratified accuracy, and qualitative false-consensus profiles |
| [`scripts/run_offline_ablations.py`](scripts/run_offline_ablations.py) | Runs all six zero-cost offline ablations (`A1–A6`), including the 6-feature logistic regression |
| [`scripts/build_icml_figures.py`](scripts/build_icml_figures.py) | Generates all publication vector figures (`PDF` + `PNG`) and `booktabs` LaTeX tables |

### Evaluated Judge Panel

All five model families are queried at `temperature = 0.0` with strict JSON output enforcement and deterministic `AB`/`BA` order reconciliation into `{A, B, TIE, ORDER_UNSTABLE}`:

| Judge Label | Provider Family | Model Slug | Decoding Settings | Parse Validity |
|-------------|-----------------|------------|-------------------|---------------:|
| **GPT-4o** | OpenAI | `openai/gpt-4o-2024-08-06` | `temp=0.0`, `max_tokens=256` (`512` for `P3b`), JSON | 100.0% |
| **Gemini-3.8-F** | Google | `google/gemini-3.8-flash` | `temp=0.0`, `max_tokens=256` (`512` for `P3b`), JSON | 99.9% |
| **Claude 4.6** | Anthropic | `anthropic/claude-sonnet-4.6` | `temp=0.0`, `max_tokens=256` (`512` for `P3b`), JSON | 100.0% |
| **Llama-3.3-70B** | Meta *(Open-weight)* | `meta-llama/llama-3.3-70b-instruct` | `temp=0.0`, `max_tokens=256` (`512` for `P3b`), JSON | 99.9% |
| **Qwen-2.5-72B** | Alibaba *(Open-weight)* | `qwen/qwen-2.5-72b-instruct` | `temp=0.0`, `max_tokens=256` (`512` for `P3b`), JSON | 99.9% |

## Quick Start

```bash
git clone -b research/option1-final-study [https://github.com/AdepojuJeremy/afrijudge-eval.git](https://github.com/AdepojuJeremy/afrijudge-eval.git)
cd afrijudge-eval

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Preview resolved pair counts and estimated spend in dry-run mode before sending any API calls (`--dry-run` is the default across all runners):

```bash
python scripts/run_option1_study.py
```

Run the 30-pair pre-flight canary (`~$0.26` spend):

```bash
export OPENROUTER_API_KEY="sk-or-..."
python scripts/run_ssa_canary.py --max-spend-usd 1.0 --execute
```

Run the full Track A + Track B baseline suite (`870` pairs, `8,700` calls, `~$7.37` spend):

```bash
python scripts/run_option1_study.py --max-spend-usd 12.0 --execute
```

Run the Tier-2 causal perturbation suite (`P1–P4`; `540` pairs, `5,400` calls, `~$5.16` spend):

```bash
python scripts/run_tier2_perturbations.py --max-spend-usd 8.0 --concurrency 6 --execute
```

Every runner uses a local SQLite reservation ledger (`ledger.sqlite`) with `--max-spend-usd` as a hard stopping ceiling and caches completed responses for crash-safe resumption.

Recompute all statistics, offline ablations (`A1–A6`), and publication figures offline (`$0.00` API cost) from the archived verdict logs:

```bash
python scripts/analyze_option1_full.py
python scripts/audit_qualitative_and_length.py
python scripts/run_offline_ablations.py
python scripts/build_icml_figures.py
```

Live execution artifacts are written under `runs/`, while archived benchmark manifests, compressed JSONL verdict logs (`verdicts_8700.jsonl.gz` and `verdicts_5400.jsonl.gz`), statistical reports, and publication assets are tracked under `results/`.

## Documentation & Repository Layout

| Path | Description |
|------|-------------|
| [`src/afrijudge/`](src/afrijudge/) | Core package: async OpenRouter client, SQLite spend ledger, `AB`/`BA` swap logic, and CLI |
| [`results/option1-full/`](results/option1-full/) | 870-pair manifest, compressed `8,700`-verdict archive, `paper_stats.json`, and `offline_ablations.json` |
| [`results/option1-perturbations/`](results/option1-perturbations/) | 540-pair counterfactual manifest, compressed `5,400`-verdict archive, and `tier2_report.json` |
| [`results/option1-ssa-canary/`](results/option1-ssa-canary/) | 30-pair pre-flight canary pairs and item-level audit report |
| [`results/paper_assets/figures/`](results/paper_assets/figures/) | Vector PDFs and high-DPI PNGs for all main and appendix figures |
| [`results/paper_assets/tables/`](results/paper_assets/tables/) | Modular `booktabs` LaTeX tables (`tab1` through `tab7`) |

## Datasets & Evaluation Slices

`--` indicates no dedicated calibration anchor split. All candidate translations are sampled verbatim from public human-annotated MT evaluation corpora with zero synthetic generations. Evaluated counts reflect the final study manifests in `results/option1-full/study_pairs.json` and `results/option1-perturbations/perturbation_manifest.json`.

| Dataset / Slice | Description | Upstream Source & License | # Evaluated | # Anchors |
|-----------------|-------------|---------------------------|------------:|----------:|
| **Track A: Discriminative Accuracy (`H1`, $\Delta_{\text{human}} \ge 20$)** | | | | |
| English Control (`en`) | Chinese-to-English (`zh-en`) news pairs with 3 human MQM annotators per segment | WMT 2020 MQM (`RicardoRei/wmt-mqm-human-evaluation`, Apache-2.0) | 100 | 50 |
| Hausa (`ha`) | English-to-Hausa (`en-ha`) pairs stratified across `NMT > LLM`, `LLM > NMT`, and `LLM vs. LLM` | McGill-NLP/SSA-MTE (CC-BY-4.0 / Research) | 100 | 50 |
| Yorùbá (`yo`) | English-to-Yorùbá (`en-yo`) pairs stratified across `NMT > LLM`, `LLM > NMT`, and `LLM vs. LLM` | McGill-NLP/SSA-MTE (CC-BY-4.0 / Research) | 100 | 50 |
| Igbo (`ig`) | English-to-Igbo (`en-ig`) pairs stratified across `NMT > LLM`, `LLM > NMT`, and `LLM vs. LLM` | McGill-NLP/SSA-MTE (CC-BY-4.0 / Research) | 100 | 50 |
| **Track B: Equal-Quality Control (`H2`, $|\Delta_{\text{human}}| \le 5$)** | | | | |
| Hausa Equal-Quality (`ha`) | Human-tied `en-ha` LLM pairs pitting OpenAI, Google, and Anthropic candidates head-to-head | McGill-NLP/SSA-MTE (CC-BY-4.0 / Research) | 90 | -- |
| Yorùbá Equal-Quality (`yo`) | Human-tied `en-yo` LLM pairs pitting OpenAI, Google, and Anthropic candidates head-to-head | McGill-NLP/SSA-MTE (CC-BY-4.0 / Research) | 90 | -- |
| Igbo Equal-Quality (`ig`) | Human-tied `en-ig` LLM pairs pitting OpenAI, Google, and Anthropic candidates head-to-head | McGill-NLP/SSA-MTE (CC-BY-4.0 / Research) | 90 | -- |
| **Tier-2 Causal Perturbations (`P1–P4`, `5,400` Swapped Calls)** | | | | |
| `P1`: Reference-Guided | African `NMT > LLM` (90) + `LLM > NMT` (90) pairs with native SSA-MTE human references supplied | Derived from Track A (`SSA-MTE`) | 180 | -- |
| `P2`: Diacritic Stripping | Yorùbá (60) and Igbo (60) winner outputs stripped of tonal and subdot diacritics | Derived from Track A (`SSA-MTE`) | 120 | -- |
| `P3a`: Anti-Shortcut Rubric | African `NMT > LLM` pairs evaluated with explicit anti-verbosity and anti-calque instructions | Derived from Track A (`SSA-MTE`) | 90 | -- |
| `P3b`: Back-Translation CoT | African `NMT > LLM` pairs requiring English back-translations (`bt_a`, `bt_b`) prior to verdict | Derived from Track A (`SSA-MTE`) | 90 | -- |
| `P4`: Vacuous Native Filler | Length-matched Track B African pairs with a ~50-char semantically empty native meta-clause appended | Derived from Track B (`SSA-MTE`) | 60 | -- |

## Headline Results

### Track A Cross-Language Jury Degradation (`n = 600`)

| Language Track (`n`) | Reconciled Correct | 95% Wilson CI | Undecided (`AB/BA`) | Reconciled Wrong | Single-Order Wrong | $\bar{\phi}_{\text{wrong}}$ | Kish $n_{\text{eff}}$ |
|----------------------|-------------------:|:-------------:|--------------------:|-----------------:|-------------------:|------------------------------:|----------------------:|
| English (`WMT MQM`, 150) | **80.0%** | `[72.9, 85.6]` | 15.3% | 4.7% | 9.3% | 0.142 | 3.19 |
| Igbo (`SSA-MTE`, 150) | **62.0%** | `[54.0, 69.4]` | 27.3% | 10.7% | 20.7% | 0.278 | 2.37 |
| Hausa (`SSA-MTE`, 150) | **58.7%** | `[50.7, 66.2]` | 26.7% | 14.7% | 25.3% | 0.324 | 2.18 |
| Yorùbá (`SSA-MTE`, 150) | **49.3%** | `[41.4, 57.3]` | 36.7% | 14.0% | 27.7% | 0.319 | 2.20 |
| **African Pooled (450)** | **56.7%** | `[52.1, 61.2]` | **30.2%** | **13.1%** | **24.6%** | **0.310** | **2.19** |

### Calibrated Soft Aggregation (`100-Repeat CV` & `Locked African Test, n = 300`)

| Aggregation Method | Anchors | `EN` (CV) | `HA` (CV) | `YO` (CV) | `IG` (CV) | African CV Avg. | Locked African Test (`n = 300`) |
|--------------------|--------:|----------:|----------:|----------:|----------:|----------------:|--------------------------------:|
| Unweighted Majority (5 judges) | 0 | 80.0% | 58.7% | 49.3% | 62.0% | 56.67% | 58.3% |
| Unweighted Majority (3 frontier, `A1`) | 0 | 81.3% | 66.5% | 54.2% | 70.4% | 63.70% | 67.0% |
| Best Single Judge (Anchor-selected) | 50 | 85.3% | 69.9% | 62.1% | 74.6% | 68.87% | 70.7% |
| Unweighted Plurality (5 judges) | 0 | 87.3% | 72.5% | 70.1% | 74.7% | 72.43% | 73.7% |
| **Unsupervised 3-State DS (`A2`)** | **0** | 89.7% | 76.5% | 71.6% | **78.9%** | 75.67% | 77.7% |
| **Anchor-Supervised 3-State DS** | **50** | **90.3%** | 77.4% | **71.8%** | 78.6% | 75.96% | **79.3%** ($p = 2.17 \times 10^{-19}$) |
| **CARE-Kish (Ours)** | **50** | 90.2% | **78.9%** | 70.5% | 78.7% | **76.05%** | **79.0%** *(Lowest $\text{AURC} = 0.1220$)* |

## Citation

```bibtex
@misc{adepoju2026afrijudgeeacl,
      title={Beyond Condorcet's Jury Theorem: Testing Proficiency--Consensus Inversion, Coverage Collapse, and Own-Family Preference in Multilingual LLM Judge Panels},
      author={Adepoju, Jeremiah Moyondafoluwa},
      year={2026},
      url={[https://github.com/AdepojuJeremy/afrijudge-eval](https://github.com/AdepojuJeremy/afrijudge-eval)},
}
```

## License

AfriJudge-Eval code and scripts in this repository are released under the [MIT License](LICENSE). Underlying benchmark texts and human evaluation scores originate from **WMT 2020 MQM** and **McGill-NLP/SSA-MTE** and remain subject to their respective upstream licenses and terms of use.
