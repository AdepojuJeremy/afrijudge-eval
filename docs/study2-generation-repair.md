# Study 2: opt-in recovery of residual generation validation failures

After the 300-source mixed benchmark's H1 neutral generation, 294 of 1,200
source-language items still failed the existing strict validator after all four
generation attempts (2026-11-21). The terminal diagnostic reported 194
JSON-field/shape errors, 79 missing verbatim conclusions, 14 mismatched-length
errors, 3 FLORES sentence-count errors, 2 answer-tag errors, 1 invalid
completion, and 1 option-label reference.

This is a **post-hoc operational amendment**, not a hypothesis test or a
change to the benchmark, judges, prompts for existing attempts, or acceptance
criteria. The default remains four attempts. To opt in to a bounded extension:

```bash
git pull --ff-only
python -m pytest -q tests/test_study_generation_repair.py
caffeinate -i afrijudge study-run \
  --total-sources 300 --domain2 mixed \
  --auto-approve-programmatic \
  --gen-max-tokens 1024 --judge-max-tokens 256 \
  --generation-attempts 8 --max-spend-usd 70 --execute
```

The existing request ledger caches successful and invalid generated completions.
Attempts 0-3 retain **identical** request payloads and keys; only items that
remain invalid after those rounds generate a new attempt 4 or later. From
attempt 4, H1 neutral repair requests add explicit JSON field and exact-claim
format instructions while retaining the original semantic constraints. The
existing validators are unchanged, including strict answer tags, exact
designated conclusion, language, length, and sentence requirements.

The run manifest records the opt-in repair limit. Keep all original request
records and disclose this post-hoc repair policy and failure counts in the
manuscript. Do not silently substitute invalid items, relax language gates,
switch providers, or manually relabel generated answers. Even eight rounds
may leave invalid items; report residual failures transparently and audit
candidate semantics before interpretation. API key permissions and daily
spending limits are separate from the run ledger's spending ceiling.
