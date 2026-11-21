# Study 2: opt-in recovery of residual generation validation failures

After the 300-source mixed benchmark's H1 neutral generation, 294 of 1,200
source-language items still failed the existing strict validator after all four
generation attempts (2026-11-21). The terminal diagnostic reported 194
JSON-field/shape errors, 79 missing verbatim conclusions, 14 mismatched-length
errors, 3 FLORES sentence-count errors, 2 answer-tag errors, 1 invalid
completion, and 1 option-label reference.

The repair is a **post-hoc operational amendment** to the four-attempt
protocol. The same benchmark, pinned model routes, and validators apply.

## Resume the 300-source mixed run on macOS

Run these commands from the existing Study 2 checkout with its virtual
environment active. The run directory contains the original SQLite ledger,
all paid completions, and the pinned model lock.

```zsh
python -m pip install -e '.[dev]'
python -m pytest -q tests/test_study_generation_repair.py
afrijudge status --run-dir runs/option-c-v3-mixed-300
```

If the key needs to be entered again, use a silent prompt. The key check
shows only budget fields and sends zero completion requests. A successful
key check verifies authentication. Remaining allowance and access to the
pinned routes are separate checks.

```zsh
read -rs 'OPENROUTER_API_KEY?OpenRouter API key: '
printf '\n'
export OPENROUTER_API_KEY
curl -fsS https://openrouter.ai/api/v1/key \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  | python -c 'import json, sys; d=json.load(sys.stdin)["data"]; print({k:d.get(k) for k in ("limit_remaining","limit_reset","effective_budget")})'
```

When the status shows an empty `unresolved` list, resume with the
existing $70 total run ceiling. Keep these options on subsequent resumes.

```zsh
caffeinate -i afrijudge study-run \
  --total-sources 300 --domain2 mixed \
  --run-dir runs/option-c-v3-mixed-300 \
  --auto-approve-programmatic \
  --gen-max-tokens 1024 --judge-max-tokens 256 \
  --generation-attempts 8 --targeted-h1-repair \
  --max-spend-usd 70 --execute
```

The log's empty budget prompt failed before paid execution. The literal
`--max-spend-usd 70` avoids that shell error. The recorded 401 cleared when
the key was re-entered. The recorded 403s occurred after the daily allowance
ran out. If a 403 recurs with allowance remaining, check the key's route
permissions. The three previously requeued ambiguous transport calls retained
$0.060375 in the ledger. If another transport failure leaves a pending
request, reconcile its charge in OpenRouter Activity before requeuing it.
See [the run recovery instructions](operations.md#recovery).

## Repair behavior

The original four rounds use the same request payloads and keys. The targeted
mode is intended for a run that stopped after four attempts. If you already
ran the earlier prompt-only extension, use your previous command to reuse
those extra H1 neutral requests. Switching to targeted mode after that
extension creates different request keys for its extra H1 neutral rounds.

After the fourth failure on an item, the targeted mode asks for a fresh
response with explicit JSON, conclusion, tag, length and sentence
requirements, plus the previous validation error. Routes whose saved model
lock advertises structured outputs receive a strict JSON schema. Other routes
receive the same repair instructions in the prompt. The original validator
checks both variants. It still checks the designated conclusions, tags,
matched length and FLORES sentence count. The prompt specifies the target
language. Other generation stages use the existing repair policy.

The run manifest records the repair mode and attempt limit. Disclose both
and the original and residual failure counts in the manuscript. If drafts
still fail validation after the additional rounds, the runner lists their
source IDs, languages and validation errors. Judging starts after all
stimuli pass the generation checks.
