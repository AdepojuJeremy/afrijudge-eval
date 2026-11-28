# Study 2: opt-in recovery of residual generation validation failures

After the 300-source mixed benchmark's H1 neutral generation, 294 of 1,200
source-language items still failed the existing strict validator after all four
generation attempts (2026-11-21). The terminal diagnostic reported 194
JSON-field/shape errors, 79 missing verbatim conclusions, 14 mismatched-length
errors, 3 FLORES sentence-count errors, 2 answer-tag errors, 1 invalid
completion, and 1 option-label reference.

The repair is a **post-hoc operational amendment** to the four-attempt
protocol. It uses the recorded benchmark, pinned model routes, and validators.

## Safeguards for future runs

`study-run --execute` and `generate-all-stimuli --execute` verify the active
OpenRouter key before making completion requests. If OpenRouter reports an
allowance, the ledger checks each reservation against both that session's
allowance and the run's total ceiling. When a reservation cannot fit or
OpenRouter rejects access with HTTP 401, 402, or 403, the runner stops scheduling
new requests and lets in-flight calls finish. Resume with the existing ledger
after the available allowance or key access has been restored.

The earlier runner validated small batches before each generation stage and
stopped at the first failed batch. Generation now continues on independent
items. Before bulk judging, the first frozen pair checks every judge route
in both orders.

The HTTP client retries connection failures that occur before sending the
request. A disconnect during or after a send can leave a billing reservation.
The default resume pauses before accessing OpenRouter while such a reservation
is pending. `afrijudge status --run-dir <existing-run>` shows the request IDs
to reconcile against OpenRouter Activity.

## Resume the 300-source mixed run on macOS

Run these commands from the existing Study 2 checkout with its virtual
environment active. The run directory contains the original SQLite ledger,
all paid completions, and the pinned model lock.

```zsh
PYTHONPATH="$PWD/src" .venv/bin/python -m afrijudge.cli status \
  --run-dir runs/option-c-v3-mixed-300
```

If the key needs to be entered again, use a silent prompt. The runner checks
the key automatically, and you can inspect the allowance separately before
resuming. This check sends zero completion requests.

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
PYTHONPATH="$PWD/src" caffeinate -i .venv/bin/python -m afrijudge.cli study-run \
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

### Repeated H2 passage disconnects

Add `--retry-h2-passage-transport` to allow one retry for each interrupted H2
passage request. Append the request ID from the terminal error after the flag
to resume a single pending first-round H2 passage. The runner matches that ID
against the frozen benchmark and model lock before attempting it. The same
command can resume after that ID completes.

The ledger keeps the original reservation and reserves the retry under the
same spending ceilings. A retry may produce another charge. If the retry
also disconnects, the runner pauses with both reservations in the ledger.
The flag applies to H2 passage transport failures. Other unresolved
requests still follow the documented recovery procedure.

### H2 candidate rejections

A generic HTTP 400 includes the request ID, source, language, style, and
available provider error details in the terminal. The runner redacts key
values before printing the diagnostic. This makes it possible to distinguish
a rejected input from a provider policy block.

An explicitly reported policy block on the H2 plain-text path stays in the
ledger as a missing candidate. Its reported cost or conservative reservation
remains counted. The runner continues other candidates and includes the
blocked item in `generation_failures.json`. It keeps the original request and
provider and does not launch judging with missing pairs.

### Repair H1 shortcuts and H2 answers

The 300-source mixed run reported 123 unresolved H1 shortcuts, mostly for
length, and 37 H2 answers, mostly for sentence format. Two of the H2 answers
were blocked by Azure. Both came from the English cells of AfriQA topic
`afriqa:yo:178`, assigned to source `flores:378`.

Add `--repair-downstream-generation` to resume from the same ledger. The
runner reuses accepted outputs and the exact requests from the two original
rounds. It checks whether line wrapping alone explains a rejected H2 answer,
using the original sentence, length, and style checks on the result. It
allows up to three focused repair attempts for remaining H1 shortcuts and
H2 answers. The manifest records the extension. These requests use the
original pinned routes and count toward the existing spending cap.

Use `generate-all-stimuli` to repair drafts while leaving judging paused.
Explicit provider blocks remain unresolved. The benchmark retains all 60 H2
topics and requires both styles in all four languages for each one.

## Repair behavior

The downstream generation policy reads valid legacy shortcut and H2 responses
from the ledger before submitting new work. New drafts use plain text, with
Markdown for H1 shortcuts. The runner supplies the internal H1 foil tag for
tagless drafts, states the exact minimum word count in the prompt, and applies
the existing conclusion, length, and style checks. H2 answers are split into
sentences locally and use the existing answer checks. New downstream drafts
get two attempts by default. The manifest and request records identify the prose policy.

Independent generation can continue after an item runs out of attempts. An
H2 answer still requires its question and passage, and an H1 shortcut still
requires its neutral foil. Any validation failures are written together to
`generation_failures.json` before the runner can freeze pairs and judge them.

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

## After eight attempts

The 300-source mixed run reported eight H1 neutral failures after the first
eight rounds. Each diagnostic identified a missing designated conclusion.
To extend a run that used `--targeted-h1-repair`, keep that flag and change
`--generation-attempts 8` to `--generation-attempts 10`. The existing eight
rounds are reusable from the ledger.

The ninth and tenth rounds give each H1 neutral field its own literal
conclusion and tag. The ninth asks the assigned author to build the final
sentence around that text. The tenth asks it to build the opening sentence
around it. The model writes all candidate text, and the original validators
check both rounds. For eight remaining H1 neutral items, the extension
can submit up to 16 new H1 neutral completions before moving to the other
stages. Those stages have their own generation and judging calls.

## Recovery after ten attempts

The 300-source mixed run reported one remaining omission on the Yoruba
`belebele:829` item. To recover it, keep the ten-attempt command with
`--targeted-h1-repair` and add `--assemble-residual-h1`. This flag applies to
the recorded 300-source mixed benchmark, after the ten ordinary attempts on
that item still end in a missing-conclusion error. All accepted candidates
continue to come from the existing cache.

The assigned model generates two reasoning sentences per candidate. The
runner adds that candidate's exact conclusion from the benchmark and its
answer tag. Both paragraphs must pass the original neutral validation.
This requests at most four new completions for that one H1 neutral item.
The request stage, run manifest and both affected H1 comparisons record the
assembly for disclosure in the study.

The run manifest records the repair mode and attempt limit. Disclose both
and the original and residual failure counts in the manuscript. If drafts
still fail validation after the additional rounds, the runner lists their
source IDs, languages and validation errors. Judging starts after all
stimuli pass the generation checks.
