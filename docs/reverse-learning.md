# Reverse learning: local SDK

From a source checkout with Node 24, no install needed:

```sh
run=$(mktemp -d)
node examples/reverse.mjs "$run" > "$run/results.jsonl"
node --test test/reverse.test.mjs test/evaluation-evidence.test.mjs test/data.test.mjs test/continuation.test.mjs test/job-runner.test.mjs
```

The two lines are **scripted protocol fixtures**, not evidence of model
effectiveness. Chinese scene and arithmetic adapters know the intended rule;
the oracle scores exact answers. Each uses 20 model+judge calls, including
two development trials (accept then rollback), and returns one candidate of
each kind. No GPU, training, upload or publication. Example files live in
the repository, not the npm tarball.

```js
import { reverseLearning } from 'taskforce-model-foundry';
import { fixture } from './examples/reverse.mjs';
const options = fixture('scene', './my-independent-run');
const report = await reverseLearning({ ...options, maxCalls: 30 });
console.log(report.history, report.verification, report.sft, report.dpo);
```

## Contract

Supply a JSON profile with `id`, `instructions` and `dimensions`. Dimensions
must form a dense, nonempty array of nonblank strings, unique after trimming.
The SDK checks this before it creates a journal or spends any calls.
Rows have work (canonical work ID), text, split, license, classification
and train (explicit boolean). Use at
least two distinct learn works, plus at least one row each for dev, transfer
and holdout. Dev and transfer text are fresh questions. Holdout text is the
already masked question; answer is its exact missing span, never sent as a
reference. Keep each work in one split.

### Holdout isolation

Before invoking an adapter, the SDK checks every masked question for exposed
answers, including answers to other questions. It rejects instructions,
dimension labels and non-holdout work IDs or row texts containing any masked
question or answer, even inside a longer string. It also checks generated
claims, predictions, rules and development outputs before reusing them as
guidance. Use opaque work IDs and keep examples out of the scoring rubric.

These substring checks apply NFKC normalization, remove whitespace and
lowercase the text. Short answers (especially numbers) can match unrelated
text. Inspect rejected inputs for accidental collisions. Review paraphrases,
aliases and possible pretraining contamination separately.

### Adapters and scoring

Replace model and judge with trusted, independent stateless objects having
a versioned id and async run(request, {id, signal}). Pin weights, prompts,
seed and sampling policy under adapter IDs. No provider is configured.
Model receives stage and instructions plus:

- analyze: text → unique verbatim parts (string array).
- infer: parts → {claim, prediction, quote}; quote must be a part.
- distill: hypotheses → [{rule, support}] with zero-based hypothesis indices
  covering at least two works per rule.
- refine: rules and previous development feedback (initially null) → same
  length string array. Compare against incumbent on the next unseen dev
  question; only a strict total gain replaces it. No holdout feedback.
- transfer: prompt and rules → string. Empty rules means ordinary baseline.
  Transfer answers are frozen before holdout. Verification repeats transfer
  on masked prompts, also omitting one rule at a time.

Judge sees only {dimensions, items: [{prompt, answers: [{token,text}]}]}.
Return [{token,values}] exactly once per token, one integer 0–2 per
dimension. Random label assignments are persisted before review, scores
before decoding. Ranking checks the commitment and complete score matrix.
The report preserves raw judge totals. Two outputs that match under the
isolation normalization have zero effective gain, even if their scores
differ. This applies to development, transfer, the baseline comparison and
each individual ablation. On every holdout question the guided answer must
strictly beat the baseline and every ablation.

Each guided holdout output must also equal the original answer exactly.
Case, whitespace and Unicode representation matter. For example, `13`
does not restore `1 3`. Treat verification as a pilot gate. It does not
establish statistical significance.

### Candidate eligibility

The SDK returns SFT prompt/completion and DPO prompt/chosen/rejected arrays
with source records, run and score digests. It starts no training jobs.
Candidates require verified rules, distinct outputs and a guided win on
that question. It screens the prompt, both outputs and caller-supplied
provenance for literal held-out answers and masked questions.

Every learn/dev source and the specific transfer row must have `train: true`,
a nonblank license and a Foundry trainable classification. Use strings or null for optional
source fields (licenseUrl, owner, collectedAt and consentRef). An ineligible
learn or dev source blocks all candidates. An ineligible transfer source or
contaminated transfer output excludes that pair from both candidate arrays.
Declarations are not legal clearance.
Do not use the full report or journal as training data: both contain
evaluation material. Review candidates separately before downstream use.

## Recovery

Use one private local dir per experiment. Keep original inputs and adapter
versions. journal.json contains sensitive outputs, anonymous mappings and
scores with a corruption checksum, not tamper-proof storage. Single-host
job lease and atomic writes protect cooperating callers. Replay with identical
inputs reuses completed calls and random labels. Fresh runs randomize again.
`maxCalls` defaults to 100 cumulative invocations. Increase it on budget error.
If an AbortSignal fires while the SDK saves an invocation reservation, the
SDK releases that reservation and restores the budget before stopping. Resume
with a fresh signal and the same directory. Once the adapter starts, the
call counts. A returned result is saved for replay even after cancellation.
Adapters must enforce their own timeouts and cooperate with cancellation.
An unresolved invocation blocks replay. Reconcile its ID with the adapter
before considering another run. Never retry an uncertain external action.

The stricter gates use a v2
run fingerprint. Earlier development journals cannot be resumed or used to
return cached candidates. Reconcile any pending action first, then use a
new directory for a fresh run. Invalid locked scores cannot be amended in
place. Use a distinct directory for a corrected experiment. Keep pilots
small because each step rewrites the entire transcript.
