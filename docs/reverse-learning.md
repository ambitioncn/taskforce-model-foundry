# Reverse learning: local SDK

From a source checkout with Node 24, no install needed:

```sh
run=$(mktemp -d)
node examples/reverse.mjs "$run" > "$run/results.jsonl"
node --test test/{reverse,evaluation-evidence,data,continuation,job-runner}.test.mjs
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

Supply JSON data. Domain Profile = {id, instructions, dimensions} with
nonempty unique scoring dimensions. Rows have work (canonical work ID),
text, split, license, classification and train (explicit boolean). Use at
least two distinct learn works, plus at least one row each for dev, transfer
and holdout. Dev and transfer text are fresh questions. Holdout text is the
already masked question; answer is its exact missing span, never sent as a
reference. Keep each work in one split. NFKC, whitespace removal and lower
case catch literal duplicates and exposed answers, not paraphrases, aliases
or pretraining contamination. Short spans can cause conservative rejections.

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
Each held-out guided answer must restore the span and strictly beat both
baseline and every ablation. This is a pilot gate, not statistical validation.

Materialize returns arrays (not training jobs): SFT prompt/completion and
DPO prompt/chosen/rejected with source records, run and score digests.
Require verified rules, distinct outputs, a guided win on that question,
no literal held-out answer or masked question in outputs, and train=true,
nonblank license and Foundry trainable classification for every learn/dev
source and the specific transfer row. Declarations are not legal clearance.
Do not use the full report or journal as training data: both contain
evaluation material. Review candidates separately before downstream use.

## Recovery

Use one private local dir per experiment. Keep original inputs and adapter
versions. journal.json contains sensitive outputs, anonymous mappings and
scores with a corruption checksum, not tamper-proof storage. Single-host
job lease and atomic writes protect cooperating callers. Replay with identical
inputs reuses completed calls and random labels. Fresh runs randomize again.
maxCalls defaults to 100 cumulative invocations; increase on budget error.
AbortSignal stops between calls; adapters must enforce their own timeouts
and cooperate with cancellation. A failed or interrupted pending invocation
blocks replay: reconcile its id with the adapter before considering another
run. Never retry an uncertain external action. Invalid locked scores cannot
be amended in place. Use a distinct directory for a corrected experiment.
Designed for small local pilots: the entire transcript is rewritten per step.
