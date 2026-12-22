# Changelog

All notable changes to this project are recorded here. Releases before
0.5.0 are described in their [GitHub releases](https://github.com/ambitioncn/taskforce-model-foundry/releases).

## 0.10.0 - 2026-12-22

### Added

- The offline `reverseLearning` JavaScript SDK derives rules from multiple
  works, tests them with blind comparisons and checks the effect of removing
  each rule. Guided answers must restore the exact held-out text.
- The SDK returns SFT and DPO candidates for review after checking source
  permissions, holdout isolation and transfer scores. Training stays separate.
- A local journal tracks the call budget and saves completed work for replay.
  See the [reverse learning guide](https://github.com/ambitioncn/taskforce-model-foundry/blob/v0.10.0/docs/reverse-learning.md)
  for adapter contracts, cancellation and recovery.

## 0.9.0 - 2026-12-22

### Added

- Foreground evaluations can now compare holdout and validation targets with
  historical model answers using `--reference-outputs`. Reports flag exact
  matches and unusual loss trends without changing the quality gates.
- The `evaluationEvidence` JavaScript API supports blind comparisons across
  checkpoints. It validates paired scores and withholds recommendations for
  ties and undersized samples.
- The [evaluation guide](https://github.com/ambitioncn/taskforce-model-foundry/blob/v0.9.0/docs/evaluation-evidence.md)
  explains how to protect private answers and reuse the reviewed report on export.

## 0.8.0 - 2026-12-22

### Added

- The continuation SDK now supports `prepareOnly` ticks so a CPU scheduler can
  prepare a run and leave reserved work to an authorized training service.
- Monitored training phases report overdue handoffs and stalled steps once per
  phase. The controller remembers the training attempt and checkpoint across
  restarts and blocks mismatched or regressing progress.
- The optional `trainingWorkerEnv` helper forwards an allowlist of settings and
  checks CUDA availability in the worker's Python environment. The host still
  controls dispatch, timeouts, notification delivery and final acceptance.

## 0.7.0 - 2026-12-21

### Added

- The opt-in `taskforce-model-foundry/continuation` SDK lets a recurring
  scheduler advance a project in bounded batches. It saves each request
  before dispatch so a restarted handler can inspect the same request
  without starting it again or charging its compute budget twice.
- Compute phases require a fresh, single-use notifier confirmation. The SDK
  records milestone notices and requires explicit final acceptance before
  the project deadline. The host still enforces worker limits and delivers
  notifications. Existing campaign defaults are unchanged.

## 0.6.2 - 2026-12-20

### Fixes

- Background training keeps launch metadata separate from worker status.
  Concurrent starts, including those from Node worker threads, respect the
  same lease. Recovery cannot overwrite a newer receipt, and cancellation
  targets only the attempt first observed by the caller.
- Evaluate and export verify the training job's recorded digests even when
  callers pass `artifacts` directly. New jobs cover all of `data-report.json`,
  including provenance. Export also checks the staged copy. Older jobs keep
  their report-only check when that is the only digest available.
- Evaluate refuses a recorded split removed after training (`SPLIT_CHANGED`).
  Fixed `split.datasetAssignments` must include a training dataset.
- Export checks supplied metrics against project gates. Non-finite or
  non-numeric values and invalid sample counts fail their gates. A passing
  verdict with failing metrics returns `verdict_mismatch`. An ordinary failed
  evaluation still returns `failed` with or without `--report`.
- API and host evaluations reject invalid `maxNewTokens` values. The CLI
  accepts `--max-new-tokens` only with `evaluate` or its `eval` alias.

## 0.6.1 - 2026-12-20

### Fixes

- Extending a completed HF-PEFT run applies the longer schedule on the
  first additional step. Checkpoint matching uses the effective step count
  across defaults, `hyper.steps` and `trainBudget.maxSteps`.
- HF-PEFT validates checkpoint shards and tensor values before resuming or
  publishing. Extending a finished run keeps the original schedule and
  checkpoints available. Failed saves preserve previously returned models.
- Config validation accepts `data.config.split.datasetAssignments` again
  (each declared dataset assigned exactly once to `train`, `validation` or
  `holdout`) and a regex string for `hyper.lora.targets` on hf-peft; 0.6.0
  rejected both although the runtime supports them.
- In lora mode, builtin-js `hyper.lora.targets` are checked against its layer
  names (`attn.q`, `attn.k`, `attn.v`, `attn.o`, `ffn.in`, `ffn.out`): an
  unknown name passed validation and failed only at the train step. A string
  target is refused for builtin-js, which matches layers by exact name.
- An hf-peft regex string target must compile and contain regex syntax: PEFT
  matches it against the full module path, so a plain name such as `"q_proj"`
  matched nothing and failed at the train step (use `["q_proj"]`).
- `split.datasetAssignments` must assign at least one dataset to `holdout`
  unless `split.requireNonEmptyHoldout` is `false`, instead of failing at the
  data step.
- A full-finetune or pretrain bundle's `inference.md` recipe loads
  `weights/tuned.json`; it loaded the untrained base checkpoint.
- Evaluate and export refuse a checkpoint or data report changed after
  training (`CHECKPOINT_CHANGED`, exit 1): an edited adapter was evaluated and
  exported under the original job's lineage. For hf-peft the recorded digest
  covers the pointer file; its weight directory is checked at export
  (`assertEvaluatedWeights`).
- Ingest errors no longer copy the offending input into `data-report.json`
  (JSON parse errors quoted it, and the report ships in export bundles).
- Exact match generates up to `model.maxSeqLen` tokens (was a fixed 48, so a
  longer completion could never match); `tmf evaluate --max-new-tokens` sets it.
  hf-peft evaluation takes correspondingly longer with a large `maxSeqLen`
  (raise `model.hf.evalMaxSeconds` or pass `--max-new-tokens`), and a campaign
  resumed across the upgrade may rank trials evaluated with both lengths.
- `hyper.weightDecay`, `clipNorm` and `warmupRatio` accept `0` (off).
- `tmf export --report` refuses a report file that is not a JSON object
  instead of re-evaluating; an unsafe job id is a usage error
  (`JOB_ID_INVALID`, exit 2); `tmf status` prints audit timestamps.
- Proposal campaigns: the `configFile` recorded for trials and in the decision
  (and passed to a quality runner) works with `tmf status`, `evaluate` and
  `export`. Generated configs were written under the run root, where their
  relative paths resolved wrongly (`JOB_NOT_FOUND`), and the base config gave
  `JOB_INPUT_CHANGED` for non-baseline trials.
- Proposal campaigns no longer pick and charge a candidate again after it was
  skipped for the deadline or step budget; proposal dimensions may include `0`
  for `weightDecay`, `clipNorm` and `warmupRatio`.
- `"proposal": null` (or any non-object) in a campaign plan is a validation
  error instead of a TypeError.
- Background workers started with systemd-run get the Hugging Face cache
  location (`HF_HOME`, `HF_HUB_CACHE`, `TRANSFORMERS_CACHE`, `HF_HUB_OFFLINE`,
  `TRANSFORMERS_OFFLINE`; never tokens), and a relative `TMF_PYTHON` is
  resolved against the caller's directory.
- `scripts/probe-openclaw-host.mjs` checks the tool count against the
  manifest's actions.
- hf-peft supervises every completion token. The label mask was the length
  of the prompt's own encoding applied to the encoding of prompt+completion;
  with a byte-level BPE a prompt ending in a space (`"Answer: "` + `"eight"`)
  merges into the completion's first token, which was then masked, so only
  EOS was trained. When the two encodings disagree at the boundary the
  completion is now encoded on its own after the prompt's ids (the ids
  generation feeds), for training and loss evaluation alike.
- A diverged training run (non-finite loss or parameter displacement) fails
  with `BACKEND_NONFINITE` ("training diverged") on both backends. The hf-peft
  worker printed `NaN`/`Infinity`, which is not JSON, so the result line threw
  an uncoded `SyntaxError`; it now prints strict JSON (non-finite values as
  `null`, listed in `nonFinite`), and an unparsable or missing result line is
  `BACKEND_BAD_RESULT`. builtin-js reported such a run as "zero parameter
  displacement". A campaign records a diverged candidate as `trial_failed`
  (steps charged) and continues with the next one instead of failing.
- Background workers (systemd and direct launch alike) get relative
  `HF_HOME`, `HF_HUB_CACHE` and `TRANSFORMERS_CACHE` resolved against the
  caller's directory (a worker runs in its request directory, so a relative
  cache path pointed elsewhere), and a systemd unit gets the caller's
  `CUDA_VISIBLE_DEVICES`, which a direct worker already inherited.
- An unsafe job id for `tmf train --background`, `tmf evaluate --background`,
  `train-status` or `evaluate-status` is a usage error (`JOB_ID_INVALID`,
  exit 2) instead of an uncoded error with a stack trace.
- `tmf campaign start` records `TMF_DEVICE` and `TMF_PYTHON` and its worker
  trains every trial with them. A restart (after an interruption or with
  `--resume-cancelled`) from a shell with other values is refused; before,
  a campaign started on `cuda` and resumed without `TMF_DEVICE` trained its
  remaining trials on CPU. Background campaign liveness accepts a systemd
  unit that is `activating`/`reloading` (or unreadable) as alive, as
  background train/evaluate requests already did, so a restart cannot start
  a second worker beside one that is still starting.
- Re-running a proposal campaign id whose generated config from an earlier
  run no longer matches (run root deleted, base config edited) names the file
  `<base>+<campaign id>+<candidate id>.json` and says to remove it or use a
  new campaign id, instead of reporting that the file "was changed after
  proposal".
- `scripts/probe-openclaw-host.mjs` passes the manifest's `toolkitVersion` as
  the plugin version (it read a missing `version` field).
- Docs: the hf-peft capability table lists bf16 and 4-bit nf4 as validated
  but unverified (it said float32 only), notes that the `scripts/` it names
  are in the source checkout rather than the npm package, and the README says
  the test suite needs Node.js 22 (the toolkit itself still runs on 20).

- Background workers: an HF cache path starting with `~` is expanded and one
  containing `$` is passed on for huggingface_hub to expand, instead of being
  made relative to the caller's directory. A background campaign's
  `TMF_PYTHON` is pinned as the resolved interpreter path.

### Behaviour changes

| Change | What to do |
| --- | --- |
| Generated proposal configs are written next to the base config as `<base>+<campaign id>+<candidate id>.json`, not under `<runRoot>/campaigns/<id>/proposals/`, and are kept as the campaign's record | Exclude the pattern from version control if needed. For a campaign that finished before the upgrade, copy its old generated file next to the base config under the new name to evaluate or export it |
| Exact match generates up to `model.maxSeqLen` tokens by default | Pass `--max-new-tokens` (or `maxNewTokens`) to keep a shorter length |
| Evaluate and export refuse checkpoints or data reports changed after training (`CHECKPOINT_CHANGED`) | Evaluate the files the job produced, or train a new `--job` id |
| hf-peft: a prompt+completion record whose prompt ends in whitespace now trains (and is scored) on its whole completion; before, the first completion token was masked, often leaving only EOS supervised. Training on such data changes results. The label encoding is part of the run binding, so an hf-peft job interrupted before the upgrade does not continue its old checkpoints: they are moved to `stale-checkpoints-*` and the train step starts over | Retrain affected jobs under a new `--job` id to compare; holdout loss of such records is now measured over the whole completion and is not comparable with earlier reports |
| A campaign candidate whose training diverges is recorded as `trial_failed` (with `reason`, steps charged) and the campaign continues; before, the whole campaign failed | Treat `trial_failed` like `technical_failed` when reading campaign results; lower the candidate's learning rate |
| Restarting a background campaign with a different `TMF_DEVICE` or `TMF_PYTHON` than its first `start` is refused (`JOB_INPUT_CHANGED`, exit 2) | Restart from a shell with the original values, or use a new campaign id. Campaigns started before the upgrade are pinned at their next start |

## 0.6.0 - 2026-12-08

Fixes from three further full reviews and two design changes: `tmf init`
projects now reach an exported bundle with clearly marked demo gates, and the
misleading `budget.maxSteps` is gone. Several checks are stricter, so read
**Behaviour changes** before upgrading.

### Fixes

- builtin-js no longer stops after a hidden 120 s with the job still reported
  successful: a run trains `hyper.steps`, and the job's `budget.maxWallClockMs`
  is the time limit.
- An exported bundle's `inference.md` recipe runs as written (it loads the
  default backends and uses the evaluation's `maxNewTokens`); the model card
  describes non-synthetic data and the real independence result.
- builtin-js lineage: the tuned (base+adapter) fingerprint covers the adapter,
  and `adapterBoundToBase` checks the base the adapter recorded.
- `tmf train` on an existing job id with a changed config exits 2
  (`JOB_INPUT_CHANGED`) with a clean message; `tmf export --report` with
  malformed JSON is a usage error.
- The placeholder filter matches whole words ("Mastodon" is no longer dropped
  for "todo"); very long texts and runs no longer overflow the stack.
- hf-peft `full-finetune` results load as a complete model, so they can be
  evaluated, gated and exported (every evaluation used to fail); LoRA training
  on top of a full model is refused instead of silently training every
  parameter.
- hf-peft honours `hyper.weightDecay`, `clipNorm`, `warmupRatio` and
  `minLrRatio` (campaign candidates that varied them trained identically) and
  keeps a fractional LoRA alpha; set hyper keys override the matching
  `model.hf` options, reported in `metrics.hyperOverrides`.
- A proposal campaign whose base config sits in a subdirectory resolves its
  candidates like the base config (the first trial failed with "dataset
  changed").
- A cancel requested while a background request was still queued ends as
  `cancelled` when the worker never started, instead of blocking the job id.
- OpenClaw terminal observer example: events are keyed by attempt (a retry
  that ends in the same state alerts again) and `budget_exceeded` is terminal;
  the review ledger rejects boolean indexes.
- Evaluate and export describe a job with the config it trained with: a config
  edited since training is refused (`JOB_INPUT_CHANGED`) instead of relabelling
  the job's lineage, seed and hyperparameters, and exported dataset licenses
  come from what the job recorded.
- Ingest treats JSON `null` fields as absent (text rows no longer collapse into
  a fake `"null"` pair); evaluation refuses a split file edited after training
  (`SPLIT_CHANGED`).
- `tmf evaluate`/`tmf export` refuse an unknown job (`JOB_NOT_FOUND`), a job
  that did not succeed (`JOB_NOT_SUCCEEDED`) and an invalid or altered report
  (`REPORT_INVALID`) with clean messages and stable exit codes.
- `tmf init -c sub/tmf.config.json` writes dataset paths relative to the
  config file; a re-export restores the previous bundle if the new one cannot
  be moved into place.
- hf-peft `fingerprint()` no longer crashes on weight files over 2 GiB
  (single-shard full-finetune models of ~1B+ parameters): files are hashed in
  chunks, and existing digests are unchanged.
- hf-peft does not resume a checkpoint whose `tmf_tokens.json` is missing or
  unreadable (a kill between the Trainer's save and the token record): the
  token count restarted at zero, so `trainBudget.maxTokens` could be exceeded.
- Campaigns: `status` reports `interrupted`/`failed` when the background
  worker has exited while the run is still non-terminal (for example a trial
  hit `JOB_LOCKED`), and `status`/`cancel` still reach a running worker after
  a plan input was edited or broken. An operator's `tmf evaluate` of a trial
  job (for example with a gates override) no longer fails the campaign.
- A background train/evaluate request left `queued` with no launch record
  (the CLI died before recording it) becomes `interrupted`
  (`WORKER_NOT_LAUNCHED`) after the grace period, so `--retry` works.
- `scripts/e2e-demo.sh` works from a path containing spaces; the review ledger
  example exits with a clean error on a JSONL line that is not an object.

### Behaviour changes

| Change | What to do |
| --- | --- |
| `trainBudget` keys and types, `model` keys (`dModel` must be divisible by `nHeads`), `beta1`/`beta2` < 1 and `warmupRatio`/`minLrRatio` ≤ 1 are validated | Fix the config; `tmf config validate` names each problem by path |
| A `trainBudget.maxTokens` smaller than the first batch is an error | Raise it or lower `hyper.batchSize` |
| builtin-js `lineage.tunedFingerprint` of an adapter run differs from the base fingerprint; an adapter that recorded no base digest reports `adapterBoundToBase: null` | Re-run the external quality scorer after re-evaluating a builtin LoRA job: a quality report bound to the old `tunedFingerprint` no longer matches |
| `trainBudget: { maxSteps: null }` needs `maxSeconds` or `maxTokens` | Add one, or omit `maxSteps` |
| An hf-peft config that already set `hyper.weightDecay`, `clipNorm`, `warmupRatio` or `minLrRatio` now trains with them, so its run binding changes and older checkpoints of that run are not resumed | Nothing; the run restarts from step 0 with the settings it declared |
| The OpenClaw observer example's event key includes the attempt | A deduplicating trigger may alert once more for receipts seen before the upgrade |
| `budget.maxSteps` is refused: it capped the job's pipeline steps (data, base, train, finalize), not training steps | Use `trainBudget.maxSteps` or `hyper.steps`. A job that already recorded the limit keeps it on resume and fails it again: start over with a new `--job` id |
| `tmf init` writes demo gates (`demo_holdout_loss_improvement`, `demo_no_validation_regression`) so a first run can export; `tmf doctor`, the model card and the manifest (`lineage.evaluation.demoGates`) flag them, and campaigns refuse them | Replace `eval.gates` with your own thresholds before real use; existing configs are unchanged. Gates are recognised by the `demo_` id prefix |
| `tmf init --count` must be at least 60 | Smaller corpora could not train (too few scorable holdout pairs) |
| `data.config` keys and types, the PII `policy`/`blockSeverity` values and `hyper.lora` (`rank`, `alpha`, `dropout`, `targets`) are validated | Fix the config; a typo was silently ignored before (`pii.blockSeverity: "critcal"` meant `policy: "fail"` never failed) |
| Evaluating or exporting with a config edited since training exits 2 (`JOB_INPUT_CHANGED`) | Use the config the job trained with, or train a new `--job` id |
| Campaign trials write their technical report to `<runRoot>/<jobId>/campaign-eval-report.json` (the trial's `reportFile`), not `eval-report.json` | Read the trial's `reportFile`. A quality trial interrupted under an older version adopts its earlier `eval-report.json` when that report carries the campaign's frozen gates |
| hf-peft checkpoints without `tmf_tokens.json` (including ones written before that file existed) are no longer resumed | Nothing; the steps since the previous complete checkpoint are trained again |

### Verification

The full suite with the HF/PEFT Python stack installed passes on the release
commit (422 tests, none skipped). CUDA and reduced precision remain
unverified.

## 0.5.1 - 2026-12-07

A maintenance release: safer OpenClaw plugin upgrades, systemd worker
settings, and fixes from a full review of 0.5.0. Two checks are stricter, so
read **Behaviour changes** before upgrading.

### New

- **Safe OpenClaw plugin upgrades (#26).** `scripts/openclaw-safe-upgrade.sh`
  (shipped in the package) upgrades the plugin from a detached user-systemd
  unit instead of from the agent session the Gateway serves. It refuses while
  a Foundry job or worker is running, always restarts the Gateway, and records
  success only after the requested version is verified loaded; a unit stopped
  mid-update records a failure. See `docs/integration.md`.
- **Runtime settings reach systemd workers (#27, #30).** A transient unit does
  not inherit the caller's environment: `TMF_DEVICE`, `TMF_PYTHON`,
  `TMF_HF_MAX_MEMORY_MB` and `TMF_CUDA_MEMORY_FRACTION` are passed to it, and
  nothing else. `TMF_BACKGROUND_MEMORY_SWAP_MAX` (a systemd size such as `0`,
  `2G`, `50%` or `infinity`) sets the unit's `MemorySwapMax`.
- **Durable OpenClaw outer continuation example (#28).**
  `examples/openclaw/outer-continuation-gate.mjs` renders a read-only
  condition-trigger body that fires on due, changed or stalled controller
  state. Its tests run in CI and in release verification.

### Fixes

- **hf-peft evaluations no longer share scratch space.** Two overlapping
  evaluations (two tools in one Gateway, two CLIs in one directory) could run
  with each other's model and prompts and record the wrong metrics. Each call
  now uses its own temporary directory. `doctor`/`backends` no longer write
  probe files into the working directory, and the probe never imports modules
  from it.
- **An orphaned hf-peft worker stops.** If Node dies (SIGKILL, OOM, a wrapper
  timeout), the Python worker exits instead of training on while a resume
  starts a second worker in the same directory with uncharged tokens.
- **An exported hf-peft bundle serves its own adapter.** The inference recipe
  loaded the original run's adapter directory, which the checksums do not
  cover, or silently served the base model once it was gone. Inside a bundle
  the embedded `weights/<role>-weights` is used, and a missing adapter
  directory is an error.
- **Background launches are not duplicated or lost.** If `systemd-run` fails
  after creating the unit, that unit is the launch (no second, direct worker).
  A failed campaign launch no longer blocks every later `campaign start` with
  `EEXIST`.
- `tmf train --json` reports a step failure or budget overrun as JSON on the
  first run, as a replay does, instead of a stack trace.

### Behaviour changes

| Change | What to do |
| --- | --- |
| `--retry` on a background training job the runner recorded as `failed` or `budget_exceeded` exits 2 (`JOB_TERMINAL`) instead of replaying the failure | Use a new `--job` id; interrupted jobs and failed launches are still retried |
| An invalid `TMF_BACKGROUND_MEMORY_SWAP_MAX` fails the background start | Use a systemd size (`0`, `512M`, `2G`, `50%`, `infinity`) or unset it |

The release workflow now uses `actions/checkout@v6` and `actions/setup-node@v6`
(#29).

### Verification

The full suite with the HF/PEFT Python stack installed passes on the release
commit (395 tests, none skipped). CUDA and reduced precision remain
unverified.

## 0.5.0 - 2026-12-03

This release adds quality-feedback campaigns and closes the findings of three
full code reviews. Several fixes make checks stricter, so read **Breaking
changes** before upgrading.

### New

- **Campaigns continue after external quality failures (#9).** A campaign can
  run a frozen, local quality scorer after the technical gates pass, reflect on
  a quality-gate failure and try another candidate within the approved search
  space and budget. With a quality runner, candidates are ranked by the quality
  report's `rankMetric`, and the result reports `technicalOnly: false`. Quality
  evidence is staged and verified before it becomes the trial's report.
- **OpenClaw continuation examples (#13).** Project-neutral, read-only helpers
  for terminal-state alerts and bounded review progress
  (`examples/openclaw/`), with their tests run in CI.

### Delivery and gate integrity

- Export only accepts a report evaluated with the project's own `eval.gates`
  for the job being exported. The checkpoints it packages must be
  byte-identical to the ones evaluated, including an hf-peft adapter's weight
  directory. The bundled `eval-report.json` must be the verified report. These
  checks apply to every export entry point, including the package root
  `exportModel` and the low-level packager.
- Export is atomic: it builds in a staging directory, leaves nothing behind
  when blocked, and never deletes a directory that is not a previous bundle.
- The model card shows the real gate values and results.
- Campaigns train, evaluate and decide on the configs and datasets hashed at
  submission, and charge the steps a candidate actually trains.

### Safety and compliance

- Dataset descriptors keep their compliance metadata (`classification`,
  `owner`, `consentRef`, …) and custom field names, so `restricted` data is
  refused for training instead of being treated as `internal`.
- Agent-facing path parameters are confined to the mounted workspace, symlinks
  included. A mount whose workspace is the filesystem root, or an unconfigured
  one that falls back to the home directory, refuses every action.
- PII handling scans prompt and completion separately. A secret split across
  the two fields is dropped, and so is one whose tail would otherwise survive.
  New rules cover hyphenated provider keys, Bearer tokens, JWTs, GitLab tokens
  and North American phone numbers. Detection and redaction share the same
  merged match spans, so a credential value is redacted in full even when it
  is a Bearer token or a private-key block. Credential keys are recognised in
  JSON, camelCase and with prefixes (`dbPassword`, `DB_PASSWORD`,
  `client_secret`, `pwd`, `passphrase`); connection-URL passwords
  (`postgres://user:pass@host`) and Basic auth are redacted; token-named keys
  need a secret-like value, so tokenizer code (`pad_token=…`) is left intact;
  and every rule is linear on adversarial input. Detection is pattern-based and therefore not
  exhaustive: review and classify real data before training.
- Known limits of the PII rules: lists of numbers are no longer mistaken for
  card numbers, so a card written in an uncommon grouping (for example
  `4172 4648 8621 7204 88`) and directly followed by more digits is not
  redacted; standard layouts (4-4-4-4, 4-6-5, 4-6-4, 4-4-4-4-3 and unbroken
  13–19 digits) are. Code that names a credential variable, such as
  `SECRET_KEY = os.environ.get("SECRET_KEY")`, is redacted as a credential
  assignment, as `password = os.getenv(…)` already was.

### Budgets, resume and durability

- Job budgets survive interruptions: wall-clock time is cumulative and
  persisted during a step, a resume cannot raise a recorded limit, and hf-peft
  tokens are charged once even when an attempt or its Node process is killed.
- hf-peft honours `hyper.steps`, the job seed and the job's remaining time
  (stopping at a step boundary with a checkpoint). Resume metrics cover the
  current attempt only. Plain-text datasets train instead of crashing.
- A system stop of a background worker (unit stop, logout) is recorded as
  `interrupted` and can be continued. A dead worker no longer leaves a request
  `queued` forever. A job id is run by one process at a time.
- State writes are fsynced and serialized, and audit logs survive a torn line.

### Breaking changes

| Change | What to do |
| --- | --- |
| Unknown dataset keys, an unknown `format`, or an invalid `classification` are config errors | Fix the config; `tmf config validate` names each problem by path. |
| `budget.maxCostCny` / `maxCostUsd` are rejected (nothing enforces them) | Bound jobs with `maxTokens`, `maxSteps` or `maxWallClockMs`. |
| Export refuses reports evaluated with ad hoc gates or for another job | Evaluate with the project's `eval.gates` (`tmf evaluate` without `gates`). |
| hf-peft reports written before 0.5.0 have no weight-directory digest | Re-run `tmf evaluate` before exporting. |
| `--no-resume` on a job id that already has state exits 2 (`JOB_EXISTS`) | Use a new `--job` id to start over. |
| A second process on a running job id fails with `JOB_LOCKED` (exit 1) | Wait for the first run; a lease left by a crashed runner is released automatically (at once on the same host, within 30 seconds from another host). A runner that loses its lease stops without writing further state. |
| Agent mounts need an explicit workspace when run from `/` or the home directory | Set `baseDir` (OpenClaw config) or `TMF_WORKSPACE` (Hermes). |
| Hermes: unrecognised `TMF_ALLOW_COMPUTE` values mount read-only; keyword args are ignored when an args dict is passed | Use `1`/`0`; no change needed for standard dispatch. |
| `tmf export --out` refuses a non-empty directory that is not a previous bundle (`EXPORT_TARGET_NOT_EMPTY`, exit 2) | Choose an empty output directory. |
| hf-peft trains `hyper.steps` (default config: 120) instead of 20 | Set `trainBudget.maxSteps` to cap a run explicitly. |
| A campaign candidate needs a bounded step count; one that exceeds its own job budget is recorded as `trial_budget_exceeded` and the campaign continues | Declare `hyper.steps` (or `trainBudget.maxSteps`). |

The operation contract stays at version 1: the action set and the envelope
shape are unchanged. The `gates` parameter is now correctly declared as an
array, and `synthesize` honours `count` and validates `profile`.

### Verification

The full suite with the HF/PEFT Python stack installed passes on the release
commit (372 tests, none skipped). CUDA and reduced precision remain
unverified. Release verification and the registry receipt should be recorded
after publishing rather than inferred from this source commit.
