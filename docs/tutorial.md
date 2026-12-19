# First run: from install to a trained adapter

This tutorial takes about five minutes and needs nothing but Node.js 20+. It
uses a corpus the tool generates for you, so no private data, no API key and no
network access are involved. Every step below does real work: the training step
actually moves weights, and the job state it writes survives the process.

## 1. Install

From a clone:

```bash
git clone https://github.com/ambitioncn/taskforce-model-foundry.git
cd taskforce-model-foundry
npm install          # there are no runtime dependencies; this just links `tmf`
node bin/tmf.mjs version
```

Or as a dependency of your own project:

```bash
npm install taskforce-model-foundry
npx tmf version
```

The rest of this page writes `tmf`. From an install the binary lives in
`node_modules/.bin`, so write `npx tmf` (or add that directory to `PATH`); from
a source checkout without a link, write `node bin/tmf.mjs`.

## 2. Check the environment first

```bash
tmf doctor
```

`doctor` reports *every* check instead of stopping at the first failure, split
into `required` (a missing one makes the exit code 1) and `optional` (reported
as a warning — an unavailable GPU backend is normal on a laptop). `tmf doctor
--json` gives the same result as machine-readable JSON, which is what CI and
the OpenClaw/Hermes adapters consume.

```bash
tmf backends     # which trainer backends exist and which are usable here
```

## 3. Create a project

```bash
mkdir my-foundry && cd my-foundry
tmf init --count 160
```

This writes `tmf.config.json` plus a synthetic corpus under `data/` (`--count`
must be at least 60, or the holdout has too few scorable pairs to train). `init`
refuses to overwrite an existing config (exit code 1), so re-running it cannot
silently destroy your settings.

The generated config carries two **demo gates** in `eval.gates` (ids `demo_*`):
the tuned model must cut holdout loss by 20% without a validation regression.
They let this walkthrough reach an exported bundle; they are not a quality bar.
`tmf doctor` warns while they are in place, a bundle judged by them says so in
its model card, and campaigns refuse them. Replace them with your own
thresholds before real use. To regenerate only the corpus later:

```bash
tmf synth --out data --count 320
```

## 4. Validate the config before spending time on training

```bash
tmf config validate
```

Validation is exhaustive: you get one line per problem with the exact field
path (`mode`, `data.datasets[1].path`, …) rather than one error at a
time. `mode` must be one of `lora`, `pretrain` or `full-finetune`; whether
the selected backend supports that mode is checked by `tmf doctor`
(`backend-supports-mode`) and again before training starts, so an impossible
run fails before any training step instead of halfway through.

## 5. Train

```bash
tmf train --job my-first-job
```

The job runs as four durable steps — `data -> base -> train -> finalize` — and
each one is checkpointed. Useful properties:

- **Resumable.** Re-run the same `--job` id and finished steps are reused
  instead of recomputed. `--no-resume` refuses a job id that already has
  state instead of overwriting its history (use a new `--job` id); a job an
  operator cancelled needs the explicit `--resume-cancelled`.
- **Auditable.** Every step and training step appends to an audit log.
- **Honest about results.** The final manifest reports the parameter L2 delta,
  so "it trained" is a measured claim, not a hope.

### Default hyperparameters

`tmf init` writes these, and they are the ones the tests pin:

| key | default | why |
| --- | --- | --- |
| `steps` | `120` | enough to see the loss move on a first run; raise it for real jobs |
| `lr` | `0.005` | a conservative start; tune it against the holdout gates, not the training loss |
| `batchSize` | `4` | keeps a CPU-only run inside the default wall-clock budget |

Judge a change to `steps` or `lr` by the holdout gates, not the training loss:
a run can look trained while the independent evaluation rejects it.

## 6. Inspect what happened

```bash
tmf status my-first-job
```

The state and audit trail are read back from disk, not from memory, so this
works from a new shell, after a reboot, or from another process. An unknown job
id exits 1.

## 7. Evaluate on held-out data

Evaluation is deliberately a separate job from training: it loads the base and
adapter checkpoints from disk, scores both on a holdout split that is asserted
to be disjoint from training data, and only then decides whether an improvement
may be claimed at all. `verdict.improvementClaimAllowed` is false unless the
gates pass, and `evalJob.assertDeliverable(report)` throws `EVAL_NOT_DELIVERABLE`
on a failed gate (the package-root `assertDeliverable` that export uses throws
`EXPORT_BLOCKED`), so a regression cannot be exported as a win.

The evaluation job is available programmatically as `evalJob.runEvaluationJob`
(see `test/eval-job.test.mjs` for a complete worked example, including the
refusal path).

## 8. Use it from code instead of the shell

The CLI is a thin wrapper over the programmatic API, so embedders get identical
behaviour without shelling out:

```js
import { doctor, synthesize, train, status } from 'taskforce-model-foundry';

const health = await doctor({ baseDir: process.cwd() });
if (!health.ok) throw new Error('environment is not ready');

await synthesize({ baseDir: process.cwd(), outDir: 'data', taskCount: 160 });
const { job, artifacts } = await train({ baseDir: process.cwd(), jobId: 'from-code' });
console.log(job.state, artifacts.metrics.parameterL2Delta);  // 'succeeded', e.g. 19.1

const st = await status({ baseDir: process.cwd(), jobId: 'from-code' });
console.log(st.found, st.state.state, st.audit.length);
```

Lower-level building blocks are re-exported under stable namespaces —
`data`, `synth`, `jobs`, `trainJob`, `evalJob`, `gates`, `backends` — so you can
compose your own job without importing internal file paths.

## 9. See the whole thing run

```bash
# from an install (the script ships in the tarball)
bash node_modules/taskforce-model-foundry/scripts/e2e-demo.sh
TMF_DEMO_KEEP=1 bash node_modules/taskforce-model-foundry/scripts/e2e-demo.sh

# from a source checkout
npm run demo          # bash scripts/e2e-demo.sh
TMF_DEMO_KEEP=1 npm run demo   # keep the temp workdir to poke at the artifacts
```

The demo runs in a throwaway directory and walks the full chain: version,
backends, init, config validate, doctor, train, status, and a resumed re-run.

## 10. Full-parameter runs instead of LoRA

`mode` accepts exactly three values (`src/config.mjs`, `MODES`):

| mode | what it trains | checkpoint written under `<runRoot>/<jobId>/model/` |
| --- | --- | --- |
| `lora` | low-rank adapter on top of a frozen base | `adapter.json` |
| `pretrain` | all parameters, from the seeded init | `tuned.json` |
| `full-finetune` | all parameters, starting from the base checkpoint | `tuned.json` |

Backends advertise which modes they accept, and the train job refuses the rest
*before* spending a step:

| backend | modes |
| --- | --- |
| `builtin-js` | `pretrain`, `lora`, `full-finetune` |
| `hf-peft` | `lora`, `full-finetune` |

```
$ tmf backends
```

### What `hf-peft` actually does, and what it does not

`hf-peft` runs `src/train/backends/hf_peft_runner.py` as a local subprocess
against a model already on disk. It is a local-execution backend: HF offline
mode is forced, so a missing local model fails instead of downloading one.
Capabilities are reported in three states, and the third state is never
dressed up as the first.

| capability | state | evidence / limit |
| --- | --- | --- |
| LoRA train on CPU, loss history, weight movement | measured | `scripts/hf-peft-e2e.mjs` reports `firstLoss`, `finalLoss` and a non-zero `parameterL2Delta` |
| `full-finetune` mode (all weights trainable) | measured | same script, `train_full_finetune` step |
| checkpoint save, reload, independent re-evaluation | measured | `saveModel` → `loadModel` → `evaluate` in a fresh process, `adapterLoaded: true` |
| baseline vs tuned evaluation | measured | two separate `evaluate()` processes, not two reads of one training log |
| greedy/sampled generation | measured | `generate()` returns the decoded continuation, same shape as `builtin-js` |
| resume from a trainer checkpoint | measured, step-coarse | automatic resume uses the latest complete `checkpoint-<step>` of the same run and replays any subsequent steps. Foreign checkpoints move to `stale-checkpoints-*`. Explicit `resume` checks the source `run-binding.json` against the model, data, recipe and label encoding. A finished run can explicitly extend `maxSteps` with the same recipe. `steps` and `history` cover only this attempt (`startStep` names the resume point). |
| explicit extension, rewind or import | isolated | The effective step count can come from the default, `hyper.steps` or `trainBudget.maxSteps`. Extending a finished run writes to an `extension-*` subdirectory. The first additional update uses the longer schedule at the completed step, retaining optimizer state. Repeat the request with the original checkpoint and larger budget to resume the latest committed extension step. Selecting an earlier step when later steps exist, or importing from another run directory, uses a separate `resume-*` directory. The original schedule and checkpoints remain available. |
| checkpoint integrity and publication | validated | The worker checks the weight index, shards and tensor values before continuing or reusing a run. Continued training also requires optimizer and scheduler state. Invalid checkpoints fail with `BACKEND_BAD_CHECKPOINT`. The worker saves and validates the model in a temporary directory before publishing it. Use the returned `handle.adapterDir`. Later publications use new directories, so keep space for each copy and remove old copies only after retiring their handles. |
| cancellation | measured, destructive | `SIGKILL` to the worker. In-flight work is lost; only written checkpoints survive |
| memory bound (`maxMemoryMb`) | measured | `RLIMIT_AS` on the worker. Exceeding it terminates the process (`BACKEND_MEMORY_LIMIT`). A bound below the framework's own footprint fails at import, not mid-step — it is a cap, not a guarantee that a given job fits |
| CPU-seconds bound (`maxCpuSeconds`), thread pin | measured | `RLIMIT_CPU` and thread env pinning on the worker |
| step / wall-clock budget | measured, cooperative | checked between steps by a `Trainer` callback, never mid-kernel. The job's remaining `maxWallClockMs` is a hard limit: the worker stops at a step boundary, saves a checkpoint and fails as `budget_exceeded` (`BACKEND_TIME_BUDGET`). The worker is only killed on wall clock (`BACKEND_TIMEOUT`) when `maxSeconds` or a job wall-clock limit is set, after a 120 s grace period. A run whose checkpoint already reached `maxSteps` is not trained again (`stopReason: already_complete`) |
| token budget | measured | counted when a micro-batch trains, not when the loader prefetches it. `trainBudget.maxTokens` stops gracefully before the batch that would cross it and counts tokens already in a resumed checkpoint (`runTokensSeen`); the job's remaining `budget.maxTokens` is a hard cap (`BACKEND_TOKEN_BUDGET`), and an attempt that stops without a result is charged the tokens it committed |
| divergence (non-finite loss or weights) | measured | the worker prints strict JSON with paths in `nonFinite`. A diverged run fails as `BACKEND_NONFINITE` and the attempt's committed tokens are charged. A campaign records such a candidate as `trial_failed` and continues. An unparsable or missing result line is `BACKEND_BAD_RESULT` |
| export of an `hf-peft` adapter | measured | `exportModel()` now embeds the directory a pointer checkpoint references (`weights/<role>-weights/`, extension-filtered, depth-bounded, 512 MB cap) and hashes every embedded file into the manifest, so the bundle carries the adapter bytes. The *base* model is still referenced by `modelId`, not copied: a consumer needs the same local base model (`test/export.test.mjs`) |
| `fingerprint(handle)` (same contract as `builtin-js`) | measured | synchronous sha256 over the sorted weight/config files of the model and adapter dirs plus `modelId` and `mode`. Path-independent: moving a checkpoint dir keeps the digest, changing one weight byte changes it (`test/train-hf-peft.test.mjs`, runs without Python) |
| `train()` with in-memory `examples` (same parameter shape as `builtin-js`) | measured | the records are materialized under the run's `outDir` as `train-examples.jsonl` or, for explicit resume, `train-examples-<digest>.jsonl`. `examplesFile` still works. Verified by `scripts/g12-contract-verify.mjs` (8 real CPU steps, non-zero `parameterL2Delta`) |
| `tmf train` job orchestration with `hf-peft` | measured | the tokenizer-ownership change landed: `capabilities.ownsTokenizer` plus `prepareDataset()` lets the job hand raw text to the Python worker instead of builtin token ids, so `train` -> `status` -> `evaluate` -> `export` all run on `hf-peft` from the CLI (`docs/reports/g12d-cli-e2e-evidence.json`) |
| operator cancel from the CLI (`Ctrl-C` / `SIGTERM`) | measured, cooperative at job-step granularity | `tmf train` installs SIGINT/SIGTERM handlers that abort the job's `AbortSignal`; the job finishes writing durable state, prints the completed steps and the exact `--resume-cancelled` command, and exits **130**. The signal is observed between job steps (and between training steps via the budget callback), so the step in flight is abandoned, not suspended. A second signal exits immediately and says so. Measured on jobs `g12d-cancel4` / `g12d-cancel5` (`docs/reports/g12d-cancel-resume-evidence.json`) |
| resume after cancel (`tmf train --resume-cancelled`) | measured, job-step granular | re-runs only the job steps that have no durable receipt. `g12d-cancel4` cancelled after `data`,`base` then resumed `train`,`finalize` to `succeeded` in 15s against ~40s for the same config cold. It is **not** training-step resume: a cancelled `train` step restarts from the last trainer checkpoint, and on this fixture 240 LoRA steps take 0.883s of wall clock while Python startup and model load dominate, so there is no practical window to land a signal inside the step loop |
| forced/immediate abort of a running job | **not supported** | cancellation is cooperative at the orchestration level. The CLI does `SIGKILL` the Python worker, but there is no guarantee of bounded-latency abort for an arbitrary backend step, and no rollback of partial writes beyond the durable step receipts |
| CUDA execution | **unverified** | the code path exists and `devices` reports `cuda` when torch sees it; this project has only exercised CPU |
| bf16 / 4-bit (nf4) precision | **unverified** | `model.hf.dtype: "bfloat16"` loads the model in bfloat16 (and turns on bf16 mixed precision when training on CUDA); `model.hf.loadIn4Bit` (`quantType: "nf4"`) needs `TMF_DEVICE=cuda` and bitsandbytes. Both validate and are advertised in `capabilities.precision`, but only float32 (the default) is exercised here |
| fp16 precision | **not supported** | `model.hf.dtype` accepts `float32` or `bfloat16` |
| filesystem / network isolation | **not supported** | `isolation: "process-rlimit"` bounds resources, it is not a sandbox |
| multi-GPU, distributed, or hosted training | **not supported** | out of scope: no paid compute, no egress |

Verify the claim rather than trusting the table. The `scripts/` named in
this table are in the source checkout, not in the npm package; run them from
a clone of the repository:

```bash
.tmf-venv/bin/python scripts/make-tiny-hf-fixture.py .tmf-run/fixtures/tiny-llama .tmf-run/fixtures/synth.jsonl
TMF_PYTHON=$PWD/.tmf-venv/bin/python node scripts/hf-peft-e2e.mjs
```

The fixture is a randomly initialised 2-layer model with a word-level
tokenizer and synthetic data: no downloads, no accounts, no paid compute.
When the Python stack is available, `test/train-hf-peft.test.mjs` builds a
missing fixture locally before running real backend tests. If the Python
dependencies are unavailable, those tests skip with the concrete reason
instead of asserting against a mock. The normal-path test memory budget is
65536 MiB of virtual address space to allow CUDA-enabled PyTorch to import;
the 64 MiB failure-path test remains deliberately constrained.

Ask for a mode a backend does not support and the job fails fast with
`backend "<id>" does not support mode "<mode>"` (`src/jobs/train.mjs`), so a
typo costs you a second, not an afternoon.

To switch a project to a full fine-tune, change one field:

```json
{ "mode": "full-finetune" }
```

Then re-run `tmf config validate` and `tmf train`. Two consequences worth
knowing before you do:

- The deliverable is a whole model (`model/tuned.json`), not a small adapter,
  so exports are larger and no longer compose with a separately shipped base.
- `tmf evaluate` scores the tuned checkpoint instead of base+adapter; the
  baseline comparison in the report is still the untouched base checkpoint, so
  the gate still answers "did training help?".

## 11. Exporting against a report you already reviewed

By default `tmf export` re-evaluates, because an export is gated on evaluation.
When a human has already read a report and signed off on the numbers, pin the
bundle to *that* report instead of to a fresh run:

```
$ tmf export --job <jobId> --report .tmf-run/<jobId>/eval-report.json
```

Both arguments matter. Reports live under `<runRoot>/<jobId>/`, and `runRoot`
defaults to `.tmf-run` (`src/config.mjs`), not `runs/`. Pass `--job` as well:
without it the job id falls back to `train-<project>` (the config's `project`),
and export fails with `no durable job state for "train-<project>"` (`JOB_NOT_FOUND`)
before it ever reads your report. Note also that `tmf evaluate` exits 1 when the gates fail, yet it
still writes `eval-report.json` — a report on disk is evidence of a scored
run, not proof that it passed.

The supplied report has to prove it is the same file that was produced
(`assertReportIntegrity`, `src/jobs/evaluate.mjs`). Export refuses it otherwise:

| situation | error |
| --- | --- |
| not a JSON object | `eval report must be an object` |
| wrong/absent `format` | `eval report format mismatch: expected <format>, got <got>` |
| no `reportDigest` | `eval report is missing reportDigest` |
| contents edited after the fact | `eval report digest mismatch: file claims <a>, contents hash to <b>` |
| report belongs to another run | `eval report belongs to job <other>, not <jobId>` |

That last check is the one that matters in practice: it stops a bundle from
claiming the metrics of a different, better job. Editing a single number in the
report file — even a comment-like string — breaks the digest, so an accidental
or careless edit is caught.

The digest is an integrity check, **not a signature**: anyone who can write the
report can also recompute `reportDigest`. Export therefore re-applies the
project's gates to the report's metrics and refuses a report whose verdict
says "passed" while its metrics do not pass (`verdict_mismatch`). Gate metrics
must be finite numbers. Sample floors require non-negative safe integer counts.
An ordinary failed evaluation returns `failed` with or without `--report`. Edited
*metrics* with a recomputed digest are not detectable from the file alone; if
that is in your threat model, keep reports where only the evaluator can write
them, or re-evaluate at export (omit `--report`).

Programmatically the same path is `exportModel({ evalReport })`; passing
`evaluateIfMissing: false` with no report is an error rather than a silent
re-evaluation (`src/api.mjs`).

## 12. Rolling back

Nothing here mutates a previous run. Every job owns an immutable directory
`<runRoot>/<jobId>/` holding its `model/`, its `eval-report.json`, its job
state and its audit events, and `tmf export` writes into
`<runRoot>/<jobId>/export/` unless you pass `--out`. Rolling back is therefore
re-pointing at an older job, not undoing a newer one.

1. Find the job you want to go back to and confirm it is actually finished:

   ```
   $ tmf status <oldJobId>
   ```

2. Re-export it from its own reviewed report, so the bundle you ship is byte-
   for-byte justified by the evaluation you trust:

   ```
   $ tmf export --job <oldJobId> --report .tmf-run/<oldJobId>/eval-report.json --out dist/rollback
   ```

   The digest and `lineage.jobId` checks from section 11 are what make this
   safe: if you accidentally hand it the newer run's report, export fails
   instead of producing a mislabelled bundle.

3. Point the consumer at the rolled-back bundle. For the OpenClaw / Hermes
   integrations that means the bundle path in the host config — see
   [docs/integration.md](./integration.md); no state inside the toolkit needs
   to be rewound.

To abandon a bad run rather than roll back to a good one, leave its directory
in place and stop referencing it. Deleting `<runRoot>/<jobId>/` is allowed but
destroys the audit trail for that job, and any bundle already exported from it
keeps its own copy of the report, so deletion is not a recall.

## Troubleshooting

| Symptom | What it means |
| --- | --- |
| `tmf doctor` exits 1 with `node-version` | Node is older than 20; upgrade. |
| `tmf doctor` exits 1 with `trainer-backend` | No backend is usable here; `tmf backends` shows why. |
| `tmf init` exits 1 | A config already exists; edit it or pick another directory. |
| `tmf config validate` lists dataset problems | A `data.datasets[].path` file is missing — `tmf synth` regenerates the corpus — or a dataset key, `format` or `classification` is not one of the allowed values. |
| `tmf status <id>` exits 1 | No job with that id in this project directory. |
| Exit code 2 from any command | Usage error (unknown command or flag, or `--no-resume` on a job id that already has state); `tmf help` lists the surface. |

## What is *not* in scope here

Private company data, paid training runs, publishing and production changes are
each separately authorized operations. This tutorial stays entirely on
self-generated synthetic data and local CPU training.
