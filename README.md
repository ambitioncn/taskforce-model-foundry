# taskforce-model-foundry

An independent model customization engine with optional OpenClaw and Hermes
adapters: it generates or ingests a corpus, runs **real** post-training (weights
actually move), evaluates the result on an independent holdout split, and
refuses to call a regression an improvement.

- Node.js 20+, **zero runtime dependencies**
- Real training, not a simulation: every job reports its parameter L2 delta
- Durable, resumable, audited jobs — state is re-read from disk, not memory
- Gate-guarded evaluation: `assertDeliverable()` throws on a failed gate
- No private data and no network needed to try it out
- No agent harness is required for the CLI or programmatic API

## Quickstart

```bash
git clone https://github.com/ambitioncn/taskforce-model-foundry.git
cd taskforce-model-foundry
node bin/tmf.mjs --version
node bin/tmf.mjs init -C /tmp/my-foundry
node bin/tmf.mjs train -C /tmp/my-foundry --job first
node bin/tmf.mjs status first -C /tmp/my-foundry
```

Versioned releases are available on GitHub and npm. The built-in CPU backend
needs no npm dependencies; HF/PEFT requires a separate Python environment.

See the full walkthrough in **[docs/tutorial.md](docs/tutorial.md)**, the host-side
contract in **[docs/integration.md](docs/integration.md)**, or watch the
whole chain run end to end:

```bash
# from an install (the script ships in the tarball)
bash node_modules/taskforce-model-foundry/scripts/e2e-demo.sh

# from a source checkout
npm run demo              # bash scripts/e2e-demo.sh
```

The demo writes to a temporary workdir and removes it again, so it is safe to
run against an installed copy.

## Programmatic API

```js
import { doctor, synthesize, train, status } from 'taskforce-model-foundry/api';
```

The CLI is a thin wrapper over this API, so embedders get identical behaviour
without shelling out. Lower-level building blocks are exported under the stable
namespaces `data`, `synth`, `jobs`, `trainJob`, `evalJob`, `gates`, `backends`.
Harnesses can consume the typed, host-neutral operation contract from
`taskforce-model-foundry/operations`; OpenClaw and Hermes are optional adapters.

For opt-in multi-phase scheduling, see [Portable continuation](docs/continuation.md).

## Autonomous, bounded campaigns

The optional [campaign controller](docs/campaign.md) runs a preapproved list of
candidate configs or creates new candidates within an approved hyperparameter
search space, then performs train → independent evaluate → fixed-rule decision.
An optional `reflective` strategy records each failed gate, compares prior
evidence and proposes a bounded contrasting, extrapolated or pivoted trial
rather than only searching adjacent grid points.
It persists each step, deduplicates background starts and resumes after a
worker interruption. The controller requires no agent harness. It never
creates new data, changes quality gates or auto-exports a model.

The harness-neutral [agent skill](skills/taskforce-model-foundry/SKILL.md)
documents the operational workflow. Its completion rule distinguishes a
successful job or diagnostic from acceptance of the overall multi-phase model
objective; unfinished work must be continued or reported as blocked.

## CLI surface

| Command | Purpose |
| --- | --- |
| `tmf doctor` | Check environment, backends and config (`--json` for CI) |
| `tmf init` | Write a starter `tmf.config.json` plus synthetic data |
| `tmf config validate` | Report *every* config problem with its field path |
| `tmf backends` | List trainer backends and their availability |
| `tmf synth` | Generate a synthetic corpus |
| `tmf train` | Run a real post-training job (resumable, cancellable with `Ctrl-C`) |
| `tmf status <jobId>` | Durable job state and recent audit events |
| `tmf evaluate --job <id>` | Independent baseline-vs-tuned evaluation on the holdout, gated (`--background` for a worker) |
| `tmf train-status` / `evaluate-status` / `train-cancel` | Follow or cancel a background worker by request ID |
| `tmf export --job <id>` | Package a deliverable bundle; refused unless the evaluation passed the project gates |
| `tmf campaign start/status/cancel --plan <file>` | Independent background campaign lifecycle |
| `tmf campaign run --plan <file>` | Supervised foreground campaign run |

Exit codes: `0` ok, `1` check/job failed, `2` usage error, `130` job cancelled
by an operator signal (durable state kept; the printed `--resume-cancelled`
command continues it).

Two trainer backends ship: `builtin-js` (pure JS, CPU, no extra deps) and
`hf-peft` (local transformers + PEFT subprocess, no downloads, no hosted API).
`hf-peft` train / checkpoint-reload / independent baseline-vs-tuned evaluation
/ generation are exercised for real on CPU against a random-init local fixture
(`scripts/make-tiny-hf-fixture.py` + `scripts/hf-peft-e2e.mjs`, in the
source checkout rather than the npm package); CUDA and
reduced precision are **not** verified here, and its per-worker RLIMIT bounds
are resource caps, not a sandbox. The capability table in
[docs/tutorial.md](docs/tutorial.md) marks each item measured, unverified or
not supported. `hf-peft` implements the same backend contract as `builtin-js`
(including `fingerprint()` and in-memory `examples`).

Tokenizer ownership is a backend capability, not a job assumption:
`capabilities.ownsTokenizer` plus `prepareDataset()` is the single place that
decides whether ids come from a vocabulary the job built from the data split
(`builtin-js`) or from the model's own tokenizer inside the Python worker
(`hf-peft`). Both the training job and the evaluation split loader go through
it, so `tmf train` is no longer builtin-only. Measured on CPU against the
random-init local fixture (`docs/reports/g12d-cli-e2e-evidence.json`):
`tmf train` succeeds (16 steps, loss 3.4277 -> 3.3744, parameter L2 delta
0.652, step checkpoints written), `tmf status` reports the durable state, and
`tmf evaluate` scores baseline and tuned in two independent processes (tuned
holdout loss 3.9% better).

Long jobs can use `tmf train --background --job <id>` and
`tmf evaluate --background --job <id>`; each returns a request ID for
`train-status` / `evaluate-status`. Training also supports `train-cancel` and
explicit `--retry` after an interruption or a worker that failed to launch (a
job the runner recorded as `failed` or `budget_exceeded` is terminal: `--retry`
exits 2 with `JOB_TERMINAL`, use a new job ID); `--resume-cancelled` resumes a
cancelled request as a new attempt. A job ID is bound to one training request:
changed config/device needs a new job ID. On Linux a user systemd unit
keeps the worker outside the calling CLI or Gateway process; a direct detached
fallback is reported as `restartDurable: false`. `TMF_BACKGROUND_LAUNCHER`
selects `systemd` (fail if it cannot start) or `direct`. A systemd unit does
not inherit the caller's environment: only `TMF_DEVICE`, `TMF_PYTHON`,
`TMF_HF_MAX_MEMORY_MB`, `TMF_CUDA_MEMORY_FRACTION`, `CUDA_VISIBLE_DEVICES`
and the Hugging Face cache location (`HF_HOME`, `HF_HUB_CACHE`,
`TRANSFORMERS_CACHE`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`; never tokens)
are passed to it. A relative `TMF_PYTHON`, `HF_HOME`, `HF_HUB_CACHE` or
`TRANSFORMERS_CACHE` path is resolved against the caller's directory for
either launcher, since a worker does not run there; request identity uses
`TMF_PYTHON` as written, so
use an absolute `TMF_PYTHON` when starting or retrying the same job from
different directories. `TMF_BACKGROUND_MEMORY_SWAP_MAX` (a systemd size such as `0`, `512M` or `2G`)
sets the unit's `MemorySwapMax`. The direct fallback inherits the full
environment and ignores the swap cap; an invalid cap fails the start. HF evaluation scores holdout,
generates predictions and scores validation in one model load per side.
For HF/PEFT training, `tmf train-status <job> <requestId> --json` includes
`progress.step`, `progress.maxSteps`, `progress.checkpointStep`, and
`progress.updatedAt` after the first step. The runner atomically writes
`<runRoot>/<jobId>/model/train-progress.json` after each step and checkpoint;
`train-status` ignores a sidecar older than the current attempt. Step progress
is an observation, **not** a resumable checkpoint: only completed
`checkpoint-<step>` directories are recoverable. During model loading, the
receipt may be `running` without `progress`. The final receipt retains the
last observed progress. Clients that need user notifications must watch
state transitions themselves; Foundry does not send chat messages.
The report records the actual evaluation device. See
[`docs/external-quality.md`](docs/external-quality.md) to require separate,
predeclared domain-quality gates before export.
`restartDurable: true` means isolated from a **Gateway process restart**, not
survival of a host reboot or power loss. Token caps are checked before a batch
trains, on both backends, and count only batches that actually trained:
`trainBudget.maxTokens` stops the run gracefully (`stopReason: max_tokens`,
adapter saved; a cap smaller than the first batch is an error, since no step
could run), while the job's `budget.maxTokens` is a hard cap that fails the
job (`budget_exceeded`) instead of training the batch that would cross it.
The builtin-js learning-rate schedule (warmup, then cosine decay to
`minLrRatio`) is sized from the step count. A run with no step count
(`trainBudget.maxSteps: null` and no `hyper.steps`, stopping on `maxTokens` or
`maxSeconds`) decays over its first epoch and then stays at the minimum rate,
with no warmup; set a step count when the schedule matters.
After a hard-killed attempt, tokens spent since the last durable training-step
receipt cannot be reconstructed and must not be reported as a verified
cumulative total. `hf-peft` takes its step count from `trainBudget.maxSteps`,
then `hyper.steps` (20 if neither is set), honours the job `seed`, trains
plain-text records on every position (rows whose prompt leaves no supervised
token are skipped and counted), and only kills its worker on wall clock when
`trainBudget.maxSeconds` is set. Across cancel and resume, `hf-peft` keeps its
token accounting: each checkpoint stores the tokens its weights were trained
on, so `trainBudget.maxTokens` bounds the whole run (`runTokensSeen`), and an
attempt that stops without a result is charged the tokens it committed (from
`train-progress.json`), so a resume never gets a fresh job token budget. This
holds even when the Node process itself was killed: an uncharged attempt's
progress is charged before the next attempt starts, and every charge is
persisted before it is marked done, so a crash can only over-charge. A job id
is run by one process at a time (`JOB_LOCKED`): the runner holds a lease
(`<runRoot>/<jobId>/run.lock`). On the same host the lease lives exactly as long
as its process (matched by pid and process start time, so a long synchronous
training phase is never taken over and a reused pid is not mistaken for the
owner); a lease from another host expires 30 seconds after its last heartbeat.
A run that loses its lease commits nothing further. No manual cleanup is
needed after a crash. The
job's remaining `maxWallClockMs` is passed to the worker as a hard limit (an
absolute deadline, so interpreter start-up counts against it): it
stops at a step boundary, keeps a checkpoint and fails the job as
`budget_exceeded`. Re-entering a run whose checkpoint already reached
`maxSteps` publishes that checkpoint (`stopReason: already_complete`) instead
of training past it.

Job budgets survive resumes: wall-clock time is cumulative across attempts,
and a resume may tighten but never raise or remove a limit recorded by an
earlier attempt. A background request whose worker dies before reporting
`running` becomes `interrupted` after a 60-second grace period, so it can be
retried explicitly instead of staying `queued`. A background training worker
stopped by the system (SIGTERM without `train-cancel`, e.g. a unit stop or
logout) is recorded as `interrupted`, and `--retry` continues it from its
completed step receipts; only `train-cancel` records an operator cancel.

Use `train-status` to read the current attempt. It combines the worker's
status with launch details from that attempt's `launch.json`. A late
launcher cannot return a running job to the queue, and an earlier attempt
cannot update the receipt or cancel a worker after a retry.

Cancel and resume are stated at the precision the evidence supports.
`Ctrl-C` or `SIGTERM` during `tmf train` aborts the job's `AbortSignal`: the
job stops between steps, persists `cancelled` with the steps it did finish,
prints the exact resume command and exits `130`; a second signal exits at once
and says the in-flight step is lost. `tmf train --resume-cancelled` then re-runs
only the steps without a durable receipt -- measured on job `g12d-cancel4`,
which cancelled after `data`,`base` and resumed `train`,`finalize` to
`succeeded` in 15s against ~40s cold
(`docs/reports/g12d-cancel-resume-evidence.json`). This is **job-step** resume,
not training-step resume: a cancelled `train` step restarts from the last
trainer checkpoint. Cancellation is **cooperative** -- the Python worker is
`SIGKILL`ed, but bounded-latency forced abort of an arbitrary backend step is
not offered, and there is no rollback beyond the step receipts.

Gate thresholds are project policy, declared under `eval.gates`, and the
built-in list is only the default. The defaults are a real quality bar
(absolute holdout loss and exact match included) that a short CPU demo run
cannot clear, so `tmf init` writes two **demo gates** instead (ids `demo_*`):
the tuned model must cut holdout loss by 20% without a validation regression.
That lets a first run go all the way to an exported bundle; `tmf doctor`
warns while they are in place, and a bundle judged by them says so in its
model card. Replace them with your own thresholds before real use. Declaring
`eval.gates` replaces the default list wholesale instead of merging it, because
a half-overridden gate set silently drops checks; an empty list, a duplicate
gate id, an unknown comparator and a `minSamples` without its `sampleMetric`
are all config errors reported by path. A project that narrows its gates is
stating, on the record, which quality bar its deliverable was actually held to.
Export enforces that bar: a report evaluated with ad hoc gates, for another
job, or for checkpoints that differ from the ones being packaged is refused
with `EXPORT_BLOCKED`. `hf-peft` reports written before weight-directory
digests were recorded must be re-evaluated before export.

`tmf doctor` grades an absent or unreadable config as a *warning* and still
exits `0`, so the environment and backend verdict survives a project that has
no config yet. Point it at the file with `--config <file>`, or use `tmf config
validate`, when CI must fail on a bad config.

## Scope and authority

Sensitive-data handling in the data pipeline is pattern-based: it redacts,
drops or fails on the formats its rules know (emails, phone numbers, card and
ID numbers, provider keys and tokens, `key=value` credentials, private-key
blocks, IP addresses). It is a safety net, not a guarantee: formats it has no
rule for pass through. Review and classify real data before training on it;
`classification: restricted` keeps a dataset out of training altogether.

Synthetic data and local CPU training are the default. Real private company
data, paid training runs, production changes and publishing are each separately
authorized operations and are never performed implicitly.

## Development

```bash
npm test                  # the full suite
```

The toolkit runs on Node.js 20+, but the test suite needs Node.js 22 (the
version CI uses): `npm test` passes a quoted glob that `node --test` expands
only from Node.js 21 on.

MIT licensed.

### Reverse learning (offline SDK)

[Reverse learning guide](docs/reverse-learning.md): derive evidence-backed
rules across works, test them blindly and return gated SFT/DPO candidates.
No training or external service is started by the engine.
