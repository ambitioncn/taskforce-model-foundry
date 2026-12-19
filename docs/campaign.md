# Bounded autonomous campaigns

Foundry can advance an explicit candidate list **or create new hyperparameter
candidates** inside a preapproved search space, without an agent harness or an
active chat session. The campaign controller uses the core API, durable job
receipts and an independent background worker. It chooses the next proposal
from completed evaluation scores; it cannot generate new datasets, change the
base model or quality gates, export, publish or claim business acceptance.

## Manifest

An hf-peft campaign freezes the label encoding used for training and scoring.
If an upgrade changes that encoding, use a new campaign id. Earlier trials
may have measured loss on a different set of tokens.

Write a `campaign.json` beside all candidate configs and their datasets. An
explicit-candidate campaign looks like this:

```json
{
  "format": "tmf-campaign-v1",
  "id": "ticket-pilot-r1",
  "candidates": [
    { "id": "small-lr", "configFile": "candidate-small-lr.json" },
    { "id": "larger-lr", "configFile": "candidate-larger-lr.json" }
  ],
  "budget": {
    "maxTrials": 2,
    "maxTotalTrainSteps": 400,
    "deadlineAt": "2026-12-01T00:00:00Z"
  },
  "policy": {
    "stopOnTechnicalPass": true,
    "rankMetric": "tuned.holdout.loss",
    "direction": "min"
  }
}
```

Each candidate is a normal Foundry config and must explicitly declare
`eval.gates`; the built-in default gates and the `demo_*` gates `tmf init`
writes are both rejected. Candidates must have the same
project, backend, mode, model, dataset definitions and bytes, and technical
and external-quality contracts. Hyperparameters and seed may differ. Before
execution the controller fingerprints the manifest, configs and datasets; any
post-hoc edit makes replay fail instead of silently changing the experiment.
`maxTotalTrainSteps` charges each attempted candidate the optimizer steps it
will actually train (`trainBudget.maxSteps` when set, otherwise `hyper.steps`);
an unbounded or implicit default step count is refused. A candidate that
exceeds its own job budget (`budget.maxTokens`, `maxWallClockMs`) is recorded as
`trial_budget_exceeded` with its steps charged, and the campaign continues with
the next candidate; only the campaign's own limits end the campaign. A
candidate whose training diverges (a non-finite loss or parameter
displacement, `BACKEND_NONFINITE`, for example from too high a learning rate)
is recorded as `trial_failed` with its reason and its steps charged, and the
campaign likewise continues. Any other training or evaluation error is
operational: the campaign stops as `failed` (or stays resumable when the
trial's job is locked by another runner). The UTC deadline prevents starting another candidate after it;
active training/evaluation is not forcibly killed by that deadline, so each
candidate must also set its own resource/time budgets. A candidate whose
training already finished before an interruption is still evaluated and
recorded after the deadline; one with partial training is recorded as
`skipped_deadline` with its declared steps charged. Each trial trains,
evaluates and is judged on the configs and datasets hashed at submission: they
are re-verified before training, before evaluation and before the decision.
A trial's technical report is written to
`<runRoot>/<jobId>/campaign-eval-report.json` (the trial's `reportFile`), not
to the `eval-report.json` that `tmf evaluate` writes, so an operator's own
evaluation of the same job (for example with a gates override) neither
replaces nor fails the campaign's frozen-gate judgement.

## Create new candidates

Replace `candidates` with `proposal` to let Foundry generate new configs:

```json
{
  "format": "tmf-campaign-v1",
  "id": "ticket-search-r1",
  "proposal": {
    "baseConfigFile": "base.json",
    "strategy": "best-neighbor",
    "parameters": [
      { "path": "hyper.lr", "values": [0.0001, 0.0003, 0.001] },
      { "path": "hyper.batchSize", "values": [2, 4, 8] }
    ]
  },
  "budget": {
    "maxTrials": 4,
    "maxTotalTrainSteps": 800,
    "deadlineAt": "2026-12-01T00:00:00Z"
  },
  "policy": {
    "stopOnTechnicalPass": false,
    "rankMetric": "tuned.holdout.loss",
    "direction": "min"
  }
}
```

The base config must include its own value for every search parameter and
predeclare `eval.gates`. The first trial uses those base values. Later trials
move to an untried neighboring point around the best measured candidate;
ties are deterministic. The search is bounded to at most four numeric
hyperparameter dimensions and 64 combinations. Supported paths are
`hyper.lr`, `hyper.batchSize`, `hyper.weightDecay`, `hyper.clipNorm`,
`hyper.warmupRatio`, `hyper.minLrRatio`, `hyper.lora.rank`, and
`hyper.lora.alpha`; `hyper.steps`, data, model and gate paths are forbidden.
Generated configs are saved next to the base config as
`<base>+<campaign id>+<candidate id>.json` (for example
`base+proposal-run+p-0.json`), so their relative `runRoot` and dataset paths
resolve exactly as the base config's do. They are kept as the campaign's
record (the trial and decision point at them) and are not cleaned up; exclude
the pattern from version control if the config directory is tracked. The trial record and the decision
name that file as `configFile`, with the parent proposal, selected values and
evaluation digest; pass it to `tmf status`, `tmf evaluate` or `tmf export`
together with the trial's `jobId`. Editing the base config, generated config or datasets after
submission is rejected rather than silently changing the search.

For a **failure-driven loop**, set `strategy` to `reflective` instead. After
each failed technical evaluation, Foundry saves a structured reflection in
the trial receipt: immutable report digest, failed gates and their
actual/threshold/sample counts, normalized gate shortfall, prior comparison,
a testable hypothesis, and the exact next configuration changes. The first
failure tests a distant contrast (possibly changing several parameters), not
merely a neighbor. If gate shortfall improves it may extrapolate to a farther
permitted point; if not, it pivots to a different untried combination. The
frozen rank metric breaks ties, but a better proxy score cannot override worse
gate failures. Missing metrics or insufficient holdout samples stop proposal
search with `skipped_unactionable_evidence`; they do not trigger speculative
training. When the approved space or budget is exhausted, the loop stops and
reports failure. Every choice remains reproducible from the frozen manifest
and recorded reports.

This built-in reflection is an evidence-driven **bounded experiment heuristic**,
not an LLM generating arbitrary training recipes or a causal diagnosis. It
cannot invent data, a new base model, new gate thresholds, extra training
steps, or unapproved intervention types. Those need a separately reviewed
campaign contract. Operational failures such as a crashed training worker
remain terminal for this campaign rather than being mislabeled as a quality
failure and retried blindly.

### Continue after an external quality failure

To include domain quality in the loop, freeze `eval.externalQuality` in every
candidate config **before training**, then add a local runner to the manifest:

```json
"qualityRunner": { "moduleFile": "quality-runner.mjs" }
```

The module exports `async runQuality(context)` and writes a sealed
`tmf.external-quality/v1` report to `context.reportFile`. Its context includes
the frozen contract, job ID, technical report, checkpoint digest, config path,
run root and cancellation signal. The module SHA-256 must match the frozen
`eval.externalQuality.scorerSha256`; replay rejects edits. It is operator-supplied
trusted local code, not a Foundry-supplied judge. The project scorer must
retain raw outputs and enforce any domain-specific GPU/time budget.

After a technical pass, Foundry validates the quality report against the
frozen suite, scorer, checkpoint and technical report, then applies the frozen
external gates. A quality gate failure becomes `quality_failed` with an
evidence-linked reflection; `reflective` can select another candidate only
within the approved search grid and remaining step/deadline budget. With a
quality runner, `stopOnTechnicalPass` means stop after **all required gates**
pass. Invalid or missing evidence is an operational failure, not permission
to retry training. Existing campaigns without a quality runner retain their
technical-only behavior. No automatic export or deployment occurs.

With a quality runner, `policy.rankMetric` and `policy.direction` refer to the
**quality report's** metrics (for example `"rankMetric": "quality.passRate",
"direction": "max"`): among candidates that pass every gate, the one with the
best domain-quality score is selected. A trial without quality evidence has no
score. The campaign result reports `technicalOnly: false`.

`context.reportFile` is a staging path. Foundry verifies the evidence written
there and only then moves it to `<runRoot>/<jobId>/quality-report.json`. A
worker killed mid-write therefore leaves no partial final report: the resumed
trial discards the staging file and runs the scorer again. Evidence that fails
verification is kept at the staging path for diagnosis and never becomes the
final report.

## Run without a harness

```bash
tmf campaign start --plan campaign.json --json
tmf campaign status --plan campaign.json --json
tmf campaign cancel --plan campaign.json
tmf campaign start --plan campaign.json --resume-cancelled
```

`start` is idempotent. It prefers a transient user systemd unit on Linux,
falling back to a detached process where systemd is unavailable. The worker
persists a campaign state, audit log, per-candidate job states and evaluation
reports. If the worker exits unexpectedly, or is stopped by the system (a
unit stop, logout or shutdown sends SIGTERM), `status` reports `interrupted`;
run `start` again to continue from completed step receipts. Only `tmf campaign
cancel` (or SIGINT) is an operator cancel, which needs `--resume-cancelled`.
The first `start` records `TMF_DEVICE` (default `cpu`) and `TMF_PYTHON`
(default `python3`). A command name is resolved on the caller's `PATH` and
the worker uses that absolute path, including the virtual environment's
directory. Switching virtual environments can therefore change the interpreter.
For an older record containing a bare command, the first restart must use
the same command and pins its resolved path. Later starts with a different
device or interpreter fail with `JOB_INPUT_CHANGED` (exit 2).
Use the same values, or a new campaign id.
(Campaigns started before this was recorded are pinned at their next start.)
For a supervised foreground run use `tmf campaign run --plan campaign.json`,
which uses the current shell's environment.
The direct fallback is not guaranteed to survive a host's cgroup shutdown;
use a service manager for that durability requirement. A failed campaign is
terminal and requires a new campaign id after the underlying issue is fixed.

A campaign decision of `technical_passed` only means its predeclared technical
gates passed. If the configs require external-quality evidence, the decision is
`awaiting_external_quality`. Neither is a business acceptance verdict.
No candidate is automatically exported. Review the reports, supply any
predeclared external-quality evidence, then use the normal gated export path.

Harnesses may call `tmf_campaign_start`, `tmf_campaign_status` and
`tmf_campaign_cancel` through the optional adapter. The campaign continues in
the Foundry worker; an agent harness is not its scheduler or source of truth.
