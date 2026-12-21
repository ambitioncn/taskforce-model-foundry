# Portable continuation (opt-in)

Use a recurring scheduler with one dedicated local directory per approved run.
This library does not install jobs, change campaign defaults or contact providers.
Use the same immutable policy on each invocation, including an absolute deadline
(not Date.now() plus an allowance). Changing policy requires a separate reviewed
run; never reset the directory to retry or replenish a budget.

```js
import { continuation, renderContinuationGate } from 'taskforce-model-foundry/continuation';

const run = continuation(stateDir, {
  project: projectId, model: approvedModel, notifier: notifierJobId,
  deadlineMs: approvedEndEpochMs, computeMs: approvedComputeMs,
  batchMs: 1200000, maxSteps: 12, receiptMs: 900000,
  phases: [
    { name: 'validate', reserveMs: 0 },
    { name: 'prepare', reserveMs: 0 },
    { name: 'train', reserveMs: 7200000 },
    { name: 'evaluate', reserveMs: 3600000 },
    { name: 'accept', reserveMs: 0 },
  ],
});
await run.init(); // idempotent; also returns current state
const triggerBody = renderContinuationGate(run.file); // for the outer job only
```

Use a private, trusted directory. In each job normalize **its own live** scheduler
record to {id, enabled, model, fallbacks, delivery}. Require explicit empty
fallbacks. Never synthesize a record from policy. In the recurring notifier:

```js
const { status, challenge, notices } = await run.init();
if (status === 'active' && challenge && !challenge.confirmed && Date.now() < challenge.until) {
  await run.attest(challenge.nonce, ownLiveNotifierRecord);
}
for (const notice of notices) await deliverOnce(run.file, notice.revision, notice);
```

Only the named enabled notifier with announce/owner delivery can attest.
The nonce is single-use per reservation. The outer tick consumes confirmation
before dispatch. This is cooperative coordination, not authentication or
proof of delivery. Poll independently even after a stop. Persist your delivery
cursor after acknowledgement; use run identity + revision for idempotency.
Both blocked and complete runs reject attestations. Continue delivering their
outstanding notices. Routine CPU work and waiting polls generate no notices.
Retry after a lock conflict. Never bypass the lock.

In the recurring outer job:

```js
await run.tick(ownLiveOuterRecord, async context => {
  const handler = handlers.get(context.phase);
  if (context.reconcileOnly) return handler.inspect(context.requestId);
  return handler.start(context);
});
```

Handlers are trusted project code. Return {status:'passed'} for verified phases,
optionally milestone:true; final success also requires accepted:true from
independent acceptance checks. A worker exit alone is insufficient.
Return {status:'waiting',delayMs:30000,started:true} for an observed start,
then omit started on polls. Other results block with an optional reason.
Blocked states need operator review. If a handler throws or dies, retry the tick:
the durable requestId stays reserved and reconcileOnly is true. Inspect durable
receipts; **never redispatch an uncertain request**. Block if inconclusive.

`computeMs` is a conservative per-run reservation pool. Each nonzero
`reserveMs` requires a fresh confirmation and is charged in full, once.
Zero means CPU-only. If the batch or confirmation expires before dispatch,
the tick releases its own unused reservation and yields. An earlier request
keeps its ID and charge and can only be inspected, even after a crash.

`batchEndMs` limits when the next call can start. Results returned at or
after the absolute `deadlineMs` block the run, including final acceptance
and reconciliation results. The request ID remains available for inspection.
Handlers must bound their own work. Enforce `reservedMs` and `deadlineMs`
independently in the worker supervisor. Verify global budgets, input seals,
service uniqueness and live authorization before starting anything. Keep
monitoring real workers even if the outer deadline expires. No callback
can be forcibly stopped by this SDK.

## Separate preparation and training workers

For a monitored HF phase use, for example,
`{ name: 'train', reserveMs: 7200000, training: { maxSteps: 400, stallMs: 900000 } }`.
The scheduler calls `run.tick(job, step, { prepareOnly: true })` during CPU preparation.
A passed preparation advances to the next due phase; this mode may request
attestation but **never** dispatches or reconciles a reserved phase. Route that
phase to a separate authorized `run.tick(job, step)`, not another CPU-only batch.
Check live authorization and enforce the timeout in the service. For a five-minute
scheduler set `renderContinuationGate(run.file, { recoveryMs: 300000 })`.
NO_PROGRESS means inspect state, not retry. Deliver new notices by revision.

Inside the service, before spawning, import `trainingWorkerEnv` from
`taskforce-model-foundry/continuation` and call:

```js
const env = await trainingWorkerEnv({
  env: approvedWorkerEnvironment, loadIn4Bit: config.model.hf.loadIn4Bit,
});
// Supply env to the worker, without a shell. Set any other reviewed service
// variables explicitly; do not merge an unrelated scheduler environment.
```

Only PATH, TMF_PYTHON, TMF_DEVICE, CUDA_VISIBLE_DEVICES, TMF_CUDA_MEMORY_FRACTION
and TMF_HF_MAX_MEMORY_MB are forwarded. Set TMF_DEVICE=cuda explicitly for
4-bit. The helper probes PyTorch with that interpreter and device visibility;
it does not grant permission, reserve a GPU or test model fit.

For monitored phases return `{ status: 'waiting', delayMs, attemptId, progress }`
from the handler. Read progress from the current run's model/train-progress.json;
obtain attemptId independently from its trusted HF train spec, not the progress
file. Use null progress while loading. A positive advancing step, not process
liveness, a heartbeat or started:true, triggers the started notice. Stale or
regressing evidence blocks. The first overdue handoff and first stalled training
step each produce one notice per phase (handoff-stalled and stalled); neither
releases the reservation or authorizes another submission. A stall before step
one may indicate slow model loading. A verified training success requires
`{ status: 'passed', requestId, terminal: 'succeeded' }` from the trusted adapter
after checking the actual worker outcome and artifacts; still require separate
objective acceptance. Never infer success from the last step alone.
