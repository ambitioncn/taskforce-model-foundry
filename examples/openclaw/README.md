# OpenClaw Foundry continuation helpers

These read-only examples support two separate responsibilities:

- `foundry_terminal_observe.py` scans durable training/evaluation receipts
  under a Foundry run root and, optionally, an external quality runner's
  `started_at`, `finished_at`, and per-suite `rc` files. It prints one JSON
  terminal event per receipt with a stable `key`. Use it in an owner-routed,
  deduplicating OpenClaw automation condition trigger, and seed the trigger
  with already-seen keys so installing it does not replay old alerts. A
  `succeeded` **generation** event is not a passing quality gate.
- `review_ledger_state.py` validates an append-only review ledger against one
  group of rows in an approved JSONL dataset. It exposes a bounded
  progress/completion gate for a separate CPU-only continuation. A
  notification watcher does not execute that continuation.

Both programs take paths as explicit arguments; neither starts training or
sends messages. Keep model/data paths, account routing, and automation state
in the operator's private configuration, not in a published repository.

Example observation commands:

```bash
python3 foundry_terminal_observe.py \
  --run-root /path/to/foundry-run-root \
  --quality-root /path/to/quality-runs \
  --expected-quality-suites 4 \
  --quality-unit-template 'my-quality-{name}.service'

python3 review_ledger_state.py \
  --dataset /path/to/approved-train.jsonl \
  --ledger /path/to/review-ledger.jsonl \
  --decision /path/to/final-decision.md \
  --group <task-type> --expected-count <rows-in-group>
```

Quality-run conventions:

- Run directories match `--quality-glob` (default `quality-*`). Each has a
  `started_at`, a `finished_at` once the runner ends, and one subdirectory per
  suite with its own `started_at` and an `rc` exit-code file.
- A finished run **succeeds** only when every started suite wrote `rc` `0` and,
  if `--expected-quality-suites` is given, exactly that many suites ran.
- A run without `finished_at` is reported **interrupted** only when
  `--quality-unit-template` is given, the run is older than
  `--stale-after-seconds`, and `systemctl --user is-active` reports the unit as
  inactive or failed. Without a template, or when the unit state cannot be
  determined, the run is treated as still running.

Unreadable or half-written receipts are skipped with a warning on stderr so
they never hide other jobs' events. Receipts older than `--max-age-days`
(default 30) are ignored to bound stale churn. Verify the first quiet check
and one real terminal delivery before relying on alerts. Use an OpenClaw
delivery route to the job's owner, and explicitly say that the GPU job
**stopped**, whether another job will start, and whether the overall
acceptance contract passed.

## Durable outer continuation (separate from terminal notifications)

`outer-continuation-gate.mjs` exports `renderContinuationGate(statePath,
{ recoveryMs })`. Call it with your private absolute controller-state path and
install the returned JavaScript body as a recurring OpenClaw condition trigger
(e.g. every five minutes). It uses the condition runtime's `exec` and `trigger`
bindings; paths are shell-quoted and then JSON-encoded, not pasted as code.
It does not install or change a scheduler. Verify your runtime supports these
bindings and commits returned trigger state **only after payload success**.
Do not silently depend on an unsupported `next_check` action or on a one-shot
job surviving completion. Use one durable controller, not duplicate watchers.

A synthetic state document (keep actual state outside the repository):

```json
{"revision":1,"status":"active","phase":"preflight","nextDueAt":"2030-01-01T00:00:00Z"}
```

Active, due revisions fire; future due times and unchanged revisions stay quiet
without inference. After one hour an unchanged active revision fires for recovery
(configurable). If a payload fails, leave the previous trigger state uncommitted
so the next tick retries. Missing/malformed state throws rather than hiding an
error. Blocked/complete states are quiet. Test actual scheduler retry semantics
and one owner-routed terminal delivery before relying on the installation.

The payload must do **one bounded phase**, then atomically persist revision + 1,
phase, status, nextDueAt and durable evidence/job IDs before returning success.
Verify existing effects before retrying; a trigger cursor is not an exactly-once
launch guarantee. Reconcile live worker identity and receipts to avoid duplicate
GPU submissions. Bound phase/global budgets and deadlines, enforce approval/data
and frozen acceptance gates before each launch, and stop resources on failure.
Persist immutable launch contracts and use approved checkpoints/data only.

A successful worker or exhausted candidate search completes a **phase**, not the
overall objective. Keep status active while authorized next phases remain. Mark
blocked only with a concrete dependency and resume condition, after checking
other authorized routes; notify once. Mark complete only when the entire frozen
acceptance contract passes. Keep terminal notifications separate from execution.
On no material change, retain revision and use `no_change`/`NO_REPLY`.

Run the fixture-only gate tests (no scheduler, GPU, or private files required):

```bash
node examples/openclaw/outer-continuation-gate.test.mjs
```
