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
