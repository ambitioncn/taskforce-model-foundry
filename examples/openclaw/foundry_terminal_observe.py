#!/usr/bin/env python3
"""Read-only terminal-state observer for Foundry jobs and external quality runs.

Prints a JSON list of terminal events, one per durable receipt, sorted by a
stable ``key`` that a deduplicating automation trigger can remember. Files
that cannot be read or parsed (for example a receipt caught mid-write) are
skipped with a warning on stderr; they never hide other jobs' events.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


TERMINAL = {"succeeded", "failed", "budget_exceeded", "cancelled", "canceled", "interrupted"}
RECEIPT_PATTERNS = (
    ("training", "*/background-training/*/status.json"),
    ("technical_evaluation", "*/plugin-evaluations/*/status.json"),
)


def warn(message):
    print(f"warning: {message}", file=sys.stderr)


def is_recent(path, max_age_seconds, now):
    return now - path.stat().st_mtime <= max_age_seconds


def observe_receipts(run_root, max_age_seconds, now):
    items = []
    for kind, pattern in RECEIPT_PATTERNS:
        for path in sorted(run_root.glob(pattern)):
            try:
                if not is_recent(path, max_age_seconds, now):
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("receipt is not a JSON object")
            except (OSError, ValueError) as error:
                warn(f"skipping unreadable receipt {path}: {error}")
                continue
            state = str(data.get("state", "unknown"))
            if state not in TERMINAL:
                continue
            items.append({
                # The attempt keeps a retried request that ends in the same
                # state again (e.g. interrupted twice) from being deduplicated away.
                "key": f"{kind}:{data.get('requestId', path.parent.name)}:{data.get('attempt', 1)}:{state}",
                "kind": kind,
                "name": str(data.get("jobId", path.parents[2].name)),
                "state": state,
                "finished_at": data.get("finishedAt"),
                "reason": str(data.get("error") or data.get("reason") or "")[:240],
            })
    return items


def unit_state(unit):
    """Return True/False for an active/inactive systemd user unit, None if unknown."""
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", unit],
            text=True, capture_output=True, timeout=3, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        warn(f"cannot query unit {unit}: {error}")
        return None
    status = result.stdout.strip()
    if status in {"active", "activating", "reloading", "deactivating"}:
        return True
    if status in {"inactive", "failed"}:
        return False
    warn(f"unit {unit} reported unrecognised state {status!r}")
    return None


def quality_run_state(directory, expected_suites):
    suite_starts = list(directory.glob("*/started_at"))
    rcs = [p.read_text(encoding="utf-8").strip() for p in sorted(directory.glob("*/rc"))]
    complete = bool(suite_starts) and len(rcs) == len(suite_starts)
    expected_ok = expected_suites is None or len(rcs) == expected_suites
    if complete and expected_ok and all(rc == "0" for rc in rcs):
        return "succeeded", ""
    return "failed", f"suite rc values: {','.join(rcs) or 'missing'}"


def observe_quality(quality_root, args, now):
    items = []
    for directory in sorted(quality_root.glob(args.quality_glob)):
        started = directory / "started_at"
        finished = directory / "finished_at"
        try:
            if not started.exists() or not is_recent(started, args.max_age_seconds, now):
                continue
            if finished.exists():
                state, reason = quality_run_state(directory, args.expected_quality_suites)
                finish_time = finished.read_text(encoding="utf-8").strip()
            else:
                # Without a unit template there is no reliable liveness signal,
                # so a run without finished_at is treated as still running.
                if not args.quality_unit_template:
                    continue
                if now - started.stat().st_mtime <= args.stale_after_seconds:
                    continue
                unit = args.quality_unit_template.format(name=directory.name)
                if unit_state(unit) is not False:
                    continue
                state, finish_time = "interrupted", None
                reason = f"no finished_at; unit {unit} inactive"
        except OSError as error:
            warn(f"skipping unreadable quality run {directory}: {error}")
            continue
        items.append({
            "key": f"quality:{directory.name}:{state}:{finish_time or ''}",
            "kind": "quality_generation",
            "name": directory.name,
            "state": state,
            "finished_at": finish_time,
            "reason": reason,
        })
    return items


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-root", type=Path, required=True,
                        help="Foundry run root containing <jobId>/ directories")
    parser.add_argument("--quality-root", type=Path,
                        help="optional root of external quality-run directories")
    parser.add_argument("--quality-glob", default="quality-*",
                        help="glob for quality-run directories (default: %(default)s)")
    parser.add_argument("--expected-quality-suites", type=int,
                        help="number of suite rc files a passing run must have")
    parser.add_argument("--quality-unit-template",
                        help="systemd user unit for a run, e.g. 'my-quality-{name}.service'; "
                             "enables 'interrupted' detection")
    parser.add_argument("--stale-after-seconds", type=int, default=600,
                        help="age before a run without finished_at may be called interrupted")
    parser.add_argument("--max-age-days", type=float, default=30.0,
                        help="ignore receipts older than this (default: %(default)s)")
    args = parser.parse_args(argv)
    args.max_age_seconds = args.max_age_days * 86400
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.run_root.is_dir():
        raise SystemExit(f"run root is not a directory: {args.run_root}")
    if args.quality_root is not None and not args.quality_root.is_dir():
        raise SystemExit(f"quality root is not a directory: {args.quality_root}")
    now = time.time()
    items = observe_receipts(args.run_root, args.max_age_seconds, now)
    if args.quality_root is not None:
        items += observe_quality(args.quality_root, args, now)
    items.sort(key=lambda item: item["key"])
    print(json.dumps(items, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
