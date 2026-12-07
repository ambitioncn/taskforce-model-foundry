#!/usr/bin/env python3
"""Read-only progress gate for a bounded, append-only review of approved rows.

Selects the rows of an approved JSONL dataset whose ``--group-field`` equals
``--group``, checks that an append-only review ledger refers to those rows by
unique position and matching id, and prints review progress as JSON. Exits
non-zero when the dataset or ledger is inconsistent.
"""

import argparse
import json
import sys
from pathlib import Path


def read_jsonl(path):
    """Yield (line_number, object) for each non-blank line."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as error:
                raise SystemExit(f"{path}:{number}: invalid JSON: {error}")
            if not isinstance(value, dict):
                raise SystemExit(f"{path}:{number}: expected a JSON object, got {type(value).__name__}")
            yield number, value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True, help="approved JSONL dataset")
    parser.add_argument("--ledger", type=Path, required=True, help="append-only review ledger JSONL")
    parser.add_argument("--decision", type=Path, required=True,
                        help="file whose existence marks the review as decided")
    parser.add_argument("--group", required=True, help="value of --group-field to review")
    parser.add_argument("--group-field", default="task_type", help="(default: %(default)s)")
    parser.add_argument("--id-field", default="id", help="(default: %(default)s)")
    parser.add_argument("--expected-count", type=int, required=True,
                        help="number of dataset rows the review must cover")
    args = parser.parse_args(argv)

    ids = []
    for number, row in read_jsonl(args.dataset):
        if row.get(args.group_field) == args.group:
            if args.id_field not in row:
                raise SystemExit(f"{args.dataset}:{number}: row has no {args.id_field!r}")
            ids.append(row[args.id_field])
    if len(ids) != args.expected_count:
        raise SystemExit(f"expected {args.expected_count} rows in group {args.group!r}, found {len(ids)}")

    seen = set()
    for number, record in read_jsonl(args.ledger):
        index = record.get("index")
        # bool is an int subclass: true/false must not pass as index 1/0.
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(ids):
            raise SystemExit(f"{args.ledger}:{number}: index {index!r} out of range")
        if index in seen:
            raise SystemExit(f"{args.ledger}:{number}: duplicate index {index}")
        if record.get(args.id_field) != ids[index]:
            raise SystemExit(f"{args.ledger}:{number}: id does not match dataset row {index}")
        seen.add(index)

    print(json.dumps({
        "reviewed": len(seen),
        "total": len(ids),
        "complete": len(seen) == len(ids),
        "decision_exists": args.decision.exists(),
    }))


if __name__ == "__main__":
    sys.exit(main())
