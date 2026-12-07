"""Fixture checks for the read-only OpenClaw observer examples."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


HERE = Path(__file__).parent
OBSERVE = "foundry_terminal_observe.py"
LEDGER = "review_ledger_state.py"


def run_script(name, *args, env=None):
    return subprocess.run(
        [sys.executable, str(HERE / name), *map(str, args)],
        capture_output=True, text=True, check=False, env=env,
    )


def observe(*args, env=None):
    result = run_script(OBSERVE, *args, env=env)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout), result.stderr


def write_receipt(runs, job, request, state):
    receipt = runs / job / "background-training" / request / "status.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"jobId": job, "requestId": request, "state": state}))
    return receipt


def fake_systemctl(root, status):
    """Return an env whose PATH puts a systemctl stub printing `status` first."""
    bin_dir = root / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "systemctl"
    stub.write_text(f"#!/bin/sh\necho {status}\n")
    stub.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"}


class TerminalObserverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runs, self.quality = self.root / "runs", self.root / "quality"
        self.runs.mkdir()
        self.quality.mkdir()
        self.args = ("--run-root", self.runs, "--quality-root", self.quality)

    def tearDown(self):
        self.temp.cleanup()

    def test_terminal_receipt_and_quality_suite_completion(self):
        receipt = write_receipt(self.runs, "job", "request", "running")
        suite = self.quality / "quality-example" / "suite-a"
        suite.mkdir(parents=True)
        (suite.parent / "started_at").write_text("start")
        (suite / "started_at").write_text("start")
        (suite.parent / "finished_at").write_text("end")
        (suite / "rc").write_text("0")
        args = (*self.args, "--expected-quality-suites", "4")
        observed, _ = observe(*args)
        self.assertEqual([item["state"] for item in observed], ["failed"])
        receipt.write_text(json.dumps({"jobId": "job", "requestId": "request", "state": "failed"}))
        observed, _ = observe(*args)
        self.assertEqual({item["kind"]: item["state"] for item in observed},
                         {"quality_generation": "failed", "training": "failed"})
        for name in ("suite-b", "suite-c", "suite-d"):
            directory = suite.parent / name
            directory.mkdir()
            (directory / "started_at").write_text("start")
            (directory / "rc").write_text("0")
        observed, _ = observe(*args)
        quality = next(item for item in observed if item["kind"] == "quality_generation")
        self.assertEqual(quality["state"], "succeeded")

    def test_quality_root_is_optional(self):
        write_receipt(self.runs, "job", "request", "succeeded")
        observed, _ = observe("--run-root", self.runs)
        self.assertEqual([item["key"] for item in observed], ["training:request:1:succeeded"])

    def test_a_retried_attempt_ending_in_the_same_state_is_a_new_event(self):
        receipt = write_receipt(self.runs, "job", "request", "interrupted")
        first, _ = observe("--run-root", self.runs)
        receipt.write_text(json.dumps({"jobId": "job", "requestId": "request", "state": "interrupted", "attempt": 2}))
        second, _ = observe("--run-root", self.runs)
        self.assertNotEqual(first[0]["key"], second[0]["key"])

    def test_unreadable_receipt_is_skipped_not_fatal(self):
        write_receipt(self.runs, "good", "r1", "succeeded")
        broken = write_receipt(self.runs, "broken", "r2", "succeeded")
        broken.write_text('{"state":')  # caught mid-write
        observed, stderr = observe(*self.args)
        self.assertEqual([item["name"] for item in observed], ["good"])
        self.assertIn("skipping unreadable receipt", stderr)

    def _stale_unfinished_run(self):
        run = self.quality / "quality-stale"
        run.mkdir()
        started = run / "started_at"
        started.write_text("start")
        old = time.time() - 3600
        os.utime(started, (old, old))

    def test_unfinished_run_not_interrupted_without_unit_template(self):
        self._stale_unfinished_run()
        observed, _ = observe(*self.args, env=fake_systemctl(self.root, "inactive"))
        self.assertEqual(observed, [])

    def test_unfinished_run_interrupted_only_when_unit_inactive(self):
        self._stale_unfinished_run()
        args = (*self.args, "--quality-unit-template", "q-{name}.service")
        observed, _ = observe(*args, env=fake_systemctl(self.root, "active"))
        self.assertEqual(observed, [])
        observed, _ = observe(*args, env=fake_systemctl(self.root, "inactive"))
        self.assertEqual([item["state"] for item in observed], ["interrupted"])
        self.assertIn("q-quality-stale.service", observed[0]["reason"])

    def test_unknown_unit_state_is_not_interrupted(self):
        self._stale_unfinished_run()
        args = (*self.args, "--quality-unit-template", "q-{name}.service")
        observed, stderr = observe(*args, env=fake_systemctl(self.root, "unknown"))
        self.assertEqual(observed, [])
        self.assertIn("unrecognised state", stderr)


class ReviewLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.dataset, self.ledger, self.decision = root / "data.jsonl", root / "ledger.jsonl", root / "decision.md"
        self.args = ("--dataset", self.dataset, "--ledger", self.ledger, "--decision", self.decision,
                     "--group", "group-a", "--expected-count", "1")

    def tearDown(self):
        self.temp.cleanup()

    def test_progress_and_duplicate_index(self):
        self.dataset.write_text(json.dumps({"id": "a", "task_type": "group-a"}) + "\n")
        self.ledger.write_text(json.dumps({"index": 0, "id": "a"}) + "\n")
        result = run_script(LEDGER, *self.args)
        self.assertEqual(json.loads(result.stdout),
                         {"reviewed": 1, "total": 1, "complete": True, "decision_exists": False})
        self.ledger.write_text(self.ledger.read_text() * 2)
        result = run_script(LEDGER, *self.args)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate index", result.stderr)

    def test_boolean_index_is_rejected(self):
        rows = [{"id": "a", "task_type": "group-a"}, {"id": "b", "task_type": "group-a"}]
        self.dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.ledger.write_text(json.dumps({"index": True, "id": "b"}) + "\n")
        args = (*self.args[:-1], "2")  # two rows in the group, so index 1 is in range
        result = run_script(LEDGER, *args)
        self.assertIn("out of range", result.stderr)
        self.assertNotEqual(result.returncode, 0)

    def test_blank_lines_are_ignored(self):
        rows = [{"id": "a", "task_type": "group-a"}, {"id": "b", "task_type": "other"}]
        self.dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n")
        self.ledger.write_text("\n" + json.dumps({"index": 0, "id": "a"}) + "\n\n")
        result = run_script(LEDGER, *self.args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["reviewed"], 1)

    def test_non_object_line_is_a_clean_error(self):
        for dataset, ledger, where in (
            ('["a"]\n', json.dumps({"index": 0, "id": "a"}) + "\n", "data.jsonl:1"),
            (json.dumps({"id": "a", "task_type": "group-a"}) + "\n", "3\n", "ledger.jsonl:1"),
        ):
            self.dataset.write_text(dataset)
            self.ledger.write_text(ledger)
            result = run_script(LEDGER, *self.args)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Traceback", result.stderr)
            self.assertIn(f"{where}: expected a JSON object", result.stderr)

    def test_mismatched_id_and_custom_fields(self):
        self.dataset.write_text(json.dumps({"key": "a", "split": "group-a"}) + "\n")
        self.ledger.write_text(json.dumps({"index": 0, "key": "b"}) + "\n")
        args = (*self.args, "--group-field", "split", "--id-field", "key")
        result = run_script(LEDGER, *args)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("id does not match", result.stderr)


if __name__ == "__main__":
    unittest.main()
