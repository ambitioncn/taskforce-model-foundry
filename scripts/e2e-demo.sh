#!/usr/bin/env bash
# Repeatable end-to-end demonstration of taskforce-model-foundry.
#
# Everything here is real work: a synthetic corpus is generated, a model is
# actually post-trained (weights move), and the job state it leaves behind is
# re-read from disk afterwards. No private data and no network are involved.
#
# Usage:
#   bash scripts/e2e-demo.sh [workdir]           # a supplied workdir is never removed
#   TMF_DEMO_KEEP=1 bash scripts/e2e-demo.sh    # keep the workdir for inspection
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# A function, not a string: a repo path with spaces must stay one argument.
tmf() { node "$REPO/bin/tmf.mjs" "$@"; }
# Only a workdir this script created with mktemp is ever removed. A directory
# passed by the caller belongs to the caller and is always kept.
if [ -n "${1:-}" ]; then
  WORKDIR="$1"
  OWN_WORKDIR=0
else
  WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/tmf-demo-XXXXXX")"
  OWN_WORKDIR=1
fi
mkdir -p "$WORKDIR"

finish() {
  status=$?
  if [ "$OWN_WORKDIR" != "1" ]; then
    echo "workdir kept (supplied by caller): $WORKDIR"
  elif [ "${TMF_DEMO_KEEP:-0}" = "1" ] || [ "$status" -ne 0 ]; then
    echo "workdir kept for inspection: $WORKDIR"
  else
    rm -rf "$WORKDIR"
    echo "workdir removed (set TMF_DEMO_KEEP=1 to keep it)"
  fi
}
trap finish EXIT

step() { echo; echo "=== $* ==="; }

step "0. version and backends"
tmf version
tmf backends

step "1. init: starter config + synthetic corpus (no private data)"
tmf init -C "$WORKDIR" --count 160

step "2. config validate: every problem at once, with field paths"
tmf config validate -C "$WORKDIR"

step "3. doctor: environment, backend and dataset self-check"
tmf doctor -C "$WORKDIR"

step "4. train: a real post-training job (deterministic seed from the config)"
tmf train -C "$WORKDIR" --job demo-job

step "5. status: durable job state and audit trail re-read from disk"
tmf status -C "$WORKDIR" demo-job

step "6. re-run train: resumes the finished job instead of redoing the work"
tmf train -C "$WORKDIR" --job demo-job

step "demo complete"
echo "Trained artifacts and job state live under: $WORKDIR"
echo "Independent held-out evaluation and its gate verdict are exercised by the"
echo "test suite (test/eval-job.test.mjs, test/eval.test.mjs): npm test"
