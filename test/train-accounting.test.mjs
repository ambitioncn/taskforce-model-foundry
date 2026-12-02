// Job-level accounting for backends whose training runs out of process
// (hf-peft): tokens of every attempt are charged exactly once and durably, and
// a time-budget kill is reported as a budget stop.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { runTrainingJob } from '../src/jobs/train.mjs';
import { readJobState, readAuditLog, JobCancelledError } from '../src/jobs/runner.mjs';
import { writeSyntheticCorpus } from '../src/data/synth.mjs';
import builtin from '../src/train/backends/builtin-js.mjs';
import { timeoutCodeFor } from '../src/train/backends/hf-peft.mjs';

const WORK = '.tmf-run/test-train-accounting';
let corpus = null;

async function fixture() {
  if (!corpus) {
    await fs.rm(WORK, { recursive: true, force: true });
    corpus = await writeSyntheticCorpus(path.join(WORK, 'corpus'), { taskCount: 60, pretrainCount: 20, seed: 'accounting' });
  }
  return {
    root: WORK, datasets: corpus.datasets,
    modelConfig: { dModel: 32, nLayers: 2, nHeads: 2, dFF: 64, maxSeqLen: 64 },
    hyper: { batchSize: 4, lr: 0.01 }, maxSeqLen: 64,
  };
}

// The builtin backend under the hf-peft id: the job then takes its
// out-of-process accounting path, with a scripted train() per attempt.
function scriptedHfBackend(attempts) {
  const seen = [];
  const backend = {
    ...builtin,
    id: 'hf-peft',
    async train(args) {
      seen.push(args);
      return attempts[seen.length - 1](args);
    },
  };
  return { backend, seen };
}

async function writeProgress(outDir, attemptId, tokens) {
  await fs.mkdir(outDir, { recursive: true });
  await fs.writeFile(path.join(outDir, 'train-progress.json'), JSON.stringify({ attemptId, attemptTokensSeen: tokens, step: 3 }));
}

test('tokens of an attempt whose Node process died are charged before the next attempt', async () => {
  const base = await fixture();
  const controller = new AbortController();
  const { backend, seen } = scriptedHfBackend([
    // Attempt 1 trains 900 tokens, then the job process "dies": the error
    // carries no progress pointer, exactly like a SIGKILL that never reached
    // the charge in the catch block.
    async ({ outDir, attemptId }) => {
      await writeProgress(outDir, attemptId, 900);
      controller.abort('process killed');
      throw new JobCancelledError('process killed');
    },
    async (args) => builtin.train({ ...args, hooks: {}, budget: { maxSteps: 2 } }),
  ]);
  await assert.rejects(() => runTrainingJob({ ...base, backend, jobId: 'orphan', budget: { maxTokens: 1000 }, signal: controller.signal }));
  assert.equal((await readJobState(WORK, 'orphan')).budget.usage.tokens, 0, 'nothing was charged for the dead attempt');
  await assert.rejects(() => runTrainingJob({ ...base, backend, jobId: 'orphan', budget: { maxTokens: 1000 }, resumeCancelled: true }));
  assert.equal(seen[1].budget.hardMaxTokens, 100, 'the next attempt only gets what is left of the job budget');
  const charges = (await readAuditLog(WORK, 'orphan')).filter((row) => row.event === 'train.attempt_tokens_charged');
  // The dead attempt is charged once, before the next attempt; the next
  // attempt's own tokens follow (and here push the job past its limit).
  assert.deepEqual(charges.map((row) => row.reason), ['orphaned_attempt', 'completed']);
  assert.equal(charges[0].tokens, 900);
  const state = await readJobState(WORK, 'orphan');
  assert.equal(state.budget.usage.tokens, 900 + charges[1].tokens);
});

test('a completed attempt that overruns the wall clock still records its tokens', async () => {
  const base = await fixture();
  const { backend } = scriptedHfBackend([
    async (args) => {
      // No job hooks: an out-of-process worker reports its tokens only at the end.
      const trained = await builtin.train({ ...args, hooks: {}, budget: { maxSteps: 1 } });
      await new Promise((resolve) => setTimeout(resolve, 1600));
      return { ...trained, metrics: { ...trained.metrics, tokensSeen: 50 } };
    },
  ]);
  await assert.rejects(() => runTrainingJob({ ...base, backend, jobId: 'late', budget: { maxWallClockMs: 1500 } }), /wallClockMs/);
  const state = await readJobState(WORK, 'late');
  assert.equal(state.state, 'budget_exceeded');
  assert.equal(state.budget.usage.tokens, 50, 'the trained tokens are recorded, not dropped by the overrun');
});

test('a worker kill caused by the job wall-clock budget is a budget stop, not a backend timeout', () => {
  assert.equal(timeoutCodeFor('BACKEND_TIMEOUT', { hardMaxSeconds: 30 }), 'BACKEND_TIME_BUDGET');
  assert.equal(timeoutCodeFor('BACKEND_TIMEOUT', { hardMaxSeconds: 30, maxSeconds: 60 }), 'BACKEND_TIME_BUDGET');
  assert.equal(timeoutCodeFor('BACKEND_TIMEOUT', { hardMaxSeconds: 90, maxSeconds: 60 }), 'BACKEND_TIMEOUT');
  assert.equal(timeoutCodeFor('BACKEND_TIMEOUT', {}), 'BACKEND_TIMEOUT');
  assert.equal(timeoutCodeFor('BACKEND_FAILED', { hardMaxSeconds: 30 }), 'BACKEND_FAILED');
});

test('the hard time deadline is fixed by the job before the backend starts, and the kill timer honours it', async () => {
  const { trainTimeoutMs } = await import('../src/train/backends/hf-peft.mjs');
  const base = await fixture();
  let seenBudget = null;
  const started = Date.now() / 1000;
  const { backend } = scriptedHfBackend([
    async (args) => {
      seenBudget = args.budget;
      return builtin.train({ ...args, hooks: {}, budget: { maxSteps: 1 } });
    },
  ]);
  await runTrainingJob({ ...base, backend, jobId: 'deadline', budget: { maxWallClockMs: 600000 } }).catch(() => null);
  assert.ok(seenBudget.hardDeadlineAt >= started && seenBudget.hardDeadlineAt <= started + 600 + 5, 'absolute deadline from the job');
  // A probe that took 30s before the worker started shortens the kill timer.
  const now = 1000;
  assert.equal(trainTimeoutMs({ hardMaxSeconds: 100, hardDeadlineAt: now + 70 }, now), (70 + 120) * 1000);
  assert.equal(trainTimeoutMs({ hardMaxSeconds: 100 }, now), (100 + 120) * 1000);
});
