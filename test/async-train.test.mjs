import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { startBackgroundTraining, backgroundTrainingStatus } from '../src/jobs/async-train.mjs';
import { synthesize } from '../src/api.mjs';

test('background training deduplicates, persists and exposes a stable receipt', async (t) => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-async-train-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await synthesize({ baseDir: dir, taskCount: 80, pretrainCount: 80, includeNoise: false });
  const configFile = path.join(dir, 'tmf.config.json');
  await fs.writeFile(configFile, JSON.stringify({
    format: 'tmf-config-v1', project: 'async-train-fixture', runRoot: '.tmf-run',
    backend: 'builtin-js', mode: 'lora', seed: 'async-train-fixture',
    model: { maxVocab: 256, maxSeqLen: 96 },
    data: { datasets: [
      { name: 'task', path: 'data/tickets.jsonl', format: 'jsonl', license: 'synthetic' },
      { name: 'pretrain', path: 'data/corpus.jsonl', format: 'jsonl', license: 'synthetic' },
    ], config: {} },
    hyper: { steps: 8, lr: 0.005, batchSize: 4 },
    budget: { maxTokens: 200000, maxWallClockMs: 120000 },
  }));
  const jobId = 'async-train-fixture';
  const old = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  t.after(() => { if (old === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER; else process.env.TMF_BACKGROUND_LAUNCHER = old; });
  const first = await startBackgroundTraining({ baseDir: dir, configFile, jobId });
  assert.match(first.requestId, /^[a-f0-9]{24}$/);
  const second = await startBackgroundTraining({ baseDir: dir, configFile, jobId });
  assert.equal(second.requestId, first.requestId);
  assert.equal(second.attempt, 1);
  const oldDevice = process.env.TMF_DEVICE;
  process.env.TMF_DEVICE = first.device === 'cuda' ? 'cpu' : 'cuda';
  await assert.rejects(
    () => startBackgroundTraining({ baseDir: dir, configFile, jobId }),
    /bound to request/,
    'changed execution inputs cannot launch a second worker against one jobId',
  );
  if (oldDevice === undefined) delete process.env.TMF_DEVICE; else process.env.TMF_DEVICE = oldDevice;
  let final;
  for (let n = 0; n < 600; n++) {
    final = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId, requestId: first.requestId });
    if (['succeeded', 'failed', 'interrupted'].includes(final.state)) break;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  assert.equal(final.state, 'succeeded', JSON.stringify(final.error));
  assert.equal(final.jobState, 'succeeded');
  assert.ok(final.checkpoint);
  assert.ok(final.logFile);
  // The HF runner publishes this sidecar per step. A status read must expose
  // current-attempt progress, but not stale progress after a retry/termination.
  const savedStatus = JSON.parse(await fs.readFile(first.statusFile, 'utf8'));
  const progressFile = path.join(dir, '.tmf-run', jobId, 'model', 'train-progress.json');
  const running = { ...savedStatus, state: 'running', pid: process.pid,
    startedAt: new Date(Date.now() - 1000).toISOString() };
  await fs.writeFile(first.statusFile, JSON.stringify(running));
  await fs.writeFile(progressFile, JSON.stringify({ format: 'tmf-train-progress-v1',
    step: 3, maxSteps: 8, checkpointStep: 2, updatedAt: new Date().toISOString() }));
  let observed = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId, requestId: first.requestId });
  assert.deepEqual(observed.progress, { step: 3, maxSteps: 8, checkpointStep: 2,
    updatedAt: observed.progress.updatedAt });
  await fs.utimes(progressFile, new Date(0), new Date(0));
  observed = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId, requestId: first.requestId });
  assert.equal(observed.progress, undefined, 'a prior attempt cannot masquerade as live progress');
  await fs.writeFile(first.statusFile, JSON.stringify(savedStatus));
  await fs.utimes(progressFile, new Date(), new Date());
  observed = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId, requestId: first.requestId });
  assert.equal(observed.progress?.step, 3, 'terminal receipt retains the final observed step');
  const resumeVariant = await startBackgroundTraining({ baseDir: dir, configFile, jobId, resumeCancelled: true });
  assert.equal(resumeVariant.requestId, first.requestId, 'resume-cancelled is an attempt option, not a second job owner');
  assert.equal(resumeVariant.attempt, 1);
});

test('a system SIGTERM marks background training interrupted and an explicit retry continues it', async (t) => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-async-sigterm-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await synthesize({ baseDir: dir, taskCount: 80, pretrainCount: 80, includeNoise: false });
  const configFile = path.join(dir, 'tmf.config.json');
  await fs.writeFile(configFile, JSON.stringify({
    format: 'tmf-config-v1', project: 'async-sigterm', runRoot: '.tmf-run',
    backend: 'builtin-js', mode: 'lora', seed: 'async-sigterm',
    model: { maxVocab: 256, maxSeqLen: 96 },
    data: { datasets: [{ name: 'task', path: 'data/tickets.jsonl', format: 'jsonl', license: 'synthetic' }], config: {} },
    hyper: { steps: 600, lr: 0.005, batchSize: 4 },
    budget: { maxTokens: 2000000, maxWallClockMs: 600000 },
  }));
  const old = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  t.after(() => { if (old === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER; else process.env.TMF_BACKGROUND_LAUNCHER = old; });
  const waitFor = async (requestId, predicate) => {
    const deadline = Date.now() + 90000;
    let s;
    while (Date.now() < deadline) {
      s = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId: 'j', requestId });
      if (predicate(s)) return s;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    throw new Error(`timed out: ${JSON.stringify(s)}`);
  };
  const first = await startBackgroundTraining({ baseDir: dir, configFile, jobId: 'j' });
  const running = await waitFor(first.requestId, (s) => s.state === 'running' && s.pid);
  process.kill(running.pid, 'SIGTERM'); // unit stop / logout, no cancel.json
  const stopped = await waitFor(first.requestId, (s) => !['queued', 'running'].includes(s.state));
  assert.equal(stopped.state, 'interrupted');
  const retried = await startBackgroundTraining({ baseDir: dir, configFile, jobId: 'j', retry: true });
  assert.equal(retried.attempt, 2, 'an interrupted request is retried, not refused');
  const resumed = await waitFor(first.requestId, (s) => s.attempt === 2 && s.state === 'running' && s.pid);
  const { cancelBackgroundTraining } = await import('../src/jobs/async-train.mjs');
  await cancelBackgroundTraining({ baseDir: dir, configFile, jobId: 'j', requestId: first.requestId });
  const cancelled = await waitFor(first.requestId, (s) => s.attempt === 2 && !['queued', 'running', 'cancel_requested'].includes(s.state));
  assert.equal(cancelled.state, 'cancelled', `an operator cancel is still a cancel (pid ${resumed.pid})`);
});

test('--retry refuses a job the runner recorded as failed instead of replaying it', async (t) => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-async-retry-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await synthesize({ baseDir: dir, taskCount: 80, pretrainCount: 80, includeNoise: false });
  const configFile = path.join(dir, 'tmf.config.json');
  await fs.writeFile(configFile, JSON.stringify({
    format: 'tmf-config-v1', project: 'async-retry-fixture', runRoot: '.tmf-run',
    backend: 'builtin-js', mode: 'lora', seed: 'async-retry-fixture',
    model: { maxVocab: 256, maxSeqLen: 96 },
    data: { datasets: [
      { name: 'task', path: 'data/tickets.jsonl', format: 'jsonl', license: 'synthetic' },
      { name: 'pretrain', path: 'data/corpus.jsonl', format: 'jsonl', license: 'synthetic' },
    ], config: {} },
    hyper: { steps: 4, lr: 0.005, batchSize: 4 },
    budget: { maxTokens: 200000, maxWallClockMs: 120000 },
  }));
  const old = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  t.after(() => { if (old === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER; else process.env.TMF_BACKGROUND_LAUNCHER = old; });
  const corpus = path.join(dir, 'data/corpus.jsonl');
  await fs.rename(corpus, `${corpus}.away`);
  const jobId = 'retry-fixture';
  const first = await startBackgroundTraining({ baseDir: dir, configFile, jobId });
  let final;
  for (let n = 0; n < 600; n++) {
    final = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId, requestId: first.requestId });
    if (['succeeded', 'failed', 'interrupted'].includes(final.state)) break;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  assert.equal(final.state, 'failed', JSON.stringify(final));
  await fs.rename(`${corpus}.away`, corpus);
  await assert.rejects(startBackgroundTraining({ baseDir: dir, configFile, jobId, retry: true }),
    (err) => err.code === 'JOB_TERMINAL' && /use a new jobId/.test(err.message));
});
