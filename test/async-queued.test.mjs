// A background request whose worker died before reporting `running` must not
// stay `queued` forever: after a grace period it becomes `interrupted`, which
// an explicit retry accepts.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import fs from 'node:fs/promises';
import { spawnSync } from 'node:child_process';

import { exampleConfig } from '../src/config.mjs';
import { backgroundEvaluationStatus, QUEUE_GRACE_MS } from '../src/jobs/async-evaluate.mjs';
import { backgroundTrainingStatus } from '../src/jobs/async-train.mjs';
import { writeJson } from '../src/core/fsx.mjs';

const REQUEST_ID = 'a'.repeat(24);
const deadPid = () => spawnSync(process.execPath, ['-e', '0']).pid;

async function project(t) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-queued-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const configFile = path.join(dir, 'tmf.config.json');
  await fs.writeFile(configFile, JSON.stringify(exampleConfig()));
  return { dir, configFile, runRoot: path.join(dir, '.tmf-run') };
}

const queued = (createdAt) => ({ requestId: REQUEST_ID, jobId: 'j', state: 'queued', attempt: 1, createdAt });

test('a queued evaluation whose worker is gone becomes interrupted after the grace period', async (t) => {
  const { dir, configFile, runRoot } = await project(t);
  const statusFile = path.join(runRoot, 'j', 'plugin-evaluations', REQUEST_ID, 'status.json');
  const launch = { launcher: 'direct', pid: deadPid() };
  await writeJson(statusFile, { ...queued(new Date().toISOString()), ...launch });
  const fresh = await backgroundEvaluationStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(fresh.state, 'queued', 'within the grace period a slow start is not an interruption');
  await writeJson(statusFile, { ...queued(new Date(Date.now() - QUEUE_GRACE_MS - 1000).toISOString()), ...launch });
  const stale = await backgroundEvaluationStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(stale.state, 'interrupted');
  assert.equal(stale.error.code, 'WORKER_NEVER_STARTED');
});

test('a queued training request whose worker is gone becomes interrupted; a live one stays queued', async (t) => {
  const { dir, configFile, runRoot } = await project(t);
  const reqDir = path.join(runRoot, 'j', 'background-training', REQUEST_ID);
  const old = new Date(Date.now() - QUEUE_GRACE_MS - 1000).toISOString();
  await writeJson(path.join(reqDir, 'status.json'), queued(old));
  await writeJson(path.join(reqDir, 'attempt-1', 'launch.json'), { launcher: 'direct', pid: process.pid });
  const alive = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(alive.state, 'queued', 'a worker that is still alive is not declared dead');
  await writeJson(path.join(reqDir, 'attempt-1', 'launch.json'), { launcher: 'direct', pid: deadPid() });
  const dead = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(dead.state, 'interrupted');
});

test('a cancel requested while queued ends as cancelled once the worker is known never to start', async (t) => {
  const { dir, configFile, runRoot } = await project(t);
  const reqDir = path.join(runRoot, 'j', 'background-training', REQUEST_ID);
  const old = new Date(Date.now() - QUEUE_GRACE_MS - 1000).toISOString();
  await writeJson(path.join(reqDir, 'status.json'), { ...queued(old), state: 'cancel_requested' });
  await writeJson(path.join(reqDir, 'attempt-1', 'launch.json'), { launcher: 'direct', pid: process.pid });
  const alive = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(alive.state, 'cancel_requested', 'a live worker still gets to see the cancel');
  await writeJson(path.join(reqDir, 'attempt-1', 'launch.json'), { launcher: 'direct', pid: deadPid() });
  const dead = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(dead.state, 'cancelled');
  assert.equal(dead.error.code, 'CANCELLED_BEFORE_START');
});

test('a queued request with no launch record becomes interrupted after the grace period', async (t) => {
  // The CLI died between writing `queued` and recording the launch.
  const { dir, configFile, runRoot } = await project(t);
  const reqDir = path.join(runRoot, 'j', 'background-training', REQUEST_ID);
  await fs.mkdir(path.join(reqDir, 'attempt-1'), { recursive: true });
  await writeJson(path.join(reqDir, 'status.json'), queued(new Date().toISOString()));
  const fresh = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(fresh.state, 'queued', 'a launch in progress is not an interruption');
  await writeJson(path.join(reqDir, 'status.json'), queued(new Date(Date.now() - QUEUE_GRACE_MS - 1000).toISOString()));
  const train = await backgroundTrainingStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(train.state, 'interrupted');
  assert.equal(train.error.code, 'WORKER_NOT_LAUNCHED');

  const evalStatus = path.join(runRoot, 'j', 'plugin-evaluations', REQUEST_ID, 'status.json');
  await writeJson(evalStatus, queued(new Date(Date.now() - QUEUE_GRACE_MS - 1000).toISOString()));
  const evaluation = await backgroundEvaluationStatus({ baseDir: dir, configFile, jobId: 'j', requestId: REQUEST_ID });
  assert.equal(evaluation.state, 'interrupted');
  assert.equal(evaluation.error.code, 'WORKER_NOT_LAUNCHED');
});

test('a training request stuck queued without a launch record is retryable', async (t) => {
  const { synthesize } = await import('../src/api.mjs');
  const { startBackgroundTraining } = await import('../src/jobs/async-train.mjs');
  const saved = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  t.after(() => { if (saved === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER; else process.env.TMF_BACKGROUND_LAUNCHER = saved; });
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-queued-retry-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await synthesize({ baseDir: dir, taskCount: 100, pretrainCount: 50, includeNoise: false });
  await fs.writeFile(path.join(dir, 'c.json'), JSON.stringify({
    format: 'tmf-config-v1', project: 'p', runRoot: '.tmf-run', backend: 'builtin-js', mode: 'lora', seed: 's',
    model: { maxVocab: 256, maxSeqLen: 96 },
    data: { datasets: [{ name: 'task', path: 'data/tickets.jsonl', format: 'jsonl', license: 'synthetic' }], config: {} },
    hyper: { steps: 2, lr: 0.005, batchSize: 4 }, budget: { maxTokens: 200000, maxWallClockMs: 120000 },
    eval: { gates: [{ id: 'loss-cap', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 100 }] } }));
  const args = { baseDir: dir, configFile: 'c.json', jobId: 'j1' };
  const waitTerminal = async (requestId) => {
    const deadline = Date.now() + 60000;
    let s;
    while (Date.now() < deadline) {
      s = await backgroundTrainingStatus({ ...args, requestId });
      if (!['queued', 'running', 'cancel_requested'].includes(s.state)) return s;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    throw new Error(`timed out in ${s?.state}`);
  };
  const first = await startBackgroundTraining(args);
  await waitTerminal(first.requestId);
  // Rewrite the request as a second attempt the CLI queued and then died on.
  const reqDir = path.dirname(first.statusFile);
  await writeJson(first.statusFile, { requestId: first.requestId, jobId: 'j1', state: 'queued', attempt: 2,
    createdAt: new Date(Date.now() - QUEUE_GRACE_MS - 1000).toISOString(), device: 'cpu' });
  await fs.mkdir(path.join(reqDir, 'attempt-2'));
  const stuck = await backgroundTrainingStatus({ ...args, requestId: first.requestId });
  assert.equal(stuck.state, 'interrupted');
  const retried = await startBackgroundTraining({ ...args, retry: true });
  assert.equal(retried.attempt, 3, 'retry launches a new attempt');
  const done = await waitTerminal(first.requestId);
  assert.equal(done.state, 'succeeded', JSON.stringify(done.error ?? null));
});
