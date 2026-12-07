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
