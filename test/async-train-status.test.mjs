import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess, { spawnSync } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs/promises';
import { syncBuiltinESMExports } from 'node:module';
import { promisify } from 'node:util';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { exampleConfig } from '../src/config.mjs';
import { readJson, writeJson } from '../src/core/fsx.mjs';
import { startBackgroundTraining, backgroundTrainingStatus, cancelBackgroundTraining } from '../src/jobs/async-train.mjs';
import { updateTrainingAttempt } from '../src/jobs/training-status.mjs';
import { withJobLock } from '../src/jobs/runner.mjs';

const worker = fileURLToPath(new URL('../src/jobs/async-train-worker.mjs', import.meta.url));

// Keep the real launcher, request files and status reads. Hold the worker
// until the test chooses exactly which side of a write it should run on.
async function project(t) {
  const baseDir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-receipt-'));
  const configFile = path.join(baseDir, 'tmf.config.json');
  await writeJson(configFile, exampleConfig());
  const old = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  const launches = [];
  t.mock.method(childProcess, 'spawn', (_, [file, requestFile, statusFile]) => {
    assert.equal(file, worker);
    launches.push({ requestFile, statusFile });
    return { pid: process.pid, unref() {} };
  });
  syncBuiltinESMExports();
  t.after(async () => {
    t.mock.restoreAll();
    syncBuiltinESMExports();
    if (old === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER;
    else process.env.TMF_BACKGROUND_LAUNCHER = old;
    await fs.rm(baseDir, { recursive: true, force: true });
  });
  return { args: { baseDir, configFile, jobId: 'train' }, launches };
}

test('recording a launch cannot rename a queued snapshot over a worker update', async (t) => {
  const { args } = await project(t);
  const rename = fs.rename;
  let writes = 0;
  t.mock.method(fs, 'rename', async (from, to) => {
    if (path.basename(to) === 'status.json' && ++writes === 2) {
      // Force the original race after the launcher read queued, just before
      // it replaced the file. A launcher should publish queued only once.
      await fs.writeFile(to, JSON.stringify({ ...await readJson(to), state: 'running', pid: process.pid }));
    }
    return rename(from, to);
  });
  syncBuiltinESMExports();
  const first = await startBackgroundTraining(args);
  assert.equal(writes, 1);
  assert.equal(first.launcher, 'direct');
  assert.equal(first.pid, process.pid);
  const queued = await readJson(first.statusFile);
  assert.equal(queued.launcher, undefined);
  await writeJson(first.statusFile, { ...queued, state: 'running', pid: process.pid });
  const current = await backgroundTrainingStatus({ ...args, requestId: first.requestId });
  assert.equal(current.state, 'running');
  assert.equal(current.launcher, 'direct');
});

test('failure to persist launch metadata cannot fail a worker that already started', async (t) => {
  const { args, launches } = await project(t);
  const rename = fs.rename;
  t.mock.method(fs, 'rename', async (from, to) => {
    if (path.basename(to) === 'launch.json') {
      const { statusFile } = launches[0];
      await writeJson(statusFile, { ...await readJson(statusFile), state: 'running', pid: process.pid });
      throw Object.assign(new Error('launch metadata unavailable'), { code: 'EIO' });
    }
    return rename(from, to);
  });
  syncBuiltinESMExports();
  const first = await startBackgroundTraining(args);
  assert.equal(first.state, 'running');
  assert.equal((await startBackgroundTraining({ ...args, retry: true })).attempt, 1);
  assert.equal(launches.length, 1);
});

test('concurrent starts and retries each publish a single attempt', async (t) => {
  const { args, launches } = await project(t);
  const startMany = (opts) => Promise.all(Array.from({ length: 6 }, () => startBackgroundTraining(opts)));
  const receipts = await startMany(args);
  assert.equal(launches.length, 1);
  assert.ok(receipts.every((s) => s.attempt === 1 && s.requestId === receipts[0].requestId));
  const { statusFile } = receipts[0];
  await writeJson(statusFile, { ...await readJson(statusFile), state: 'interrupted' });
  const retried = await startMany({ ...args, retry: true });
  assert.equal(launches.length, 2);
  assert.ok(retried.every((s) => s.attempt === 2));
  assert.equal((await readJson(launches[1].requestFile)).resumeCancelled, true);
  const before = await readJson(statusFile);
  const late = spawnSync(process.execPath, [worker, launches[0].requestFile, statusFile], { encoding: 'utf8' });
  assert.notEqual(late.status, 0);
  assert.deepEqual(await readJson(statusFile), before);
});

test('a second Node thread cannot reserve the job during the queued rename', async (t) => {
  const { args, launches } = await project(t);
  const rename = fs.rename;
  let contention;
  t.mock.method(fs, 'rename', async (from, to) => {
    if (path.basename(to) === 'status.json' && !contention) {
      // Past the writer's last ownership check, before the receipt is visible.
      const contender = new Worker(`
        const { parentPort, workerData } = require('node:worker_threads');
        import(workerData.module).then(async ({ withJobLock }) => {
          try {
            await withJobLock(workerData.root, 'train', () => parentPort.postMessage('entered'), { ttlMs: 1 });
          } catch (err) {
            parentPort.postMessage(err.code);
          }
        });`, { eval: true, execArgv: [], workerData: {
        module: new URL('../src/jobs/runner.mjs', import.meta.url).href,
        root: path.dirname(path.dirname(to)),
      } });
      const exited = once(contender, 'exit');
      [contention] = await once(contender, 'message');
      await exited;
    }
    return rename(from, to);
  });
  syncBuiltinESMExports();
  const first = await startBackgroundTraining(args);
  assert.equal(contention, 'JOB_LOCKED');
  assert.equal((await startBackgroundTraining(args)).attempt, first.attempt);
  assert.equal(launches.length, 1);
});

test('independent module instances respect a live lease even with an expired heartbeat', async (t) => {
  const { args: { baseDir } } = await project(t);
  const other = await import('../src/jobs/runner.mjs?second-instance');
  const run = () => other.withJobLock(baseDir, 'train', () => 'entered', { ttlMs: 1 });
  await withJobLock(baseDir, 'train', async (assertHeld) => {
    const file = path.join(baseDir, 'run.lock', 'owner.json');
    await writeJson(file, { ...await readJson(file), heartbeatAt: new Date(0).toISOString() });
    await assert.rejects(run, { code: 'JOB_LOCKED' });
    await assertHeld();
  }, { refreshMs: 0 });
  assert.equal(await run(), 'entered');
});

test('same pid protects a legacy token but a different process origin permits recovery', async (t) => {
  const { args: { baseDir } } = await project(t);
  const file = path.join(baseDir, 'run.lock', 'owner.json');
  const owner = { host: os.hostname(), pid: process.pid, token: 'legacy', heartbeatAt: new Date(0).toISOString() };
  const run = () => withJobLock(baseDir, 'train', () => 'entered');
  await writeJson(file, owner);
  await assert.rejects(run, { code: 'JOB_LOCKED' });
  await writeJson(file, { ...owner, timeOrigin: 1, heartbeatAt: new Date().toISOString() });
  assert.equal(await run(), 'entered');
  await assert.rejects(fs.access(file), { code: 'ENOENT' });
});

test('a late worker cannot restart a terminal attempt or replace another running worker', async (t) => {
  const { args, launches } = await project(t);
  const { statusFile } = await startBackgroundTraining(args);
  const queued = await readJson(statusFile);
  for (const state of ['running', 'interrupted', 'failed', 'succeeded', 'cancelled']) {
    const saved = { ...queued, state, pid: process.pid };
    await writeJson(statusFile, saved);
    const result = spawnSync(process.execPath, [worker, launches[0].requestFile, statusFile], { encoding: 'utf8' });
    assert.notEqual(result.status, 0);
    assert.deepEqual(await readJson(statusFile), saved, state);
  }
});

test('queued cancellation survives worker startup and requires explicit resume', async (t) => {
  const { args, launches } = await project(t);
  const { requestId, statusFile } = await startBackgroundTraining(args);
  const cancel = () => cancelBackgroundTraining({ ...args, requestId });
  assert.equal((await cancel()).state, 'cancel_requested');
  assert.equal((await cancel()).state, 'cancel_requested');
  const stopped = spawnSync(process.execPath, [worker, launches[0].requestFile, statusFile], { encoding: 'utf8' });
  assert.equal(stopped.status, 130, stopped.stderr);
  assert.equal((await cancel()).state, 'cancelled');
  assert.equal((await startBackgroundTraining({ ...args, retry: true })).state, 'cancelled');
  assert.equal((await startBackgroundTraining({ ...args, resumeCancelled: true })).attempt, 2);
  assert.equal(launches.length, 2);
  await assert.rejects(fs.access(path.join(path.dirname(launches[1].requestFile), 'cancel.json')), { code: 'ENOENT' });
});

test('a failed launch can be retried after a crashed status writer and partial reservation', async (t) => {
  const { args, launches } = await project(t);
  const old = process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX;
  process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX = 'not-a-size';
  let first;
  try {
    first = await startBackgroundTraining(args);
  } finally {
    if (old === undefined) delete process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX;
    else process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX = old;
  }
  assert.equal(first.state, 'failed');
  assert.equal(first.error.code, 'WORKER_LAUNCH_FAILED');
  assert.equal(launches.length, 0);
  const dir = path.dirname(first.statusFile);
  const lock = path.join(path.dirname(dir), 'run.lock');
  const dead = spawnSync(process.execPath, ['-e', '0']).pid;
  await writeJson(path.join(lock, 'owner.json'), { host: os.hostname(), pid: dead, token: 'dead' });
  await fs.mkdir(path.join(dir, 'attempt-2'));
  assert.equal((await startBackgroundTraining(args)).state, 'failed');
  const second = await startBackgroundTraining({ ...args, retry: true });
  assert.equal(second.attempt, 2);
  assert.equal(second.state, 'queued');
  assert.equal(launches.length, 1);
  await assert.rejects(fs.access(lock), { code: 'ENOENT' });
});

test('a delayed cancellation or completion cannot mutate a newer attempt', async (t) => {
  const { args } = await project(t);
  const first = await startBackgroundTraining(args);
  const { statusFile } = first;
  const next = { ...await readJson(statusFile), state: 'running', pid: process.pid, attempt: 2 };
  await writeJson(statusFile, next);
  const stale = await updateTrainingAttempt(statusFile, first, ['queued', 'running'], () => {
    assert.fail('a stale writer must not even run its side effects');
  });
  assert.equal(stale, null);
  assert.deepEqual(await readJson(statusFile), next);
});

// Interleave an operation between reading the receipt and checking liveness.
function afterFirstRead(t, statusFile, fn) {
  const read = fs.readFile;
  let seen = false;
  t.mock.method(fs, 'readFile', async (file, ...rest) => {
    const bytes = await read(file, ...rest);
    if (file === statusFile && !seen) {
      seen = true;
      await fn();
    }
    return bytes;
  });
  syncBuiltinESMExports();
}

for (const state of ['queued', 'running']) {
  test(`cancelling a stale ${state} receipt cannot cancel a ${state} retry during recovery`, async (t) => {
    const { args, launches } = await project(t);
    const { statusFile, requestId } = await startBackgroundTraining(args);
    const expired = new Date(0).toISOString();
    const first = { ...await readJson(statusFile), state, createdAt: expired };
    if (state === 'running') {
      first.pid = spawnSync(process.execPath, ['-e', '0']).pid;
      first.startedAt = expired;
    }
    await fs.unlink(path.join(path.dirname(launches[0].requestFile), 'launch.json'));
    await writeJson(statusFile, first);
    const kill = process.kill;
    const signals = [];
    t.mock.method(process, 'kill', (pid, signal) => signal === 0 ? kill(pid, 0) : signals.push([pid, signal]));
    let retry;
    afterFirstRead(t, statusFile, async () => {
      await startBackgroundTraining({ ...args, retry: true });
      retry = await readJson(statusFile);
      if (state === 'running') {
        retry = { ...retry, state, pid: process.pid, startedAt: new Date().toISOString() };
        await writeJson(statusFile, retry);
      }
    });
    const result = await cancelBackgroundTraining({ ...args, requestId });
    assert.equal(result.attempt, 2);
    assert.equal(result.state, state);
    assert.deepEqual(signals, []);
    assert.deepEqual(await readJson(statusFile), retry);
    for (const { requestFile } of launches) {
      await assert.rejects(fs.access(path.join(path.dirname(requestFile), 'cancel.json')), { code: 'ENOENT' });
    }
  });
}

test('cancel reconciles an abandoned queue without inventing an operator cancellation', async (t) => {
  const { args, launches } = await project(t);
  const { statusFile, requestId } = await startBackgroundTraining(args);
  const dir = path.dirname(launches[0].requestFile);
  await fs.unlink(path.join(dir, 'launch.json'));
  await writeJson(statusFile, { ...await readJson(statusFile), createdAt: new Date(0).toISOString() });
  const cancel = () => cancelBackgroundTraining({ ...args, requestId });
  assert.equal((await cancel()).state, 'interrupted');
  assert.equal((await cancel()).state, 'interrupted');
  await assert.rejects(fs.access(path.join(dir, 'cancel.json')), { code: 'ENOENT' });
});

test('cancellation follows a queued worker into running on the same attempt', async (t) => {
  const { args, launches } = await project(t);
  const { statusFile, requestId } = await startBackgroundTraining(args);
  const signals = [];
  t.mock.method(process, 'kill', (pid, signal) => signal === 0 || signals.push([pid, signal]));
  afterFirstRead(t, statusFile, async () => {
    await writeJson(statusFile, { ...await readJson(statusFile), state: 'running', pid: process.pid });
  });
  await cancelBackgroundTraining({ ...args, requestId });
  assert.deepEqual(signals, [[process.pid, 'SIGTERM']]);
  await fs.access(path.join(path.dirname(launches[0].requestFile), 'cancel.json'));
});

test('separate processes cannot both claim the same queued attempt', async (t) => {
  const { args } = await project(t);
  const { statusFile, requestId, attempt } = await startBackgroundTraining(args);
  const exec = promisify(childProcess.execFile);
  const source = `
    import { updateTrainingAttempt } from ${JSON.stringify(new URL('../src/jobs/training-status.mjs', import.meta.url).href)};
    const result = await updateTrainingAttempt(process.argv[1], ${JSON.stringify({ requestId, attempt })}, ['queued'], async current => {
      await new Promise(resolve => setTimeout(resolve, 50));
      return { ...current, state: 'running', pid: process.pid };
    });
    console.log(result?.pid ?? 0);`;
  const claims = await Promise.all(Array.from({ length: 4 }, () =>
    exec(process.execPath, ['--input-type=module', '-e', source, statusFile])));
  const winners = claims.map(({ stdout }) => Number(stdout.trim())).filter(Boolean);
  assert.deepEqual(winners, [(await readJson(statusFile)).pid]);
});

test('contention never replays a failing status update and always releases the lease', async (t) => {
  const { args } = await project(t);
  const dir = args.baseDir;
  const options = { waitMs: 5000 };
  let calls = 0;
  const run = () => withJobLock(dir, 'test', async () => {
    calls++;
    throw Object.assign(new Error('failure after a side effect'), { code: 'JOB_LOCKED' });
  }, options);
  await Promise.all(Array.from({ length: 8 }, () => assert.rejects(run, /failure after a side effect/)));
  assert.equal(calls, 8);
  await assert.rejects(fs.access(path.join(dir, 'run.lock')), { code: 'ENOENT' });
});

test('a transient Windows sharing violation is retried only during acquisition',
  { skip: process.platform !== 'win32' }, async (t) => {
    const { args } = await project(t);
    const mkdir = fs.mkdir;
    let tries = 0;
    t.mock.method(fs, 'mkdir', async (dir, ...rest) => {
      if (path.basename(dir) === 'run.lock' && ++tries === 1) {
        throw Object.assign(new Error('directory still closing'), { code: 'EPERM' });
      }
      return mkdir(dir, ...rest);
    });
    syncBuiltinESMExports();
    let effects = 0;
    await assert.rejects(withJobLock(args.baseDir, 'test', async () => {
      effects++;
      throw Object.assign(new Error('write denied'), { code: 'EPERM' });
    }, { waitMs: 5000 }), /write denied/);
    assert.equal(tries, 2);
    assert.equal(effects, 1);
  });

test('a cancel marker is durable even if the canceller died before publishing its receipt', async (t) => {
  const { args, launches } = await project(t);
  const { statusFile, requestId } = await startBackgroundTraining(args);
  const dir = path.dirname(launches[0].requestFile);
  await writeJson(path.join(dir, 'cancel.json'), {});
  const poll = () => backgroundTrainingStatus({ ...args, requestId });
  assert.equal((await poll()).state, 'cancel_requested');
  await fs.unlink(path.join(dir, 'launch.json'));
  await writeJson(statusFile, { ...await readJson(statusFile), createdAt: new Date(0).toISOString() });
  assert.equal((await poll()).state, 'cancelled');
  assert.equal((await readJson(statusFile)).state, 'cancelled');
});

test('a stale poll cannot reconcile over a result published while checking the pid', async (t) => {
  const { args } = await project(t);
  const { statusFile, requestId } = await startBackgroundTraining(args);
  const running = { ...await readJson(statusFile), state: 'running', startedAt: new Date().toISOString(),
    pid: spawnSync(process.execPath, ['-e', '0']).pid };
  await writeJson(statusFile, running);
  const final = { ...running, state: 'succeeded', checkpoint: 'final.json' };
  let published = false;
  afterFirstRead(t, statusFile, async () => {
    published = true;
    await writeJson(statusFile, final);
  });
  const status = await backgroundTrainingStatus({ ...args, requestId });
  assert.ok(published);
  assert.equal(status.state, 'succeeded');
  assert.equal(status.checkpoint, 'final.json');
  assert.deepEqual(await readJson(statusFile), final);
});

test('recovery distinguishes a system stop from an operator cancel and respects durable success', async (t) => {
  const { args } = await project(t);
  const { statusFile, requestId } = await startBackgroundTraining(args);
  const running = { ...await readJson(statusFile), state: 'running', startedAt: new Date().toISOString(),
    pid: spawnSync(process.execPath, ['-e', '0']).pid };
  const stateFile = path.join(args.baseDir, '.tmf-run', args.jobId, 'state.json');
  const poll = () => backgroundTrainingStatus({ ...args, requestId });
  await writeJson(stateFile, { state: 'cancelled', updatedAt: running.startedAt });
  await writeJson(statusFile, running);
  assert.equal((await poll()).state, 'interrupted');
  await writeJson(path.join(path.dirname(statusFile), 'attempt-1', 'cancel.json'), {});
  await writeJson(statusFile, running);
  assert.equal((await poll()).state, 'cancelled');
  await writeJson(stateFile, { state: 'succeeded', updatedAt: running.startedAt });
  await writeJson(statusFile, running);
  assert.equal((await poll()).state, 'succeeded');
});
