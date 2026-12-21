import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import fs, { mkdtemp, rm } from 'node:fs/promises';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { continuation, renderContinuationGate } from 'taskforce-model-foundry/continuation';

const job = { enabled: true, model: 'exact', fallbacks: [] };
const notifier = { ...job, id: 'notifications', delivery: { target: 'owner', mode: 'announce' } };
const pass = () => ({ status: 'passed' });
const accept = () => ({ ...pass(), accepted: true });
const final = (reserveMs = 0) => [{ name: 'final', reserveMs }];
function clock(t) {
  let now = Date.now();
  t.mock.method(Date, 'now', () => now);
  return ms => { now += ms; };
}

// Simulate a slow checkpoint or a crash just after the durable rename.
// The callback runs before the handler can have seen this request.
function onReservation(t, c, fn) {
  const rename = fs.rename;
  let fired = false;
  const hook = t.mock.method(fs, 'rename', async (src, dst) => {
    await rename(src, dst);
    if (!fired && dst === c.file) {
      const state = JSON.parse(await fs.readFile(dst, 'utf8'));
      if (state.inFlight) {
        fired = true;
        fn(state);
      }
    }
  });
  syncBuiltinESMExports();
  t.after(() => { hook.mock.restore(); syncBuiltinESMExports(); });
}
async function setup(t, overrides = {}) {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-cont-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const policy = { project: 'demo', model: job.model, notifier: notifier.id,
    deadlineMs: Date.now() + 60000, computeMs: 5000, batchMs: 10000, maxSteps: 5,
    receiptMs: 20000, phases: ['prepare', 'check', 'train', 'accept'].map(name =>
      ({ name, reserveMs: name === 'train' ? 5000 : 0 })), ...overrides };
  const api = continuation(dir, policy);
  await api.init();
  return { ...api, dir, policy };
}

test('quiet batch, scoped challenge, single reservation and explicit acceptance', async t => {
  const c = await setup(t);
  assert.match(renderContinuationGate(c.file), /nextDueAt/);
  const s = await c.tick(job, pass);
  assert.equal(s.phase, 'train');
  assert.deepEqual(s.notices, []);
  const { nonce } = s.challenge;
  await assert.rejects(c.attest('wrong', notifier));
  await assert.rejects(c.attest(nonce, { ...notifier, enabled: false }));
  await assert.rejects(c.attest(nonce, { ...notifier, fallbacks: ['other'] }));
  await c.attest(nonce, notifier);
  await assert.rejects(c.attest(nonce, notifier));
  const done = await c.tick(job, () => ({ ...pass(), accepted: true }));
  assert.equal(done.status, 'complete');
  assert.equal(done.remainingMs, 0);
  assert.deepEqual(done.notices.map(n => n.event), ['passed', 'accepted']);
  await assert.rejects(c.attest(nonce, notifier));
  assert.deepEqual(await c.tick(job, assert.fail), done);
});

test('crash recovery reconciles the same ID without charging twice', async t => {
  const c = await setup(t);
  const s = await c.tick(job, pass);
  await c.attest(s.challenge.nonce, notifier);
  let id;
  await assert.rejects(c.tick(job, x => {
    id = x.requestId;
    throw Error('lost response');
  }), /lost response/);
  const result = await continuation(c.dir, c.policy).tick(job, x => {
    assert.equal(x.requestId, id);
    assert.equal(x.reconcileOnly, true);
    return { status: 'waiting', started: true, delayMs: 5000 };
  });
  assert.equal(result.remainingMs, 0);
  assert.equal(result.notices.length, 1);
  await c.tick(job, assert.fail);
});

test('bounds, changed policy, wrong route and missing acceptance', async t => {
  const c = await setup(t, { maxSteps: 1, computeMs: 100 });
  assert.equal((await c.tick(job, pass)).phase, 'check');
  await c.tick(job, pass);
  assert.equal((await c.tick(job, assert.fail)).status, 'blocked');
  await assert.rejects(continuation(c.dir, { ...c.policy, computeMs: 500 }).init());
  await assert.rejects(c.tick({ ...job, model: 'other' }, pass));
  const x = await setup(t, { phases: [{ name: 'final', reserveMs: 0 }] });
  assert.equal((await x.tick(job, pass)).status, 'blocked');
  const y = await setup(t, { deadlineMs: Date.now() - 100 });
  assert.equal((await y.tick(job, assert.fail)).reason, 'deadline');
});

test('concurrent worker cannot enter', async t => {
  const c = await setup(t);
  await c.tick(job, async () => {
    await assert.rejects(c.tick(job, pass), { code: 'JOB_LOCKED' });
    return { status: 'waiting', delayMs: 5000 };
  });
});

test('expired challenge is replaced, not replayed', async t => {
  const advance = clock(t);
  const c = await setup(t, { receiptMs: 5 });
  const first = await c.tick(job, pass);
  advance(5);
  await assert.rejects(c.attest(first.challenge.nonce, notifier));
  const second = await c.tick(job, assert.fail);
  assert.notEqual(second.challenge.nonce, first.challenge.nonce);
  assert.equal(second.remainingMs, first.remainingMs);
});

for (const reserveMs of [0, 5000]) {
  test(`batch expiry before dispatch yields and releases only the unstarted reservation (${reserveMs} ms)`, async t => {
    const advance = clock(t);
    const c = await setup(t, { batchMs: 10, phases: final(reserveMs) });
    let nonce;
    if (reserveMs) {
      nonce = (await c.tick(job, assert.fail)).challenge.nonce;
      await c.attest(nonce, notifier);
    }
    let unusedId;
    onReservation(t, c, state => {
      unusedId = state.inFlight.requestId;
      assert.equal(state.remainingMs, c.policy.computeMs - reserveMs);
      advance(10);
    });
    const yielded = await c.tick(job, assert.fail);
    assert.equal(yielded.status, 'active');
    assert.equal(yielded.inFlight, undefined);
    assert.equal(yielded.remainingMs, c.policy.computeMs);
    assert.deepEqual(yielded.notices, []);
    assert.ok(Date.parse(yielded.nextDueAt) <= Date.now());
    const restarted = continuation(c.dir, c.policy);
    assert.deepEqual(await restarted.init(), yielded);
    if (reserveMs) {
      await assert.rejects(restarted.attest(nonce, notifier));
      const fresh = (await restarted.tick(job, assert.fail)).challenge;
      assert.notEqual(fresh.nonce, nonce);
      await restarted.attest(fresh.nonce, notifier);
    }
    const done = await restarted.tick(job, x => {
      assert.equal(x.reconcileOnly, false);
      assert.notEqual(x.requestId, unusedId);
      return accept();
    });
    assert.equal(done.status, 'complete');
    assert.equal(done.remainingMs, c.policy.computeMs - reserveMs);
  });
}

test('a crash after reservation preserves the charge and only permits inspection', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: final(5000) });
  await c.attest((await c.tick(job, assert.fail)).challenge.nonce, notifier);
  let id;
  onReservation(t, c, state => {
    id = state.inFlight.requestId;
    advance(c.policy.batchMs);
    throw Error('crashed after rename');
  });
  await assert.rejects(c.tick(job, assert.fail), /crashed after rename/);
  const done = await continuation(c.dir, c.policy).tick(job, x => {
    assert.equal(x.reconcileOnly, true);
    assert.equal(x.requestId, id);
    return accept();
  });
  assert.equal(done.remainingMs, 0);
  assert.equal(done.status, 'complete');
});

test('a confirmation expiring during reservation cannot authorize dispatch', async t => {
  const advance = clock(t);
  const c = await setup(t, { receiptMs: 10, phases: final(5000) });
  const nonce = (await c.tick(job, assert.fail)).challenge.nonce;
  await c.attest(nonce, notifier);
  onReservation(t, c, () => advance(10));
  const s = await c.tick(job, assert.fail);
  assert.equal(s.status, 'active');
  assert.equal(s.remainingMs, c.policy.computeMs);
  assert.equal(s.inFlight, undefined);
  assert.notEqual((await c.tick(job, assert.fail)).challenge.nonce, nonce);
});

test('a batch exhausted during the lease check keeps an earlier request for inspection', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: final(5000) });
  await c.attest((await c.tick(job, assert.fail)).challenge.nonce, notifier);
  const waiting = await c.tick(job, () => ({ status: 'waiting', started: true, delayMs: 1 }));
  advance(1);
  const read = fs.readFile;
  let delayed = false;
  const hook = t.mock.method(fs, 'readFile', async (file, ...args) => {
    const bytes = await read(file, ...args);
    if (!delayed && basename(file) === 'owner.json') {
      delayed = true;
      advance(c.policy.batchMs);
    }
    return bytes;
  });
  syncBuiltinESMExports();
  t.after(() => { hook.mock.restore(); syncBuiltinESMExports(); });
  const yielded = await c.tick(job, assert.fail);
  assert.ok(delayed);
  assert.equal(yielded.status, 'active');
  assert.ok(yielded.revision > waiting.revision);
  assert.deepEqual(yielded.inFlight, waiting.inFlight);
  assert.deepEqual(yielded.notices, waiting.notices);
  assert.equal(yielded.remainingMs, 0);
  const done = await continuation(c.dir, c.policy).tick(job, x => {
    assert.equal(x.requestId, waiting.inFlight.requestId);
    assert.equal(x.reconcileOnly, true);
    return accept();
  });
  assert.equal(done.status, 'complete');
  assert.equal(done.remainingMs, 0);
});

test('a reservation must still fit the remaining deadline at dispatch', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: final(5000), deadlineMs: Date.now() + 5000 });
  await c.attest((await c.tick(job, assert.fail)).challenge.nonce, notifier);
  onReservation(t, c, () => advance(1));
  const s = await c.tick(job, assert.fail);
  assert.equal(s.status, 'blocked');
  assert.equal(s.reason, 'compute or deadline');
  assert.equal(s.remainingMs, c.policy.computeMs);
  assert.equal(s.inFlight, undefined);
});

test('absolute deadline wins over batch expiry during reservation', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: final(5000) });
  await c.attest((await c.tick(job, assert.fail)).challenge.nonce, notifier);
  onReservation(t, c, () => advance(60000));
  const s = await c.tick(job, assert.fail);
  assert.equal(s.status, 'blocked');
  assert.equal(s.reason, 'deadline');
  assert.equal(s.remainingMs, c.policy.computeMs);
  assert.equal(s.inFlight, undefined);
});

for (const mode of ['final', 'intermediate', 'waiting', 'reconcile']) {
  test(`deadline rejects a late ${mode} result before applying any effects`, async t => {
    const advance = clock(t);
    const c = await setup(t, { phases: mode === 'intermediate'
      ? [{ name: 'check', reserveMs: 0 }, ...final()] : final() });
    if (mode === 'reconcile') {
      await c.tick(job, () => ({ status: 'waiting', delayMs: 1 }));
      advance(1);
    }
    let id;
    const s = await c.tick(job, x => {
      assert.equal(x.reconcileOnly, mode === 'reconcile');
      id = x.requestId;
      advance(x.deadlineMs - Date.now() + (mode === 'final' ? 0 : 1));
      return mode === 'waiting' ? { status: 'waiting', delayMs: 1, started: true }
        : { ...accept(), milestone: true };
    });
    assert.equal(s.status, 'blocked');
    assert.equal(s.reason, 'deadline');
    assert.equal(s.inFlight.requestId, id);
    assert.equal(s.index, 0);
    assert.equal(s.nextDueAt, null);
    assert.deepEqual(s.notices.map(n => n.event), ['blocked']);
    assert.deepEqual(await continuation(c.dir, c.policy).tick(job, assert.fail), s);
  });
}

test('a completed step survives batch expiry before the absolute deadline', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: [{ name: 'first', reserveMs: 0 }, ...final()] });
  const s = await c.tick(job, () => { advance(c.policy.batchMs); return pass(); });
  assert.equal(s.phase, 'final');
  assert.equal(s.status, 'active');
  const done = await c.tick(job, x => { advance(x.deadlineMs - Date.now() - 1); return accept(); });
  assert.equal(done.status, 'complete');
});

test('blocking retires outstanding challenges and rejects late attestations', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: final(5000), deadlineMs: Date.now() + 6000 });
  const { challenge } = await c.tick(job, assert.fail);
  advance(1001);
  assert.ok(Date.now() < challenge.until);
  const stopped = await c.tick(job, assert.fail);
  assert.equal(stopped.status, 'blocked');
  await assert.rejects(c.attest(challenge.nonce, notifier), /stale/);
  assert.equal(stopped.challenge, undefined);
  assert.equal(stopped.nextDueAt, null);
  assert.deepEqual(await c.init(), stopped);
});

for (const status of ['blocked', 'complete']) {
  test(`attest leaves legacy ${status} states with residual challenges untouched`, async t => {
    const c = await setup(t);
    const s = await c.tick(job, pass);
    const raw = JSON.stringify({ ...s, status, nextDueAt: null });
    await fs.writeFile(c.file, raw);
    await assert.rejects(c.attest(s.challenge.nonce, notifier), /stale/);
    assert.equal(await fs.readFile(c.file, 'utf8'), raw);
  });
}

const watched = { name: 'train', reserveMs: 5000, training: { stallMs: 100, maxSteps: 20 } };
const waiting = { status: 'waiting', delayMs: 1000, started: true };
const sample = step => ({ ...waiting, attemptId: 'current', progress: {
  format: 'tmf-train-progress-v1', step, maxSteps: 20, checkpointStep: 0, attemptId: 'current',
} });

async function handoff(t) {
  const c = await setup(t, { phases: [{ name: 'prepare', reserveMs: 0 }, watched] });
  const state = await c.tick(job, pass, { prepareOnly: true });
  assert.equal(state.phase, 'train');
  await c.attest(state.challenge.nonce, notifier);
  return c;
}

test('CPU-only handoff preserves confirmed reservation for a separate tick', async t => {
  clock(t);
  const c = await handoff(t);
  const state = await c.tick(job, assert.fail, { prepareOnly: true });
  assert.equal(state.remainingMs, 5000);
  assert.equal(state.inFlight, undefined);
  const launched = await c.tick(job, () => waiting);
  assert.equal(launched.remainingMs, 0);
  assert.deepEqual(launched.notices, []);
});

test('expired CPU handoff is replaced, not consumed', async t => {
  const advance = clock(t);
  const c = await handoff(t);
  advance(20001);
  const state = await c.tick(job, assert.fail, { prepareOnly: true });
  assert.equal(state.remainingMs, 5000);
  assert.equal(state.challenge.confirmed, undefined);
});

test('heartbeats and repeated steps cannot suppress stalls or repeat launches', async t => {
  const advance = clock(t);
  const c = await handoff(t);
  const first = await c.tick(job, () => sample(1));
  for (const result of [sample(1), waiting, sample(2)]) {
    advance(100);
    const state = await c.tick(job, ctx => {
      assert.equal(ctx.requestId, first.inFlight.requestId);
      assert.equal(ctx.reconcileOnly, true);
      return result;
    });
    assert.deepEqual(state.notices.map(n => n.event), ['started', 'stalled']);
  }
  advance(100);
  const done = await c.tick(job, ctx => ({ ...accept(), requestId: ctx.requestId, terminal: 'succeeded' }));
  assert.equal(done.status, 'complete');
});

test('reject stale attempt, regression and bare success', async t => {
  const advance = clock(t);
  for (const result of [{ ...sample(2), attemptId: 'other' }, sample(0), accept()]) {
    const c = await handoff(t);
    await c.tick(job, () => sample(1));
    advance(100);
    const state = await c.tick(job, () => result);
    assert.equal(state.status, 'blocked');
    assert.ok(state.inFlight);
  }
});

test('worker environment excludes secrets and fails closed without CUDA', async t => {
  const { trainingWorkerEnv } = await import('taskforce-model-foundry/continuation');
  const env = { PATH: '/bin', API_TOKEN: 'not-forwarded' };
  assert.deepEqual(await trainingWorkerEnv({ env }), { PATH: '/bin', TMF_DEVICE: 'cpu', TMF_PYTHON: 'python3' });
  await assert.rejects(trainingWorkerEnv({ env, loadIn4Bit: true }), /requires/);
  env.TMF_DEVICE = 'cuda';
  env.TMF_PYTHON = join((await setup(t)).dir, 'mock-python');
  await assert.rejects(trainingWorkerEnv({ env }), /CUDA preflight/);
  env.CUDA_VISIBLE_DEVICES = '2';
  // Exercise the real missing-executable path above, then inspect the spawn
  // contract without assuming a POSIX shell, Python installation or GPU.
  const original = childProcess.execFile;
  // Replace the function itself so its native promisify hook cannot bypass the mock.
  childProcess.execFile = t.mock.fn((file, args, options, callback) => {
    assert.equal(file, env.TMF_PYTHON);
    assert.equal(args[0], '-c');
    assert.match(args[1], /torch\.cuda\.is_available\(\)/);
    assert.match(args[1], /torch\.cuda\.device_count\(\)/);
    assert.equal(options.env.TMF_DEVICE, 'cuda');
    assert.equal(options.env.CUDA_VISIBLE_DEVICES, '2');
    assert.equal(options.env.API_TOKEN, undefined);
    assert.equal(options.timeout, 30000);
    callback(null, '', '');
  });
  syncBuiltinESMExports();
  t.after(() => { childProcess.execFile = original; syncBuiltinESMExports(); });
  assert.equal((await trainingWorkerEnv({ env, loadIn4Bit: true })).TMF_DEVICE, 'cuda');
  assert.equal(childProcess.execFile.mock.callCount(), 1);
});

test('repeated prepare-only ticks report a stuck handoff once without dispatch', async t => {
  const advance = clock(t);
  const c = await handoff(t);
  for (let i = 0; i < 2; i++) {
    advance(100);
    const state = await c.tick(job, assert.fail, { prepareOnly: true });
    assert.deepEqual(state.notices.map(n => n.event), ['handoff-stalled']);
    assert.equal(state.remainingMs, 5000);
  }
});

const prepare = { prepareOnly: true };
const events = s => s.notices.map(n => n.event);
const loading = { ...waiting, attemptId: 'current', progress: null };
function checkpoint(step, checkpointStep) {
  const result = sample(step);
  result.progress.checkpointStep = checkpointStep;
  return result;
}

test('a loading attempt survives restart and cannot be replaced even with matching new evidence', async t => {
  const advance = clock(t);
  const switched = sample(1);
  switched.attemptId = switched.progress.attemptId = 'replacement';
  for (const result of [switched, { ...loading, attemptId: 'replacement' },
    { ...loading, attemptId: '  ' }, { ...loading, attemptId: 1 },
    { ...accept(), terminal: 'succeeded', attemptId: 'replacement' }]) {
    const c = await handoff(t);
    const first = await c.tick(job, () => loading);
    assert.equal(first.inFlight.attemptId, 'current');
    advance(100);
    const stopped = await continuation(c.dir, c.policy).tick(job, ctx => {
      assert.equal(ctx.reconcileOnly, true);
      assert.equal(ctx.attemptId, 'current');
      return { ...result, requestId: ctx.requestId };
    });
    assert.equal(stopped.status, 'blocked');
    assert.deepEqual(stopped.inFlight, first.inFlight);
    assert.deepEqual(events(stopped), ['blocked']);
  }
});

test('loading can precede the spec but only a positive step counts as progress', async t => {
  const advance = clock(t);
  const c = await handoff(t);
  const first = await c.tick(job, () => ({ ...waiting, delayMs: 20 }));
  advance(20);
  const bound = await c.tick(job, () => loading);
  assert.equal(bound.inFlight.attemptId, 'current');
  assert.equal(bound.inFlight.progressAt, first.inFlight.progressAt);
  advance(80);
  const stalled = await c.tick(job, () => sample(0));
  assert.deepEqual(events(stalled), ['stalled']);
  advance(100);
  const started = await c.tick(job, () => sample(1));
  assert.deepEqual(events(started), ['stalled', 'started']);
});

test('checkpoint high water mark survives same-step saves, loading and restart', async t => {
  const advance = clock(t);
  for (const next of [checkpoint(10, 9), checkpoint(11, 0), checkpoint(11, 12), checkpoint(11, 10.5)]) {
    const c = await handoff(t);
    const start = await c.tick(job, () => ({ ...checkpoint(10, 0), delayMs: 10 }));
    advance(10);
    const saved = await c.tick(job, () => checkpoint(10, 10));
    assert.equal(saved.inFlight.checkpointStep, 10);
    assert.equal(saved.inFlight.progressAt, start.inFlight.progressAt);
    advance(90);
    const stalled = await c.tick(job, () => loading);
    assert.deepEqual(events(stalled), ['started', 'stalled']);
    advance(100);
    const stopped = await continuation(c.dir, c.policy).tick(job, () => next);
    assert.equal(stopped.status, 'blocked');
    assert.deepEqual(stopped.inFlight, stalled.inFlight);
  }
});

test('a checkpoint can lag across steps and advance at the final step', async t => {
  const advance = clock(t);
  const c = await handoff(t);
  for (const result of [checkpoint(10, 10), checkpoint(11, 10), checkpoint(20, 20)]) {
    const s = await c.tick(job, () => result);
    assert.equal(s.inFlight.checkpointStep, result.progress.checkpointStep);
    assert.equal(s.status, 'active');
    assert.deepEqual(events(s), ['started']);
    advance(100);
  }
});

test('an unconfirmed challenge wakes at the handoff bound even before a short deadline', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: [watched], deadlineMs: Date.now() + 6000 });
  const first = await c.tick(job, assert.fail, prepare);
  advance(1);
  const polling = await c.tick(job, assert.fail, prepare);
  assert.equal(Date.parse(polling.nextDueAt), first.handoffAt + 100);
  advance(98);
  assert.deepEqual(await c.tick(job, assert.fail, prepare), polling);
  advance(1);
  const stalled = await continuation(c.dir, c.policy).tick(job, assert.fail, prepare);
  assert.deepEqual(events(stalled), ['handoff-stalled']);
  assert.deepEqual(stalled.challenge, first.challenge);
  await c.attest(first.challenge.nonce, notifier);
  const started = await c.tick(job, () => sample(1));
  assert.deepEqual(events(started), ['handoff-stalled', 'started']);
});

test('handoff starts on phase entry across init, batch boundaries and receipt renewals', async t => {
  const advance = clock(t);
  for (const phases of [[watched], [{ name: 'prepare', reserveMs: 0 }, watched]]) {
    const c = await setup(t, { phases, maxSteps: 1, receiptMs: 40 });
    const entry = phases.length === 1 ? await c.init() : await c.tick(job, pass, prepare);
    assert.equal(entry.handoffAt, Date.now());
    advance(50);
    const first = await c.tick(job, assert.fail, prepare);
    advance(40);
    const renewed = await c.tick(job, assert.fail, prepare);
    assert.notEqual(renewed.challenge.nonce, first.challenge.nonce);
    assert.deepEqual(events(renewed), []);
    advance(10);
    assert.deepEqual(events(await c.tick(job, assert.fail, prepare)), ['handoff-stalled']);
  }
});

function gate(c, recoveryMs) {
  const body = renderContinuationGate(c.file, { recoveryMs });
  const evaluate = new Function('exec', 'trigger', 'return (async () => {' + body + '})();');
  const exec = async () => ({ status: 'completed', exitCode: 0, aggregated: await fs.readFile(c.file, 'utf8') });
  let state;
  return async () => {
    const result = await evaluate(exec, { state });
    state = result.state;
    return result;
  };
}

test('confirmed handoff and missing reconciler wake the gate before its recovery interval', async t => {
  const advance = clock(t);
  for (const launched of [false, true]) {
    const c = await handoff(t);
    if (launched) await c.tick(job, () => ({ ...sample(1), delayMs: 10 }));
    const check = gate(c, 1000);
    advance(10);
    assert.equal((await check()).fire, true);
    const before = await c.init();
    assert.deepEqual(await c.tick(job, assert.fail, prepare), before);
    advance(89);
    assert.equal((await check()).fire, false);
    advance(1);
    assert.equal((await check()).fire, true);
    const stalled = await c.tick(job, assert.fail, prepare);
    assert.deepEqual(events(stalled), launched ? ['started', 'stalled'] : ['handoff-stalled']);
    assert.deepEqual(stalled.inFlight, before.inFlight);
    assert.equal(stalled.remainingMs, before.remainingMs);
    assert.equal((await check()).fire, true);
    assert.deepEqual(await c.tick(job, assert.fail, prepare), stalled);
    advance(1000);
    assert.match((await check()).message, /^NO_PROGRESS/);
    assert.deepEqual(await c.tick(job, assert.fail, prepare), stalled);
    const done = await c.tick(job, ctx => {
      assert.equal(ctx.reconcileOnly, launched);
      if (launched) assert.equal(ctx.requestId, before.inFlight.requestId);
      return { ...accept(), terminal: 'succeeded', requestId: ctx.requestId };
    });
    assert.equal(done.status, 'complete');
    assert.equal(done.remainingMs, 0);
    assert.equal((await check()).fire, false);
  }
});

test('a lost dispatch response stays charged and observable until the deadline', async t => {
  const advance = clock(t);
  const c = await handoff(t);
  let id;
  await assert.rejects(c.tick(job, ctx => {
    id = ctx.requestId;
    throw Error('lost response');
  }), /lost response/);
  const restarted = continuation(c.dir, c.policy);
  advance(100);
  const s = await restarted.tick(job, assert.fail, prepare);
  assert.deepEqual(events(s), ['stalled']);
  assert.equal(s.inFlight.requestId, id);
  assert.equal(s.remainingMs, 0);
  const check = gate(c, 120000);
  assert.equal((await check()).fire, true);
  advance(c.policy.deadlineMs - Date.now());
  assert.equal((await check()).fire, true);
  const stopped = await restarted.tick(job, assert.fail, prepare);
  assert.equal(stopped.reason, 'deadline');
  assert.equal(stopped.watchAt, undefined);
  assert.deepEqual(stopped.inFlight, s.inFlight);
  assert.deepEqual(events(stopped), ['stalled', 'blocked']);
});

test('expiry wakes a confirmed handoff without postponing its stall or reusing its nonce', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: [watched], receiptMs: 50 });
  const first = await c.tick(job, assert.fail, prepare);
  await c.attest(first.challenge.nonce, notifier);
  const check = gate(c, 5000);
  assert.equal((await check()).fire, true);
  await c.tick(job, assert.fail, prepare);
  advance(50);
  assert.equal((await check()).fire, true);
  const next = await c.tick(job, assert.fail, prepare);
  assert.notEqual(next.challenge.nonce, first.challenge.nonce);
  await assert.rejects(c.attest(first.challenge.nonce, notifier));
  await c.attest(next.challenge.nonce, notifier);
  advance(50);
  const overdue = await c.tick(job, assert.fail, prepare);
  assert.deepEqual(events(overdue), ['handoff-stalled']);
  assert.notEqual(overdue.challenge.nonce, next.challenge.nonce);
  assert.equal(overdue.remainingMs, 5000);
});

test('consecutive training phases use independent timers, identities and checkpoint bounds', async t => {
  const advance = clock(t);
  const c = await setup(t, { computeMs: 10000, phases: [watched, { ...watched, name: 'retune' }, ...final()] });
  for (const [index, id] of ['A', 'B'].entries()) {
    const entry = await c.init();
    assert.equal(entry.handoffAt, Date.now());
    advance(100);
    const request = await c.tick(job, assert.fail, prepare);
    await c.attest(request.challenge.nonce, notifier);
    const row = index ? checkpoint(1, 0) : checkpoint(20, 20);
    row.attemptId = row.progress.attemptId = id;
    const started = await c.tick(job, () => row);
    assert.equal(started.inFlight.attemptId, id);
    advance(100);
    const stalled = await c.tick(job, assert.fail, prepare);
    assert.deepEqual(stalled.notices.filter(n => n.index === index).map(n => n.event),
      ['handoff-stalled', 'started', 'stalled']);
    const next = await c.tick(job, ctx => {
      if (ctx.phase === 'final') return { status: 'waiting', delayMs: 1 };
      return { ...pass(), requestId: ctx.requestId, attemptId: id, terminal: 'succeeded' };
    });
    assert.equal(next.index, index + 1);
  }
  const finalState = await c.init();
  assert.equal(finalState.handoffAt, undefined);
  assert.equal(finalState.watchAt, undefined);
  assert.equal(finalState.remainingMs, 0);
  advance(1);
  assert.equal((await c.tick(job, accept)).status, 'complete');
});

test('absolute deadline wins when it coincides with a missing first step', async t => {
  const advance = clock(t);
  const c = await setup(t, { phases: [{ ...watched, reserveMs: 100 }], deadlineMs: Date.now() + 100 });
  await c.attest((await c.tick(job, assert.fail)).challenge.nonce, notifier);
  const first = await c.tick(job, () => loading);
  advance(100);
  const stopped = await c.tick(job, assert.fail, prepare);
  assert.deepEqual(events(stopped), ['blocked']);
  assert.equal(stopped.reason, 'deadline');
  assert.deepEqual(stopped.inFlight, first.inFlight);
});
