import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { continuation, renderContinuationGate } from 'taskforce-model-foundry/continuation';

const job = { enabled: true, model: 'exact', fallbacks: [] };
const notifier = { ...job, id: 'notifications', delivery: { target: 'owner', mode: 'announce' } };
const pass = () => ({ status: 'passed' });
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
  const c = await setup(t, { receiptMs: 5 });
  const first = await c.tick(job, pass);
  await new Promise(resolve => setTimeout(resolve, 12));
  await assert.rejects(c.attest(first.challenge.nonce, notifier));
  const second = await c.tick(job, assert.fail);
  assert.notEqual(second.challenge.nonce, first.challenge.nonce);
  assert.equal(second.remainingMs, first.remainingMs);
});
