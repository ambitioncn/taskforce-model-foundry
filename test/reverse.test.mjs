import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { reverseLearning as run } from 'taskforce-model-foundry';
import { fixture } from '../examples/reverse.mjs';

const setup = async (name = 'scene') => fixture(name, await mkdtemp(join(tmpdir(), 'reverse-')));
const fail = (opts, error) => assert.rejects(async () => run(opts), error);

for (const name of ['scene', 'arithmetic']) test(name + ': blind, refine, rollback, materialize, replay', async () => {
  const o = await setup(name);
  const judge = o.judge.run;
  o.judge.run = packet => {
    assert.deepEqual(Object.keys(packet).sort(), ['dimensions','items']);
    for (const a of packet.items[0].answers) assert.deepEqual(Object.keys(a).sort(), ['text','token']);
    return judge(packet);
  };
  const r = await run(o);
  assert.deepEqual(r.history.map(x => x.accepted), [true, false]);
  assert.deepEqual(r.rules, r.history[0].proposal);
  assert.deepEqual(r.verification[0].ablation, [2]);
  assert.equal(r.verified, true);
  assert.equal(r.sft.length, 1);
  assert.equal(r.dpo.length, 1);
  assert.equal(r.dpo[0].chosen, r.sft[0].completion);
  assert.equal(r.sft[0].prompt, o.rows[5].text);
  assert.ok(!JSON.stringify(r.sft).includes(o.rows[4].work));
  o.model.run = o.judge.run = () => assert.fail('replayed');
  assert.deepEqual(await run(o), r);
  o.rows[5].train = false;
  await fail(o, /identity/);
});

test('empty, bad adapter, work overlap, duplicate text, visible answer', async () => {
  const o = await setup();
  await fail({ ...o, rows: [] }, /Missing/);
  await fail({ ...o, judge: null }, /adapter/);
  await fail({ ...o, maxCalls: -1 }, /budget/);
  for (const patch of [{ work: o.rows[0].work }, { text: o.rows[2].text }, { answer: o.rows[4].text }]) {
    const rows = structuredClone(o.rows);
    Object.assign(rows[4], patch);
    await fail({ ...o, rows }, /leakage/i);
  }
});

test('budget and stop preserve receipts; resume does not repeat', async () => {
  const o = await setup();
  let calls = 0;
  for (const a of [o.model, o.judge]) {
    const fn = a.run;
    a.run = q => { calls++; return fn(q); };
  }
  await fail({ ...o, maxCalls: 8 }, /budget/);
  await fail({ ...o, signal: AbortSignal.abort() }, /stopped/);
  assert.equal(calls, 8);
  assert.equal((await run(o)).calls, calls);
  const file = join(o.dir, 'journal.json');
  const data = JSON.parse(await readFile(file));
  data.state.calls = 0;
  await writeFile(file, JSON.stringify(data));
  await fail(o, /Damaged/);
});

test('incomplete locked scores cannot be silently replaced', async () => {
  const o = await setup();
  const judge = o.judge.run;
  o.judge.run = p => judge(p).slice(1);
  await fail(o, /Incomplete/);
  o.judge.run = judge;
  await fail(o, /Incomplete/);
});

test('unknown adapter outcome blocks replay', async () => {
  const o = await setup();
  o.model.run = () => { throw Error('interrupted'); };
  await fail(o, /interrupted/);
  await fail(o, /Unresolved/);
});

test('invented evidence and single-work rules fail closed', async () => {
  for (const stage of ['infer','distill']) {
    const o = await setup();
    const model = o.model.run;
    o.model.run = q => q.stage !== stage ? model(q) : stage === 'infer'
      ? { ...model(q), quote: 'invented' } : [{ rule: 'only', support: [0, 0] }];
    await fail(o, /Unsupported|Insufficient/);
  }
});

test('permission, classification, failed restoration each veto both exports', async () => {
  for (const [i, patch] of [[0,{ train: false }], [5,{ classification: 'restricted' }], [4,{ answer: 'incorrect' }]]) {
    const o = await setup();
    Object.assign(o.rows[i], patch);
    const r = await run(o);
    assert.equal(r.verified, i !== 4);
    assert.deepEqual([r.sft, r.dpo], [[], []]);
  }
});

test('no ablation gain vetoes export even when the hidden answer matches', async () => {
  const o = await setup();
  const model = o.model.run;
  o.model.run = q => q.prompt === o.rows[4].text ? o.rows[4].answer : model(q);
  const r = await run(o);
  assert.equal(r.verification[0].restored, true);
  assert.deepEqual(r.verification[0].ablation, [0]);
  assert.equal(r.verified, false);
  assert.deepEqual([r.sft, r.dpo], [[], []]);
});

test('a copied holdout answer cannot enter a rejected candidate', async () => {
  const o = await setup();
  const model = o.model.run;
  o.model.run = q => q.prompt === o.rows[5].text && !q.rules.length ? o.rows[4].answer : model(q);
  const r = await run(o);
  assert.equal(r.verified, true);
  assert.deepEqual([r.sft, r.dpo], [[], []]);
});
