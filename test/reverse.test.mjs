import test from 'node:test';
import assert from 'node:assert/strict';
import fs, { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import crypto from 'node:crypto';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { reverseLearning as run } from 'taskforce-model-foundry';
import { sha256Json } from '../src/core/hash.mjs';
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

async function rejectBeforeCalls(o, error) {
  let calls = 0;
  o.model.run = o.judge.run = () => { calls++; throw Error('unexpected call'); };
  await fail(o, error);
  assert.equal(calls, 0);
  await assert.rejects(readFile(join(o.dir, 'journal.json')), { code: 'ENOENT' });
}

test('dimensions follow blind review validation before spending budget', async () => {
  for (const dimensions of [[], [' '], ['score', ' score\t'], ['score', 1], [, 'score']]) {
    const o = await setup();
    o.profile.dimensions = dimensions;
    await rejectBeforeCalls(o, /profile|dimension/i);
  }
});

test('masked prompts and answers cannot reach adapters through profile, work or split text', async () => {
  for (const fragment of ['１ ３', '６ →']) {
    for (const inject of [
      o => { o.profile.instructions += fragment; },
      o => { o.profile.dimensions = ['score ' + fragment]; },
      o => { o.rows[0].work += fragment; },
      ...[0, 2, 5].map(i => o => { o.rows[i].text += ' extra ' + fragment; }),
    ]) {
      const o = await setup('arithmetic');
      inject(o);
      await rejectBeforeCalls(o, /leakage/i);
    }
  }
});

test('check every holdout, including answers visible in another masked prompt', async () => {
  const o = await setup();
  o.rows.push({ ...o.rows[4], work: 'other', text: 'other question', answer: o.rows[4].text });
  await rejectBeforeCalls(o, /leakage/i);
});

test('generated guidance cannot carry a hidden span into verification', async () => {
  for (const stage of ['infer', 'distill', 'refine', 'transfer']) {
    const o = await setup('arithmetic');
    const model = o.model.run;
    o.model.run = q => {
      const result = model(q);
      if (q.stage === stage) {
        if (stage === 'infer') result.claim += '１ ３';
        if (stage === 'distill') result[0].rule += '１ ３';
        if (stage === 'refine') result[0] += '１ ３';
        if (stage === 'transfer' && q.prompt === '4→') return '１ ３';
      }
      return result;
    };
    await fail(o, /leakage/i);
  }
});

test('screen both answers and source metadata without losing unrelated candidates', async () => {
  for (const bad of ['chosen', 'rejected', 'owner', 'license']) {
    const o = await setup('arithmetic');
    const dirty = { ...o.rows[5], work: 'extra', text: '9→' };
    o.rows.push(dirty);
    const model = o.model.run, judge = o.judge.run;
    if (bad === 'owner' || bad === 'license') dirty[bad] = 'source ６ →';
    o.model.run = q => {
      if (q.prompt === dirty.text && (q.rules.length ? bad === 'chosen' : bad === 'rejected')) {
        return q.rules.length ? '19 + ６ →' : 'wrong １ ３';
      }
      return model(q);
    };
    o.judge.run = p => p.items[0].prompt !== dirty.text ? judge(p) :
      p.items[0].answers.map(({ token, text }) => ({ token, values: [Number(text.startsWith('19'))] }));
    const r = await run(o);
    assert.equal(r.verified, true);
    for (const rows of [r.sft, r.dpo]) assert.deepEqual(rows.map(x => x.prompt), ['7→']);
  }
  const o = await setup('arithmetic');
  o.rows[2].consentRef = 'private １ ３';
  const r = await run(o);
  assert.deepEqual([r.sft, r.dpo], [[], []]);
});

test('restoration is exact even if leakage normalization would collapse the difference', async () => {
  for (const answer of ['1 3', '13 ', '１３', 'Paris']) {
    const o = await setup('arithmetic');
    o.rows[4].answer = answer;
    const model = o.model.run, judge = o.judge.run;
    const output = answer === 'Paris' ? 'paris' : '13';
    o.model.run = q => q.prompt === o.rows[4].text && q.rules.length ? output : model(q);
    o.judge.run = p => p.items[0].prompt !== o.rows[4].text ? judge(p) :
      p.items[0].answers.map(({ token, text }) => ({ token, values: [Number(text === output)] }));
    const r = await run(o);
    assert.equal(r.verification[0].totals.guided, 1);
    assert.equal(r.verification[0].restored, false);
    assert.equal(r.verified, false);
    assert.deepEqual([r.sft, r.dpo], [[], []]);
  }
});

function intercept(t, module, method, fn) {
  const hook = t.mock.method(module, method, fn);
  syncBuiltinESMExports();
  t.after(() => { hook.mock.restore(); syncBuiltinESMExports(); });
}

// Pin one legal shuffle in which the judge always favors the second arm.
function biasedJudge(t, o) {
  intercept(t, crypto, 'randomInt', n => n - 1);
  o.judge.run = p => p.items[0].answers.map(({ token }, i) => ({ token, values: [i === 1 ? 2 : 0] }));
}

test('position bias cannot turn identical outputs into refinement or verification gains', async t => {
  const o = await setup('arithmetic');
  biasedJudge(t, o);
  const model = o.model.run;
  o.model.run = q => q.prompt === '6→' ? '13' : q.prompt === '4→' ? '9' :
    q.prompt === '5→' ? (q.rules[0] === '反例' ? 'Ａ B' : 'ab') : model(q);
  const r = await run(o);
  assert.deepEqual(r.history.map(x => x.accepted), [false, false]);
  assert.equal(r.verification[0].totals.guided, 2);
  assert.equal(r.verification[0].restored, true);
  assert.deepEqual(r.verification[0].ablation, [0]);
  assert.equal(r.verified, false);
  assert.deepEqual([r.sft, r.dpo], [[], []]);
});

test('one equivalent ablation vetoes an otherwise winning multi-rule candidate', async t => {
  const o = await setup('arithmetic');
  biasedJudge(t, o);
  const model = o.model.run;
  o.model.run = q => {
    if (q.stage === 'distill') return ['A','B'].map(rule => ({ rule, support: [0,1] }));
    if (q.stage === 'refine') return q.rules;
    if (q.prompt === '6→') return q.rules.length === 2 ? '13' : q.rules[0] === 'B' ? '１ ３' : 'wrong';
    return model(q);
  };
  const r = await run(o);
  assert.deepEqual(r.verification[0].ablation, [0, 2]);
  assert.equal(r.verified, false);
  assert.deepEqual([r.sft, r.dpo], [[], []]);
});

for (const stage of ['analyze', 'lock']) test('abort during reservation rolls back only the unstarted ' + stage, async t => {
  const o = await setup();
  const ac = new AbortController();
  const file = join(o.dir, 'journal.json');
  const rename = fs.rename;
  let reserved;
  intercept(t, fs, 'rename', async (src, dst) => {
    await rename(src, dst);
    if (dst !== file || reserved) return;
    const { state } = JSON.parse(await readFile(file));
    if (state.pending?.stage === stage) {
      reserved = state;
      ac.abort();
    }
  });
  const called = [];
  for (const a of [o.model, o.judge]) {
    const invoke = a.run;
    a.run = (q, ctx) => { called.push(ctx.id); return invoke(q); };
  }
  await fail({ ...o, signal: ac.signal }, /stopped/);
  const { state } = JSON.parse(await readFile(file));
  assert.equal(state.status, 'stopped');
  assert.equal(state.pending, undefined);
  assert.equal(state.calls, reserved.calls - 1);
  assert.equal(called.length, state.calls);
  assert.deepEqual(state.entries, reserved.entries);
  const report = await run({ ...o, maxCalls: 20 });
  assert.equal(called[state.calls], reserved.pending.id);
  assert.equal(new Set(called).size, 20);
  assert.equal(called.length, report.calls);
  assert.equal(report.verified, true);
});

test('abort inside a dispatched invocation keeps its charge and pending receipt on failure', async () => {
  const o = await setup();
  const ac = new AbortController();
  o.model.run = () => { ac.abort(); throw Error('uncertain'); };
  await fail({ ...o, signal: ac.signal }, /uncertain/);
  const { state } = JSON.parse(await readFile(join(o.dir, 'journal.json')));
  assert.equal(state.calls, 1);
  assert.equal(state.pending.stage, 'analyze');
  await fail(o, /Unresolved/);
});

test('an equivalent baseline alone blocks verification despite positive ablation scores', async t => {
  const o = await setup('arithmetic');
  biasedJudge(t, o);
  const model = o.model.run;
  o.model.run = q => {
    if (q.stage === 'distill') return ['A','B'].map(rule => ({ rule, support: [0,1] }));
    if (q.stage === 'refine') return q.rules;
    if (q.prompt === '6→') return q.rules.length === 1 ? 'wrong' : '13';
    return model(q);
  };
  const r = await run(o);
  assert.deepEqual(r.verification[0].ablation, [2, 2]);
  assert.equal(r.verified, false);
  assert.deepEqual([r.sft, r.dpo], [[], []]);
});

test('a completed invocation is charged and replayed when its adapter signals cancellation', async () => {
  const o = await setup();
  const ac = new AbortController(), model = o.model.run;
  const inputs = [];
  o.model.run = q => {
    inputs.push(q.text);
    if (inputs.length === 1) ac.abort();
    return model(q);
  };
  await fail({ ...o, signal: ac.signal }, /stopped/);
  const { state } = JSON.parse(await readFile(join(o.dir, 'journal.json')));
  assert.equal(state.calls, 1);
  assert.equal(state.entries.length, 1);
  assert.equal(state.pending, undefined);
  assert.equal((await run(o)).calls, 20);
  assert.equal(inputs.filter(text => text === o.rows[0].text).length, 1);
});

test('legacy journals cannot supply cached exports or hide pending adapter calls', async () => {
  const o = await setup();
  const { profile, rows, model, judge } = o;
  const fingerprint = sha256Json({ version: 1, profile, rows, model: model.id, judge: judge.id });
  const file = join(o.dir, 'journal.json');
  const state = { fingerprint, status: 'complete', entries: [], calls: 0 };
  await writeFile(file, JSON.stringify({ state, checksum: sha256Json(state) }));
  await fail(o, /identity/);
  state.pending = { id: 'pending-v1' };
  await writeFile(file, JSON.stringify({ state, checksum: sha256Json(state) }));
  await fail(o, /Unresolved invocation: pending-v1/);
});
