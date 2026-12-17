import test from 'node:test';
import assert from 'node:assert/strict';
import { validateConfig, exampleConfig, BUILTIN_LORA_TARGETS } from '../src/config.mjs';
import { TransformerModel } from '../src/model/transformer.mjs';
import { splitRecords } from '../src/data/split.mjs';

test('fixed assignments survive validation and drive the runtime split', () => {
  const c = exampleConfig();
  const fixed = { approved: 'train', dev: 'validation', blind: 'holdout' };
  c.data.datasets = Object.keys(fixed).map((name) => ({ name, path: `${name}.jsonl`, format: 'jsonl', license: 'internal', source: 'test' }));
  c.data.config.split = { datasetAssignments: fixed, requireScorableHoldout: false };
  const r = validateConfig(c);
  assert.equal(r.ok, true, JSON.stringify(r.errors));
  assert.deepEqual(r.config.data.config.split.datasetAssignments, fixed);
  const rows = Object.keys(fixed).map((dataset, i) => ({ text: `unique item ${i}`, source: { dataset } }));
  const splits = splitRecords(rows, r.config.data.config.split);
  for (const [dataset, name] of Object.entries(fixed)) assert.equal(splits[name][0].source.dataset, dataset);
});
test('PEFT regex and module lists survive normalization unchanged', () => {
  for (const targets of ['.*\\.self_attn\\.(q_proj|v_proj)$', ['q_proj', 'v_proj']]) {
    const c = { ...exampleConfig(), backend: 'hf-peft' };
    c.model = { ...c.model, modelId: '/models/base' };
    c.hyper.lora = { targets };
    const r = validateConfig(c);
    assert.equal(r.ok, true, JSON.stringify(r.errors));
    assert.deepEqual(r.config.hyper.lora.targets, targets);
  }
});
test('invalid or incomplete fixed assignments are rejected at the field path', () => {
  for (const value of [null, [], 'train', {}, { a: 'test' }, { a: null }, { other: 'train' }, { tasks: 'train', other: 'validation' }]) {
    const c = exampleConfig(); c.data.config.split = { datasetAssignments: value };
    assert.ok(validateConfig(c).errors.some(e => e.at === 'data.config.split.datasetAssignments'));
  }
});
test('empty or malformed target containers remain rejected', () => {
  for (const targets of ['', '   ', [], [''], ['q_proj', 2], null, 42, {}]) {
    const c = exampleConfig(); c.hyper.lora = { targets };
    assert.ok(validateConfig(c).errors.some(e => e.at === 'hyper.lora.targets'));
  }
});
test('builtin-js LoRA targets must be its own layer names, not a regex string', () => {
  // Kept in sync with the layers the builtin transformer can adapt.
  const model = new TransformerModel({ vocabSize: 8, dModel: 8, nHeads: 2, nLayers: 1, dFF: 16, maxSeqLen: 8 }, { seed: 1 });
  assert.deepEqual(Object.keys(model.blocks[0].linears()).sort(), [...BUILTIN_LORA_TARGETS].sort());
  const valid = exampleConfig(); valid.hyper.lora = { targets: ['attn.q', 'ffn.out'] };
  assert.equal(validateConfig(valid).ok, true, JSON.stringify(validateConfig(valid).errors));
  for (const targets of ['attn\\.(q|v)', ['q_proj'], ['attn.q', 'attn.x']]) {
    const c = exampleConfig(); c.hyper.lora = { targets };
    assert.ok(validateConfig(c).errors.some((e) => e.at === 'hyper.lora.targets'), JSON.stringify(targets));
  }
});
test('builtin-js only checks LoRA targets it would use; hf-peft strings must be usable regexes', () => {
  const pretrain = exampleConfig(); pretrain.mode = 'pretrain'; pretrain.hyper.lora = { targets: ['q_proj'] };
  assert.equal(validateConfig(pretrain).ok, true, 'a leftover lora block outside lora mode is unused by builtin-js');
  const hf = (targets) => { const c = { ...exampleConfig(), backend: 'hf-peft' }; c.model = { ...c.model, modelId: '/m' }; c.hyper.lora = { targets }; return validateConfig(c); };
  for (const bad of ['q_proj', '(q_proj', '[q']) {
    assert.ok(hf(bad).errors.some((e) => e.at === 'hyper.lora.targets'), bad);
  }
  for (const good of ['.*\\.(q_proj|v_proj)$', '.*(?P<proj>q_proj)$']) {
    assert.equal(hf(good).ok, true, `${good}: ${JSON.stringify(hf(good).errors)}`);
  }
});
test('fixed assignments need a holdout dataset unless an empty holdout is allowed', () => {
  const c = exampleConfig(); c.data.config.split = { datasetAssignments: { tasks: 'train' } };
  assert.ok(validateConfig(c).errors.some((e) => e.at === 'data.config.split.datasetAssignments' && /holdout/.test(e.message)));
  c.data.config.split.requireNonEmptyHoldout = false;
  assert.equal(validateConfig(c).ok, true, JSON.stringify(validateConfig(c).errors));
});
test('a non-string backend does not add a misleading builtin-js target error', () => {
  const c = exampleConfig(); c.backend = null; c.hyper.lora = { targets: '.*q' };
  assert.deepEqual(validateConfig(c).errors.map((e) => e.at), ['backend']);
});
test('fixed assignments need a train dataset', () => {
  const c = exampleConfig();
  c.data.datasets = ['a', 'b'].map((name) => ({ name, path: `${name}.jsonl`, format: 'jsonl', license: 'internal', source: 'test' }));
  c.data.config.split = { datasetAssignments: { a: 'holdout', b: 'validation' } };
  assert.ok(validateConfig(c).errors.some((e) => e.at === 'data.config.split.datasetAssignments' && /train/.test(e.message)));
  c.data.config.split = { datasetAssignments: { a: 'holdout', b: 'train' }, requireScorableHoldout: false };
  assert.equal(validateConfig(c).ok, true, JSON.stringify(validateConfig(c).errors));
});
