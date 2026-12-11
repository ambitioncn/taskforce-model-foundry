import test from 'node:test';
import assert from 'node:assert/strict';
import { validateConfig, exampleConfig } from '../src/config.mjs';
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
    const c = exampleConfig(); c.hyper.lora = { targets };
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
