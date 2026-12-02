import test from 'node:test';
import assert from 'node:assert/strict';
import { validateConfig } from '../src/config.mjs';
import { DEFAULT_GATES } from '../src/eval/gates.mjs';

const base = {
  format: 'tmf-config-v1',
  data: { datasets: [{ name: 't', path: 'x.jsonl', format: 'jsonl', license: 'internal', source: 'synthetic' }] },
};

test('eval.gates is absent by default so the built-in gates still apply', () => {
  const { ok, config } = validateConfig({ ...base });
  assert.equal(ok, true);
  assert.deepEqual(config.eval, {});
  assert.equal(config.eval.gates ?? DEFAULT_GATES, DEFAULT_GATES);
});

test('a declared gate list is normalized and reaches the config', () => {
  const { ok, config, errors } = validateConfig({
    ...base,
    eval: { gates: [{ id: 'loss', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 4, description: 'ceiling' }] },
  });
  assert.deepEqual(errors, []);
  assert.equal(ok, true);
  assert.equal(config.eval.gates.length, 1);
  assert.equal(config.eval.gates[0].threshold, 4);
});

test('an unknown comparator, a non-numeric threshold and a bare minSamples are all reported by path', () => {
  const { ok, errors } = validateConfig({
    ...base,
    eval: { gates: [{ id: 'g', metric: 'm', comparator: 'approx', threshold: 'low', minSamples: 4 }] },
  });
  assert.equal(ok, false);
  const at = errors.map((e) => e.at);
  assert.ok(at.includes('eval.gates[0].comparator'));
  assert.ok(at.includes('eval.gates[0].threshold'));
  assert.ok(at.includes('eval.gates[0].sampleMetric'));
});

test('an empty gate list is rejected rather than silently disabling every gate', () => {
  const { ok, errors } = validateConfig({ ...base, eval: { gates: [] } });
  assert.equal(ok, false);
  assert.ok(errors.some((e) => e.at === 'eval.gates' && /at least one gate/.test(e.message)));
});

test('duplicate gate ids and unknown eval keys are rejected', () => {
  const dup = validateConfig({
    ...base,
    eval: { gates: [{ id: 'g', metric: 'a', comparator: 'gte', threshold: 1 }, { id: 'g', metric: 'b', comparator: 'gte', threshold: 1 }] },
  });
  assert.equal(dup.ok, false);
  assert.ok(dup.errors.some((e) => /duplicate gate id/.test(e.message)));
  const unknown = validateConfig({ ...base, eval: { gates: [{ id: 'g', metric: 'a', comparator: 'gte', threshold: 1 }], strict: true } });
  assert.equal(unknown.ok, false);
  assert.ok(unknown.errors.some((e) => e.at === 'eval.strict'));
});

test('config validation rejects inherited comparators, infinite thresholds and null datasets', async () => {
  const { validateConfig, exampleConfig } = await import('../src/config.mjs');
  const withGate = (gate) => ({ ...exampleConfig(), eval: { gates: [{ id: 'g', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 1, ...gate }] } });
  for (const comparator of ['toString', 'constructor', 'hasOwnProperty', '__proto__']) {
    const result = validateConfig(withGate({ comparator }));
    assert.equal(result.ok, false, comparator);
    assert.ok(result.errors.some((e) => e.at === 'eval.gates[0].comparator'), comparator);
  }
  for (const threshold of [Infinity, -Infinity, NaN]) {
    const result = validateConfig(withGate({ threshold }));
    assert.ok(result.errors.some((e) => e.at === 'eval.gates[0].threshold'), String(threshold));
  }
  const nullDatasets = validateConfig({ ...exampleConfig(), data: { datasets: null, config: {} } });
  assert.ok(nullDatasets.errors.some((e) => e.at === 'data.datasets'));
});

test('evaluateGates names an inherited comparator as unknown instead of crashing on it', async () => {
  const { evaluateGates } = await import('../src/eval/gates.mjs');
  assert.throws(
    () => evaluateGates({ tuned: { holdout: { loss: 0.1 } } }, [{ id: 'g', metric: 'tuned.holdout.loss', comparator: 'toString', threshold: 1 }]),
    /unknown gate comparator "toString"/,
  );
});

test('an unenforceable cost budget is a config error, not a silent no-op', async () => {
  const { validateConfig, exampleConfig } = await import('../src/config.mjs');
  const config = exampleConfig();
  config.budget = { ...config.budget, maxCostCny: 10 };
  const result = validateConfig(config);
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((e) => e.at === 'budget.maxCostCny' && /not enforced/.test(e.message)));
});
