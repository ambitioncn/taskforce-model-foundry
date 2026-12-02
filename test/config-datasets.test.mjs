// Dataset descriptors carry compliance metadata (classification, owner,
// consent) and ingest field names. Validation must keep them, not drop them:
// a dropped classification would let restricted data train as "internal".
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import fs from 'node:fs/promises';

import { validateConfig, exampleConfig } from '../src/config.mjs';
import { train } from '../src/api.mjs';

async function project(t, descriptor) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-datasets-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const rows = Array.from({ length: 120 }, (_, i) => ({ q: `ticket ${i} about invoice ${i * 3}`, a: ` billing ${i % 4}` }));
  await fs.mkdir(path.join(dir, 'data'));
  await fs.writeFile(path.join(dir, 'data', 'hr.jsonl'), rows.map((r) => JSON.stringify(r)).join('\n'));
  const config = { ...exampleConfig(), hyper: { steps: 1, lr: 0.005, batchSize: 4 } };
  config.data.datasets = [{ name: 'hr', path: 'data/hr.jsonl', format: 'jsonl', license: 'internal', ...descriptor }];
  const configFile = path.join(dir, 'tmf.config.json');
  await fs.writeFile(configFile, JSON.stringify(config));
  return { dir, configFile };
}

test('validation keeps compliance metadata and ingest field names', () => {
  const config = exampleConfig();
  Object.assign(config.data.datasets[0], {
    classification: 'restricted', owner: 'hr-team', consentRef: 'c-1', collectedAt: '2026-01-01',
    promptField: 'q', completionField: 'a', textField: 't', licenseUrl: 'https://example.invalid/l', tags: ['hr'],
  });
  const result = validateConfig(config);
  assert.equal(result.ok, true, JSON.stringify(result.errors));
  const kept = result.config.data.datasets[0];
  for (const key of ['classification', 'owner', 'consentRef', 'collectedAt', 'promptField', 'completionField', 'textField', 'licenseUrl']) {
    assert.equal(kept[key], config.data.datasets[0][key], key);
  }
  assert.deepEqual(kept.tags, ['hr']);
});

test('unknown dataset keys and classifications are reported by path', () => {
  const config = exampleConfig();
  Object.assign(config.data.datasets[0], { classification: 'secret', clasification: 'restricted' });
  const result = validateConfig(config);
  assert.equal(result.ok, false);
  const at = result.errors.map((e) => e.at);
  assert.ok(at.includes('data.datasets[0].classification'));
  assert.ok(at.includes('data.datasets[0].clasification'), 'a misspelt key is not silently ignored');
});

test('a restricted dataset is refused for training; custom field names are honoured', async (t) => {
  const restricted = await project(t, { classification: 'restricted', promptField: 'q', completionField: 'a' });
  await assert.rejects(() => train({ configFile: restricted.configFile, baseDir: restricted.dir, jobId: 'j' }), /restricted/);
  const internal = await project(t, { classification: 'internal', promptField: 'q', completionField: 'a' });
  const { job } = await train({ configFile: internal.configFile, baseDir: internal.dir, jobId: 'j' });
  assert.equal(job.state, 'succeeded');
});

test('an unknown dataset format is rejected instead of ingesting a JSONL file as one text record', async (t) => {
  for (const format of ['ndjson', 'JSONL', 'jsonlines']) {
    const config = exampleConfig();
    config.data.datasets[0].format = format;
    const result = validateConfig(config);
    assert.ok(result.errors.some((e) => e.at === 'data.datasets[0].format'), format);
  }
  const { ingestAll } = await import('../src/data/ingest.mjs');
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-format-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await fs.writeFile(path.join(dir, 'd.jsonl'), '{"prompt":"a","completion":"b"}\n{"prompt":"c","completion":"d"}\n');
  await assert.rejects(() => ingestAll([{ name: 'd', path: 'd.jsonl', format: 'ndjson', license: 'x' }], { baseDir: dir }), /unknown dataset format "ndjson"/);
});
