// Agent hosts pass model-chosen paths. The operation client must keep every
// path param inside its workspace, including through symlinks, and must not
// leak the contents of files outside it in error messages.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import fs from 'node:fs/promises';

import { createOperationClient, parametersFor } from '../src/operations.mjs';

async function workspace(t) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-confine-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const ws = path.join(root, 'ws');
  await fs.mkdir(ws);
  await fs.writeFile(path.join(root, 'secret.env'), 'API_KEY=sk-should-never-leak\n');
  return { root, ws };
}

test('path params outside the workspace are refused without reading them', async (t) => {
  const { root, ws } = await workspace(t);
  const client = createOperationClient({ baseDir: ws, allowCompute: false });
  const cases = [
    ['campaign_status', { planFile: '../secret.env' }],
    ['campaign_status', { planFile: path.join(root, 'secret.env') }],
    ['doctor', { configFile: '../secret.env' }],
    ['status', { jobId: 'j', configFile: '../secret.env' }],
  ];
  for (const [action, params] of cases) {
    const response = await client.invoke(action, params);
    assert.equal(response.ok, false, `${action} ${JSON.stringify(params)}`);
    assert.equal(response.error.code, 'path-outside-workspace');
    assert.doesNotMatch(response.error.message, /sk-should-never-leak|API_KEY/);
  }
});

test('a symlink inside the workspace cannot point a path param outside it', async (t) => {
  const { root, ws } = await workspace(t);
  await fs.symlink(path.join(root, 'secret.env'), path.join(ws, 'plan.json'));
  await fs.symlink(root, path.join(ws, 'escape'));
  const client = createOperationClient({ baseDir: ws, allowCompute: true });
  for (const params of [{ planFile: 'plan.json' }, { planFile: 'escape/secret.env' }]) {
    const response = await client.invoke('campaign_status', params);
    assert.equal(response.error?.code, 'path-outside-workspace', JSON.stringify(params));
  }
  const write = await client.invoke('synthesize', { outDir: 'escape/new-data' });
  assert.equal(write.error?.code, 'path-outside-workspace');
  await assert.rejects(fs.access(path.join(root, 'new-data')));
});

test('paths inside the workspace still work, including ones not created yet', async (t) => {
  const { ws } = await workspace(t);
  const client = createOperationClient({ baseDir: ws, allowCompute: true });
  const response = await client.invoke('synthesize', { outDir: 'nested/data', count: 10 });
  assert.equal(response.ok, true, JSON.stringify(response.error));
  await fs.access(path.join(ws, 'nested', 'data'));
});

test('the gates param is declared as an array of gate objects', () => {
  const schema = parametersFor('evaluate').properties.gates;
  assert.equal(schema.type, 'array');
  assert.deepEqual(schema.items.required, ['id', 'metric', 'comparator', 'threshold']);
});
