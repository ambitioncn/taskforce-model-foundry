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

test('the filesystem root is always refused; home only as an unconfigured fallback', async (t) => {
  const os = await import('node:os');
  const root = createOperationClient({ baseDir: '/', allowCompute: false });
  const refused = await root.invoke('doctor', { configFile: 'etc/passwd' });
  assert.equal(refused.error?.code, 'workspace-not-configured');
  assert.doesNotMatch(JSON.stringify(refused), /root:x:0:0/);
  // No workspace configured and the process runs in home: refused.
  const cwd = process.cwd();
  t.after(() => process.chdir(cwd));
  process.chdir(os.homedir());
  const implicit = await createOperationClient({ allowCompute: false }).invoke('doctor', {});
  assert.equal(implicit.error?.code, 'workspace-not-configured');
  process.chdir(cwd);
  // A workspace explicitly configured as home (e.g. HOME=/app platforms) is the
  // operator's choice and is allowed.
  const explicit = await createOperationClient({ baseDir: os.homedir(), allowCompute: false }).invoke('doctor', {});
  assert.notEqual(explicit.error?.code, 'workspace-not-configured');
});

test('an app directory that is also $HOME works when named as the workspace', async (t) => {
  const { spawnSync } = await import('node:child_process');
  const { fileURLToPath } = await import('node:url');
  const { ws } = await workspace(t);
  const bridge = fileURLToPath(new URL('../integrations/hermes-plugin/taskforce_model_foundry/bridge.mjs', import.meta.url));
  const repoRoot = fileURLToPath(new URL('..', import.meta.url));
  const run = (env) => spawnSync(process.execPath, [bridge, 'call', 'tmf_doctor', '{}'],
    { cwd: ws, encoding: 'utf8', env: { ...process.env, HOME: ws, TMF_FOUNDRY_ROOT: repoRoot, TMF_ALLOW_COMPUTE: '0', ...env } }).stdout;
  assert.doesNotMatch(run({ TMF_WORKSPACE: ws }), /workspace-not-configured/, 'explicit TMF_WORKSPACE=$HOME is allowed');
  const unset = { ...process.env };
  delete unset.TMF_WORKSPACE;
  const implicit = spawnSync(process.execPath, [bridge, 'call', 'tmf_doctor', '{}'],
    { cwd: ws, encoding: 'utf8', env: { ...unset, HOME: ws, TMF_FOUNDRY_ROOT: repoRoot, TMF_ALLOW_COMPUTE: '0' } }).stdout;
  assert.match(implicit, /workspace-not-configured/, 'an unset workspace that falls back to $HOME is refused');
});

test('the Hermes bridge started from / without TMF_WORKSPACE cannot read outside a project', async () => {
  const { spawnSync } = await import('node:child_process');
  const { fileURLToPath } = await import('node:url');
  const bridge = fileURLToPath(new URL('../integrations/hermes-plugin/taskforce_model_foundry/bridge.mjs', import.meta.url));
  const repoRoot = fileURLToPath(new URL('..', import.meta.url));
  const env = { ...process.env, TMF_FOUNDRY_ROOT: repoRoot, TMF_ALLOW_COMPUTE: '0' };
  delete env.TMF_WORKSPACE;
  const run = spawnSync(process.execPath, [bridge, 'call', 'tmf_doctor', '{"configFile":"/etc/passwd"}'], { cwd: '/', encoding: 'utf8', env });
  const out = run.stdout.trim().split('\n').pop();
  assert.doesNotMatch(out, /root:x:0:0/);
  assert.match(out, /workspace-not-configured/);
});

test('synthesize honours count and rejects unknown profiles and out-of-range counts', async (t) => {
  const { ws } = await workspace(t);
  const client = createOperationClient({ baseDir: ws, allowCompute: true });
  const ok = await client.invoke('synthesize', { outDir: 'data', count: 5, profile: 'support-tickets' });
  assert.equal(ok.ok, true, JSON.stringify(ok.error));
  assert.equal(ok.result.counts.task, 5);
  for (const params of [{ count: 0 }, { count: 1e9 }, { count: 2.5 }, { profile: 'nonsense' }]) {
    const response = await client.invoke('synthesize', params);
    assert.equal(response.error?.code, 'invalid-params', JSON.stringify(params));
  }
});

test('adapters report the resolved workspace, and an empty baseDir does not bypass the home guard', async (t) => {
  const os = await import('node:os');
  const { createHermesAdapter } = await import('../src/integrations/hermes.mjs');
  const { buildTools } = await import('../integrations/openclaw-plugin/tools.mjs');
  assert.equal(createHermesAdapter().baseDir, process.cwd(), 'not null');
  const cwd = process.cwd();
  t.after(() => process.chdir(cwd));
  process.chdir(os.homedir());
  for (const config of [{}, { baseDir: '' }, { baseDir: '   ' }]) {
    const doctor = buildTools((def) => def, { config }).find((def) => def.name === 'tmf_doctor');
    assert.equal((await doctor.execute({})).error?.code, 'workspace-not-configured', JSON.stringify(config));
  }
});
