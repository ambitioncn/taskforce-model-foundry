// The Hermes directory plugin is Python, so its own regression suite lives in
// integrations/hermes-plugin/tests. This test makes `npm test` run that suite
// too, so the host-compatibility fixes (positional dispatch args, optional
// ctx.log) cannot regress unnoticed from the Node side of the repo.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const testsDir = path.join(repoRoot, 'integrations', 'hermes-plugin', 'tests');

function python() {
  for (const candidate of ['python3', 'python']) {
    const probe = spawnSync(candidate, ['--version'], { encoding: 'utf8' });
    if (probe.status === 0) return candidate;
  }
  return null;
}

test('hermes plugin python regression suite passes', (t) => {
  const bin = python();
  if (!bin) {
    t.skip('no python interpreter on PATH');
    return;
  }
  const run = spawnSync(bin, ['-m', 'unittest', 'discover', '-s', testsDir, '-p', 'test_*.py'], {
    cwd: repoRoot,
    encoding: 'utf8',
  });
  assert.equal(run.status, 0, `python plugin tests failed:\n${run.stdout}\n${run.stderr}`);
  // unittest reports to stderr; assert it actually collected tests rather than
  // silently discovering none.
  const report = `${run.stdout}${run.stderr}`;
  const ran = /Ran (\d+) tests?/.exec(report);
  assert.ok(ran, `could not find test count in output:\n${report}`);
  assert.ok(Number(ran[1]) >= 8, `expected at least 8 plugin tests, ran ${ran[1]}`);
});

test('the Hermes bridge honours TMF_ALLOW_COMPUTE=0 as a read-only mount', async (t) => {
  const { mkdtemp, rm } = await import('node:fs/promises');
  const os = await import('node:os');
  const ws = await mkdtemp(path.join(os.tmpdir(), 'tmf-bridge-ro-'));
  t.after(() => rm(ws, { recursive: true, force: true }));
  const bridge = fileURLToPath(new URL('../integrations/hermes-plugin/taskforce_model_foundry/bridge.mjs', import.meta.url));
  const call = (env) => JSON.parse(spawnSync(process.execPath, [bridge, 'call', 'tmf_synthesize', '{"count":5}'], {
    encoding: 'utf8', env: { ...process.env, TMF_FOUNDRY_ROOT: repoRoot, TMF_WORKSPACE: ws, ...env },
  }).stdout.trim().split('\n').pop());
  const readOnly = call({ TMF_ALLOW_COMPUTE: '0' });
  assert.equal(readOnly.envelope.ok, false);
  assert.match(JSON.stringify(readOnly.envelope), /compute-not-authorized/);
  const allowed = call({ TMF_ALLOW_COMPUTE: '' });
  assert.equal(allowed.envelope.ok, true, JSON.stringify(allowed));
});

test('the Hermes bridge treats an unrecognised TMF_ALLOW_COMPUTE as read-only and loads from a root containing "#"', async (t) => {
  const { mkdtemp, rm, symlink } = await import('node:fs/promises');
  const os = await import('node:os');
  const tmp = await mkdtemp(path.join(os.tmpdir(), 'tmf-bridge-flags-'));
  t.after(() => rm(tmp, { recursive: true, force: true }));
  const ws = path.join(tmp, 'ws');
  const { mkdir } = await import('node:fs/promises');
  await mkdir(ws);
  const oddRoot = path.join(tmp, 'foundry #1');
  await symlink(repoRoot, oddRoot);
  const bridge = fileURLToPath(new URL('../integrations/hermes-plugin/taskforce_model_foundry/bridge.mjs', import.meta.url));
  const call = (flag) => JSON.parse(spawnSync(process.execPath, [bridge, 'call', 'tmf_synthesize', '{"count":5}'], {
    encoding: 'utf8', env: { ...process.env, TMF_FOUNDRY_ROOT: oddRoot, TMF_WORKSPACE: ws, TMF_ALLOW_COMPUTE: flag },
  }).stdout.trim().split('\n').pop());
  for (const flag of ['treu', '2', 'enabled']) {
    assert.match(JSON.stringify(call(flag)), /compute-not-authorized/, `TMF_ALLOW_COMPUTE=${flag}`);
  }
  assert.equal(call('1').envelope.ok, true);
});
