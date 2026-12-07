import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';

const linuxOnly = { skip: process.platform !== 'linux' && 'systemd launcher is Linux-only' };

test('systemd worker gets only declared HF runtime selectors and swap cap', linuxOnly, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-worker-env-'));
  const fake = join(dir, 'systemd-run');
  await writeFile(fake, '#!/bin/sh\nprintf "%s\\n" "$@" > "$TMF_TEST_ARGS"\n', { mode: 0o755 });
  const code = `import { launchBackgroundWorker } from ${JSON.stringify(resolve('src/jobs/async-evaluate.mjs'))};
    await launchBackgroundWorker('/tmp/worker.mjs','/tmp/request.json','/tmp/result.json','tmf-test-env','/tmp/worker.log');`;
  const argsFile = join(dir, 'args');
  const run = spawnSync(process.execPath, ['--input-type=module', '-e', code], {
    encoding: 'utf8', env: { ...process.env, PATH: `${dir}:${process.env.PATH}`,
      TMF_TEST_ARGS: argsFile, TMF_BACKGROUND_LAUNCHER: 'systemd', TMF_DEVICE: 'cuda',
      TMF_PYTHON: '/opt/python', TMF_HF_MAX_MEMORY_MB: '262144',
      TMF_BACKGROUND_MEMORY_SWAP_MAX: '2G', TMF_SECRET_TEST: 'must-not-forward' },
  });
  assert.equal(run.status, 0, run.stderr);
  const args = await readFile(argsFile, 'utf8');
  assert.match(args, /--setenv=TMF_DEVICE=cuda/);
  assert.match(args, /--setenv=TMF_PYTHON=\/opt\/python/);
  assert.match(args, /--setenv=TMF_HF_MAX_MEMORY_MB=262144/);
  assert.match(args, /--property=MemorySwapMax=2G/);
  assert.doesNotMatch(args, /TMF_SECRET_TEST/);
});

test('an invalid swap cap fails the start instead of falling back without it', async () => {
  const code = `import { launchBackgroundWorker } from ${JSON.stringify(resolve('src/jobs/async-evaluate.mjs'))};
    await launchBackgroundWorker('/tmp/worker.mjs','/tmp/request.json','/tmp/result.json','tmf-test-env','/tmp/worker.log');`;
  for (const launcher of [undefined, 'direct']) {
    const env = { ...process.env, TMF_BACKGROUND_MEMORY_SWAP_MAX: '2 GB' };
    delete env.TMF_EVAL_LAUNCHER;
    if (launcher) env.TMF_BACKGROUND_LAUNCHER = launcher; else delete env.TMF_BACKGROUND_LAUNCHER;
    const run = spawnSync(process.execPath, ['--input-type=module', '-e', code], { encoding: 'utf8', env });
    assert.notEqual(run.status, 0, `launcher=${launcher}`);
    assert.match(run.stderr, /TMF_BACKGROUND_MEMORY_SWAP_MAX must be a systemd size/);
  }
});

test('the swap cap accepts every systemd size form and rejects others', async () => {
  const { launchBackgroundWorker } = await import('../src/jobs/async-evaluate.mjs');
  const saved = { ...process.env };
  try {
    process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
    for (const bad of ['2 GB', '1g', '-1', 'lots', '1P']) {
      process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX = bad;
      await assert.rejects(launchBackgroundWorker('/nonexistent', '/tmp/r', '/tmp/s', 'u', '/nonexistent/dir/log'), /must be a systemd size/, bad);
    }
    for (const good of ['0', '512M', '1.5G', '1T', '50%', 'infinity']) {
      process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX = good;
      // Passes validation and fails later, opening the log in a missing directory.
      await assert.rejects(launchBackgroundWorker('/nonexistent', '/tmp/r', '/tmp/s', 'u', '/nonexistent/dir/log'), /ENOENT/, good);
    }
  } finally {
    for (const key of Object.keys(process.env)) if (!(key in saved)) delete process.env[key];
    Object.assign(process.env, saved);
  }
});

test('a unit systemd-run created before failing counts as the launch', linuxOnly, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-worker-unit-'));
  await writeFile(join(dir, 'systemd-run'), '#!/bin/sh\necho "timed out" >&2\nexit 1\n', { mode: 0o755 });
  // What real systemd reports right after systemd-run timed out on the unit.
  await writeFile(join(dir, 'systemctl'), '#!/bin/sh\nprintf "LoadState=loaded\\nActiveState=activating\\nJob=42\\n"\n', { mode: 0o755 });
  const code = `import { launchBackgroundWorker } from ${JSON.stringify(resolve('src/jobs/async-evaluate.mjs'))};
    console.log(JSON.stringify(await launchBackgroundWorker('/nonexistent-worker.mjs','/tmp/request.json','/tmp/result.json','tmf-test-unit','/nonexistent/dir/worker.log')));`;
  for (const launcher of [undefined, 'systemd']) {
    const env = { ...process.env, PATH: `${dir}:${process.env.PATH}` };
    delete env.TMF_EVAL_LAUNCHER;
    if (launcher) env.TMF_BACKGROUND_LAUNCHER = launcher; else delete env.TMF_BACKGROUND_LAUNCHER;
    const run = spawnSync(process.execPath, ['--input-type=module', '-e', code], { encoding: 'utf8', env });
    assert.equal(run.status, 0, run.stderr);
    // No direct fallback worker (its log directory does not even exist).
    assert.deepEqual(JSON.parse(run.stdout), { launcher: 'systemd', unit: 'tmf-test-unit', restartDurable: true });
  }
});

test('a unit systemd does not know is not mistaken for a launch', linuxOnly, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-worker-nounit-'));
  await writeFile(join(dir, 'systemd-run'), '#!/bin/sh\nexit 1\n', { mode: 0o755 });
  await writeFile(join(dir, 'systemctl'), '#!/bin/sh\nprintf "LoadState=not-found\\nActiveState=inactive\\nJob=\\n"\n', { mode: 0o755 });
  const code = `import { launchBackgroundWorker } from ${JSON.stringify(resolve('src/jobs/async-evaluate.mjs'))};
    await launchBackgroundWorker('/nonexistent-worker.mjs','/tmp/request.json','/tmp/result.json','tmf-test-unit','/tmp/x.log');`;
  const env = { ...process.env, PATH: `${dir}:${process.env.PATH}`, TMF_BACKGROUND_LAUNCHER: 'systemd' };
  const run = spawnSync(process.execPath, ['--input-type=module', '-e', code], { encoding: 'utf8', env });
  assert.notEqual(run.status, 0);
});
