import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readdir, readFile, writeFile } from 'node:fs/promises';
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

test('systemd worker gets the HF cache location and an absolute TMF_PYTHON, never HF credentials', linuxOnly, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-worker-hfenv-'));
  const fake = join(dir, 'systemd-run');
  await writeFile(fake, '#!/bin/sh\nprintf "%s\\n" "$@" > "$TMF_TEST_ARGS"\n', { mode: 0o755 });
  const code = `import { launchBackgroundWorker } from ${JSON.stringify(resolve('src/jobs/async-evaluate.mjs'))};
    await launchBackgroundWorker('/tmp/worker.mjs','/tmp/request.json','/tmp/result.json','tmf-test-env','/tmp/worker.log');`;
  const argsFile = join(dir, 'args');
  const env = { ...process.env, PATH: `${dir}:${process.env.PATH}`, TMF_TEST_ARGS: argsFile,
    TMF_BACKGROUND_LAUNCHER: 'systemd', TMF_PYTHON: 'venv/bin/python',
    HF_HOME: '/srv/hf', HF_HUB_CACHE: '/srv/hf/hub', TRANSFORMERS_CACHE: '/srv/hf/tf',
    HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1', HF_TOKEN: 'hf_must_not_forward' };
  delete env.TMF_EVAL_LAUNCHER;
  const run = spawnSync(process.execPath, ['--input-type=module', '-e', code], { encoding: 'utf8', cwd: dir, env });
  assert.equal(run.status, 0, run.stderr);
  const args = (await readFile(argsFile, 'utf8')).split('\n');
  for (const expected of ['HF_HOME=/srv/hf', 'HF_HUB_CACHE=/srv/hf/hub', 'TRANSFORMERS_CACHE=/srv/hf/tf',
    'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1', `TMF_PYTHON=${join(dir, 'venv/bin/python')}`]) {
    assert.ok(args.includes(`--setenv=${expected}`), `${expected} in ${args.join(' ')}`);
  }
  assert.ok(!args.some((arg) => arg.includes('HF_TOKEN')));
  // A bare command name stays a PATH lookup.
  const bare = spawnSync(process.execPath, ['--input-type=module', '-e', code],
    { encoding: 'utf8', cwd: dir, env: { ...env, TMF_PYTHON: 'python3.11' } });
  assert.equal(bare.status, 0, bare.stderr);
  assert.ok((await readFile(argsFile, 'utf8')).split('\n').includes('--setenv=TMF_PYTHON=python3.11'));
});

test('background train and evaluate requests hand the worker an absolute TMF_PYTHON', linuxOnly, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-worker-pyreq-'));
  const bin = join(dir, 'bin');
  await mkdir(bin);
  await writeFile(join(bin, 'systemd-run'), '#!/bin/sh\nexit 0\n', { mode: 0o755 });
  await writeFile(join(dir, 'tmf.json'), JSON.stringify({ format: 'tmf-config-v1', project: 'p', runRoot: '.tmf-run',
    backend: 'builtin-js', mode: 'lora', seed: 's',
    data: { datasets: [{ name: 'task', path: 'data/t.jsonl', format: 'jsonl', license: 'synthetic' }] } }));
  const code = `import { startBackgroundEvaluation } from ${JSON.stringify(resolve('src/jobs/async-evaluate.mjs'))};
    import { startBackgroundTraining } from ${JSON.stringify(resolve('src/jobs/async-train.mjs'))};
    const e = await startBackgroundEvaluation({ baseDir: process.cwd(), configFile: 'tmf.json', jobId: 'j1' });
    const t = await startBackgroundTraining({ baseDir: process.cwd(), configFile: 'tmf.json', jobId: 'j2' });
    console.log(JSON.stringify([e, t]));`;
  const env = { ...process.env, PATH: `${bin}:${process.env.PATH}`, TMF_BACKGROUND_LAUNCHER: 'systemd', TMF_PYTHON: './venv/bin/python' };
  delete env.TMF_EVAL_LAUNCHER;
  const run = spawnSync(process.execPath, ['--input-type=module', '-e', code], { encoding: 'utf8', cwd: dir, env });
  assert.equal(run.status, 0, run.stderr);
  const requests = [];
  async function walk(at) {
    for (const entry of await readdir(at, { withFileTypes: true })) {
      if (entry.isDirectory()) await walk(join(at, entry.name));
      else if (entry.name === 'request.json' && /attempt-/.test(at)) requests.push(JSON.parse(await readFile(join(at, entry.name), 'utf8')));
    }
  }
  await walk(join(dir, '.tmf-run'));
  assert.equal(requests.length, 2, run.stdout);
  for (const request of requests) assert.equal(request.pythonBin, join(dir, 'venv/bin/python'));
});

test('both launchers give a worker absolute HF cache paths and the caller\'s CUDA_VISIBLE_DEVICES', linuxOnly, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-worker-hfpath-'));
  const bin = join(dir, 'bin');
  await mkdir(bin);
  await writeFile(join(bin, 'systemd-run'), '#!/bin/sh\nprintf "%s\\n" "$@" > "$TMF_TEST_ARGS"\n', { mode: 0o755 });
  // A direct worker that records the environment it was started with.
  const worker = join(dir, 'worker.mjs');
  await writeFile(worker, `import fs from 'node:fs'; fs.writeFileSync(process.argv[3], JSON.stringify(process.env));`);
  const code = `import { launchBackgroundWorker } from ${JSON.stringify(resolve('src/jobs/async-evaluate.mjs'))};
    await launchBackgroundWorker(${JSON.stringify(worker)}, 'request.json', process.env.TMF_TEST_OUT, 'tmf-test-hfpath', 'worker.log');`;
  const env = { ...process.env, PATH: `${bin}:${process.env.PATH}`, TMF_TEST_ARGS: join(dir, 'args'),
    TMF_TEST_OUT: join(dir, 'direct-env.json'),
    HF_HOME: 'hf', HF_HUB_CACHE: './hf/hub', TRANSFORMERS_CACHE: '/srv/tf', CUDA_VISIBLE_DEVICES: '1' };
  delete env.TMF_EVAL_LAUNCHER;
  const expected = { HF_HOME: join(dir, 'hf'), HF_HUB_CACHE: join(dir, 'hf/hub'), TRANSFORMERS_CACHE: '/srv/tf', CUDA_VISIBLE_DEVICES: '1' };
  const viaSystemd = spawnSync(process.execPath, ['--input-type=module', '-e', code],
    { encoding: 'utf8', cwd: dir, env: { ...env, TMF_BACKGROUND_LAUNCHER: 'systemd' } });
  assert.equal(viaSystemd.status, 0, viaSystemd.stderr);
  const args = (await readFile(join(dir, 'args'), 'utf8')).split('\n');
  for (const [key, value] of Object.entries(expected)) assert.ok(args.includes(`--setenv=${key}=${value}`), `${key}=${value} in ${args.join(' ')}`);
  const direct = spawnSync(process.execPath, ['--input-type=module', '-e', code],
    { encoding: 'utf8', cwd: dir, env: { ...env, TMF_BACKGROUND_LAUNCHER: 'direct' } });
  assert.equal(direct.status, 0, direct.stderr);
  const deadline = Date.now() + 10000;
  while (Date.now() < deadline) {
    try { await readFile(env.TMF_TEST_OUT); break; } catch { await new Promise((r) => setTimeout(r, 50)); }
  }
  const seen = JSON.parse(await readFile(env.TMF_TEST_OUT, 'utf8'));
  for (const [key, value] of Object.entries(expected)) assert.equal(seen[key], value, key);
});

test('HF cache paths with ~ or a variable are not turned into paths under the caller\'s directory', async () => {
  const { workerSelectorEnv } = await import('../src/jobs/async-evaluate.mjs');
  const { homedir } = await import('node:os');
  const env = workerSelectorEnv({ HF_HOME: '~/hfcache', HF_HUB_CACHE: '$HOME/hub', TRANSFORMERS_CACHE: 'rel/tf' });
  assert.equal(env.HF_HOME, join(homedir(), 'hfcache'));
  assert.equal(env.HF_HUB_CACHE, '$HOME/hub', 'huggingface_hub expands variables itself');
  assert.equal(env.TRANSFORMERS_CACHE, resolve('rel/tf'));
});

test('an unsafe background job id is a usage error (exit 2, no stack trace)', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-bg-jobid-'));
  const cli = resolve('bin/tmf.mjs');
  const init = spawnSync(process.execPath, [cli, 'init'], { encoding: 'utf8', cwd: dir });
  assert.equal(init.status, 0, init.stderr);
  const env = { ...process.env, TMF_BACKGROUND_LAUNCHER: 'direct' };
  for (const args of [['evaluate', '--background', '--job', '../x'], ['train', '--background', '--job', '../x'],
    ['train-status', '../x', '0123456789abcdef01234567'], ['evaluate-status', '../x', '0123456789abcdef01234567']]) {
    const run = spawnSync(process.execPath, [cli, ...args], { encoding: 'utf8', cwd: dir, env, timeout: 30000 });
    assert.equal(run.status, 2, `${args.join(' ')}: ${run.stderr}`);
    assert.match(run.stderr, /safe, explicit jobId/);
    assert.doesNotMatch(run.stderr, /\n\s+at /, 'no stack trace');
  }
});
