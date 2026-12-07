import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

// A fake interpreter: the probe (python -c) reports every package, and the
// runner answers after a delay with the model and prompts its spec names.
const FAKE_PYTHON = `#!/bin/sh
if [ "$1" = "-c" ]; then
  echo '{"torch":"x","transformers":"x","peft":"x","datasets":"x","accelerate":"x","_devices":["cpu"]}'
  exit 0
fi
sleep 1
exec node -e '
const fs = require("fs");
const spec = JSON.parse(fs.readFileSync(process.argv[1]));
const prompts = fs.readFileSync(spec.promptsFile, "utf8").trim().split("\\n").map((l) => JSON.parse(l).prompt);
const r = { loss: 1, perplexity: 2, tokens: 1, examples: 1 };
console.log("__TMF_RESULT__ " + JSON.stringify({ op: spec.op, holdout: r, validation: null,
  texts: prompts.map((p) => "model=" + spec.modelId + " prompt=" + p), adapterLoaded: false, device: "cpu" }));
' "$2"
`;

test('overlapping hf-peft evaluations do not read each other\'s inputs', { skip: process.platform === 'win32' }, async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-hf-isolation-'));
  const python = join(dir, 'python');
  await writeFile(python, FAKE_PYTHON, { mode: 0o755 });
  const saved = { python: process.env.TMF_PYTHON, cwd: process.cwd() };
  process.env.TMF_PYTHON = python;
  process.chdir(dir);
  t.after(() => {
    process.chdir(saved.cwd);
    if (saved.python === undefined) delete process.env.TMF_PYTHON; else process.env.TMF_PYTHON = saved.python;
  });
  const { default: backend } = await import('../src/train/backends/hf-peft.mjs');
  const call = (model, prompt) => backend.evaluateSplitSet({
    handle: { modelId: model, mode: 'lora' },
    holdoutExamples: [{ prompt, completion: 'x' }], prompts: [prompt],
  });
  const [a, b] = await Promise.all([
    call('modelA', 'job-A-prompt'),
    new Promise((resolve) => setTimeout(resolve, 200)).then(() => call('modelB', 'job-B-prompt')),
  ]);
  assert.deepEqual(a.texts, ['model=modelA prompt=job-A-prompt']);
  assert.deepEqual(b.texts, ['model=modelB prompt=job-B-prompt']);
  // Nothing is written into the working directory, and the scratch space is gone.
  assert.deepEqual((await readdir(dir)).sort(), ['python']);
});

test('the hf-peft worker exits when the Node process that started it dies', { skip: process.platform === 'win32' }, async () => {
  const { spawn, spawnSync } = await import('node:child_process');
  const { fileURLToPath } = await import('node:url');
  const python = process.env.TMF_PYTHON || 'python3';
  if (spawnSync(python, ['-c', 'pass']).status !== 0) return;
  const runnerDir = fileURLToPath(new URL('../src/train/backends/', import.meta.url));
  const worker = `import sys, time; sys.path.insert(0, ${JSON.stringify(runnerDir)}); import hf_peft_runner as r; r.exit_with_parent(); time.sleep(60)`;
  // An intermediate Node parent starts the worker, reports its pid, then is SIGKILLed.
  const parent = spawn(process.execPath, ['-e', `
    const c = require('child_process').spawn(${JSON.stringify(python)}, ['-c', ${JSON.stringify(worker)}],
      { stdio: 'ignore', env: { ...process.env, TMF_PARENT_PID: String(process.pid) } });
    console.log(c.pid); setInterval(() => {}, 1000);`], { stdio: ['ignore', 'pipe', 'inherit'] });
  let pid;
  const alive = () => { try { process.kill(pid, 0); return true; } catch { return false; } };
  try {
    pid = Number(await new Promise((resolve) => parent.stdout.once('data', (d) => resolve(String(d).trim()))));
    await new Promise((resolve) => setTimeout(resolve, 500));
    assert.ok(alive(), 'worker started');
  } finally {
    parent.kill('SIGKILL');
  }
  const deadline = Date.now() + 5000;
  while (alive() && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 100));
  const orphaned = alive();
  if (orphaned) process.kill(pid, 'SIGKILL');
  assert.equal(orphaned, false, 'worker outlived its parent');
});

test('a bundled hf-peft adapter loads from the bundle, not the original run directory', { skip: process.platform === 'win32' }, async (t) => {
  const { mkdir, cp, rm } = await import('node:fs/promises');
  const dir = await mkdtemp(join(tmpdir(), 'tmf-hf-bundle-'));
  const python = join(dir, 'python');
  await writeFile(python, FAKE_PYTHON, { mode: 0o755 });
  const saved = process.env.TMF_PYTHON;
  process.env.TMF_PYTHON = python;
  t.after(() => { if (saved === undefined) delete process.env.TMF_PYTHON; else process.env.TMF_PYTHON = saved; });
  const { default: backend } = await import('../src/train/backends/hf-peft.mjs');
  const runAdapter = join(dir, 'run/model/adapter');
  await mkdir(runAdapter, { recursive: true });
  await writeFile(join(runAdapter, 'adapter_model.safetensors'), 'w');
  await backend.saveModel({ handle: { modelId: '/models/base', mode: 'lora' }, file: join(dir, 'run/model/base.json'), kind: 'base' });
  await backend.saveModel({ handle: { modelId: '/models/base', mode: 'lora', adapterDir: runAdapter, dir: runAdapter },
    file: join(dir, 'run/model/adapter.json'), kind: 'adapter' });
  // What exportModel produces: the pointers copied verbatim, the weights embedded next to them.
  const weights = join(dir, 'bundle/weights');
  await mkdir(join(weights, 'adapter-weights'), { recursive: true });
  await cp(join(dir, 'run/model/base.json'), join(weights, 'base.json'));
  await cp(join(dir, 'run/model/adapter.json'), join(weights, 'adapter.json'));
  await cp(join(runAdapter, 'adapter_model.safetensors'), join(weights, 'adapter-weights/adapter_model.safetensors'));
  await writeFile(join(dir, 'bundle/manifest.json'), '{}');
  // In a run directory a stray <role>-weights sibling is ignored: the pointer's own path is what evaluation digested.
  await mkdir(join(dir, 'run/model/adapter-weights'), { recursive: true });
  const inRun = await backend.loadModel({ file: join(dir, 'run/model/base.json'), attachAdapter: join(dir, 'run/model/adapter.json') });
  assert.equal(inRun.adapterDir, runAdapter);
  const { pointerWeightDir } = await import('../src/core/weights.mjs');
  assert.equal(await pointerWeightDir(join(dir, 'run/model/adapter.json')), runAdapter);
  await rm(join(dir, 'run'), { recursive: true });
  const handle = await backend.loadModel({ file: join(weights, 'base.json'), attachAdapter: join(weights, 'adapter.json') });
  assert.equal(await pointerWeightDir(join(weights, 'adapter.json')), join(weights, 'adapter-weights'));
  assert.equal(handle.adapterDir, join(weights, 'adapter-weights'));
  // A pointer whose directory is gone (and not embedded) is an error, not a silent base model.
  await rm(join(weights, 'adapter-weights'), { recursive: true });
  await assert.rejects(backend.loadModel({ file: join(weights, 'base.json'), attachAdapter: join(weights, 'adapter.json') }), /does not exist/);
});

test('the probe does not import modules from the working directory', { skip: process.platform === 'win32' }, async (t) => {
  const { spawnSync } = await import('node:child_process');
  const { existsSync } = await import('node:fs');
  const { fileURLToPath } = await import('node:url');
  const python = process.env.TMF_PYTHON || 'python3';
  if (spawnSync(python, ['-c', 'pass']).status !== 0) return;
  const dir = await mkdtemp(join(tmpdir(), 'tmf-probe-cwd-'));
  const marker = join(dir, 'IMPORTED');
  await writeFile(join(dir, 'json.py'), `open(${JSON.stringify(marker)}, 'w').write('x')\n`);
  // sitecustomize is imported at interpreter startup, before any probe code runs.
  await writeFile(join(dir, 'sitecustomize.py'), `open(${JSON.stringify(marker)}, 'w').write('x')\n`);
  await (await import('node:fs/promises')).mkdir(join(dir, 'sub'));
  await writeFile(join(dir, 'sub', 'json.py'), `open(${JSON.stringify(marker)}, 'w').write('x')\n`);
  const backendFile = fileURLToPath(new URL('../src/train/backends/hf-peft.mjs', import.meta.url));
  // Also with an empty PYTHONPATH entry, which adds the working directory as an absolute path.
  for (const pythonPath of [undefined, ':/nonexistent', 'sub', `${tmpdir()}:sub`]) {
    const env = { ...process.env };
    if (pythonPath === undefined) delete env.PYTHONPATH; else env.PYTHONPATH = pythonPath;
    const run = spawnSync(process.execPath, ['--input-type=module', '-e',
      `const { default: b } = await import(${JSON.stringify(backendFile)}); await b.probe();`], { cwd: dir, encoding: 'utf8', env });
    assert.equal(run.status, 0, run.stderr);
    assert.equal(existsSync(marker), false, `the probe imported json.py from the working directory (PYTHONPATH=${pythonPath})`);
  }
});

test('the worker guard covers a parent that died first, and leaves hand-started workers alone', { skip: process.platform === 'win32' }, async () => {
  const { spawn, spawnSync } = await import('node:child_process');
  const { fileURLToPath } = await import('node:url');
  const python = process.env.TMF_PYTHON || 'python3';
  if (spawnSync(python, ['-c', 'pass']).status !== 0) return;
  const runnerDir = fileURLToPath(new URL('../src/train/backends/', import.meta.url));
  const worker = `import sys, time; sys.path.insert(0, ${JSON.stringify(runnerDir)}); import hf_peft_runner as r; r.exit_with_parent(); print('armed', flush=True); time.sleep(3)`;
  // A Node parent that is already gone: the worker must not start working.
  const dead = spawnSync(process.execPath, ['-e', 'console.log(process.pid)'], { encoding: 'utf8' });
  const orphan = spawnSync(python, ['-c', worker], { encoding: 'utf8', timeout: 10_000,
    env: { ...process.env, TMF_PARENT_PID: dead.stdout.trim() } });
  assert.equal(orphan.status, 137);
  assert.doesNotMatch(orphan.stdout, /armed/);
  // Without TMF_PARENT_PID (hf-peft-train.sh run by hand) the guard is off.
  const env = { ...process.env };
  delete env.TMF_PARENT_PID;
  const manual = spawn(python, ['-c', worker], { env, stdio: ['ignore', 'pipe', 'ignore'] });
  const armed = await new Promise((resolve) => manual.stdout.once('data', (d) => resolve(String(d))));
  assert.match(armed, /armed/);
  const code = await new Promise((resolve) => manual.on('exit', resolve));
  assert.equal(code, 0);
});

test('the worker exits when its Node parent dies but is not yet reaped', { skip: process.platform !== 'linux' }, async () => {
  const { spawn, spawnSync } = await import('node:child_process');
  const { fileURLToPath } = await import('node:url');
  const python = process.env.TMF_PYTHON || 'python3';
  if (spawnSync(python, ['-c', 'pass']).status !== 0) return;
  const runnerDir = fileURLToPath(new URL('../src/train/backends/', import.meta.url));
  // prctl unavailable (as on macOS), so only the watchdog can notice.
  const worker = `import ctypes, sys, time
def _no_libc(*a, **k): raise OSError("no prctl")
ctypes.CDLL = _no_libc
sys.path.insert(0, ${JSON.stringify(runnerDir)})
import hf_peft_runner as r
r.exit_with_parent()
time.sleep(60)`;
  const nodeScript = `const c = require('child_process').spawn(${JSON.stringify(python)}, ['-c', ${JSON.stringify(worker)}],
    { stdio: 'ignore', env: { ...process.env, TMF_PARENT_PID: String(process.pid) } });
    console.log(process.pid + ' ' + c.pid); setInterval(() => {}, 1000);`;
  // A grandparent that never reaps Node, so the killed Node stays a zombie.
  const grand = spawn(python, ['-c', `import subprocess, sys, time
p = subprocess.Popen([${JSON.stringify(process.execPath)}, '-e', sys.argv[1]], stdout=subprocess.PIPE)
print(p.stdout.readline().decode().strip(), flush=True)
time.sleep(30)`, nodeScript], { stdio: ['ignore', 'pipe', 'inherit'] });
  try {
    const [nodePid, workerPid] = String(await new Promise((resolve) => grand.stdout.once('data', resolve))).trim().split(' ').map(Number);
    const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };
    await new Promise((resolve) => setTimeout(resolve, 500));
    assert.ok(alive(workerPid), 'worker started');
    process.kill(nodePid, 'SIGKILL');
    const deadline = Date.now() + 5000;
    while (alive(workerPid) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 100));
    const orphaned = alive(workerPid);
    if (orphaned) process.kill(workerPid, 'SIGKILL');
    assert.equal(orphaned, false, 'worker outlived its zombie parent');
  } finally {
    grand.kill('SIGKILL');
  }
});
