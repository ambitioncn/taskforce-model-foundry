// Real-execution tests for the hf-peft backend.
//
// These tests run when the Python stack is importable. They generate the local
// random-init fixture if needed (scripts/make-tiny-hf-fixture.py), and skip
// with a concrete reason only when the dependencies are unavailable: an
// unverified capability must read as unverified.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import fs from 'node:fs';
import os from 'node:os';
import { spawnSync } from 'node:child_process';
import backend, { trainTimeoutMs, failureCode, bindResumeCheckpoint, runBinding } from '../src/train/backends/hf-peft.mjs';

const root = process.cwd();
const modelId = path.join(root, '.tmf-run/fixtures/tiny-llama');
const examplesFile = path.join(root, '.tmf-run/fixtures/synth.jsonl');
const runDir = path.join(root, '.tmf-run/test-hf-peft');
const budget = { maxSteps: 4, maxSeconds: 120, maxMemoryMb: 65536, threads: 1, checkpointEvery: 2 };

const probe = await backend.probe();
let fixtureReady = fs.existsSync(path.join(modelId, 'config.json')) && fs.existsSync(examplesFile);
if (probe.available && !fixtureReady) {
  const generated = spawnSync(process.env.TMF_PYTHON || 'python3', [
    path.join(root, 'scripts/make-tiny-hf-fixture.py'), modelId, examplesFile,
  ], { cwd: root, encoding: 'utf8' });
  if (generated.status !== 0) {
    throw new Error(`could not build local hf-peft fixture: ${generated.stderr || generated.stdout}`);
  }
  fixtureReady = fs.existsSync(path.join(modelId, 'config.json')) && fs.existsSync(examplesFile);
}
const skip = !probe.available
  ? `hf-peft unavailable: ${probe.reason}`
  : !fixtureReady
    ? 'local fixture missing: run scripts/make-tiny-hf-fixture.py'
    : false;

test('hf-peft probe requires the full training dependency set', () => {
  // datasets/accelerate are used by the training path, so they must be probed.
  assert.ok(backend.capabilities.frameworks.includes('datasets'));
  if (!probe.available) {
    assert.match(probe.reason, /missing python packages|python interpreter unusable|not valid json/);
  }
});

test('hf-peft declares resume and cancel semantics, not bare booleans', () => {
  assert.equal(backend.capabilities.resumeGranularity, 'checkpoint-step');
  assert.equal(backend.capabilities.cancelSemantics, 'sigkill-worker');
  assert.equal(backend.capabilities.isolation, 'process-rlimit');
  for (const bound of ['max-memory-mb', 'max-cpu-seconds', 'max-steps']) {
    assert.ok(backend.capabilities.resourceBounds.includes(bound), bound);
  }
});

test('hf-peft renders explicit quantized recipe and model sequence limit', async () => {
  const outDir = path.join(runDir, 'render-quantized');
  const handle = {
    modelId,
    modelConfig: { maxSeqLen: 1024, hf: { loadIn4Bit: true, dtype: 'bfloat16', gradientCheckpointing: true } },
  };
  const rendered = await backend.renderTrainingScript({
    handle, examplesFile, outDir,
    hyper: { batchSize: 1, lr: 0.00001 },
    budget: { maxSteps: 2, maxMemoryMb: 262144 },
  });
  assert.equal(rendered.spec.hf.loadIn4Bit, true);
  assert.equal(rendered.spec.maxSeqLen, 1024);
  assert.equal(rendered.spec.maxMemoryMb, 262144);
});

test('hf-peft trains, checkpoints, reloads, evaluates and generates for real', { skip }, async (t) => {
  await fs.promises.mkdir(runDir, { recursive: true });
  const loraDir = await fs.promises.mkdtemp(path.join(runDir, 'lora-fresh-'));
  t.after(() => fs.promises.rm(loraDir, { recursive: true, force: true }));
  const base = await backend.createModel({ modelId, outDir: runDir });
  const baseline = await backend.evaluate({ handle: base, examplesFile, budget, outDir: path.join(runDir, 'eval-base') });
  assert.ok(Number.isFinite(baseline.loss) && baseline.loss > 0);
  assert.equal(baseline.adapterLoaded, false);

  const trained = await backend.train({
    handle: base, examplesFile, mode: 'lora', outDir: loraDir,
    hyper: { batchSize: 4, lr: 0.05, lora: { rank: 4, alpha: 8, targets: ['q_proj', 'v_proj'] } }, budget,
  });
  assert.ok(trained.history.length > 0, 'training must report a loss history');
  assert.ok(trained.metrics.parameterL2Delta > 0, 'weights must actually move');
  assert.ok(trained.metrics.trainableParams > 0);
  assert.ok(trained.metrics.tokensSeen > 0 && Number.isInteger(trained.metrics.tokensSeen),
    'training must count collated input tokens');
  assert.ok(trained.metrics.datasetTokens > 0, 'dataset token count is reported separately');
  assert.ok(trained.metrics.supervisedTokensSeen > 0 && trained.metrics.supervisedTokensSeen <= trained.metrics.tokensSeen);
  assert.ok(trained.checkpoints.length > 0, 'checkpointEvery must write checkpoints');
  const progress = JSON.parse(fs.readFileSync(path.join(loraDir, 'train-progress.json'), 'utf8'));
  assert.equal(progress.format, 'tmf-train-progress-v1');
  assert.equal(progress.step, budget.maxSteps);
  assert.equal(progress.maxSteps, budget.maxSteps);
  assert.equal(progress.checkpointStep, budget.maxSteps);

  const file = path.join(loraDir, 'tuned.ckpt.json');
  await backend.saveModel({ handle: trained.handle, file, kind: 'adapter' });
  const reloaded = await backend.loadModel({ file });
  const tuned = await backend.evaluate({ handle: reloaded, examplesFile, budget, outDir: path.join(runDir, 'eval-tuned') });
  assert.equal(tuned.adapterLoaded, true, 'reloaded adapter must be in the eval process');
  assert.ok(Number.isFinite(tuned.loss));

  const text = await backend.generate({ handle: reloaded, prompt: 'map alpha to', maxNewTokens: 3, budget });
  assert.equal(typeof text, 'string');
});

test('single-load split evaluation matches separate loss and generation calls', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const rows = fs.readFileSync(examplesFile, 'utf8').trim().split('\n').slice(0, 16).map((line) => JSON.parse(line));
  const holdoutExamples = rows.slice(0, 8);
  const validationExamples = rows.slice(8);
  const prompts = holdoutExamples.map((row) => row.prompt);
  const oldHoldout = await backend.evaluate({ handle: base, examples: holdoutExamples, budget, outDir: path.join(runDir, 'old-holdout') });
  const oldValidation = await backend.evaluate({ handle: base, examples: validationExamples, budget, outDir: path.join(runDir, 'old-validation') });
  const oldTexts = await backend.generateBatch({ handle: base, prompts, maxNewTokens: 3, budget, outDir: path.join(runDir, 'old-generation') });
  const combined = await backend.evaluateSplitSet({
    handle: base, holdoutExamples, validationExamples, prompts, maxNewTokens: 3,
    budget, outDir: path.join(runDir, 'combined-eval'),
  });
  assert.equal(combined.holdout.loss, oldHoldout.loss);
  assert.equal(combined.validation.loss, oldValidation.loss);
  assert.deepEqual(combined.texts, oldTexts);
});

test('hf-peft enforces the memory bound instead of ignoring it', { skip }, async () => {
  const base = { backend: 'hf-peft', modelId, mode: 'lora' };
  await assert.rejects(
    () => backend.evaluate({ handle: base, examplesFile, budget: { ...budget, maxMemoryMb: 64 }, outDir: path.join(runDir, 'oom') }),
    (err) => ['BACKEND_MEMORY_LIMIT', 'BACKEND_RESOURCE_LIMIT', 'BACKEND_FAILED'].includes(err.code),
  );
});

const tokenHyper = { batchSize: 1, lr: 0.001, lora: { rank: 4, alpha: 8, targets: ['q_proj', 'v_proj'] } };
const tokenBudget = { maxSteps: 1, maxSeconds: 120, maxMemoryMb: 65536, threads: 1 };

async function freshDir(name) {
  const dir = path.join(runDir, name);
  await fs.promises.rm(dir, { recursive: true, force: true });
  return dir;
}

test('hf-peft refuses a batch that would exceed the hard token cap', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const outDir = await freshDir('token-cap');
  await assert.rejects(
    () => backend.train({
      handle: base, examplesFile, mode: 'lora', outDir,
      hyper: tokenHyper, budget: { ...tokenBudget, hardMaxTokens: 1 },
    }),
    (err) => err.code === 'BACKEND_TOKEN_BUDGET',
  );
});

test('hf-peft counts only trained batches, so an exact budget suffices', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  // Identical rows: every batch of one row has the same, known token count.
  const row = JSON.parse(fs.readFileSync(examplesFile, 'utf8').split('\n')[0]);
  const examples = Array.from({ length: 6 }, () => row);
  const run = (name, extra) => backend.train({ handle: base, examples, mode: 'lora', outDir: path.join(runDir, name), hyper: tokenHyper, budget: { ...tokenBudget, ...extra } });
  for (const name of ['tokens-one', 'tokens-two', 'tokens-hard-exact', 'tokens-soft-exact']) await freshDir(name);
  const one = await run('tokens-one', {});
  const perRow = one.metrics.datasetTokens / examples.length;
  // Only the batch that trained is counted, not the one the loader prefetched.
  assert.equal(one.metrics.tokensSeen, perRow);
  assert.equal((await run('tokens-two', { maxSteps: 2 })).metrics.tokensSeen, 2 * perRow);
  // A budget of exactly one step's tokens lets that step run, as a hard cap
  // and as a soft cap.
  const hard = await run('tokens-hard-exact', { hardMaxTokens: perRow });
  assert.equal(hard.metrics.steps, 1);
  const soft = await run('tokens-soft-exact', { maxTokens: perRow });
  assert.equal(soft.metrics.steps, 1);
  assert.equal(soft.stopReason, 'completed');
});

test('hf-peft soft token cap stops gracefully and still saves the adapter', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const trained = await backend.train({
    handle: base, examplesFile, mode: 'lora', outDir: await freshDir('tokens-soft-stop'),
    hyper: tokenHyper, budget: { ...tokenBudget, maxSteps: 50, maxTokens: 1 },
  });
  assert.equal(trained.stopReason, 'max_tokens');
  assert.equal(trained.metrics.steps, 0);
  assert.equal(trained.metrics.tokensSeen, 0);
  assert.ok(fs.existsSync(trained.handle.adapterDir));
});

test('hf-peft trains plain-text records, supervising every position', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const trained = await backend.train({
    handle: base, mode: 'lora', outDir: await freshDir('text-rows'),
    examples: [{ text: 'alpha beta gamma delta' }, { text: 'epsilon zeta eta theta' }],
    hyper: { ...tokenHyper, lr: 0.05 }, budget: { ...tokenBudget, maxSteps: 2 },
  });
  assert.equal(trained.metrics.steps, 2);
  assert.ok(trained.metrics.parameterL2Delta > 0);
  assert.equal(trained.metrics.supervisedTokensSeen, trained.metrics.tokensSeen);
});

test('hf-peft resume reports only the steps of this attempt', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const dir = await freshDir('resume-metrics');
  const first = await backend.train({ handle: base, examplesFile, mode: 'lora', outDir: dir, hyper: tokenHyper, budget: { ...tokenBudget, maxSteps: 2, checkpointEvery: 2 } });
  assert.equal(first.metrics.steps, 2);
  const resumed = await backend.train({
    handle: base, examplesFile, mode: 'lora', outDir: dir, resume: path.join(dir, 'checkpoint-2'),
    hyper: tokenHyper, budget: { ...tokenBudget, maxSteps: 4, checkpointEvery: 2 },
  });
  assert.equal(resumed.metrics.startStep, 2);
  assert.equal(resumed.metrics.totalSteps, 4);
  assert.equal(resumed.metrics.steps, 2);
  assert.ok(resumed.history.length > 0 && resumed.history.every((h) => h.step > 2));
});

// The rest of the contract is pure JS and runs without the Python stack.
test('hf-peft honours hyper.steps, the job seed and both token caps in its spec', async () => {
  const outDir = path.join(runDir, 'spec-render');
  const render = (args) => backend.renderTrainingScript({ handle: { modelId: 'local/tiny' }, examplesFile: 'x.jsonl', outDir, ...args });
  const steps = await render({ hyper: { steps: 120 } });
  assert.equal(steps.spec.budget.maxSteps, 120);
  assert.equal(steps.spec.budget.stepBudgetSource, 'hyper.steps');
  assert.equal((await render({ hyper: { steps: 120 }, budget: { maxSteps: 7 } })).spec.budget.maxSteps, 7);
  assert.equal((await render({})).spec.budget.maxSteps, 20);
  const a = await render({ seed: 'seed-a' });
  const b = await render({ seed: 'seed-b' });
  assert.ok(Number.isInteger(a.spec.seed) && a.spec.seed !== b.spec.seed, 'the job seed must reach the worker');
  assert.equal((await render({ seed: 'seed-a' })).spec.seed, a.spec.seed, 'the derived seed is stable');
  assert.equal((await render({ seed: 'seed-a', hyper: { seed: 42 } })).spec.seed, 42);
  const caps = await render({ budget: { maxTokens: 500, hardMaxTokens: 300 } });
  assert.equal(caps.spec.budget.maxTokens, 500);
  assert.equal(caps.spec.budget.hardMaxTokens, 300);
});

test('hf-peft sets no hidden wall-clock kill and labels a timeout as one', () => {
  assert.equal(trainTimeoutMs({}), null);
  assert.equal(trainTimeoutMs({ maxSeconds: 60 }), 180000);
  // The timeout itself kills with SIGKILL; it must not read as a resource limit.
  assert.equal(failureCode({ timedOut: true, signal: 'SIGKILL' }), 'BACKEND_TIMEOUT');
  assert.equal(failureCode({ signal: 'SIGKILL' }), 'BACKEND_RESOURCE_LIMIT');
  assert.equal(failureCode({ code: 1 }, 'x TMF_TRAIN_TOKEN_BUDGET_EXCEEDED y'), 'BACKEND_TOKEN_BUDGET');
});

test('hf-peft resumes only its own checkpoints and skips a torn trainer state', async () => {
  const dir = path.join(runDir, 'binding');
  await fs.promises.rm(dir, { recursive: true, force: true });
  const checkpoint = async (step, state = '{"global_step":1}') => {
    await fs.promises.mkdir(path.join(dir, `checkpoint-${step}`), { recursive: true });
    await fs.promises.writeFile(path.join(dir, `checkpoint-${step}`, 'trainer_state.json'), state);
  };
  // Checkpoints left by an unrecorded (or different) run are moved aside.
  await checkpoint(4);
  assert.equal(await bindResumeCheckpoint(dir, 'run-a'), null);
  assert.equal(fs.existsSync(path.join(dir, 'checkpoint-4')), false);
  assert.ok(fs.readdirSync(dir).some((name) => name.startsWith('stale-checkpoints-')));
  // This run's checkpoints resume, newest readable first.
  await checkpoint(2);
  await checkpoint(3, '{"global_st');
  assert.equal(await bindResumeCheckpoint(dir, 'run-a'), path.join(dir, 'checkpoint-2'));
  // Another run sharing the directory never continues run-a's weights.
  assert.equal(await bindResumeCheckpoint(dir, 'run-b'), null);
  assert.equal(fs.existsSync(path.join(dir, 'checkpoint-2')), false);
});

test('hf-peft refuses a model that is not on local disk', { skip }, async () => {
  await assert.rejects(
    () => backend.generate({ handle: { modelId: path.join(root, '.tmf-run/fixtures/absent') }, prompt: 'x', maxNewTokens: 1, budget }),
    (err) => err.code === 'BACKEND_FAILED',
  );
});

// These run everywhere: fingerprinting is pure JS over files on disk, so it is
// part of the backend contract that must hold even where Python is absent.
test('hf-peft fingerprint digests weight content, not the directory path', async () => {
  const dir = path.join(runDir, 'fp', 'weights');
  const moved = path.join(runDir, 'fp', 'weights-moved');
  await fs.promises.mkdir(dir, { recursive: true });
  await fs.promises.writeFile(path.join(dir, 'adapter_model.safetensors'), 'weights-v1');
  await fs.promises.writeFile(path.join(dir, 'trainer_state.json.log'), 'ignored-by-extension');
  const handle = { backend: 'hf-peft', modelId: 'local/tiny', dir, mode: 'lora' };
  const first = backend.fingerprint(handle);
  assert.match(first, /^[0-9a-f]{64}$/);
  assert.equal(backend.fingerprint(handle), first);

  await fs.promises.cp(dir, moved, { recursive: true });
  assert.equal(backend.fingerprint({ ...handle, dir: moved }), first, 'moving the same weights must not change the fingerprint');

  await fs.promises.writeFile(path.join(moved, 'adapter_model.safetensors'), 'weights-v2');
  assert.notEqual(backend.fingerprint({ ...handle, dir: moved }), first, 'changed weights must change the fingerprint');
  assert.notEqual(backend.fingerprint({ ...handle, mode: 'full-finetune' }), first);
  assert.notEqual(backend.fingerprint({ ...handle, modelId: 'local/other' }), first);
  assert.throws(() => backend.fingerprint({}), /requires a handle with modelId/);
});

test('hf-peft train() rejects a call with neither examples nor examplesFile', async () => {
  await assert.rejects(
    () => backend.train({ handle: { modelId: 'local/tiny', mode: 'lora' }, outDir: path.join(runDir, 'no-examples'), budget: { maxSteps: 1 } }),
    (err) => /requires examplesFile or examples/.test(err.message) || err.code === 'BACKEND_UNAVAILABLE',
  );
});

test('the hf-peft run binding ignores stop conditions so a tightened resume keeps its checkpoints', async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tmf-binding-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const examplesFile = path.join(dir, 'train.jsonl');
  fs.writeFileSync(examplesFile, '{"prompt":"a","completion":"b"}\n');
  const spec = (budget, extra = {}) => ({ op: 'train', modelId: 'm', mode: 'lora', examplesFile, outDir: dir, resumeFrom: null,
    lr: 0.001, seed: 1, budget: { maxSteps: 10, maxTokens: 1000, hardMaxTokens: 5000, maxSeconds: 60, checkpointEvery: 2, ...budget }, ...extra });
  const base = await runBinding(spec({}));
  assert.equal(await runBinding(spec({ maxTokens: 10, hardMaxTokens: 20, maxSeconds: 5, checkpointEvery: 1 })), base);
  assert.notEqual(await runBinding(spec({ maxSteps: 11 })), base, 'maxSteps drives the LR schedule');
  assert.notEqual(await runBinding(spec({}, { lr: 0.002 })), base);
  fs.writeFileSync(examplesFile, '{"prompt":"a","completion":"c"}\n');
  assert.notEqual(await runBinding(spec({})), base, 'different data is a different run');
});
