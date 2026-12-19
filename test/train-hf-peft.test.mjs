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
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import backend, { trainTimeoutMs, failureCode, bindResumeCheckpoint, prepareTrainingRun, runBinding } from '../src/train/backends/hf-peft.mjs';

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
  const binding = fs.readFileSync(path.join(dir, 'run-binding.json'));
  const fingerprint = backend.fingerprint(first.handle);
  const resumed = await backend.train({
    handle: base, examplesFile, mode: 'lora', outDir: dir, resume: path.join(dir, 'checkpoint-2'),
    hyper: tokenHyper, budget: { ...tokenBudget, maxSteps: 4, checkpointEvery: 2 },
  });
  assert.equal(resumed.metrics.startStep, 2);
  assert.equal(resumed.metrics.totalSteps, 4);
  assert.equal(resumed.metrics.steps, 2);
  assert.ok(resumed.history.length > 0 && resumed.history.every((h) => h.step > 2));
  assert.deepEqual(fs.readFileSync(path.join(dir, 'run-binding.json')), binding);
  assert.equal(backend.fingerprint(first.handle), fingerprint);
  for (const maxSteps of [4, 2]) {
    const retry = await backend.train({
      handle: base, examplesFile, mode: 'lora', outDir: dir, hyper: tokenHyper,
      resume: maxSteps === 4 ? path.join(dir, 'checkpoint-2') : null,
      budget: { ...tokenBudget, maxSteps, checkpointEvery: 2 },
    });
    assert.equal(retry.stopReason, 'already_complete');
    assert.equal(retry.metrics.startStep, maxSteps);
    assert.equal(retry.metrics.tokensSeen, 0);
  }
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
  const checkpoint = async (step, state = JSON.stringify({ global_step: step }), tokens = '{"input":1,"supervised":1}') => {
    await fs.promises.mkdir(path.join(dir, `checkpoint-${step}`), { recursive: true });
    await fs.promises.writeFile(path.join(dir, `checkpoint-${step}`, 'trainer_state.json'), state);
    if (tokens !== null) await fs.promises.writeFile(path.join(dir, `checkpoint-${step}`, 'tmf_tokens.json'), tokens);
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

test('explicit hf-peft resume validates the source binding before changing the destination', async (t) => {
  const outDir = await freshDir('explicit');
  const source = path.join(outDir, 'source');
  const resume = path.join(source, 'checkpoint-2');
  const file = path.join(outDir, 'data.jsonl');
  fs.mkdirSync(resume, { recursive: true });
  fs.writeFileSync(file, '{"text":"one two three"}\n');
  fs.writeFileSync(path.join(resume, 'trainer_state.json'), '{"global_step":2,"max_steps":2}');
  const tokens = path.join(resume, 'tmf_tokens.json');
  fs.writeFileSync(tokens, '{"input":6,"supervised":4,"globalStep":2}');
  const args = { handle: { modelId: 'tiny' }, outDir, examplesFile: file, budget: { maxSteps: 4 } };
  const { spec } = await backend.renderTrainingScript({ ...args, resumeFrom: resume });
  const bind = (value) => fs.writeFileSync(path.join(source, 'run-binding.json'), JSON.stringify({ binding: value }));
  const outputBinding = path.join(outDir, 'run-binding.json');
  const original = { ...spec, budget: { ...spec.budget, maxSteps: 2 } };
  const originalBinding = await runBinding(original);
  const binding = await runBinding(spec);
  // Exercise the real train entry point without needing a Python installation.
  t.mock.method(backend, 'probe', async () => ({ available: true }));
  for (const foreign of [null, 'legacy', await runBinding({ ...original, lr: 0.1 })]) {
    if (foreign) bind(foreign);
    await assert.rejects(backend.train({ ...args, resume }), { code: 'JOB_INPUT_CHANGED' });
    assert.equal(fs.existsSync(outputBinding), false);
  }
  bind(originalBinding);
  const extension = await prepareTrainingRun(spec, binding);
  assert.equal(extension.resumeFrom, resume, 'a finished run can be extended');
  assert.equal(fs.existsSync(outputBinding), false, 'an extension never claims the ordinary four-step run');
  assert.equal(JSON.parse(fs.readFileSync(path.join(extension.outDir, 'run-binding.json'))).binding, binding);
  const inPlace = { ...spec, outDir: source };
  const prepared = await prepareTrainingRun(inPlace, binding);
  assert.notEqual(prepared.outDir, source);
  assert.equal(prepared.resumeFrom, resume);
  // The worker never started. Both the original recipe and a retry still work.
  assert.equal(await bindResumeCheckpoint(source, originalBinding, original), resume);
  assert.deepEqual(await prepareTrainingRun(inPlace, binding), prepared);
  const next = path.join(prepared.outDir, 'checkpoint-3');
  fs.mkdirSync(next);
  fs.writeFileSync(path.join(next, 'trainer_state.json'), '{"global_step":3,"max_steps":4}');
  fs.writeFileSync(path.join(next, 'tmf_tokens.json'), '{"input":9,"supervised":6,"globalStep":3}');
  assert.equal((await prepareTrainingRun(inPlace, binding)).resumeFrom, next, 'retry picks its own later step');
  const explicitNext = { ...inPlace, resumeFrom: next };
  assert.deepEqual(await prepareTrainingRun(explicitNext, binding), { outDir: prepared.outDir, resumeFrom: next });
  const later = path.join(prepared.outDir, 'checkpoint-4');
  fs.mkdirSync(later);
  fs.writeFileSync(path.join(later, 'trainer_state.json'), '{"global_step":4,"max_steps":4}');
  fs.writeFileSync(path.join(later, 'tmf_tokens.json'), '{"input":12,"supervised":8,"globalStep":4}');
  const rewind = await prepareTrainingRun(explicitNext, binding);
  assert.equal(rewind.resumeFrom, next);
  assert.notEqual(rewind.outDir, prepared.outDir, 'a rewind leaves later steps alone');
  assert.equal((await prepareTrainingRun(inPlace, binding)).resumeFrom, later);
  const imported = await prepareTrainingRun({ ...original, outDir }, originalBinding);
  assert.notEqual(imported.outDir, outDir);
  assert.equal(imported.resumeFrom, resume);
  assert.equal(fs.existsSync(outputBinding), false);
  assert.equal(await bindResumeCheckpoint(source, originalBinding), resume);
  assert.equal(JSON.parse(fs.readFileSync(path.join(source, 'run-binding.json'))).binding, originalBinding);
  assert.ok(fs.existsSync(tokens));
  fs.writeFileSync(tokens, '{"input":null,"supervised":4}');
  await assert.rejects(backend.train({ ...args, resume }), { code: 'BACKEND_BAD_CHECKPOINT' });
});

test('hf-peft binds the effective schedule across default, hyper and budget step sources', async () => {
  const outDir = await freshDir('step-sources');
  fs.mkdirSync(outDir, { recursive: true });
  const file = path.join(outDir, 'data.jsonl');
  fs.writeFileSync(file, '{"text":"one two three"}\n');
  const render = async (args) => (await backend.renderTrainingScript({
    handle: { modelId: 'tiny' }, outDir, examplesFile: file, ...args,
  })).spec;
  const original = await render({});
  const byHyper = await render({ hyper: { steps: 20 } });
  const byBudget = await render({ budget: { maxSteps: 20 } });
  const source = await prepareTrainingRun(original);
  const binding = await runBinding(original);
  assert.equal(await runBinding(byHyper), binding);
  assert.equal(await runBinding(byBudget), binding);
  const checkpoint = path.join(source.outDir, 'checkpoint-20');
  fs.mkdirSync(checkpoint);
  const state = path.join(checkpoint, 'trainer_state.json');
  fs.writeFileSync(state, '{"global_step":20,"max_steps":20}');
  fs.writeFileSync(path.join(checkpoint, 'tmf_tokens.json'), '{"input":100,"supervised":40,"globalStep":20}');
  const extension = await render({ resumeFrom: checkpoint, budget: { maxSteps: 22 } });
  const expected = await prepareTrainingRun(extension);
  assert.equal(expected.resumeFrom, checkpoint);
  assert.notEqual(expected.outDir, outDir);
  const viaHyper = await render({ resumeFrom: checkpoint, hyper: { steps: 22 } });
  assert.deepEqual(await prepareTrainingRun(viaHyper), expected);

  // Recreate the hashes written before the step source became diagnostic.
  const { sha256File, sha256Json } = await import('../src/core/hash.mjs');
  const { outDir: _dir, resumeFrom, examplesFile: _file, op, attemptId, maxMemoryMb, maxCpuSeconds, threads,
    budget: { maxTokens, hardMaxTokens, maxSeconds, hardMaxSeconds, hardDeadlineAt, checkpointEvery, ...trajectory },
    ...shape } = original;
  const recipe = { format: 'tmf-hf-run-binding-v1', labelEncoding: 2, ...shape, examplesSha256: await sha256File(file) };
  const marker = path.join(outDir, 'run-binding.json');
  for (const spec of [original, byHyper, byBudget]) {
    const legacy = sha256Json({ ...recipe, budget: { ...trajectory, stepBudgetSource: spec.budget.stepBudgetSource } });
    fs.writeFileSync(marker, JSON.stringify({ binding: legacy }));
    assert.equal((await prepareTrainingRun(byBudget)).resumeFrom, checkpoint);
    assert.equal((await prepareTrainingRun({ ...byHyper, resumeFrom: checkpoint })).resumeFrom, checkpoint);
    assert.deepEqual(await prepareTrainingRun(extension), expected);
    assert.equal(JSON.parse(fs.readFileSync(marker)).binding, legacy);
  }
  await assert.rejects(prepareTrainingRun({ ...extension, lr: 0.1 }), { code: 'JOB_INPUT_CHANGED' });
  fs.writeFileSync(state, '{"global_step":20,"max_steps":21}');
  await assert.rejects(prepareTrainingRun(extension), { code: 'JOB_INPUT_CHANGED' });
  fs.writeFileSync(state, '{"global_step":20,"max_steps":20}');
  fs.appendFileSync(file, '{"text":"changed"}\n');
  await assert.rejects(prepareTrainingRun(extension), { code: 'JOB_INPUT_CHANGED' });
});

test('hf-peft does not resume a checkpoint whose token record is missing or torn', async () => {
  // The Trainer writes trainer_state.json before the on_save callback writes
  // tmf_tokens.json; a kill in between leaves the token count unknown.
  const dir = path.join(runDir, 'binding-tokens');
  await fs.promises.rm(dir, { recursive: true, force: true });
  assert.equal(await bindResumeCheckpoint(dir, 'run-a'), null);
  const checkpoint = async (step, tokens) => {
    await fs.promises.mkdir(path.join(dir, `checkpoint-${step}`), { recursive: true });
    await fs.promises.writeFile(path.join(dir, `checkpoint-${step}`, 'trainer_state.json'), `{"global_step":${step}}`);
    if (tokens !== null) await fs.promises.writeFile(path.join(dir, `checkpoint-${step}`, 'tmf_tokens.json'), tokens);
  };
  await checkpoint(2, '{"input":10,"supervised":5,"globalStep":2}');
  await checkpoint(4, '{"inp');
  await checkpoint(6, null);
  await checkpoint(7, '{"input":7,"supervised":8,"globalStep":7}');
  await checkpoint(8, '{"input":8,"supervised":2,"globalStep":7}');
  await checkpoint(9, '{"input":9,"supervised":2}');
  fs.writeFileSync(path.join(dir, 'checkpoint-9', 'trainer_state.json'), '{"global_step":8}');
  assert.equal(await bindResumeCheckpoint(dir, 'run-a'), path.join(dir, 'checkpoint-2'));
  await fs.promises.rm(dir, { recursive: true, force: true });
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

test('hf-peft fingerprint digest is stable across chunked hashing', async () => {
  // Pinned against the previous whole-file readFileSync digest: existing
  // fingerprints (and the lineage built on them) must not change.
  const dir = path.join(runDir, 'fp-chunked');
  await fs.promises.rm(dir, { recursive: true, force: true });
  await fs.promises.mkdir(dir, { recursive: true });
  await fs.promises.writeFile(path.join(dir, 'adapter_model.safetensors'), 'weights-v1');
  await fs.promises.writeFile(path.join(dir, 'config.json'), '{}');
  const small = { modelId: 'local/tiny', dir, mode: 'lora' };
  assert.equal(backend.fingerprint(small), '3b5b67f5f5c32f72e35e2e95fb8ee49ce6654d8550b9094898c5cc1f782f604e');
  // A file spanning several read chunks, with a partial last chunk.
  const buf = Buffer.alloc(9 * 1024 * 1024 + 3);
  for (let i = 0; i < buf.length; i += 1) buf[i] = (i * 31 + 7) & 255;
  await fs.promises.writeFile(path.join(dir, 'model.safetensors'), buf);
  assert.equal(backend.fingerprint({ ...small, mode: 'full-finetune' }), '12536fefffa42f85233b8540c2732a59988a66c33af3cade8713def3877b4d0d');
  await fs.promises.rm(dir, { recursive: true, force: true });
});

test('hf-peft fingerprint hashes a weight shard larger than 2 GiB', async (t) => {
  // transformers saves a ~1B+ parameter full model as one shard; readFileSync
  // refuses files over 2 GiB. A sparse file keeps this fast and disk-free.
  const dir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'tmf-fp-large-'));
  t.after(() => fs.promises.rm(dir, { recursive: true, force: true }));
  const file = path.join(dir, 'model.safetensors');
  const size = 2 ** 31 + 4096;
  try {
    await fs.promises.writeFile(file, 'header');
    await fs.promises.truncate(file, size);
    if ((await fs.promises.stat(file)).size !== size) throw new Error('size mismatch');
  } catch (err) {
    t.skip(`filesystem refused a sparse ${size}-byte file: ${err.message}`);
    return;
  }
  const digest = backend.fingerprint({ modelId: 'local/big', dir, mode: 'full-finetune' });
  assert.match(digest, /^[0-9a-f]{64}$/);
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
  // Resource bounds and per-attempt ids are not part of the trajectory either.
  assert.equal(await runBinding(spec({ hardMaxSeconds: 3 }, { maxMemoryMb: 8192, maxCpuSeconds: 60, threads: 4, attemptId: 'other' })), base);
  assert.notEqual(await runBinding(spec({ maxSteps: 11 })), base, 'maxSteps drives the LR schedule');
  assert.notEqual(await runBinding(spec({}, { lr: 0.002 })), base);
  fs.writeFileSync(examplesFile, '{"prompt":"a","completion":"c"}\n');
  assert.notEqual(await runBinding(spec({})), base, 'different data is a different run');
  // A checkpoint written before the label-masking change carries the old
  // binding, so it is moved aside rather than continued with the new masking.
  const { sha256Json } = await import('../src/core/hash.mjs');
  const { outDir, resumeFrom, examplesFile: _e, op, budget: { maxTokens, hardMaxTokens, maxSeconds, checkpointEvery, ...trajectory }, ...shape } = spec({});
  const before = sha256Json({ format: 'tmf-hf-run-binding-v1', ...shape, budget: trajectory,
    examplesSha256: crypto.createHash('sha256').update(fs.readFileSync(examplesFile)).digest('hex') });
  assert.notEqual(await runBinding(spec({})), before, 'the label encoding is part of the run binding');
});

// ---- Round-2 review: resume accounting, finished reruns, wall clock ------

const sameRows = (count) => {
  const row = JSON.parse(fs.readFileSync(examplesFile, 'utf8').split('\n')[0]);
  return Array.from({ length: count }, () => row);
};
const sha = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

test('hf-peft per-run token cap counts tokens already in a resumed checkpoint', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const dir = await freshDir('soft-cap-resume');
  const examples = sameRows(8);
  const probeRun = await backend.train({
    handle: base, examples, mode: 'lora', outDir: await freshDir('soft-cap-probe'), hyper: tokenHyper, budget: { ...tokenBudget },
  });
  const perRow = probeRun.metrics.tokensSeen;
  const run = (extra, resume = null) => backend.train({
    handle: base, examples, mode: 'lora', outDir: dir, resume, hyper: tokenHyper,
    budget: { ...tokenBudget, maxSteps: 6, checkpointEvery: 1, ...extra },
  });
  // First attempt stops at its per-run cap after 3 steps (checkpoint-3).
  const first = await run({ maxTokens: 3 * perRow });
  assert.equal(first.stopReason, 'max_tokens');
  assert.equal(first.metrics.totalSteps, 3);
  assert.equal(first.metrics.runTokensSeen, 3 * perRow);
  // Resuming under a 4-row cap may train exactly one more step, not three.
  const resumed = await run({ maxTokens: 4 * perRow }, path.join(dir, 'checkpoint-3'));
  assert.equal(resumed.metrics.startStep, 3);
  assert.equal(resumed.metrics.steps, 1);
  assert.equal(resumed.metrics.tokensSeen, perRow, 'tokens of this attempt');
  assert.equal(resumed.metrics.runTokensSeen, 4 * perRow, 'tokens the weights were trained on');
  // At the same cap again, nothing is left: no step, and no displacement
  // measured from a fresh adapter init.
  const idle = await run({ maxTokens: 4 * perRow }, path.join(dir, 'checkpoint-4'));
  assert.equal(idle.metrics.steps, 0);
  assert.equal(idle.metrics.parameterL2Delta, 0, 'delta is measured after the checkpoint is loaded');
});

test('hf-peft does not train past maxSteps when a finished run is re-entered', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const dir = await freshDir('finished-rerun');
  const args = { handle: base, examples: sameRows(6), mode: 'lora', outDir: dir, hyper: tokenHyper, budget: { ...tokenBudget, maxSteps: 2, checkpointEvery: 2 } };
  const first = await backend.train(args);
  assert.equal(first.metrics.totalSteps, 2);
  const again = await backend.train(args); // auto-resumes this run's checkpoint-2
  assert.equal(again.stopReason, 'already_complete');
  assert.equal(again.metrics.steps, 0);
  assert.equal(again.metrics.tokensSeen, 0);
  assert.equal(again.metrics.totalSteps, 2);
  assert.ok(!fs.existsSync(path.join(dir, 'checkpoint-3')), 'no step past maxSteps');
  assert.equal(sha(path.join(again.handle.adapterDir, 'adapter_model.safetensors')),
    sha(path.join(dir, 'checkpoint-2', 'adapter_model.safetensors')), 'the finished checkpoint is published unchanged');
});

test('hf-peft resume skips a checkpoint killed before its token record was written', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const examples = sameRows(8);
  const perRow = (await backend.train({
    handle: base, examples, mode: 'lora', outDir: await freshDir('tokens-file-probe'), hyper: tokenHyper, budget: { ...tokenBudget },
  })).metrics.tokensSeen;
  const dir = await freshDir('tokens-file-missing');
  const args = { handle: base, examples, mode: 'lora', outDir: dir, hyper: tokenHyper,
    budget: { ...tokenBudget, maxSteps: 6, checkpointEvery: 1, maxTokens: 4 * perRow } };
  const first = await backend.train(args);
  assert.equal(first.metrics.totalSteps, 4);
  // Emulate a SIGKILL between trainer_state.json and tmf_tokens.json.
  fs.rmSync(path.join(dir, 'checkpoint-4', 'tmf_tokens.json'));
  const resumed = await backend.train(args);
  assert.equal(path.basename(resumed.metrics.resumedFrom), 'checkpoint-3');
  assert.equal(resumed.metrics.runTokensSeen, 4 * perRow, 'tokens in the weights are counted from the last complete checkpoint');
  assert.ok(resumed.metrics.runTokensSeen <= args.budget.maxTokens, 'the per-run token cap holds');
});

test('hf-peft stops at the job wall-clock hard limit, keeps a checkpoint and records its tokens', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const dir = await freshDir('hard-time');
  await assert.rejects(
    () => backend.train({ handle: base, examples: sameRows(6), mode: 'lora', outDir: dir, hyper: tokenHyper,
      budget: { ...tokenBudget, maxSteps: 50, checkpointEvery: 100, hardMaxSeconds: 0 } }),
    (err) => {
      assert.equal(err.code, 'BACKEND_TIME_BUDGET');
      const progress = JSON.parse(fs.readFileSync(err.progressFile, 'utf8'));
      assert.equal(progress.attemptId, err.attemptId);
      assert.ok(progress.attemptTokensSeen > 0, 'committed tokens are on disk for the job to charge');
      return true;
    },
  );
  assert.ok(fs.existsSync(path.join(dir, 'checkpoint-1')), 'progress up to the stop is kept as a checkpoint');
});

test('hf-peft skips rows whose prompt leaves no supervised token', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const longPrompt = Array.from({ length: 40 }, (_, i) => `word${i}`).join(' ');
  const trained = await backend.train({
    handle: base, mode: 'lora', outDir: await freshDir('prompt-only'),
    examples: [{ prompt: longPrompt, completion: ' end' }, { prompt: 'a', completion: ' b' }],
    hyper: { ...tokenHyper, maxSeqLen: 8 }, budget: { ...tokenBudget, maxSteps: 4 },
  });
  assert.equal(trained.metrics.skippedNoSupervisedTokens, 1);
  assert.ok(trained.history.every((entry) => entry.loss > 0), JSON.stringify(trained.history));
});

test('a cancelled hf-peft job attempt is charged the tokens it trained, so resume cannot reset the budget', { skip }, async () => {
  const { runTrainingJob } = await import('../src/jobs/train.mjs');
  const { readJobState } = await import('../src/jobs/runner.mjs');
  const { writeSyntheticCorpus } = await import('../src/data/synth.mjs');
  const root = path.join(runDir, 'job-cancel-tokens');
  await fs.promises.rm(root, { recursive: true, force: true });
  const corpus = await writeSyntheticCorpus(path.join(root, 'corpus'), { taskCount: 60, pretrainCount: 0, seed: 'hf-cancel' });
  const job = {
    root, backend, datasets: corpus.datasets.filter((d) => d.name !== 'pretrain'), jobId: 'hf-cancel',
    modelConfig: { modelId }, hyper: tokenHyper, maxSeqLen: 64,
    trainBudget: { maxSteps: 40, checkpointEvery: 2, maxMemoryMb: 65536, threads: 1 },
    budget: { maxTokens: 1000000 },
  };
  const controller = new AbortController();
  const checkpoint = path.join(root, 'hf-cancel', 'model', 'checkpoint-4');
  // tmf_tokens.json is the last file of a complete checkpoint.
  const watcher = setInterval(() => { if (fs.existsSync(path.join(checkpoint, 'tmf_tokens.json'))) controller.abort('pause'); }, 20);
  await assert.rejects(() => runTrainingJob({ ...job, signal: controller.signal }));
  clearInterval(watcher);
  const cancelled = await readJobState(root, 'hf-cancel');
  assert.equal(cancelled.state, 'cancelled');
  const progress = JSON.parse(fs.readFileSync(path.join(root, 'hf-cancel', 'model', 'train-progress.json'), 'utf8'));
  assert.ok(progress.attemptTokensSeen > 0);
  assert.equal(cancelled.budget.usage.tokens, progress.attemptTokensSeen, 'the unfinished attempt is charged');
  const resumed = await runTrainingJob({ ...job, resumeCancelled: true });
  assert.equal(resumed.state, 'succeeded');
  const metrics = resumed.result.train.metrics;
  assert.ok(metrics.startStep >= 4, 'resumed from the checkpoint');
  assert.equal(resumed.budget.usage.tokens, progress.attemptTokensSeen + metrics.tokensSeen,
    'job usage covers both attempts');
  assert.ok(resumed.budget.usage.tokens >= metrics.runTokensSeen, 'every token in the weights was charged');
});

test('a full-finetune result reloads and evaluates as a complete model', { skip }, async (t) => {
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "tmf-hf-full-"));
  t.after(() => fs.rmSync(outDir, { recursive: true, force: true }));
  const base = await backend.createModel({ modelId, modelConfig: { mode: 'full-finetune' } });
  const trained = await backend.train({ handle: base, examplesFile, mode: 'full-finetune', hyper: { steps: 2 },
    budget: { maxSteps: 2, maxMemoryMb: 8192 }, outDir });
  const saved = await backend.saveModel({ handle: trained.handle, file: path.join(outDir, 'tuned.json'), kind: 'tuned' });
  const handle = await backend.loadModel({ file: saved.file });
  const evaluated = await backend.evaluate({ handle, examplesFile, budget: { maxMemoryMb: 8192 } });
  assert.ok(Number.isFinite(evaluated.loss));
  assert.equal(evaluated.adapterLoaded, true, 'the tuned weights, not the base, were evaluated');
  // LoRA training on top of a full model would silently become a full finetune.
  await assert.rejects(backend.train({ handle, examplesFile, mode: 'lora', hyper: { steps: 1 },
    budget: { maxSteps: 1, maxMemoryMb: 8192 }, outDir: path.join(outDir, 'lora') }), /holds a full model/);
});

test('hf-peft honours the optimizer hyperparameters a campaign may vary', async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tmf-hyper-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const examples = path.join(dir, 'train.jsonl');
  fs.writeFileSync(examples, '{"prompt":"a","completion":"b"}\n');
  const render = async (hyper) => JSON.parse(fs.readFileSync((await backend.renderTrainingScript({
    handle: { modelId: 'local/tiny' }, examplesFile: examples, outDir: path.join(dir, String(Math.random())), hyper, budget: { maxSteps: 10 },
  })).specFile, 'utf8'));
  const plain = await render({ lr: 0.001 });
  const varied = await render({ lr: 0.001, weightDecay: 0.1, clipNorm: 0.5, warmupRatio: 0.2, minLrRatio: 0.05 });
  for (const key of ['weightDecay', 'clipNorm', 'warmupRatio', 'minLrRatio']) {
    // Absent unless set, so existing run bindings (and their checkpoints) are unchanged.
    assert.equal(Object.hasOwn(plain, key), false, `${key} absent unless set`);
    assert.notEqual(varied[key], undefined, `${key} reaches the worker`);
  }
  const spec = { op: 'train', modelId: 'm', mode: 'lora', examplesFile: examples, outDir: dir, lr: 0.001, budget: { maxSteps: 10 } };
  assert.notEqual(await runBinding({ ...spec, weightDecay: 0.1 }), await runBinding(spec));
});

test('hf-peft trains with every campaign hyperparameter and a fractional LoRA alpha', { skip }, async (t) => {
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tmf-hf-hyper-'));
  t.after(() => fs.rmSync(outDir, { recursive: true, force: true }));
  // model.hf options for the same knobs are overridden by the hyper keys, and reported.
  const base = await backend.createModel({ modelId, modelConfig: { hf: { maxGradNorm: 1, warmupSteps: 1, lrScheduler: 'linear' } } });
  const trained = await backend.train({ handle: base, examplesFile, mode: 'lora', outDir,
    hyper: { steps: 2, weightDecay: 0.1, clipNorm: 0.5, warmupRatio: 0.5, minLrRatio: 0.1,
      lora: { rank: 4, alpha: 0.5, targets: ['q_proj', 'v_proj'] } },
    budget: { maxSteps: 2, maxMemoryMb: 8192 } });
  assert.deepEqual(trained.metrics.unsupportedTrainerArgs, [], 'no mapped argument was dropped');
  assert.deepEqual(trained.metrics.hyperOverrides.sort(), ['model.hf.lrScheduler<-hyper.minLrRatio',
    'model.hf.maxGradNorm<-hyper.clipNorm', 'model.hf.warmupSteps<-hyper.warmupRatio']);
  assert.ok(trained.metrics.parameterL2Delta > 0, 'a 0.5 alpha still trains (int() made it 0)');
});

test('a diverged hf-peft run fails as BACKEND_NONFINITE, not as an unparsable result', { skip }, async () => {
  const base = await backend.createModel({ modelId, outDir: runDir });
  const outDir = await freshDir('diverged');
  // An absurd learning rate (clipping off) drives the weights non-finite; the
  // worker's NaN/Infinity used to be printed as invalid JSON.
  await assert.rejects(() => backend.train({
    handle: base, mode: 'lora', examplesFile, outDir,
    hyper: { ...tokenHyper, lr: 1e30, clipNorm: 1e30 }, budget: { ...tokenBudget, maxSteps: 2 },
  }), (err) => {
    assert.equal(err.code, 'BACKEND_NONFINITE', err.message);
    assert.match(err.message, /training diverged/);
    assert.ok(err.attemptId && err.progressFile, 'the job can still charge the attempt');
    return true;
  });
});
