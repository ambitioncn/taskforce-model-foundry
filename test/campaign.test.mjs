import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { synthesize, train } from '../src/api.mjs';
import { loadCampaign, runCampaign, campaignStatus } from '../src/controller/campaign.mjs';
import { readAuditLog, readJobState, runJob } from '../src/jobs/runner.mjs';

async function fixture(t, { candidateCount = 2, budgetSteps = 8 } = {}) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-campaign-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await synthesize({ baseDir: dir, taskCount: 100, pretrainCount: 100, includeNoise: false });
  const candidates = [];
  for (let i = 0; i < candidateCount; i++) {
    const configFile = `candidate-${i}.json`;
    await fs.writeFile(path.join(dir, configFile), JSON.stringify({
      format: 'tmf-config-v1', project: 'campaign-fixture', runRoot: '.tmf-run',
      backend: 'builtin-js', mode: 'lora', seed: `candidate-${i}`,
      model: { maxVocab: 256, maxSeqLen: 96 },
      data: { datasets: [
        { name: 'task', path: 'data/tickets.jsonl', format: 'jsonl', license: 'synthetic' },
        { name: 'pretrain', path: 'data/corpus.jsonl', format: 'jsonl', license: 'synthetic' },
      ], config: {} },
      hyper: { steps: 2, lr: 0.005, batchSize: 4 },
      budget: { maxTokens: 200000, maxWallClockMs: 120000 },
      eval: { gates: [{ id: 'loss-cap', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 100 }] },
    }));
    candidates.push({ id: `c${i}`, configFile });
  }
  const planFile = path.join(dir, 'campaign.json');
  await fs.writeFile(planFile, JSON.stringify({ format: 'tmf-campaign-v1', id: 'fixture', candidates,
    budget: { maxTrials: candidateCount, maxTotalTrainSteps: budgetSteps, deadlineAt: '2099-01-01T00:00:00Z' },
    policy: { stopOnTechnicalPass: true, rankMetric: 'tuned.holdout.loss', direction: 'min' },
  }));
  return { dir, planFile };
}

test('campaign autonomously trains, evaluates and stops after technical success', async (t) => {
  const { planFile } = await fixture(t);
  const first = await runCampaign({ planFile });
  assert.equal(first.state, 'succeeded');
  assert.equal(first.result.status, 'technical_passed');
  assert.equal(first.result.selected.id, 'c0');
  assert.equal(first.result.trials[1].state, 'skipped_goal_reached');
  assert.equal(first.result.exported, false);
  const replay = await runCampaign({ planFile });
  assert.equal(replay.replayed, true);
  assert.deepEqual(replay.result, first.result);
  assert.equal((await campaignStatus({ planFile })).state.state, 'succeeded');
});

test('hf-peft campaigns cannot rank trials scored with different label encodings', async (t) => {
  const { dir, planFile } = await fixture(t);
  assert.ok(!Object.hasOwn((await loadCampaign(planFile)).input, 'hfLabelEncoding'),
    'builtin-js campaigns keep their existing input digest');
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.policy.stopOnTechnicalPass = false;
  await fs.writeFile(planFile, JSON.stringify(plan));
  for (const { configFile } of plan.candidates) {
    const file = path.join(dir, configFile);
    const config = JSON.parse(await fs.readFile(file));
    await fs.writeFile(file, JSON.stringify({ ...config, backend: 'hf-peft' }));
  }
  const { input, runRoot } = await loadCampaign(planFile);
  const { hfLabelEncoding, ...legacy } = input;
  // A prior controller recorded the first score and stopped before the second.
  const blocked = Object.assign(new Error('trial locked'), { code: 'JOB_LOCKED' });
  await assert.rejects(runJob({ jobId: plan.id, root: path.join(runRoot, 'campaigns'), kind: 'campaign',
    input: legacy, steps: [
      { name: 'candidate-c0', run: async () => ({ id: 'c0', state: 'technical_passed', score: 0.1 }) },
      { name: 'candidate-c1', run: async () => { throw blocked; } },
      { name: 'decision', run: async () => null },
    ] }), { code: 'JOB_LOCKED' });
  await assert.rejects(runCampaign({ planFile }), { code: 'JOB_INPUT_CHANGED' });
  assert.equal(hfLabelEncoding, 2);

  delete plan.candidates;
  plan.proposal = { baseConfigFile: 'candidate-0.json', strategy: 'best-neighbor',
    parameters: [{ path: 'hyper.lr', values: [0.001, 0.005] }] };
  await fs.writeFile(planFile, JSON.stringify(plan));
  assert.equal((await loadCampaign(planFile)).input.hfLabelEncoding, hfLabelEncoding);
});

test('campaign rejects post-hoc gate or data edits and freezes the budget', async (t) => {
  const { dir, planFile } = await fixture(t, { budgetSteps: 1 });
  await assert.rejects(() => loadCampaign(planFile), /cannot fund the first candidate/);
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.budget.maxTotalTrainSteps = 8;
  await fs.writeFile(planFile, JSON.stringify(plan));
  await runCampaign({ planFile });
  const configFile = path.join(dir, 'candidate-0.json');
  const config = JSON.parse(await fs.readFile(configFile));
  config.eval.gates[0].threshold = 101;
  await fs.writeFile(configFile, JSON.stringify(config));
  await assert.rejects(() => runCampaign({ planFile }), /different input\/plan digest|candidates must share/);
});

test('loosening gates while a campaign runs cannot turn a failure into a pass', async (t) => {
  const { dir, planFile } = await fixture(t);
  const setThreshold = async (threshold) => {
    for (const name of ['candidate-0.json', 'candidate-1.json']) {
      const file = path.join(dir, name);
      const config = JSON.parse(await fs.readFile(file));
      config.eval.gates[0].threshold = threshold;
      await fs.writeFile(file, JSON.stringify(config));
    }
  };
  await setThreshold(0.0001); // unreachable: every candidate must fail
  const running = runCampaign({ planFile }).then((value) => ({ value }), (error) => ({ error }));
  const firstJobState = path.join(dir, '.tmf-run', 'fixture--c0', 'state.json');
  while (!(await fs.access(firstJobState).then(() => true, () => false))) {
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  await setThreshold(100); // an operator or agent loosens the frozen gate mid-run
  const outcome = await running;
  if (outcome.error) {
    assert.match(outcome.error.message, /changed after campaign submission/);
  } else {
    assert.equal(outcome.value.result.status, 'no_candidate_passed');
  }
  const report = JSON.parse(await fs.readFile(path.join(dir, '.tmf-run', 'fixture--c0', 'campaign-eval-report.json')));
  assert.equal(report.lineage.gateDefinitions[0].threshold, 0.0001, 'the first trial was judged by the frozen gate');
  assert.equal(report.verdict.status, 'failed');
});

test('standalone background campaign deduplicates and reaches a durable decision', async (t) => {
  const { planFile } = await fixture(t);
  const old = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  t.after(() => { if (old === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER; else process.env.TMF_BACKGROUND_LAUNCHER = old; });
  const { startCampaign, backgroundCampaignStatus } = await import('../src/controller/background.mjs');
  const first = await startCampaign({ planFile });
  const second = await startCampaign({ planFile });
  assert.equal(first.requestId, second.requestId);
  assert.equal(second.reused, true);
  let final;
  // Multiple background fixtures share constrained CI runners; assert a
  // terminal receipt within a bounded wall-clock window, not 15 seconds of
  // scheduler-dependent polling.
  const deadline = Date.now() + 90000;
  while (Date.now() < deadline) {
    final = await backgroundCampaignStatus({ planFile });
    // The run persists `succeeded` just before the worker writes its result.
    if (['failed', 'interrupted'].includes(final.state) || (final.state === 'succeeded' && final.workerResult)) break;
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  assert.equal(final.state, 'succeeded', JSON.stringify({ state: final.run, worker: final.workerResult }));
  assert.equal(final.decision.status, 'technical_passed');
  assert.equal(final.workerResult.state, 'succeeded');
  const replay = await startCampaign({ planFile });
  assert.equal(replay.reused, true);
  assert.equal(replay.state, 'succeeded');
});

test('a failed worker launch does not block later campaign starts', async (t) => {
  const { planFile } = await fixture(t, { candidateCount: 1 });
  const saved = { launcher: process.env.TMF_BACKGROUND_LAUNCHER, swap: process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX };
  t.after(() => {
    for (const [key, value] of [['TMF_BACKGROUND_LAUNCHER', saved.launcher], ['TMF_BACKGROUND_MEMORY_SWAP_MAX', saved.swap]]) {
      if (value === undefined) delete process.env[key]; else process.env[key] = value;
    }
  });
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX = '2 GB';
  const { startCampaign, cancelCampaign } = await import('../src/controller/background.mjs');
  await assert.rejects(startCampaign({ planFile }), /TMF_BACKGROUND_MEMORY_SWAP_MAX/);
  delete process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX;
  const started = await startCampaign({ planFile });
  assert.equal(started.reused, false);
  assert.equal(started.launch.attempt, 1);
  await cancelCampaign({ planFile });
});

test('CLI runs and queries a campaign without an agent harness', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const { execFile } = await import('node:child_process');
  const { promisify } = await import('node:util');
  const exec = promisify(execFile);
  const cli = path.resolve('bin/tmf.mjs');
  const run = await exec(process.execPath, [cli, 'campaign', 'run', '--plan', planFile, '--json'], { cwd: dir, timeout: 120000 });
  assert.equal(JSON.parse(run.stdout).result.status, 'technical_passed');
  const status = await exec(process.execPath, [cli, 'campaign', 'status', '--plan', planFile, '--json'], { cwd: dir, timeout: 120000 });
  assert.equal(JSON.parse(status.stdout).decision.status, 'technical_passed');
});

test('campaign bounds work when no candidate passes and never exports', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const configFile = path.join(dir, 'candidate-0.json');
  const config = JSON.parse(await fs.readFile(configFile));
  config.eval.gates[0].threshold = -1;
  await fs.writeFile(configFile, JSON.stringify(config));
  const result = await runCampaign({ planFile });
  assert.equal(result.state, 'succeeded');
  assert.equal(result.result.status, 'no_candidate_passed');
  assert.equal(result.result.selected, null);
  assert.equal(result.result.exported, false);
  assert.equal(result.result.stepsCharged, 2);
});

test('cancelled campaign requires explicit resume and keeps frozen inputs', async (t) => {
  const { planFile } = await fixture(t, { candidateCount: 1 });
  const controller = new AbortController();
  controller.abort(new Error('operator cancelled'));
  await assert.rejects(() => runCampaign({ planFile, signal: controller.signal }), { code: 'JOB_CANCELLED' });
  const cancelled = await campaignStatus({ planFile });
  assert.equal(cancelled.state.state, 'cancelled');
  const unchanged = await runCampaign({ planFile });
  assert.equal(unchanged.state, 'cancelled');
  assert.equal(unchanged.replayed, true);
  const resumed = await runCampaign({ planFile, resumeCancelled: true });
  assert.equal(resumed.state, 'succeeded');
  assert.equal(resumed.result.status, 'technical_passed');
});

test('a deadline does not discard a candidate whose training already finished', async (t) => {
  const { dir, planFile } = await fixture(t);
  // An earlier attempt finished training c0, then the worker died before
  // evaluating it; the campaign is resumed after its deadline.
  const { train } = await import('../src/api.mjs');
  await train({ configFile: path.join(dir, 'candidate-0.json'), baseDir: dir, jobId: 'fixture--c0' });
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.budget.deadlineAt = '2000-01-01T00:00:00Z';
  await fs.writeFile(planFile, JSON.stringify(plan));
  const run = await runCampaign({ planFile });
  assert.equal(run.result.trials[0].state, 'technical_passed');
  assert.equal(run.result.trials[0].stepsCharged, 2);
  assert.equal(run.result.selected.id, 'c0');
});

test('a system stop of the campaign worker is resumable by start; an operator cancel is not', async (t) => {
  const { dir, planFile } = await fixture(t);
  // Long enough that the worker is still training when it is signalled.
  for (const name of ['candidate-0.json', 'candidate-1.json']) {
    const file = path.join(dir, name);
    const config = JSON.parse(await fs.readFile(file));
    config.hyper.steps = 400;
    await fs.writeFile(file, JSON.stringify(config));
  }
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.budget.maxTotalTrainSteps = 800;
  await fs.writeFile(planFile, JSON.stringify(plan));
  const old = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  t.after(() => { if (old === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER; else process.env.TMF_BACKGROUND_LAUNCHER = old; });
  const { startCampaign, backgroundCampaignStatus, cancelCampaign } = await import('../src/controller/background.mjs');
  const waitFor = async (predicate) => {
    const deadline = Date.now() + 90000;
    let status;
    while (Date.now() < deadline) {
      status = await backgroundCampaignStatus({ planFile });
      if (predicate(status)) return status;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    throw new Error(`timed out: ${JSON.stringify({ state: status?.state, worker: status?.workerResult })}`);
  };
  const first = await startCampaign({ planFile });
  await waitFor((s) => s.run?.state === 'running');
  process.kill(first.launch.pid, 'SIGTERM'); // e.g. systemd stop or logout, no cancel marker
  const stopped = await waitFor((s) => s.workerResult);
  assert.equal(stopped.workerResult.state, 'interrupted');
  assert.equal(stopped.state, 'interrupted');
  const resumed = await startCampaign({ planFile });
  assert.equal(resumed.reused, false, 'a plain start continues an interrupted campaign');
  await waitFor((s) => s.run?.state === 'running' && s.launch?.attempt === 2);
  await cancelCampaign({ planFile });
  const cancelled = await waitFor((s) => s.workerResult && s.launch?.attempt === 2);
  assert.equal(cancelled.workerResult.state, 'cancelled');
  const again = await startCampaign({ planFile });
  assert.equal(again.reused, true);
  assert.equal(again.state, 'cancelled', 'an operator cancel needs an explicit resumeCancelled');
});

test('a background campaign restart must use the device and interpreter it was started with', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const keys = ['TMF_BACKGROUND_LAUNCHER', 'TMF_DEVICE', 'TMF_PYTHON', 'PATH'];
  const saved = Object.fromEntries(keys.map((key) => [key, process.env[key]]));
  t.after(() => { for (const key of keys) if (saved[key] === undefined) delete process.env[key]; else process.env[key] = saved[key]; });
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  delete process.env.TMF_DEVICE;
  delete process.env.TMF_PYTHON;
  const command = process.platform === 'win32' ? 'python3.exe' : 'python3';
  const python = path.join(dir, 'venv-a', command);
  const otherPython = path.join(dir, 'venv-b', command);
  for (const file of [python, otherPython]) {
    await fs.mkdir(path.dirname(file));
    await fs.writeFile(file, '', { mode: 0o755 });
  }
  process.env.PATH = path.dirname(python);
  const { startCampaign, backgroundCampaignStatus } = await import('../src/controller/background.mjs');
  // An earlier worker, started on cuda, was stopped by the system.
  const campaignDir = path.join(dir, '.tmf-run', 'campaigns', 'fixture');
  const attemptDir = path.join(campaignDir, 'controller-attempt-1');
  await fs.mkdir(attemptDir, { recursive: true });
  await fs.writeFile(path.join(attemptDir, 'worker-result.json'), JSON.stringify({ state: 'interrupted', attempt: 1 }));
  const launch = { launcher: 'direct', restartDurable: false, pid: 999999999, attempt: 1, requestId: 'x', campaignId: 'fixture',
    runtime: { device: 'cuda', pythonBin: '/opt/venv/bin/python' }, startedAt: '2020-01-01T00:00:00.000Z',
    workerResultFile: path.join(attemptDir, 'worker-result.json'), logFile: path.join(attemptDir, 'worker.log') };
  const launchFile = path.join(campaignDir, 'controller-launch.json');
  await fs.writeFile(launchFile, JSON.stringify(launch));
  await assert.rejects(startCampaign({ planFile }), (err) => err.code === 'JOB_INPUT_CHANGED'
    && err.message.includes(`started with TMF_DEVICE=cuda, TMF_PYTHON=/opt/venv/bin/python, not TMF_DEVICE=cpu, TMF_PYTHON=${python}`));
  process.env.TMF_DEVICE = 'cuda';
  await assert.rejects(startCampaign({ planFile }), (err) => err.message.includes(`not TMF_PYTHON=${python}`));
  // Same command, different virtual environment after a PATH change.
  await fs.writeFile(launchFile, JSON.stringify({ ...launch, runtime: { device: 'cuda', pythonBin: python } }));
  process.env.PATH = path.dirname(otherPython);
  await assert.rejects(startCampaign({ planFile }), (err) => err.code === 'JOB_INPUT_CHANGED'
    && err.message.includes(`started with TMF_PYTHON=${python}, not TMF_PYTHON=${otherPython}`));
  process.env.PATH = path.dirname(python);
  // TMF_PYTHON is compared resolved: the same relative spelling from another
  // directory is a different interpreter.
  await fs.writeFile(launchFile, JSON.stringify({ ...launch, runtime: { device: 'cuda', pythonBin: 'venv/bin/python' } }));
  process.env.TMF_PYTHON = 'venv/bin/python';
  await assert.rejects(startCampaign({ planFile }), (err) => err.code === 'JOB_INPUT_CHANGED'
    && err.message.includes(`not TMF_PYTHON=${path.resolve('venv/bin/python')}`));
  delete process.env.TMF_PYTHON;
  await fs.writeFile(launchFile, JSON.stringify(launch));
  await assert.rejects(fs.stat(path.join(campaignDir, 'controller-attempt-2')), /ENOENT/, 'a refused restart starts nothing');
  // A launch record from before runtimes were recorded stays resumable, and
  // the restart is pinned from then on.
  delete process.env.TMF_DEVICE;
  const { runtime, ...legacy } = launch;
  await fs.writeFile(launchFile, JSON.stringify(legacy));
  const resumed = await startCampaign({ planFile });
  assert.equal(resumed.reused, false);
  assert.deepEqual(resumed.launch.runtime, { device: 'cpu', pythonBin: python });
  const request = JSON.parse(await fs.readFile(path.join(campaignDir, 'controller-attempt-2', 'request.json')));
  assert.equal(request.device, 'cpu');
  assert.equal(request.pythonBin, python);
  const deadline = Date.now() + 90000;
  let status;
  while (Date.now() < deadline) {
    status = await backgroundCampaignStatus({ planFile });
    if (status.workerResult) break;
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  assert.equal(status.workerResult?.state, 'succeeded', JSON.stringify(status.workerResult));
});

test('hf-peft refuses to launch a campaign with an unresolved Python command', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const file = path.join(dir, 'candidate-0.json');
  const config = JSON.parse(await fs.readFile(file));
  await fs.writeFile(file, JSON.stringify({ ...config, backend: 'hf-peft' }));
  const saved = process.env.TMF_PYTHON;
  t.after(() => { if (saved === undefined) delete process.env.TMF_PYTHON; else process.env.TMF_PYTHON = saved; });
  process.env.TMF_PYTHON = 'tmf-missing-interpreter';
  const { startCampaign } = await import('../src/controller/background.mjs');
  await assert.rejects(startCampaign({ planFile }), /cannot find TMF_PYTHON=tmf-missing-interpreter on PATH/);
  await assert.rejects(fs.stat(path.join(dir, '.tmf-run', 'campaigns', 'fixture', 'controller-attempt-1')), /ENOENT/);
});

test('a campaign unit that systemd reports as activating is alive, as for train and evaluate requests', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const bin = path.join(dir, 'bin');
  await fs.mkdir(bin);
  // `systemctl is-active` prints the state and exits non-zero for anything but active.
  await fs.writeFile(path.join(bin, 'systemctl'), '#!/bin/sh\necho activating\nexit 3\n', { mode: 0o755 });
  const savedPath = process.env.PATH;
  process.env.PATH = `${bin}:${savedPath}`;
  t.after(() => { process.env.PATH = savedPath; });
  const campaignDir = path.join(dir, '.tmf-run', 'campaigns', 'fixture');
  const attemptDir = path.join(campaignDir, 'controller-attempt-1');
  await fs.mkdir(attemptDir, { recursive: true });
  await fs.writeFile(path.join(campaignDir, 'controller-launch.json'), JSON.stringify({ launcher: 'systemd',
    unit: 'tmf-campaign-test-1', restartDurable: true, attempt: 1, requestId: 'x', campaignId: 'fixture',
    startedAt: '2020-01-01T00:00:00.000Z', workerResultFile: path.join(attemptDir, 'worker-result.json') }));
  const { backgroundCampaignStatus, startCampaign } = await import('../src/controller/background.mjs');
  const status = await backgroundCampaignStatus({ planFile });
  assert.equal(status.workerActive, true);
  assert.notEqual(status.state, 'interrupted');
  const again = await startCampaign({ planFile });
  assert.equal(again.reused, true, 'no second worker while the unit is starting');
});

test('the campaign charges the steps a candidate actually trains, not just hyper.steps', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const file = path.join(dir, 'candidate-0.json');
  const config = JSON.parse(await fs.readFile(file));
  config.hyper.steps = 1;
  config.trainBudget = { maxSteps: 40 }; // backends train this many
  await fs.writeFile(file, JSON.stringify(config));
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.budget.maxTotalTrainSteps = 1;
  await fs.writeFile(planFile, JSON.stringify(plan));
  await assert.rejects(() => loadCampaign(planFile), /cannot fund the first candidate/);
  plan.budget.maxTotalTrainSteps = 40;
  await fs.writeFile(planFile, JSON.stringify(plan));
  const loaded = await loadCampaign(planFile);
  assert.equal(loaded.snapshots[0].steps, 40);
  // An unbounded step count cannot be charged and is refused: with no other
  // stop condition it is already a config error, and with a time cap it is
  // still refused by the campaign.
  config.trainBudget = { maxSteps: null };
  await fs.writeFile(file, JSON.stringify(config));
  await assert.rejects(() => loadCampaign(planFile), /invalid config/);
  config.trainBudget = { maxSteps: null, maxSeconds: 60 };
  await fs.writeFile(file, JSON.stringify(config));
  await assert.rejects(() => loadCampaign(planFile), /must be a positive integer in a campaign/);
});

test('tmf campaign run exits non-zero when it replays a failed campaign', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const configFile = path.join(dir, 'candidate-0.json');
  const config = JSON.parse(await fs.readFile(configFile));
  config.budget.maxTokens = 10; // the candidate's training exceeds its budget
  await fs.writeFile(configFile, JSON.stringify(config));
  const { spawnSync } = await import('node:child_process');
  const cli = path.resolve('bin/tmf.mjs');
  const run = () => spawnSync(process.execPath, [cli, 'campaign', 'run', '--plan', planFile, '--json'], { cwd: dir, encoding: 'utf8', timeout: 60000 });
  const first = run();
  assert.notEqual(first.status, 0, 'the failing run itself is non-zero');
  const replay = run();
  assert.equal(replay.status, 1, `replay of a ${JSON.parse(replay.stdout || '{}').state} campaign must not exit 0`);
});

test('a candidate exceeding its own job budget is a trial outcome; the campaign continues', async (t) => {
  const { dir, planFile } = await fixture(t);
  const first = path.join(dir, 'candidate-0.json');
  const config = JSON.parse(await fs.readFile(first));
  config.budget.maxTokens = 50; // c0 cannot finish within its own budget
  await fs.writeFile(first, JSON.stringify(config));
  const run = await runCampaign({ planFile });
  assert.equal(run.state, 'succeeded', 'the campaign itself is not budget_exceeded');
  assert.equal(run.result.trials[0].state, 'trial_budget_exceeded');
  assert.equal(run.result.trials[0].stepsCharged, 2);
  assert.equal(run.result.trials[1].state, 'technical_passed', 'the next candidate still runs');
  assert.equal(run.result.selected.id, 'c1');
  const replay = await runCampaign({ planFile });
  assert.deepEqual(replay.result, run.result);
});

test('a candidate whose training diverges is a failed trial; it is charged and the campaign continues', async (t) => {
  const { dir, planFile } = await fixture(t);
  const first = path.join(dir, 'candidate-0.json');
  const config = JSON.parse(await fs.readFile(first));
  config.hyper.lr = 1e30; // c0's loss becomes non-finite
  await fs.writeFile(first, JSON.stringify(config));
  const run = await runCampaign({ planFile });
  assert.equal(run.state, 'succeeded', 'the campaign itself does not fail');
  assert.equal(run.result.trials[0].state, 'trial_failed');
  assert.match(run.result.trials[0].reason, /BACKEND_NONFINITE: training diverged/);
  assert.equal(run.result.trials[0].stepsCharged, 2);
  assert.equal(run.result.trials[1].state, 'technical_passed', 'the next candidate still runs');
  assert.equal(run.result.selected.id, 'c1');
  assert.equal(run.result.stepsCharged, 4);
  const replay = await runCampaign({ planFile });
  assert.deepEqual(replay.result, run.result);
});

test('a diverged training job found on resume is recorded as a failed trial', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const configFile = path.join(dir, 'candidate-0.json');
  const config = JSON.parse(await fs.readFile(configFile));
  config.hyper.lr = 1e30;
  await fs.writeFile(configFile, JSON.stringify(config));
  // The trial's job failed in an attempt interrupted before the campaign
  // recorded it: the resumed campaign gets the failed job back, not a throw.
  const jobId = 'fixture--c0';
  const root = path.join(dir, '.tmf-run');
  await assert.rejects(() => train({ configFile, baseDir: dir, jobId, auditEveryStep: 1 }), { code: 'BACKEND_NONFINITE' });
  const steps = (await readAuditLog(root, jobId)).filter((row) => row.event === 'train.step');
  assert.deepEqual(steps.map((row) => row.step), [1, 2]);
  assert.equal(steps[1].loss, null);
  assert.ok(steps[1].tokens > steps[0].tokens, 'the diverging batch consumed tokens');
  assert.equal((await readJobState(root, jobId)).budget.usage.tokens, steps[1].tokens);
  const run = await runCampaign({ planFile });
  assert.equal((await readJobState(root, jobId)).budget.usage.tokens, steps[1].tokens, 'no double charge on replay');
  assert.equal(run.state, 'succeeded');
  assert.equal(run.result.trials[0].state, 'trial_failed');
  assert.equal(run.result.trials[0].stepsCharged, 2);
  assert.equal(run.result.status, 'no_candidate_passed');
});

test('a trial whose job is locked by another runner leaves the campaign resumable, not failed', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const os = await import('node:os');
  // Another live runner (this test process, as a foreign holder) owns c0's job.
  const lockDir = path.join(dir, '.tmf-run', 'fixture--c0', 'run.lock');
  await fs.mkdir(lockDir, { recursive: true });
  await fs.writeFile(path.join(lockDir, 'owner.json'), JSON.stringify({ pid: process.ppid, host: os.hostname(), token: 'x', heartbeatAt: new Date().toISOString() }));
  await assert.rejects(() => runCampaign({ planFile }), (err) => err.code === 'JOB_LOCKED');
  const { state } = await campaignStatus({ planFile });
  assert.equal(state.state, 'running', 'the campaign is not terminal');
  await fs.rm(lockDir, { recursive: true });
  const resumed = await runCampaign({ planFile });
  assert.equal(resumed.state, 'succeeded');
});

test('an operator evaluation of a trial job with a gates override does not fail the campaign', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const { train, evaluate } = await import('../src/api.mjs');
  await train({ baseDir: dir, configFile: 'candidate-0.json', jobId: 'fixture--c0' });
  const operator = await evaluate({ baseDir: dir, configFile: 'candidate-0.json', jobId: 'fixture--c0',
    gates: [{ id: 'strict', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 0.001 }] });
  const operatorFile = path.join(dir, '.tmf-run', 'fixture--c0', 'eval-report.json');
  const operatorBytes = await fs.readFile(operatorFile);
  const result = await runCampaign({ planFile });
  assert.equal(result.state, 'succeeded');
  assert.equal(result.result.status, 'technical_passed', 'judged by the frozen gate, not the override');
  assert.equal(result.result.trials[0].reportFile, path.join(dir, '.tmf-run', 'fixture--c0', 'campaign-eval-report.json'));
  assert.notEqual(result.result.trials[0].reportDigest, operator.report?.reportDigest ?? operator.reportDigest);
  assert.deepEqual(await fs.readFile(operatorFile), operatorBytes, "the operator's report is left untouched");
});

async function directLauncher(t) {
  const old = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  t.after(() => { if (old === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER; else process.env.TMF_BACKGROUND_LAUNCHER = old; });
  return import('../src/controller/background.mjs');
}

async function pollStatus(backgroundCampaignStatus, planFile, predicate) {
  const deadline = Date.now() + 90000;
  let status;
  while (Date.now() < deadline) {
    status = await backgroundCampaignStatus({ planFile });
    if (predicate(status)) return status;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  throw new Error(`timed out: ${JSON.stringify({ state: status?.state, run: status?.run?.state, worker: status?.workerResult })}`);
}

test('background status reports a worker that gave up on a locked trial as interrupted, and start continues it', async (t) => {
  const { dir, planFile } = await fixture(t, { candidateCount: 1 });
  const { startCampaign, backgroundCampaignStatus, cancelCampaign } = await directLauncher(t);
  const lockDir = path.join(dir, '.tmf-run', 'fixture--c0', 'run.lock');
  await fs.mkdir(lockDir, { recursive: true });
  await fs.writeFile(path.join(lockDir, 'owner.json'), JSON.stringify({ pid: process.pid, host: os.hostname(), token: 'x', heartbeatAt: new Date().toISOString() }));
  await startCampaign({ planFile });
  const stopped = await pollStatus(backgroundCampaignStatus, planFile, (s) => s.workerResult);
  assert.equal(stopped.workerResult.error.code, 'JOB_LOCKED');
  assert.equal(stopped.run.state, 'running', 'the durable run is resumable, not terminal');
  assert.equal(stopped.state, 'interrupted', 'an exited worker is not reported as running');
  const cancel = await cancelCampaign({ planFile });
  assert.equal(cancel.cancelRequested, undefined, 'nothing to signal');
  assert.equal(cancel.state, 'interrupted');
  await fs.rm(lockDir, { recursive: true });
  const resumed = await startCampaign({ planFile });
  assert.equal(resumed.reused, false, 'a plain start continues the interrupted campaign');
  const done = await pollStatus(backgroundCampaignStatus, planFile, (s) => s.workerResult && s.launch?.attempt === 2);
  assert.equal(done.state, 'succeeded', JSON.stringify(done.workerResult));
});

test('a running campaign can be queried and cancelled after one of its inputs becomes invalid', async (t) => {
  const { dir, planFile } = await fixture(t);
  for (const name of ['candidate-0.json', 'candidate-1.json']) {
    const file = path.join(dir, name);
    const config = JSON.parse(await fs.readFile(file));
    config.hyper.steps = 400;
    await fs.writeFile(file, JSON.stringify(config));
  }
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.budget.maxTotalTrainSteps = 800;
  await fs.writeFile(planFile, JSON.stringify(plan));
  const { startCampaign, backgroundCampaignStatus, cancelCampaign } = await directLauncher(t);
  const first = await startCampaign({ planFile });
  t.after(() => { try { process.kill(first.launch.pid, 'SIGKILL'); } catch { /* already exited */ } });
  await pollStatus(backgroundCampaignStatus, planFile, (s) => s.run?.state === 'running');
  await fs.writeFile(path.join(dir, 'candidate-1.json'), '{ broken');
  await assert.rejects(() => loadCampaign(planFile), /not valid JSON|invalid config/);
  const running = await backgroundCampaignStatus({ planFile });
  assert.equal(running.state, 'running');
  const cancel = await cancelCampaign({ planFile });
  assert.equal(cancel.cancelRequested, true);
  const cancelled = await pollStatus(backgroundCampaignStatus, planFile, (s) => s.workerResult);
  assert.equal(cancelled.workerResult.state, 'cancelled');
  assert.equal((await campaignStatus({ planFile })).state.state, 'cancelled');
});
