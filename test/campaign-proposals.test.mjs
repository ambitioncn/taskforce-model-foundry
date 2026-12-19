import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { synthesize } from '../src/api.mjs';
import { sha256File } from '../src/core/hash.mjs';
import { buildProposalPool, chooseNextProposal, chooseReflectiveProposal, reflectOnFailedTrial, gateFailureSeverity } from '../src/controller/index.mjs';
import { loadCampaign, runCampaign } from '../src/controller/campaign.mjs';

const baseRaw = {
  format: 'tmf-config-v1', project: 'proposal-fixture', runRoot: '.tmf-run',
  backend: 'builtin-js', mode: 'lora', seed: 'proposal-fixture',
  model: { maxVocab: 256, maxSeqLen: 96 },
  data: { datasets: [
    { name: 'task', path: 'data/tickets.jsonl', format: 'jsonl', license: 'synthetic' },
    { name: 'pretrain', path: 'data/corpus.jsonl', format: 'jsonl', license: 'synthetic' },
  ], config: {} },
  hyper: { steps: 2, lr: 0.005, batchSize: 4 },
  budget: { maxTokens: 200000, maxWallClockMs: 120000 },
  eval: { gates: [{ id: 'loss-cap', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 100 }] },
};

const space = { baseConfigFile: 'base.json', strategy: 'best-neighbor', parameters: [
  { path: 'hyper.lr', values: [0.001, 0.005, 0.01] },
  { path: 'hyper.batchSize', values: [2, 4, 8] },
] };

test('proposal selection follows the best measured candidate, never repeats a candidate', () => {
  const built = buildProposalPool({ proposal: space, baseRaw, baseDir: '/tmp' });
  const first = chooseNextProposal({ ...built, previous: [], direction: 'min' });
  assert.equal(first.id, 'p-1-1');
  const second = chooseNextProposal({ ...built, previous: [{ id: first.id, score: 1 }], direction: 'min' });
  assert.equal(second.id, 'p-0-1');
  const third = chooseNextProposal({ ...built, previous: [
    { id: first.id, score: 1 }, { id: second.id, score: 0.5 },
  ], direction: 'min' });
  assert.equal(third.id, 'p-0-0');
  assert.equal(third.parentId, second.id);
  assert.equal(new Set([first.id, second.id, third.id]).size, 3);
});

test('proposal refuses edits outside approved numeric hyperparameters', () => {
  for (const forbidden of ['eval.gates', 'data.datasets', 'model.maxSeqLen', 'hyper.steps']) {
    assert.throws(() => buildProposalPool({ proposal: { ...space, parameters: [{ path: forbidden, values: [1, 2] }] },
      baseRaw, baseDir: '/tmp' }), /not allowed/);
  }
  assert.throws(() => buildProposalPool({ proposal: { ...space, parameters: [{ path: 'hyper.lr', values: [0.005, 0.001] }] },
    baseRaw, baseDir: '/tmp' }), /strictly increasing/);
});

test('reflective search records failed evidence and jumps beyond neighbors', () => {
  const built = buildProposalPool({ proposal: { ...space, strategy: 'reflective' }, baseRaw, baseDir: '/tmp' });
  const first = chooseReflectiveProposal({ ...built, previous: [] });
  assert.equal(first.id, 'p-1-1');
  const report = { reportDigest: 'frozen-report', gates: { results: [
    { id: 'loss', metric: 'tuned.holdout.loss', actual: 2, comparator: 'lte', threshold: 1, ok: false, reason: 'loss too high' },
  ] } };
  const reflection = reflectOnFailedTrial({ pool: built.pool, previous: [], current: { ...first, score: 2 }, report, direction: 'min' });
  assert.equal(reflection.observation.failedGates[0].threshold, 1);
  assert.equal(reflection.action.method, 'contrast');
  const second = chooseReflectiveProposal({ ...built, previous: [{ ...first, score: 2, reflection }] });
  assert.equal(second.id, 'p-0-0'); // two dimensions away, not a neighbor
  assert.equal(reflection.action.nextCandidateId, second.id);
  assert.deepEqual(Object.keys(reflection.action.changes), ['hyper.lr', 'hyper.batchSize']);
  const failedAgain = reflectOnFailedTrial({ pool: built.pool, previous: [{ ...first, score: 2, reflection }],
    current: { ...second, score: 1.5 }, report, direction: 'min' });
  assert.equal(failedAgain.observation.bestPrior.id, first.id);
  assert.equal(failedAgain.action.method, 'pivot'); // improved but no farther point in that direction
});

test('reflective search stops rather than pretending hyperparameters fix missing evidence', () => {
  const built = buildProposalPool({ proposal: { ...space, strategy: 'reflective' }, baseRaw, baseDir: '/tmp' });
  const first = chooseReflectiveProposal({ ...built, previous: [] });
  const reflection = reflectOnFailedTrial({ pool: built.pool, previous: [], current: { ...first, score: 1 },
    report: { reportDigest: 'missing-samples', gates: { results: [
      { id: 'exact-match', metric: 'tuned.holdout.exactMatch.accuracy', actual: 0.9,
        comparator: 'gte', threshold: 0.25, samples: 2, minSamples: 10, ok: false },
    ] } }, direction: 'max' });
  assert.equal(reflection.action.method, 'stop_unactionable');
  assert.equal(chooseReflectiveProposal({ ...built, previous: [{ ...first, score: 1, reflection }] }), null);
  assert.equal(chooseReflectiveProposal({ ...built, previous: [
    { ...first, score: 1, reflection }, { state: 'skipped_unactionable_evidence' },
  ] }), null);
});

test('reflection prioritizes frozen gate failures over a misleading rank metric', () => {
  assert.equal(gateFailureSeverity([{ actual: 0.2, comparator: 'gte', threshold: 0.5, ok: false }]), 0.3);
  const built = buildProposalPool({ proposal: { ...space, strategy: 'reflective' }, baseRaw, baseDir: '/tmp' });
  const prior = built.pool.find((item) => item.id === 'p-0-1');
  const current = built.pool.find((item) => item.id === 'p-1-1');
  const result = reflectOnFailedTrial({ pool: built.pool,
    previous: [{ ...prior, score: 0.1, gateSeverity: 0.6 }],
    current: { ...current, score: 0.2, gateSeverity: 0.3 },
    report: { reportDigest: 'gate-evidence', gates: { results: [
      { id: 'quality', metric: 'tuned.quality', actual: 0.2, comparator: 'gte', threshold: 0.5, ok: false },
    ] } }, direction: 'min' });
  assert.equal(result.action.method, 'extrapolate');
  assert.equal(result.action.nextCandidateId, 'p-2-0');
  assert.equal(result.observation.gateSeverity, 0.3);
});

async function fixture(t) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-proposal-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await synthesize({ baseDir: dir, taskCount: 100, pretrainCount: 100, includeNoise: false });
  await fs.writeFile(path.join(dir, 'base.json'), JSON.stringify(baseRaw));
  const planFile = path.join(dir, 'campaign.json');
  await fs.writeFile(planFile, JSON.stringify({ format: 'tmf-campaign-v1', id: 'proposal-run',
    proposal: { baseConfigFile: 'base.json', strategy: 'best-neighbor', parameters: [
      { path: 'hyper.lr', values: [0.001, 0.005, 0.01] },
    ] },
    budget: { maxTrials: 2, maxTotalTrainSteps: 4, deadlineAt: '2099-01-01T00:00:00Z' },
    policy: { stopOnTechnicalPass: false, rankMetric: 'tuned.holdout.loss', direction: 'min' },
  }));
  return { dir, planFile };
}

test('campaign creates reviewable configs and evaluates new candidates within budget', async (t) => {
  const { dir, planFile } = await fixture(t);
  const run = await runCampaign({ planFile });
  assert.equal(run.state, 'succeeded');
  assert.deepEqual(run.result.trials.map((trial) => trial.id), ['p-1', 'p-0']);
  assert.equal(run.result.stepsCharged, 4);
  assert.equal(run.result.exported, false);
  const first = JSON.parse(await fs.readFile(run.result.trials[0].configFile));
  const second = JSON.parse(await fs.readFile(run.result.trials[1].configFile));
  assert.equal(first.hyper.lr, 0.005);
  assert.equal(second.hyper.lr, 0.001);
  assert.equal(second.eval.gates[0].threshold, first.eval.gates[0].threshold);
  assert.deepEqual(second.data, first.data);
  assert.equal(run.result.trials[1].proposal.parentId, 'p-1');
  assert.equal((await runCampaign({ planFile })).replayed, true);
  const generatedFile = run.result.trials[0].configFile;
  const generated = JSON.parse(await fs.readFile(generatedFile));
  generated.hyper.lr = 0.01;
  await fs.writeFile(generatedFile, JSON.stringify(generated));
  await assert.rejects(() => runCampaign({ planFile }), /generated candidate file .* does not match this proposal/);
  await fs.writeFile(generatedFile, JSON.stringify(first));
  const raw = JSON.parse(await fs.readFile(path.join(dir, 'base.json')));
  raw.eval.gates[0].threshold = 101;
  await fs.writeFile(path.join(dir, 'base.json'), JSON.stringify(raw));
  await assert.rejects(() => runCampaign({ planFile }), /different input\/plan digest|generated candidate file .* does not match this proposal/);
});

test('failed campaign trials retain reflection, proposed action, and frozen gates', async (t) => {
  const { dir, planFile } = await fixture(t);
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.proposal.strategy = 'reflective';
  plan.proposal.parameters.push({ path: 'hyper.batchSize', values: [2, 4, 8] });
  plan.budget.maxTrials = 2;
  await fs.writeFile(planFile, JSON.stringify(plan));
  const configFile = path.join(dir, 'base.json');
  const config = JSON.parse(await fs.readFile(configFile));
  config.eval.gates[0].threshold = -1;
  await fs.writeFile(configFile, JSON.stringify(config));
  const run = await runCampaign({ planFile });
  assert.equal(run.result.status, 'no_candidate_passed');
  assert.deepEqual(run.result.trials.map((item) => item.id), ['p-1-1', 'p-0-0']);
  assert.equal(run.result.trials[0].reflection.observation.failedGates[0].threshold, -1);
  assert.equal(run.result.trials[0].reflection.action.method, 'contrast');
  assert.equal(run.result.trials[1].proposal.parentId, 'p-1-1');
  assert.equal(run.result.trials[1].stepsCharged, 2);
  assert.equal((await runCampaign({ planFile })).replayed, true);
});

// A campaign whose local quality runner reports `rates[candidateId]` as
// quality.passRate; the frozen gate requires passRate >= 0.95.
async function qualityFixture(t, { rates, strategy = 'reflective', stopOnTechnicalPass = true }) {
  const { dir, planFile } = await fixture(t);
  const runnerFile = path.join(dir, 'quality-runner.mjs');
  const qualityUrl = pathToFileURL(path.resolve('src/eval/external-quality.mjs')).href;
  const hashUrl = pathToFileURL(path.resolve('src/core/hash.mjs')).href;
  await fs.writeFile(runnerFile, `import fs from 'node:fs/promises';
import { sealExternalQualityEvidence } from ${JSON.stringify(qualityUrl)};
import { sha256Json } from ${JSON.stringify(hashUrl)};
const RATES = ${JSON.stringify(rates)};
export async function runQuality({ contract, jobId, evalReport, checkpointSha256, reportFile }) {
  const rate = RATES[jobId.split('--').pop()];
  const report = sealExternalQualityEvidence({ format: 'tmf.external-quality/v1', jobId,
    suiteSha256: contract.suiteSha256, scorerSha256: contract.scorerSha256,
    contractDigest: sha256Json(contract), checkpointSha256,
    evalReportDigest: evalReport.reportDigest,
    tunedFingerprint: evalReport.lineage.tunedFingerprint,
    metrics: { quality: { passRate: rate, count: 120 } } });
  await fs.writeFile(reportFile, JSON.stringify(report));
}
`);
  const configFile = path.join(dir, 'base.json');
  const config = JSON.parse(await fs.readFile(configFile));
  config.eval.externalQuality = { suiteSha256: 'a'.repeat(64), scorerSha256: await sha256File(runnerFile),
    gates: [{ id: 'quality-pass-rate', metric: 'quality.passRate', comparator: 'gte',
      threshold: 0.95, sampleMetric: 'quality.count', minSamples: 120 }] };
  await fs.writeFile(configFile, JSON.stringify(config));
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.proposal.strategy = strategy;
  plan.policy = { stopOnTechnicalPass, rankMetric: 'quality.passRate', direction: 'max' };
  plan.qualityRunner = { moduleFile: 'quality-runner.mjs' };
  await fs.writeFile(planFile, JSON.stringify(plan));
  return { dir, planFile, runnerFile };
}

test('external quality failure reflects and advances to a new bounded candidate', async (t) => {
  const { planFile, runnerFile } = await qualityFixture(t, { rates: { 'p-1': 0.8, 'p-0': 1.0, 'p-2': 1.0 } });
  const run = await runCampaign({ planFile });
  assert.equal(run.result.trials[0].state, 'quality_failed');
  assert.equal(run.result.trials[0].reflection.observation.failedGates[0].actual, 0.8);
  assert.equal(run.result.trials[0].reflection.observation.failedGates[0].threshold, 0.95);
  assert.equal(run.result.trials[1].state, 'quality_passed');
  assert.equal(run.result.status, 'quality_passed');
  assert.equal(run.result.exported, false);
  assert.equal(run.result.technicalOnly, false);
  assert.equal((await runCampaign({ planFile })).replayed, true);
  await fs.writeFile(runnerFile, `${await fs.readFile(runnerFile)}\n// changed`);
  await assert.rejects(() => runCampaign({ planFile }), /different input\/plan digest|module SHA-256 must match/);
});

test('quality campaigns rank passing candidates by the quality metric', async (t) => {
  // p-1 runs first; p-0 has the better quality score and must be selected.
  const { planFile } = await qualityFixture(t, { rates: { 'p-1': 0.96, 'p-0': 0.99, 'p-2': 0.97 },
    strategy: 'best-neighbor', stopOnTechnicalPass: false });
  const run = await runCampaign({ planFile });
  assert.deepEqual(run.result.trials.map((trial) => [trial.id, trial.state, trial.score]),
    [['p-1', 'quality_passed', 0.96], ['p-0', 'quality_passed', 0.99]]);
  assert.equal(run.result.selected.id, 'p-0');
  assert.equal(run.result.technicalOnly, false);
});

test('a stale partial quality report from a killed worker does not block the trial', async (t) => {
  const { dir, planFile } = await qualityFixture(t, { rates: { 'p-1': 1.0, 'p-0': 1.0, 'p-2': 1.0 } });
  const jobDir = path.join(dir, '.tmf-run', 'proposal-run--p-1');
  await fs.mkdir(jobDir, { recursive: true });
  await fs.writeFile(path.join(jobDir, 'quality-report.partial.json'), '{"format":');
  const run = await runCampaign({ planFile });
  assert.equal(run.result.trials[0].state, 'quality_passed');
  assert.equal(run.result.trials[0].qualityReportFile, path.join(jobDir, 'quality-report.json'));
  await assert.rejects(fs.access(path.join(jobDir, 'quality-report.partial.json')));
});

test('invalid quality evidence never becomes the final quality report', async (t) => {
  const { dir, planFile, runnerFile } = await qualityFixture(t, { rates: { 'p-1': 1.0, 'p-0': 1.0, 'p-2': 1.0 } });
  // Rewrite the runner to emit unsealed evidence, and re-pin its digest.
  await fs.writeFile(runnerFile, `import fs from 'node:fs/promises';
export async function runQuality({ reportFile }) { await fs.writeFile(reportFile, '{"format":"tmf.external-quality/v1"}'); }
`);
  const configFile = path.join(dir, 'base.json');
  const config = JSON.parse(await fs.readFile(configFile));
  config.eval.externalQuality.scorerSha256 = await sha256File(runnerFile);
  await fs.writeFile(configFile, JSON.stringify(config));
  await assert.rejects(() => runCampaign({ planFile }), /external quality report digest mismatch/);
  const jobDir = path.join(dir, '.tmf-run', 'proposal-run--p-1');
  await assert.rejects(fs.access(path.join(jobDir, 'quality-report.json')));
  await fs.access(path.join(jobDir, 'quality-report.partial.json'));
});

test('reflective campaign completes in a standalone background worker', async (t) => {
  const { dir, planFile } = await fixture(t);
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.proposal.strategy = 'reflective';
  plan.proposal.parameters.push({ path: 'hyper.batchSize', values: [2, 4, 8] });
  await fs.writeFile(planFile, JSON.stringify(plan));
  const configFile = path.join(dir, 'base.json');
  const config = JSON.parse(await fs.readFile(configFile));
  config.eval.gates[0].threshold = -1;
  await fs.writeFile(configFile, JSON.stringify(config));
  const priorLauncher = process.env.TMF_BACKGROUND_LAUNCHER;
  process.env.TMF_BACKGROUND_LAUNCHER = 'direct';
  t.after(() => { if (priorLauncher === undefined) delete process.env.TMF_BACKGROUND_LAUNCHER;
    else process.env.TMF_BACKGROUND_LAUNCHER = priorLauncher; });
  const { startCampaign, backgroundCampaignStatus } = await import('../src/controller/background.mjs');
  const started = await startCampaign({ planFile });
  assert.equal(started.state, 'starting');
  let final;
  // The full suite runs workers concurrently on shared CI runners. Bound the
  // wait by wall clock, but leave enough room for scheduler contention.
  const deadline = Date.now() + 90000;
  while (Date.now() < deadline) {
    final = await backgroundCampaignStatus({ planFile });
    if (['succeeded', 'failed', 'interrupted'].includes(final.state)) break;
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  assert.equal(final.state, 'succeeded', JSON.stringify({ state: final.run, worker: final.workerResult }));
  assert.equal(final.decision.status, 'no_candidate_passed');
  assert.equal(final.decision.trials[0].reflection.action.nextCandidateId, 'p-0-0');
  assert.equal(final.decision.trials[1].proposal.parentId, 'p-1-1');
  assert.equal(final.decision.exported, false);
});

test('a proposal base config in a subdirectory resolves like loadConfig does', async (t) => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-prop-subdir-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await synthesize({ baseDir: dir, taskCount: 60, pretrainCount: 60, includeNoise: false });
  await fs.mkdir(path.join(dir, 'configs'));
  // Paths are relative to the config file, as loadConfig resolves them.
  await fs.writeFile(path.join(dir, 'configs/base.json'), JSON.stringify({
    format: 'tmf-config-v1', project: 'p', runRoot: '../.tmf-run', backend: 'builtin-js', mode: 'lora', seed: 's',
    model: { maxVocab: 256, maxSeqLen: 96 },
    data: { datasets: [
      { name: 'task', path: '../data/tickets.jsonl', format: 'jsonl', license: 'synthetic' },
      { name: 'pretrain', path: '../data/corpus.jsonl', format: 'jsonl', license: 'synthetic' }], config: {} },
    hyper: { steps: 2, lr: 0.005, batchSize: 4 },
    budget: { maxTokens: 200000, maxWallClockMs: 120000 },
    eval: { gates: [{ id: 'loss-cap', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 100 }] },
  }));
  const planFile = path.join(dir, 'plan.json');
  await fs.writeFile(planFile, JSON.stringify({ format: 'tmf-campaign-v1', id: 'sub',
    proposal: { baseConfigFile: 'configs/base.json', strategy: 'best-neighbor', parameters: [{ path: 'hyper.lr', values: [0.001, 0.005] }] },
    budget: { maxTrials: 1, maxTotalTrainSteps: 10, deadlineAt: '2099-01-01T00:00:00Z' },
    policy: { stopOnTechnicalPass: false, rankMetric: 'tuned.holdout.loss', direction: 'min' } }));
  const loaded = await loadCampaign(planFile);
  assert.equal(loaded.snapshots[0].config.runRootAbsolute, loaded.runRoot);
  assert.equal(loaded.snapshots[0].config.baseDir, path.join(dir, 'configs'));
});

test('a quality trial interrupted before an upgrade resumes from its earlier eval-report.json', async (t) => {
  const { dir, planFile } = await qualityFixture(t, { rates: { 'p-1': 1.0, 'p-0': 1.0, 'p-2': 1.0 } });
  const first = await runCampaign({ planFile });
  assert.equal(first.result.trials[0].state, 'quality_passed');
  // Recreate what an older version left behind: the trial report under the
  // canonical name, its quality evidence in place, and no recorded trial.
  const jobDir = path.join(dir, '.tmf-run', 'proposal-run--p-1');
  await fs.rename(path.join(jobDir, 'campaign-eval-report.json'), path.join(jobDir, 'eval-report.json'));
  await fs.rm(path.join(dir, '.tmf-run', 'campaigns', 'proposal-run'), { recursive: true, force: true });
  const resumed = await runCampaign({ planFile });
  assert.equal(resumed.result.trials[0].state, 'quality_passed', JSON.stringify(resumed.error ?? resumed.result));
  const adopted = JSON.parse(await fs.readFile(path.join(jobDir, 'campaign-eval-report.json')));
  const legacy = JSON.parse(await fs.readFile(path.join(jobDir, 'eval-report.json')));
  assert.equal(adopted.reportDigest, legacy.reportDigest, 'the earlier report was adopted, not re-evaluated');
});

test('recorded proposal configFile works for status, evaluate and export (base config in a subdirectory)', async (t) => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-prop-export-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await synthesize({ baseDir: dir, taskCount: 100, pretrainCount: 100, includeNoise: false });
  await fs.mkdir(path.join(dir, 'configs'));
  await fs.writeFile(path.join(dir, 'configs/base.json'), JSON.stringify({
    ...baseRaw, runRoot: '../.tmf-run',
    data: { datasets: [
      { name: 'task', path: '../data/tickets.jsonl', format: 'jsonl', license: 'synthetic' },
      { name: 'pretrain', path: '../data/corpus.jsonl', format: 'jsonl', license: 'synthetic' }], config: {} },
  }));
  const planFile = path.join(dir, 'plan.json');
  await fs.writeFile(planFile, JSON.stringify({ format: 'tmf-campaign-v1', id: 'exp',
    proposal: { baseConfigFile: 'configs/base.json', strategy: 'best-neighbor', parameters: [{ path: 'hyper.lr', values: [0.001, 0.005] }] },
    budget: { maxTrials: 2, maxTotalTrainSteps: 10, deadlineAt: '2099-01-01T00:00:00Z' },
    policy: { stopOnTechnicalPass: false, rankMetric: 'tuned.holdout.loss', direction: 'min' } }));
  const run = await runCampaign({ planFile });
  assert.equal(run.result.status, 'technical_passed');
  assert.deepEqual(run.result.trials.map((trial) => trial.id), ['p-1', 'p-0']);
  const { status, evaluate, exportModel } = await import('../src/api.mjs');
  // Run from an unrelated directory: only the recorded configFile is given.
  const elsewhere = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-prop-elsewhere-'));
  t.after(() => fs.rm(elsewhere, { recursive: true, force: true }));
  assert.ok(run.result.trials.some((trial) => trial.configFile === run.result.selected.configFile));
  for (const trial of run.result.trials) {
    assert.equal(path.dirname(trial.configFile), path.join(dir, 'configs'));
    const found = await status({ configFile: trial.configFile, baseDir: elsewhere, jobId: trial.jobId });
    assert.equal(found.found, true, trial.id);
    const { bundle } = await exportModel({ configFile: trial.configFile, baseDir: elsewhere, jobId: trial.jobId,
      evalReport: trial.reportFile, outDir: path.join(dir, `export-${trial.id}`) });
    assert.ok(bundle.manifest, trial.id);
  }
  // p-0 is not the baseline: its training input differs from base.json, so
  // only its recorded config can evaluate it.
  const p0 = run.result.trials.find((trial) => trial.id === 'p-0');
  const { report } = await evaluate({ configFile: p0.configFile, baseDir: elsewhere, jobId: p0.jobId,
    reportFile: path.join(dir, 'p-0-operator-report.json') });
  assert.equal(report.lineage.jobId, p0.jobId);
  await assert.rejects(() => evaluate({ configFile: path.join(dir, 'configs/base.json'), baseDir: elsewhere, jobId: 'exp--p-0' }),
    (err) => err.code === 'JOB_INPUT_CHANGED');
});

test('a proposal campaign started before configs moved next to the base config still resumes', async (t) => {
  const { dir, planFile } = await fixture(t);
  const run = await runCampaign({ planFile });
  const stateFile = path.join(dir, '.tmf-run', 'campaigns', 'proposal-run', 'state.json');
  const state = JSON.parse(await fs.readFile(stateFile));
  // Recreate an interrupted older campaign: trial-1 recorded the legacy file
  // under the run root, the decision never ran.
  const legacyDir = path.join(dir, '.tmf-run', 'campaigns', 'proposal-run', 'proposals');
  await fs.mkdir(legacyDir, { recursive: true });
  const legacyFile = path.join(legacyDir, 'p-1.json');
  await fs.copyFile(run.result.trials[0].configFile, legacyFile);
  await fs.rm(run.result.trials[0].configFile);
  state.completedSteps = state.completedSteps.filter((step) => step.name !== 'decision');
  state.completedSteps[0].output.configFile = legacyFile;
  state.state = 'running';
  await fs.writeFile(stateFile, JSON.stringify(state));
  await fs.rm(path.join(dir, '.tmf-run', 'campaigns', 'proposal-run', 'result.json'), { force: true });
  const resumed = await runCampaign({ planFile });
  assert.equal(resumed.state, 'succeeded', JSON.stringify(resumed.error));
  assert.equal(resumed.result.trials[0].configFile, path.join(dir, 'base+proposal-run+p-1.json'));
  assert.equal(JSON.parse(await fs.readFile(resumed.result.trials[0].configFile)).hyper.lr, 0.005);
  // The legacy file is still integrity-checked.
  const legacy = JSON.parse(await fs.readFile(legacyFile));
  legacy.hyper.lr = 0.01;
  await fs.writeFile(legacyFile, JSON.stringify(legacy));
  await assert.rejects(() => loadCampaign(planFile), /generated candidate file .* does not match this proposal/);
});

test('candidates skipped for the deadline or step budget are recorded once and never re-picked', async (t) => {
  for (const strategy of ['best-neighbor', 'reflective']) {
    const { dir, planFile } = await fixture(t);
    // A trial whose training started but did not finish (a cancelled worker).
    await fs.mkdir(path.join(dir, '.tmf-run', 'proposal-run--p-1'), { recursive: true });
    await fs.writeFile(path.join(dir, '.tmf-run', 'proposal-run--p-1', 'state.json'),
      JSON.stringify({ jobId: 'proposal-run--p-1', state: 'cancelled' }));
    const plan = JSON.parse(await fs.readFile(planFile));
    plan.proposal.strategy = strategy;
    plan.budget = { maxTrials: 3, maxTotalTrainSteps: 100, deadlineAt: '2020-01-01T00:00:00Z' };
    await fs.writeFile(planFile, JSON.stringify(plan));
    const run = await runCampaign({ planFile });
    const ids = run.result.trials.map((trial) => trial.id).filter(Boolean);
    assert.equal(new Set(ids).size, ids.length, `${strategy}: ${JSON.stringify(run.result.trials)}`);
    assert.equal(run.result.trials[0].id, 'p-1');
    assert.equal(run.result.trials[0].state, 'skipped_deadline');
    assert.equal(run.result.stepsCharged, 2, strategy);
  }
  const { planFile } = await fixture(t);
  const plan = JSON.parse(await fs.readFile(planFile));
  plan.budget = { maxTrials: 3, maxTotalTrainSteps: 2, deadlineAt: '2099-01-01T00:00:00Z' };
  await fs.writeFile(planFile, JSON.stringify(plan));
  const run = await runCampaign({ planFile });
  assert.deepEqual(run.result.trials.map((trial) => [trial.id, trial.state]),
    [['p-1', 'technical_passed'], ['p-0', 'skipped_step_budget'], ['p-2', 'skipped_step_budget']]);
  assert.equal(run.result.stepsCharged, 2);
});

test('a null or non-object proposal is a validation error, not a crash', async (t) => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-prop-null-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const planFile = path.join(dir, 'plan.json');
  for (const proposal of [null, false, 0, [], 'base.json']) {
    await fs.writeFile(planFile, JSON.stringify({ format: 'tmf-campaign-v1', id: 'bad', proposal,
      budget: { maxTrials: 1, maxTotalTrainSteps: 2, deadlineAt: '2099-01-01T00:00:00Z' },
      policy: { stopOnTechnicalPass: true, rankMetric: 'tuned.holdout.loss', direction: 'min' } }));
    await assert.rejects(() => loadCampaign(planFile), (err) => !(err instanceof TypeError) &&
      /campaign\.proposal must be an object/.test(err.message), JSON.stringify(proposal));
  }
});

test('rerunning a campaign id after deleting its run root names the earlier generated file', async (t) => {
  const { dir, planFile } = await fixture(t);
  const run = await runCampaign({ planFile });
  assert.equal(run.state, 'succeeded');
  await fs.rm(path.join(dir, '.tmf-run'), { recursive: true });
  const raw = JSON.parse(await fs.readFile(path.join(dir, 'base.json')));
  raw.hyper.batchSize = 2; // an edited base config: every proposal differs now
  await fs.writeFile(path.join(dir, 'base.json'), JSON.stringify(raw));
  const earlier = path.join(dir, 'base+proposal-run+p-0.json');
  await assert.rejects(() => runCampaign({ planFile }), (err) => {
    assert.ok(err.message.includes(earlier), err.message);
    assert.match(err.message, /from an earlier run of campaign proposal-run/);
    assert.match(err.message, /Remove it .*or use a new campaign id/);
    return true;
  });
});

test('generated config names cannot collide across base configs or campaigns', async () => {
  const { generatedConfigFile } = await import('../src/controller/campaign.mjs');
  // Ids may contain "." but never "+": with "." separators these two collided.
  assert.notEqual(generatedConfigFile('/p/cfg.json', 'a.b', 'p-0'), generatedConfigFile('/p/cfg.a.json', 'b', 'p-0'));
});

test('proposal dimensions may include 0 for knobs where 0 means off', () => {
  const raw = structuredClone(baseRaw);
  raw.hyper.weightDecay = 0;
  const built = buildProposalPool({ proposal: { baseConfigFile: 'base.json', strategy: 'best-neighbor',
    parameters: [{ path: 'hyper.weightDecay', values: [0, 0.01, 0.1] }] }, baseRaw: raw, baseDir: '/tmp' });
  assert.equal(built.pool.length, 3);
  assert.throws(() => buildProposalPool({ proposal: { baseConfigFile: 'base.json', strategy: 'best-neighbor',
    parameters: [{ path: 'hyper.lr', values: [0, 0.01] }] }, baseRaw, baseDir: '/tmp' }), /strictly increasing valid numbers/);
});
