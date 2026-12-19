// Export authorizes delivery only under the project's own gate policy, for the
// job that was evaluated, and job ids can never address paths outside runRoot.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import fs from 'node:fs/promises';

import { synthesize, train, evaluate, exportModel, status } from '../src/api.mjs';
import { exampleConfig } from '../src/config.mjs';
import { ExportBlockedError } from '../src/export/package.mjs';
import { sha256Json } from '../src/core/hash.mjs';

// A deliberately lax gate so a few training steps pass; the point is policy
// binding, not model quality.
const PROJECT_GATES = [{ id: 'loss-sane', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 1000 }];

async function project(t) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf-export-policy-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const corpus = await synthesize({ baseDir: dir, taskCount: 60 });
  const config = { ...exampleConfig(), hyper: { steps: 2, lr: 0.005, batchSize: 4 }, eval: { gates: PROJECT_GATES } };
  config.data.datasets = Object.entries(corpus.files).map(([name, p]) => ({
    name, path: path.relative(dir, p), format: 'jsonl', license: 'synthetic', source: 'tmf synth' }));
  const configFile = path.join(dir, 'tmf.config.json');
  await fs.writeFile(configFile, JSON.stringify(config));
  return { dir, configFile };
}

test('direct training artifacts enforce recorded files on evaluation and both export paths', async (t) => {
  const { dir, configFile } = await project(t);
  const { artifacts } = await train({ configFile, jobId: 'direct' });
  const { report } = await evaluate({ configFile, artifacts, maxNewTokens: 2 });
  assert.equal(report.verdict.status, 'passed');
  const outDir = path.join(dir, 'dist');
  const opts = { configFile, artifacts, outDir };
  const changed = { code: 'CHECKPOINT_CHANGED' };
  assert.ok(artifacts.dataReportSha256);
  assert.ok(artifacts.dataReportDigest);
  for (const file of [artifacts.baseCheckpoint, artifacts.adapterCheckpoint, artifacts.dataReportFile]) {
    const original = await fs.readFile(file);
    // Valid JSON with different bytes must fail even if parsing it yields the same object.
    await fs.appendFile(file, ' ');
    await assert.rejects(evaluate({ configFile, artifacts }), changed);
    await assert.rejects(exportModel({ ...opts, evalReport: report }), changed);
    await assert.rejects(exportModel(opts), changed);
    await fs.writeFile(file, original);
  }
  const data = JSON.parse(await fs.readFile(artifacts.dataReportFile));
  data.provenance = { licenses: ['changed'] };
  await fs.writeFile(artifacts.dataReportFile, JSON.stringify(data));
  await assert.rejects(exportModel({ ...opts, evalReport: report }), changed);
  await assert.rejects(fs.access(outDir), { code: 'ENOENT' });
  // A legacy job recorded only the inner report and can still be exported.
  const legacy = { ...artifacts, dataReportSha256: null };
  await exportModel({ ...opts, artifacts: legacy, evalReport: report });
  await fs.writeFile(artifacts.dataReportFile, JSON.stringify({ ...data, report: {} }));
  await assert.rejects(evaluate({ configFile, artifacts: legacy }), changed);
  await fs.writeFile(artifacts.dataReportFile, '{');
  await assert.rejects(exportModel({ ...opts, artifacts: legacy, evalReport: report }), changed);
  await fs.unlink(artifacts.dataReportFile);
  for (const a of [artifacts, legacy, { ...artifacts, dataReportFile: null }]) {
    await assert.rejects(exportModel({ ...opts, artifacts: a, evalReport: report }), changed);
  }
});

test('a digest-valid passed report cannot supply non-numeric metrics to export', async (t) => {
  const { dir, configFile } = await project(t);
  const opts = { configFile, jobId: 'invalid-score' };
  await train(opts);
  const { report } = await evaluate({ ...opts, maxNewTokens: 2 });
  const pinned = JSON.parse(await fs.readFile(report.reportFile));
  for (const loss of [false, [], '', '0', null, 1001]) {
    pinned.metrics.tuned.holdout.loss = loss;
    pinned.reportDigest = sha256Json({ ...pinned, reportDigest: undefined });
    await fs.writeFile(report.reportFile, JSON.stringify(pinned));
    await assert.rejects(exportModel({ ...opts, evalReport: report.reportFile, outDir: 'dist' }),
      { code: 'EXPORT_BLOCKED', status: 'verdict_mismatch', failed: ['loss-sane'] });
  }
  await assert.rejects(fs.access(path.join(dir, 'dist')), { code: 'ENOENT' });
});

test('a report evaluated with ad hoc gates cannot be exported', async (t) => {
  const { dir, configFile } = await project(t);
  await train({ configFile, baseDir: dir, jobId: 'j1' });
  const laxer = [{ id: 'anything', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 1e9 }];
  const { report } = await evaluate({ configFile, baseDir: dir, jobId: 'j1', gates: laxer, reportFile: 'lax.json' });
  assert.equal(report.verdict.status, 'passed');
  await assert.rejects(
    () => exportModel({ configFile, baseDir: dir, jobId: 'j1', evalReport: 'lax.json', outDir: 'dist-lax', evaluateIfMissing: false }),
    (err) => err instanceof ExportBlockedError && /differ from the project's eval.gates policy/.test(err.message),
  );
  await assert.rejects(fs.access(path.join(dir, 'dist-lax')));

  // The same job evaluated under the project's own gates exports normally.
  await evaluate({ configFile, baseDir: dir, jobId: 'j1', reportFile: 'policy.json' });
  const { bundle } = await exportModel({ configFile, baseDir: dir, jobId: 'j1', evalReport: 'policy.json', outDir: 'dist', evaluateIfMissing: false });
  assert.equal(bundle.manifest.verdict.status, 'passed');
});

test('a report for one job cannot export another job, even when jobId is left to its default', async (t) => {
  const { dir, configFile } = await project(t);
  await train({ configFile, baseDir: dir, jobId: 'j1' });
  await train({ configFile, baseDir: dir }); // default job id train-<project>
  await evaluate({ configFile, baseDir: dir, jobId: 'j1', reportFile: 'j1.json' });
  await assert.rejects(
    () => exportModel({ configFile, baseDir: dir, evalReport: 'j1.json', outDir: 'dist', evaluateIfMissing: false }),
    (err) => err instanceof ExportBlockedError && /belongs to job j1, not train-tmf-project/.test(err.message),
  );
});

test('job ids that would leave the run root are rejected before anything is written', async (t) => {
  const { dir, configFile } = await project(t);
  for (const jobId of ['../escaped', '..', 'a/b', 'a\\b', '.']) {
    await assert.rejects(() => train({ configFile, baseDir: dir, jobId }), /unsafe jobId/, jobId);
    await assert.rejects(() => status({ configFile, baseDir: dir, jobId }), /unsafe jobId/, jobId);
  }
  await assert.rejects(fs.access(path.join(dir, 'escaped')));
  // Ordinary ids, including ones with spaces from free-text project names, still work.
  const { job } = await train({ configFile, baseDir: dir, jobId: 'job with spaces' });
  assert.equal(job.state, 'succeeded');
});
