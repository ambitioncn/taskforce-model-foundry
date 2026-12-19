import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import { mkdtemp, readFile, writeFile, mkdir, readdir, rm } from 'node:fs/promises';
import { writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

import { exportModel, assertDeliverable, ExportBlockedError, EXPORT_FORMAT } from '../src/export/package.mjs';
import { pointerWeightDir, weightTreeDigest } from '../src/core/weights.mjs';
import { sha256Json } from '../src/core/hash.mjs';
import { DEFAULT_GATES } from '../src/eval/gates.mjs';

const sha256Of = async (file) => createHash('sha256').update(await readFile(file)).digest('hex');

// A passed report that actually evaluated `artifacts`' checkpoints, the way
// runEvaluationJob records them (sha256, plus a weight-tree digest for pointers).
async function evaluatedReport(artifacts, overrides = {}) {
  const inputs = { splits: { holdout: 24, validation: 24, trainWithheld: 80 } };
  for (const role of ['base', 'adapter', 'tuned']) {
    const file = artifacts[`${role}Checkpoint`];
    if (!file) { inputs[`${role}Checkpoint`] = null; continue; }
    const ref = { file, sha256: await sha256Of(file) };
    const dir = await pointerWeightDir(file);
    if (dir) ref.weightsDigest = await weightTreeDigest(dir);
    inputs[`${role}Checkpoint`] = ref;
  }
  return passedReport({ inputs, ...overrides });
}

async function fixture() {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'tmf-export-'));
  await mkdir(path.join(dir, 'run'), { recursive: true });
  const base = path.join(dir, 'run', 'base.json');
  const adapter = path.join(dir, 'run', 'adapter.json');
  const dataReport = path.join(dir, 'run', 'data-report.json');
  await writeFile(base, JSON.stringify({ weights: [1, 2, 3] }));
  await writeFile(adapter, JSON.stringify({ lora: [0.5] }));
  await writeFile(dataReport, JSON.stringify({ records: 128, dedupeRemoved: 3, pii: { findings: 0 } }));
  return {
    dir,
    artifacts: {
      jobId: 'train-demo',
      dataDir: path.join(dir, 'run', 'data'),
      dataReportFile: dataReport,
      baseCheckpoint: base,
      adapterCheckpoint: adapter,
      tunedCheckpoint: null,
      metrics: { steps: 40, finalLoss: 0.42, parameterL2Delta: 19.11 },
    },
  };
}

function passedReport(overrides = {}) {
  return {
    jobId: 'eval-demo',
    backend: { id: 'builtin-js', label: 'builtin' },
    inputs: { splits: { holdout: 24, validation: 24, trainWithheld: 80 } },
    independence: { verdict: 'independent' },
    metrics: {
      baseline: { holdout: { loss: 2.4, exactMatch: { accuracy: 0.04 } } },
      tuned: { holdout: { loss: 0.9, exactMatch: { accuracy: 0.5, correct: 12, total: 24 } } },
      improvement: { holdoutLossRelative: 0.625, exactMatchAbsolute: 0.46, validationLossRelative: 0.6 },
    },
    gates: {
      passed: true,
      failed: [],
      summary: '5/5 gates passed',
      results: [{ id: 'holdout_loss_improvement', metric: 'improvement.holdoutLossRelative', comparator: 'gte', threshold: 0.3, actual: 0.625, ok: true }],
    },
    verdict: { status: 'passed', improvementClaimAllowed: true, deliveryEligible: true, summary: 'improvement confirmed' },
    // What runEvaluationJob records: the evaluated job and the gate set used
    // (the defaults here, since these fixtures pass no eval.gates).
    lineage: { tokenizerFingerprint: 'abc123', jobId: 'train-demo', gateDefinitionsDigest: sha256Json(DEFAULT_GATES) },
    reportDigest: 'deadbeef',
    ...overrides,
  };
}

test('assertDeliverable only admits a passed, gated evaluation', () => {
  assert.equal(assertDeliverable(passedReport()).verdict.status, 'passed');
  for (const bad of [
    null,
    undefined,
    {},
    passedReport({ verdict: { status: 'failed', deliveryEligible: false }, gates: { passed: false, failed: [{ id: 'exact_match' }], results: [] } }),
    passedReport({ verdict: { status: 'baseline_only', deliveryEligible: false } }),
    // verdict and gates disagree: still refused
    passedReport({ gates: { passed: false, failed: [], results: [] } }),
    passedReport({ verdict: { status: 'passed', deliveryEligible: false } }),
  ]) {
    assert.throws(() => assertDeliverable(bad), ExportBlockedError);
  }
});

test('a data report replaced during staging cannot overwrite a good bundle', async (t) => {
  const { dir, artifacts } = await fixture();
  t.after(() => rm(dir, { recursive: true, force: true }));
  const outDir = path.join(dir, 'dist');
  const evalReport = await evaluatedReport(artifacts);
  const report = { records: 128 };
  const original = JSON.stringify({ report, provenance: { licenses: ['original'] } });
  const bundled = path.join(outDir, 'data-report.json');
  for (const legacy of [false, true]) {
    await writeFile(artifacts.dataReportFile, original);
    artifacts.dataReportDigest = sha256Json(report);
    artifacts.dataReportSha256 = legacy ? null : await sha256Of(artifacts.dataReportFile);
    await assert.rejects(exportModel({ outDir, artifacts: { ...artifacts, dataReportFile: null }, evalReport }),
      { code: 'CHECKPOINT_CHANGED' });
    await exportModel({ outDir, artifacts, evalReport });
    // The packager asks for its timestamp when staging starts, after preflight.
    const clock = () => {
      writeFileSync(artifacts.dataReportFile, JSON.stringify({
        report: legacy ? {} : report, provenance: { licenses: ['changed'] },
      }));
      return '2026-11-18T00:00:00.000Z';
    };
    await assert.rejects(exportModel({ outDir, artifacts, evalReport, clock }), { code: 'CHECKPOINT_CHANGED' });
    assert.equal(await readFile(bundled, 'utf8'), original);
    assert.deepEqual((await readdir(dir)).sort(), ['dist', 'run']);
  }
});

test('exportModel writes a checksummed, lineage-bearing bundle', async () => {
  const { dir, artifacts } = await fixture();
  const out = path.join(dir, 'export');
  const result = await exportModel({
    outDir: out,
    artifacts,
    evalReport: await evaluatedReport(artifacts),
    config: { project: 'demo', mode: 'adapter', seed: 7, backend: 'builtin-js', model: { dim: 48 }, hyper: { lr: 0.01 }, trainBudget: { maxSteps: 40 }, data: { datasets: ['synthetic'] } },
    version: '1.2.3',
    toolkitVersion: '0.1.0',
    clock: () => '2026-11-18T00:00:00.000Z',
  });

  const manifest = JSON.parse(await readFile(result.manifestFile, 'utf8'));
  assert.equal(manifest.format, EXPORT_FORMAT);
  assert.equal(manifest.version, '1.2.3');
  assert.equal(manifest.kind, 'adapter');
  assert.equal(manifest.toolkit.version, '0.1.0');
  assert.equal(manifest.createdAt, '2026-11-18T00:00:00.000Z');

  // data / parameter / evaluation lineage are all present and real
  assert.deepEqual(manifest.lineage.parameters.hyper, { lr: 0.01 });
  assert.equal(manifest.lineage.parameters.seed, 7);
  assert.equal(manifest.lineage.data.synthetic, true);
  assert.deepEqual(manifest.lineage.data.splits, { holdout: 24, validation: 24, trainWithheld: 80 });
  assert.equal(manifest.lineage.training.jobId, 'train-demo');
  assert.equal(manifest.lineage.evaluation.reportDigest, 'deadbeef');
  assert.equal(manifest.lineage.evaluation.gates.length, 1);
  assert.equal(manifest.metrics.holdoutLoss, 0.9);

  // every declared file exists and its recorded digest is the real one
  const names = (await readdir(out)).sort();
  assert.deepEqual(names, ['checksums.txt', 'data-report.json', 'eval-report.json', 'inference.md', 'manifest.json', 'model-card.md', 'weights']);
  for (const file of manifest.files) {
    const bytes = await readFile(path.join(out, file.path));
    assert.equal(createHash('sha256').update(bytes).digest('hex'), file.sha256, `digest mismatch for ${file.path}`);
  }
  assert.ok(manifest.files.some((f) => f.path === 'weights/base.json' && f.role === 'base'));
  assert.ok(manifest.files.some((f) => f.path === 'weights/adapter.json' && f.role === 'adapter'));
  assert.ok(manifest.files.some((f) => f.path === 'model-card.md' && f.role === 'doc'));
  assert.match(manifest.bundleDigest, /^[0-9a-f]{64}$/);

  // checksums.txt covers the manifest too, in sha256sum -c format
  const checksums = await readFile(path.join(out, 'checksums.txt'), 'utf8');
  for (const file of [...manifest.files.map((f) => f.path), 'manifest.json']) {
    assert.ok(checksums.includes(`  ${file}\n`), `checksums.txt missing ${file}`);
  }

  const card = await readFile(path.join(out, 'model-card.md'), 'utf8');
  assert.match(card, /# Model card: demo 1\.2\.3/);
  assert.match(card, /0\.900000/);
  assert.match(card, /62\.50%/);
  assert.match(card, /\| holdout_loss_improvement \| improvement\.holdoutLossRelative \| gte 0\.3 \| 0\.625000 \| pass \|/);
  assert.doesNotMatch(card, /FAIL|n\/a \|/);
  assert.match(card, /synthetic data generated by this/i);

  const inference = await readFile(path.join(out, 'inference.md'), 'utf8');
  assert.match(inference, /sha256sum -c checksums\.txt/);
  assert.match(inference, /attachAdapter: 'weights\/adapter\.json'/);
  assert.match(inference, /roll back/i);
  assert.match(inference, /`weights\/base\.json` alone/);
});

test('exportModel refuses to package a failed evaluation', async () => {
  const { dir, artifacts } = await fixture();
  const out = path.join(dir, 'blocked');
  const failed = passedReport({
    verdict: { status: 'failed', improvementClaimAllowed: false, deliveryEligible: false, summary: 'gates failed' },
    gates: { passed: false, failed: [{ id: 'exact_match', reason: 'below threshold' }], results: [], summary: '4/5' },
  });
  await assert.rejects(() => exportModel({ outDir: out, artifacts, evalReport: failed }), (err) => {
    assert.equal(err.code, 'EXPORT_BLOCKED');
    assert.match(err.message, /exact_match/);
    return true;
  });
  await assert.rejects(() => readdir(out), /ENOENT/); // nothing was written
});

test('exportModel reports a full tuned checkpoint and its rollback path', async () => {
  const { dir, artifacts } = await fixture();
  const full = { ...artifacts, adapterCheckpoint: null, tunedCheckpoint: path.join(dir, 'run', 'adapter.json') };
  const result = await exportModel({ outDir: path.join(dir, 'full'), artifacts: full, evalReport: await evaluatedReport(full), config: { project: 'demo', mode: 'full' } });
  assert.equal(result.manifest.kind, 'full');
  assert.ok(result.manifest.files.some((f) => f.path === 'weights/tuned.json'));
  assert.match(result.manifest.rollback, /weights\/base\.json/);
  const inference = await readFile(path.join(result.outDir, 'inference.md'), 'utf8');
  assert.match(inference, /full tuned checkpoint/);
});

test('exportModel inlines an eval report that has no file on disk', async () => {
  const { dir, artifacts } = await fixture();
  const result = await exportModel({ outDir: path.join(dir, 'inline'), artifacts, evalReport: await evaluatedReport(artifacts) });
  const inlined = result.manifest.files.find((f) => f.path === 'eval-report.json');
  assert.equal(inlined.source, 'inline');
  const parsed = JSON.parse(await readFile(path.join(result.outDir, 'eval-report.json'), 'utf8'));
  assert.equal(parsed.verdict.status, 'passed');
});

test('exportModel embeds the weight directory a hf-peft pointer checkpoint references', async () => {
  const { dir, artifacts } = await fixture();
  // A hf-peft checkpoint is a pointer: the weights live in a directory.
  const adapterDir = path.join(dir, 'adapter-weights');
  await mkdir(path.join(adapterDir, 'nested'), { recursive: true });
  await writeFile(path.join(adapterDir, 'adapter_model.safetensors'), 'real-adapter-bytes');
  await writeFile(path.join(adapterDir, 'adapter_config.json'), JSON.stringify({ r: 4 }));
  await writeFile(path.join(adapterDir, 'optimizer.pt.tmp'), 'ignored-by-extension');
  await writeFile(path.join(adapterDir, 'nested', 'extra.bin'), 'nested-bytes');
  await writeFile(artifacts.adapterCheckpoint, JSON.stringify({
    format: 'tmf-checkpoint-v1', backend: 'hf-peft', kind: 'adapter', modelId: path.join(dir, 'model'), adapterDir, mode: 'lora',
  }));

  const result = await exportModel({
    outDir: path.join(dir, 'hf'),
    artifacts,
    evalReport: await evaluatedReport(artifacts),
    config: { project: 'demo', mode: 'adapter', backend: 'hf-peft' },
  });

  const embedded = result.manifest.files.filter((f) => f.role === 'adapter-weights').map((f) => f.path).sort();
  assert.deepEqual(embedded, [
    'weights/adapter-weights/adapter_config.json',
    'weights/adapter-weights/adapter_model.safetensors',
    'weights/adapter-weights/nested/extra.bin',
  ], 'weight files are embedded, non-weight files are not');
  // Self-contained: the embedded bytes are present in the bundle and hashed.
  const bytes = await readFile(path.join(result.outDir, 'weights/adapter-weights/adapter_model.safetensors'), 'utf8');
  assert.equal(bytes, 'real-adapter-bytes');
  const entry = result.manifest.files.find((f) => f.path === 'weights/adapter-weights/adapter_model.safetensors');
  assert.equal(entry.sha256, createHash('sha256').update('real-adapter-bytes').digest('hex'));
});

test('exportModel leaves a builtin-js checkpoint untouched (no phantom weight dirs)', async () => {
  const { dir, artifacts } = await fixture();
  const result = await exportModel({
    outDir: path.join(dir, 'builtin-only'), artifacts, evalReport: await evaluatedReport(artifacts), config: { project: 'demo', mode: 'adapter' },
  });
  assert.equal(result.manifest.files.some((f) => String(f.role).endsWith('-weights')), false);
});

test('exportModel refuses checkpoints that differ from the evaluated ones', async () => {
  const { dir, artifacts } = await fixture();
  const report = await evaluatedReport(artifacts);
  // Adapter swapped (or retrained) after the passed evaluation.
  await writeFile(artifacts.adapterCheckpoint, JSON.stringify({ lora: [9.9] }));
  await assert.rejects(() => exportModel({ outDir: path.join(dir, 'swapped'), artifacts, evalReport: report }),
    (err) => err instanceof ExportBlockedError && /adapter checkpoint differs from the one evaluated/.test(err.message));
  // A report that never evaluated an adapter cannot vouch for one.
  const baseOnly = await evaluatedReport({ ...artifacts, adapterCheckpoint: null });
  await assert.rejects(() => exportModel({ outDir: path.join(dir, 'unevaluated'), artifacts, evalReport: baseOnly }),
    /adapter checkpoint being exported was not the one evaluated/);
});

test('exportModel refuses a pointer checkpoint whose weight directory changed after evaluation', async () => {
  const { dir, artifacts } = await fixture();
  const adapterDir = path.join(dir, 'adapter-weights');
  await mkdir(adapterDir, { recursive: true });
  await writeFile(path.join(adapterDir, 'adapter_model.safetensors'), 'evaluated-bytes');
  await writeFile(artifacts.adapterCheckpoint, JSON.stringify({ format: 'tmf-checkpoint-v1', backend: 'hf-peft', kind: 'adapter', adapterDir }));
  const report = await evaluatedReport(artifacts);
  await writeFile(path.join(adapterDir, 'adapter_model.safetensors'), 'different-bytes');
  await assert.rejects(() => exportModel({ outDir: path.join(dir, 'changed'), artifacts, evalReport: report }),
    /adapter weight directory changed after evaluation/);
  // A report without a recorded weight digest (older evaluation) must be re-run.
  const legacy = await evaluatedReport(artifacts);
  delete legacy.inputs.adapterCheckpoint.weightsDigest;
  await assert.rejects(() => exportModel({ outDir: path.join(dir, 'legacy'), artifacts, evalReport: legacy }),
    /did not record the adapter weight directory digest/);
});

test('exportModel bundles only the verified report file, never one a report field points at', async () => {
  const { dir, artifacts } = await fixture();
  const report = await evaluatedReport(artifacts);
  const decoy = path.join(dir, 'decoy.json');
  await writeFile(decoy, JSON.stringify({ verdict: { status: 'failed' }, note: 'not the reviewed report' }));
  await assert.rejects(() => exportModel({ outDir: path.join(dir, 'decoy'), artifacts, evalReport: { ...report, reportFile: decoy } }),
    /not the verified evaluation report/);
});

test('the low-level packager enforces project gate policy and job binding too', async () => {
  const { dir, artifacts } = await fixture();
  const adHoc = await evaluatedReport(artifacts, { lineage: { jobId: 'train-demo', gateDefinitionsDigest: sha256Json([{ id: 'lax' }]) } });
  await assert.rejects(() => exportModel({ outDir: path.join(dir, 'adhoc'), artifacts, evalReport: adHoc }),
    (err) => err instanceof ExportBlockedError && /differ from the project's eval.gates policy/.test(err.message));
  const otherJob = await evaluatedReport(artifacts, { lineage: { jobId: 'train-other', gateDefinitionsDigest: sha256Json(DEFAULT_GATES) } });
  await assert.rejects(() => exportModel({ outDir: path.join(dir, 'other'), artifacts, evalReport: otherJob }), /belongs to job train-other/);
});

test('the package root exportModel is the gated API export', async () => {
  const root = await import('../src/index.mjs');
  const api = await import('../src/api.mjs');
  assert.equal(root.exportModel, api.exportModel);
  assert.equal(root.exportBundle, api.exportModel);
});

test('exportModel refuses a pointer checkpoint whose evaluated weight directory is gone or empty', async () => {
  const { rm } = await import('node:fs/promises');
  for (const remove of ['empty', 'delete']) {
    const { dir, artifacts } = await fixture();
    const adapterDir = path.join(dir, 'adapter-weights');
    await mkdir(adapterDir, { recursive: true });
    await writeFile(path.join(adapterDir, 'adapter_model.safetensors'), 'evaluated-bytes');
    await writeFile(artifacts.adapterCheckpoint, JSON.stringify({ format: 'tmf-checkpoint-v1', backend: 'hf-peft', kind: 'adapter', adapterDir }));
    const report = await evaluatedReport(artifacts);
    if (remove === 'empty') await rm(path.join(adapterDir, 'adapter_model.safetensors'));
    else await rm(adapterDir, { recursive: true });
    await assert.rejects(() => exportModel({ outDir: path.join(dir, `out-${remove}`), artifacts, evalReport: report }),
      /adapter weight directory changed after evaluation/, remove);
  }
});

test('export is atomic: a blocked export leaves nothing behind and a re-export replaces the bundle cleanly', async () => {
  const { dir, artifacts } = await fixture();
  const out = path.join(dir, 'bundle');
  const report = await evaluatedReport(artifacts);
  await exportModel({ outDir: out, artifacts, evalReport: report });
  await writeFile(path.join(out, 'stale-extra.txt'), 'left by an older export');
  await exportModel({ outDir: out, artifacts, evalReport: report });
  await assert.rejects(readFile(path.join(out, 'stale-extra.txt')), /ENOENT/);
  // A block discovered while copying (checkpoint changed) must not touch the
  // existing bundle or leave a staging directory.
  const before = await readFile(path.join(out, 'manifest.json'), 'utf8');
  await writeFile(artifacts.adapterCheckpoint, JSON.stringify({ lora: [7] }));
  await assert.rejects(() => exportModel({ outDir: out, artifacts, evalReport: report }), /differs from the one evaluated/);
  assert.equal(await readFile(path.join(out, 'manifest.json'), 'utf8'), before);
  assert.deepEqual((await readdir(dir)).filter((name) => name.includes('.partial-')), []);
});

test('export refuses a non-empty output directory that is not a previous bundle', async () => {
  const { dir, artifacts } = await fixture();
  const out = path.join(dir, 'project-root');
  await mkdir(out);
  await writeFile(path.join(out, 'notes.txt'), 'mine');
  const report = await evaluatedReport(artifacts);
  await assert.rejects(() => exportModel({ outDir: out, artifacts, evalReport: report }), /not a previous export bundle/);
  assert.equal(await readFile(path.join(out, 'notes.txt'), 'utf8'), 'mine');
});
