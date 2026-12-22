// Tests for the installable product surface: config validation, the public
// API, and the `tmf` CLI as an actual child process (which is the only way to
// prove exit codes and that `bin/tmf.mjs` is wired to the package).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const run = promisify(execFile);
const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const cli = path.join(repo, 'bin', 'tmf.mjs');

async function tmf(args, { cwd = repo } = {}) {
  try {
    const { stdout, stderr } = await run(process.execPath, [cli, ...args], { cwd, timeout: 240000 });
    return { code: 0, stdout, stderr };
  } catch (err) {
    return { code: err.code ?? 1, stdout: err.stdout ?? '', stderr: err.stderr ?? '' };
  }
}

async function tmpdir(label) {
  return fs.mkdtemp(path.join(os.tmpdir(), `tmf-${label}-`));
}

test('config validation reports every problem with its path', async () => {
  const { validateConfig, exampleConfig } = await import('../src/config.mjs');
  const good = validateConfig(exampleConfig());
  assert.equal(good.ok, true, JSON.stringify(good.errors));
  assert.equal(good.config.format, 'tmf-config-v1');
  assert.ok(path.isAbsolute(good.config.runRootAbsolute));

  const bad = validateConfig({
    format: 'nope', mode: 'invalid', model: { maxVocab: 0 },
    data: { datasets: [{ name: 'a' }] }, budget: { maxTokens: -1, bogus: 2 }, extra: 1,
  });
  assert.equal(bad.ok, false);
  assert.equal(bad.config, null);
  const at = bad.errors.map((e) => e.at);
  for (const expected of ['format', 'mode', 'model.maxVocab', 'data.datasets[0].path', 'budget.maxTokens', 'budget.bogus', 'extra']) {
    assert.ok(at.includes(expected), `missing error for ${expected}; got ${at.join(',')}`);
  }
});

test('hyper keys are validated instead of silently dropped', async () => {
  const { validateConfig, exampleConfig } = await import('../src/config.mjs');
  // A knob the trainer does not read must not look accepted: warmupSteps is
  // spelled warmupRatio, and a typo used to pass validation and do nothing.
  const bad = validateConfig({
    ...exampleConfig(),
    hyper: { steps: 1.5, lr: 0, batchSize: 2, warmupSteps: 2, lora: 3 },
  });
  assert.equal(bad.ok, false);
  const at = bad.errors.map((e) => e.at);
  for (const expected of ['hyper.steps', 'hyper.lr', 'hyper.warmupSteps', 'hyper.lora']) {
    assert.ok(at.includes(expected), `missing error for ${expected}; got ${at.join(',')}`);
  }

  const good = validateConfig({
    ...exampleConfig(),
    hyper: { steps: 600, lr: 0.05, batchSize: 4, warmupRatio: 0.1, minLrRatio: 0.1, lora: { rank: 4 } },
  });
  assert.equal(good.ok, true, JSON.stringify(good.errors));
  assert.equal(good.config.hyper.steps, 600);
});

test('the step budget comes from the config, not the backend default', async () => {
  const { resolveStepBudget, DEFAULT_BUDGET } = await import('../src/train/backends/builtin-js.mjs');
  assert.deepEqual(
    resolveStepBudget({ budget: {}, hyper: { steps: 600 } }),
    { maxSteps: 600, source: 'hyper.steps' },
  );
  // An explicit trainBudget still wins over hyper.steps.
  assert.deepEqual(
    resolveStepBudget({ budget: { maxSteps: 50 }, hyper: { steps: 600 } }),
    { maxSteps: 50, source: 'trainBudget.maxSteps' },
  );
  // Only an unconstrained config falls back to the built-in cap.
  assert.deepEqual(
    resolveStepBudget({ budget: {}, hyper: {} }),
    { maxSteps: DEFAULT_BUDGET.maxSteps, source: 'default' },
  );
  // maxSteps: null means "no step cap" and must survive the hyper fallback.
  assert.deepEqual(
    resolveStepBudget({ budget: { maxSteps: null }, hyper: { steps: 600 } }),
    { maxSteps: null, source: 'trainBudget.maxSteps' },
  );
  assert.throws(() => resolveStepBudget({ budget: {}, hyper: { steps: -1 } }), /hyper\.steps/);
});

test('config modes are only those a backend can actually run', async () => {
  const { validateConfig, exampleConfig } = await import('../src/config.mjs');
  const { loadDefaultBackends, listBackends } = await import('../src/train/backends/index.mjs');
  await loadDefaultBackends();
  const advertised = new Set(listBackends().flatMap((b) => b.capabilities?.modes ?? []));
  for (const mode of ['lora', 'pretrain', 'full-finetune']) {
    assert.equal(validateConfig({ ...exampleConfig(), mode }).ok, true, `mode ${mode} should validate`);
    assert.ok(advertised.has(mode), `no backend advertises mode ${mode}`);
  }
  assert.equal(validateConfig({ ...exampleConfig(), mode: 'full' }).ok, false);
});

test('doctor fails loudly when the configured dataset is missing', async () => {
  const { doctor } = await import('../src/api.mjs');
  const dir = await tmpdir('doctor');
  const { exampleConfig } = await import('../src/config.mjs');
  await fs.writeFile(path.join(dir, 'tmf.config.json'), JSON.stringify(exampleConfig()));
  const report = await doctor({ baseDir: dir });
  assert.equal(report.ok, false);
  assert.ok(report.failed.includes('dataset:tasks'), report.failed.join(','));
  const check = report.checks.find((c) => c.id === 'dataset:tasks');
  assert.match(check.detail, /missing dataset file/);
});

test('tmf help/version/unknown map to stable exit codes', async () => {
  assert.equal((await tmf(['version'])).code, 0);
  const help = await tmf(['help']);
  assert.equal(help.code, 0);
  assert.match(help.stdout, /Usage: tmf <command>/);
  assert.equal((await tmf(['no-such-command'])).code, 2, 'unknown command is a usage error');
  assert.equal((await tmf(['--bogus-flag'])).code, 2, 'unknown option is a usage error');
  assert.equal((await tmf(['config', 'validate', '-c'])).code, 2, 'missing option value is a usage error');
});

test('--help/-h short-circuits every subcommand without side effects', async () => {
  for (const flag of ['--help', '-h']) {
    const res = await tmf([flag]);
    assert.equal(res.code, 0, res.stderr);
    assert.match(res.stdout, /Usage: tmf <command>/);
  }
  for (const flag of ['--version', '-v']) {
    const res = await tmf([flag]);
    assert.equal(res.code, 0, res.stderr);
    assert.doesNotMatch(res.stdout, /Usage: tmf <command>/);
  }

  // The regression: `init --help` used to fall through to the real init and
  // write a config plus a synthetic corpus into the caller's directory.
  const dir = await tmpdir('help-init');
  const init = await tmf(['init', '--help', '-C', dir, '--count', '80']);
  assert.equal(init.code, 0, init.stderr);
  assert.match(init.stdout, /Usage: tmf <command>/);
  assert.deepEqual(await fs.readdir(dir), [], 'init --help must not write anything');

  // Same for the other file-touching subcommands, and `--help` must win even
  // when the rest of the argv is nonsense that would otherwise fail.
  for (const args of [['synth'], ['train'], ['evaluate'], ['export'], ['doctor'], ['config', 'validate'], ['status', 'job-x']]) {
    const res = await tmf([...args, '--help', '-C', dir]);
    assert.equal(res.code, 0, `${args.join(' ')} --help: ${res.stderr}`);
    assert.match(res.stdout, /Usage: tmf <command>/);
  }
  assert.deepEqual(await fs.readdir(dir), [], 'no subcommand may write files under --help');
});

test('tmf init then doctor then train is a working first run', async () => {
  const dir = await tmpdir('init');
  const init = await tmf(['init', '-C', dir, '--count', '80']);
  assert.equal(init.code, 0, init.stderr);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  assert.ok(config.data.datasets.length > 0);
  for (const dataset of config.data.datasets) {
    await fs.access(path.join(dir, dataset.path));
  }

  // init must never clobber an existing config.
  assert.equal((await tmf(['init', '-C', dir])).code, 1);

  const doctorRun = await tmf(['doctor', '-C', dir, '--json']);
  assert.equal(doctorRun.code, 0, doctorRun.stdout + doctorRun.stderr);
  assert.equal(JSON.parse(doctorRun.stdout).ok, true);

  // A real (small) post-training run through the installed CLI.
  config.hyper = { steps: 12, lr: 0.05, batchSize: 2, warmupRatio: 0.2 };
  await fs.writeFile(configFile, JSON.stringify(config));
  const train = await tmf(['train', '-C', dir, '--job', 'cli-demo', '--json']);
  assert.equal(train.code, 0, train.stdout + train.stderr);
  const result = JSON.parse(train.stdout);
  assert.equal(result.job.state, 'succeeded');
  assert.deepEqual(result.job.completedSteps.map((s) => s.name ?? s), ['data', 'base', 'train', 'finalize']);
  assert.ok(result.artifacts.metrics.parameterL2Delta > 0, 'training must really move the parameters');
  // hyper.steps is the only step knob `tmf init` writes, so the run must stop
  // where the config says -- not at the backend's built-in default.
  assert.equal(result.artifacts.metrics.stepBudget, 12);
  assert.equal(result.artifacts.metrics.stepBudgetSource, 'hyper.steps');
  assert.equal(result.artifacts.metrics.steps, 12);
  assert.equal(result.artifacts.metrics.stopReason, 'max_steps');
  await fs.access(result.artifacts.adapterCheckpoint);

  const status = await tmf(['status', 'cli-demo', '-C', dir, '--json']);
  assert.equal(status.code, 0, status.stderr);
  const statusReport = JSON.parse(status.stdout);
  assert.equal(statusReport.found, true);
  assert.equal(statusReport.state.state, 'succeeded');
  assert.ok(statusReport.auditCount > 0);

  const missing = await tmf(['status', 'no-such-job', '-C', dir]);
  assert.equal(missing.code, 1);
});

test('tmf train --json reports a first-run budget overrun as JSON, like a replay', async () => {
  const dir = await tmpdir('budget');
  assert.equal((await tmf(['init', '-C', dir, '--count', '80'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  config.budget = { ...(config.budget ?? {}), maxTokens: 50 };
  await fs.writeFile(configFile, JSON.stringify(config));
  for (const attempt of ['first run', 'replay']) {
    const train = await tmf(['train', '-C', dir, '--job', 'over', '--json']);
    assert.equal(train.code, 1, attempt);
    assert.equal(JSON.parse(train.stdout).job.state, 'budget_exceeded', `${attempt}: ${train.stdout}${train.stderr}`);
  }
  // An older terminal record must not mask a refusal of this call.
  const fresh = await tmf(['train', '-C', dir, '--job', 'over', '--no-resume', '--json']);
  assert.equal(fresh.code, 2, fresh.stdout + fresh.stderr);
  assert.equal(JSON.parse(fresh.stdout).code, 'JOB_EXISTS');
  config.hyper = { ...(config.hyper ?? {}), steps: 3 };
  await fs.writeFile(configFile, JSON.stringify(config));
  const changed = await tmf(['train', '-C', dir, '--job', 'over', '--json']);
  // A changed config on an existing job id is a clean refusal, not a stack trace.
  assert.equal(changed.code, 2, changed.stdout + changed.stderr);
  assert.equal(JSON.parse(changed.stdout).code, 'JOB_INPUT_CHANGED');
  assert.match(changed.stdout, /new jobId/);
});

test('package manifest points at files that exist', async () => {
  const pkg = JSON.parse(await fs.readFile(path.join(repo, 'package.json'), 'utf8'));
  const targets = [pkg.main, pkg.bin.tmf, ...Object.values(pkg.exports)];
  for (const target of targets) {
    if (!target) continue;
    const file = path.resolve(repo, target);
    const found = await fs.access(file).then(() => true, () => false);
    assert.equal(found, true, `package.json references missing file: ${target}`);
  }
});

// The README tells CI users to run `tmf doctor --json`, so the severity of a
// config problem is part of that promise: a bad config is only a *failure* when
// the caller named the file. Assert the behaviour and that the README still
// says so, so neither side can drift away from the other.
test('doctor config severity matches what the README promises CI', async () => {
  const dir = await tmpdir('doctor-severity');
  await fs.writeFile(path.join(dir, 'tmf.config.json'), '{ not json');

  const discovered = await tmf(['doctor', '--json'], { cwd: dir });
  assert.equal(discovered.code, 0, 'a config found by discovery is a warning, not a failure');
  const report = JSON.parse(discovered.stdout);
  assert.equal(report.ok, true);
  const check = report.checks.find((c) => c.id === 'config');
  assert.equal(check.level, 'optional');
  assert.equal(check.ok, false);
  assert.ok(report.configErrors.length, 'the problem is still reported, just not fatal');

  const named = await tmf(['doctor', '--config', 'tmf.config.json'], { cwd: dir });
  assert.equal(named.code, 1, '--config promotes the config check to required');
  assert.match(named.stdout, /tmf doctor — FAILED/);
  assert.equal((await tmf(['doctor', '--config', 'absent.json'], { cwd: dir })).code, 1);
  assert.equal((await tmf(['config', 'validate'], { cwd: dir })).code, 1, 'config validate is the strict route');

  const readme = await fs.readFile(path.join(repo, 'README.md'), 'utf8');
  assert.match(readme, /`--config <file>`/, 'README must name the flag that makes a bad config fatal');
  assert.match(
    readme.replace(/\n/g, ' '),
    /tmf doctor` grades an absent or unreadable config as a \*warning\* and still exits `0`/,
    'README must keep documenting that a discovered bad config is not fatal',
  );
});

test('usage errors raised inside commands exit 2 without a stack trace', async () => {
  const dir = await tmpdir('usage');
  const { exampleConfig } = await import('../src/config.mjs');
  await fs.writeFile(path.join(dir, 'tmf.config.json'), JSON.stringify(exampleConfig()));
  for (const args of [['status'], ['config'], ['campaign', 'run'], ['train-status', 'a'],
    ['export', '--report', 'missing.json'], ['synth', '--count', 'abc'], ['synth', '--count', '-5'], ['synth', '--count', '0']]) {
    const result = await tmf([...args, '-C', dir]);
    assert.equal(result.code, 2, `${args.join(' ')}: ${result.stderr}`);
    assert.doesNotMatch(result.stderr, /\n\s+at /, `${args.join(' ')} printed a stack trace`);
  }
});

test('a blocked export reports its status and failed gates in --json', async () => {
  const dir = await tmpdir('blocked-export');
  const { exampleConfig } = await import('../src/config.mjs');
  const { sha256Json } = await import('../src/core/hash.mjs');
  const { EVAL_REPORT_FORMAT } = await import('../src/eval/evaluator.mjs');
  await fs.writeFile(path.join(dir, 'tmf.config.json'), JSON.stringify(exampleConfig()));
  const report = { format: EVAL_REPORT_FORMAT, lineage: { jobId: 'j' }, verdict: { status: 'failed', deliveryEligible: false },
    gates: { passed: false, failed: [{ id: 'exact_match' }], results: [] } };
  report.reportDigest = sha256Json({ ...report, reportDigest: undefined });
  await fs.writeFile(path.join(dir, 'report.json'), JSON.stringify(report));
  const result = await tmf(['export', '--report', 'report.json', '--job', 'j', '--json', '-C', dir]);
  assert.equal(result.code, 1);
  const body = JSON.parse(result.stdout);
  assert.equal(body.code, 'EXPORT_BLOCKED');
  assert.equal(body.status, 'failed');
  assert.deepEqual(body.failedGates, ['exact_match']);
});

test('automatic and pinned export preserve an ordinary failed verdict and its gate ids', async (t) => {
  const dir = await tmpdir('failed-export');
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const file = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(file));
  config.hyper.steps = 2;
  config.eval = { gates: [{ id: 'strict', metric: 'tuned.holdout.loss', comparator: 'lt', threshold: 0 }] };
  await fs.writeFile(file, JSON.stringify(config));
  const args = ['-C', dir, '--job', 'failed', '--json'];
  assert.equal((await tmf(['train', ...args])).code, 0);
  for (const extra of [[], ['--report', '.tmf-run/failed/eval-report.json']]) {
    const result = await tmf(['export', ...args, ...extra]);
    assert.equal(result.code, 1, result.stdout + result.stderr);
    const body = JSON.parse(result.stdout);
    assert.equal(body.code, 'EXPORT_BLOCKED');
    assert.equal(body.status, 'failed');
    assert.deepEqual(body.failedGates, ['strict']);
  }
});

test('tmf export resolves --report, --out and --quality-report against --cwd alike', async () => {
  const dir = await tmpdir('export-paths');
  const { synthesize, train, evaluate } = await import('../src/api.mjs');
  const { exampleConfig } = await import('../src/config.mjs');
  const sub = path.join(dir, 'sub');
  await fs.mkdir(sub);
  const corpus = await synthesize({ baseDir: sub, taskCount: 60 });
  const config = { ...exampleConfig(), hyper: { steps: 2, lr: 0.005, batchSize: 4 },
    eval: { gates: [{ id: 'loss-sane', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 1000 }] } };
  config.data.datasets = Object.entries(corpus.files).map(([name, p]) => ({ name, path: path.relative(sub, p), format: 'jsonl', license: 'synthetic' }));
  const configFile = path.join(sub, 'tmf.config.json');
  await fs.writeFile(configFile, JSON.stringify(config));
  await train({ configFile, baseDir: sub, jobId: 'j' });
  await evaluate({ configFile, baseDir: sub, jobId: 'j', reportFile: path.join(dir, 'r.json') });
  const result = await tmf(['export', '-C', dir, '-c', 'sub/tmf.config.json', '--job', 'j', '--report', 'r.json', '--out', 'dist', '--json']);
  assert.equal(result.code, 0, result.stderr);
  await fs.access(path.join(dir, 'dist', 'manifest.json'));
  await assert.rejects(fs.access(path.join(sub, 'dist')), 'not resolved against the config directory');
});

test('reference input failures are safe in text and JSON, before looking up a job', async (t) => {
  const dir = await tmpdir('reference-errors');
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const { exampleConfig } = await import('../src/config.mjs');
  await fs.writeFile(path.join(dir, 'tmf.config.json'), JSON.stringify(exampleConfig()));
  const args = ['eval', '-C', dir, '--reference-outputs', 'history.json', '--report', 'review.json'];
  for (const body of [null, '{"baseline":["PRIVATE",oops]}', '{"tuned":["PRIVATE",42]}', '{"baseline":null}']) {
    if (body !== null) await fs.writeFile(path.join(dir, 'history.json'), body);
    for (const json of [true, false]) {
      const result = await tmf(json ? [...args, '--json'] : args);
      assert.doesNotMatch(result.stdout + result.stderr, /PRIVATE|SyntaxError|\n\s+at /);
      assert.equal(result.code, 2);
      if (json) {
        assert.equal(result.stderr, '');
        const error = JSON.parse(result.stdout);
        assert.equal(error.code, 'INVALID_ARGUMENT');
        assert.match(error.message, /reference/i);
      } else {
        assert.match(result.stderr, /reference/i);
      }
      await assert.rejects(fs.access(path.join(dir, 'review.json')), { code: 'ENOENT' });
    }
  }
});

test('reference files cannot alias explicit or default reports, including in a nested config', async (t) => {
  const dir = await tmpdir('reference-collision');
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  const { exampleConfig } = await import('../src/config.mjs');
  const config = { ...exampleConfig(), runRoot: 'runs' };
  const job = 'train-' + config.project;
  const relative = path.join('cfg', 'runs', job, 'eval-report.json');
  const file = path.join(dir, relative);
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(path.join(dir, 'cfg', 'tmf.config.json'), JSON.stringify(config));
  const history = JSON.stringify({ baseline: ['PRIVATE'] });
  await fs.writeFile(file, history);
  const args = ['evaluate', '-C', dir, '-c', 'cfg/tmf.config.json', '--json', '--reference-outputs'];
  async function rejected(...options) {
    const result = await tmf([...args, ...options]);
    assert.equal(result.code, 2, JSON.stringify(options));
    const error = JSON.parse(result.stdout);
    assert.equal(error.code, 'INVALID_ARGUMENT');
    assert.match(error.message, /reference.*report/i);
    assert.equal(await fs.readFile(file, 'utf8'), history);
  }
  await rejected(relative);
  await rejected(relative, '--job', job);
  await rejected(relative, '--report', 'x/../' + relative);
  for (const kind of ['link', 'symlink']) {
    await t.test(kind, async t => {
      const alias = kind + '.json';
      try {
        await fs[kind](file, path.join(dir, alias));
      } catch (err) {
        if (['EPERM', 'EACCES', 'ENOTSUP'].includes(err.code)) return t.skip(kind + ' unavailable here');
        throw err;
      }
      await rejected(alias);
      await rejected(relative, '--report', alias);
      assert.equal(await fs.readFile(path.join(dir, alias), 'utf8'), history);
    });
  }
});

test('tmf evaluate --report and tmf export --report name the same file', async () => {
  const dir = await tmpdir('evaluate-report-path');
  const { synthesize, train } = await import('../src/api.mjs');
  const { exampleConfig } = await import('../src/config.mjs');
  const sub = path.join(dir, 'cfg');
  await fs.mkdir(sub);
  const corpus = await synthesize({ baseDir: sub, taskCount: 60 });
  const config = { ...exampleConfig(), hyper: { steps: 2, lr: 0.005, batchSize: 4 },
    eval: { gates: [{ id: 'loss-sane', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 1000 }] } };
  config.data.datasets = Object.entries(corpus.files).map(([name, p]) => ({ name, path: path.relative(sub, p), format: 'jsonl', license: 'synthetic' }));
  await fs.writeFile(path.join(sub, 'tmf.config.json'), JSON.stringify(config));
  await train({ configFile: path.join(sub, 'tmf.config.json'), baseDir: sub, jobId: 'j1' });
  await fs.writeFile(path.join(dir, 'refs.json'), JSON.stringify({ baseline: ['private reference'] }));
  const collision = await tmf(['evaluate', '-C', dir, '-c', 'cfg/tmf.config.json', '--job', 'j1',
    '--report', 'refs.json', '--reference-outputs', 'refs.json', '--json']);
  assert.equal(collision.code, 2);
  assert.deepEqual(JSON.parse(await fs.readFile(path.join(dir, 'refs.json'), 'utf8')), { baseline: ['private reference'] });
  const evaluated = await tmf(['evaluate', '-C', dir, '-c', 'cfg/tmf.config.json', '--job', 'j1', '--report', 'r.json', '--reference-outputs', 'refs.json', '--json']);
  assert.equal(evaluated.code, 0, evaluated.stderr);
  assert.equal(JSON.parse(evaluated.stdout).report.evidence.references.baseline.distinctOutputs, 1);
  assert.ok(!evaluated.stdout.includes('private reference'));
  const unsupported = await tmf(['evaluate', '--background', '--reference-outputs', 'refs.json']);
  assert.equal(unsupported.code, 2);
  await fs.access(path.join(dir, 'r.json'));
  const exported = await tmf(['export', '-C', dir, '-c', 'cfg/tmf.config.json', '--job', 'j1', '--report', 'r.json', '--out', 'dist', '--json']);
  assert.equal(exported.code, 0, exported.stderr);
  const bundled = JSON.parse(await fs.readFile(path.join(dir, 'dist', 'eval-report.json'), 'utf8'));
  assert.deepEqual(bundled.evidence, JSON.parse(evaluated.stdout).report.evidence);
  assert.equal(bundled.reportDigest, JSON.parse(evaluated.stdout).report.reportDigest);
  assert.ok(!JSON.stringify(bundled).includes('private reference'));
});

test('--no-resume on a job id that already has state exits 2 with a clean message', async () => {
  const dir = await tmpdir('job-exists');
  const init = await tmf(['init', '-C', dir, '--count', '60']);
  assert.equal(init.code, 0, init.stderr);
  const config = JSON.parse(await fs.readFile(path.join(dir, 'tmf.config.json')));
  config.hyper.steps = 1;
  await fs.writeFile(path.join(dir, 'tmf.config.json'), JSON.stringify(config));
  assert.equal((await tmf(['train', '-C', dir, '--job', 'j1'])).code, 0);
  const text = await tmf(['train', '-C', dir, '--job', 'j1', '--no-resume']);
  assert.equal(text.code, 2);
  assert.match(text.stderr, /already exists/);
  assert.doesNotMatch(text.stderr, /\n\s+at /, 'no stack trace');
  const json = await tmf(['train', '-C', dir, '--job', 'j1', '--no-resume', '--json']);
  assert.equal(json.code, 2);
  assert.equal(JSON.parse(json.stdout).code, 'JOB_EXISTS');
});

test('JOB_LOCKED and a refused export target get clean messages and stable exit codes', async () => {
  const os = await import('node:os');
  const dir = await tmpdir('locked');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const lockDir = path.join(dir, '.tmf-run', 'j1', 'run.lock');
  await fs.mkdir(lockDir, { recursive: true });
  await fs.writeFile(path.join(lockDir, 'owner.json'), JSON.stringify({ pid: process.pid, host: `${os.hostname()}-other`, token: 't', heartbeatAt: new Date().toISOString() }));
  const locked = await tmf(['train', '-C', dir, '--job', 'j1', '--json']);
  assert.equal(locked.code, 1);
  assert.equal(JSON.parse(locked.stdout).code, 'JOB_LOCKED');
  assert.doesNotMatch(locked.stderr, /\n\s+at /);
  const { exportModel } = await import('../src/export/package.mjs');
  await fs.mkdir(path.join(dir, 'mine'));
  await fs.writeFile(path.join(dir, 'mine', 'notes.txt'), 'x');
  const { sha256Json } = await import('../src/core/hash.mjs');
  const { DEFAULT_GATES } = await import('../src/eval/gates.mjs');
  const evalReport = { verdict: { status: 'passed', deliveryEligible: true }, gates: { passed: true },
    metrics: {
      tuned: { holdout: { loss: 0.9, exactMatch: { accuracy: 0.5, correct: 12, total: 24 } } },
      improvement: { holdoutLossRelative: 0.625, exactMatchAbsolute: 0.46, validationLossRelative: 0.6 },
    },
    lineage: { jobId: 'j', gateDefinitionsDigest: sha256Json(DEFAULT_GATES) }, inputs: { baseCheckpoint: { sha256: 'x' } } };
  await assert.rejects(() => exportModel({ outDir: path.join(dir, 'mine'), artifacts: { baseCheckpoint: 'x', jobId: 'j' }, evalReport }),
    (err) => err.code === 'EXPORT_TARGET_NOT_EMPTY');
});

test('config validation covers trainBudget, model keys and optimizer ranges', async () => {
  const dir = await tmpdir('strict');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  const cases = [
    [{ trainBudget: { maxSteps: '5' } }, /trainBudget\.maxSteps/],
    [{ trainBudget: { maxStep: 5 } }, /trainBudget\.maxStep/],
    [{ trainBudget: { targetLoss: 'low' } }, /trainBudget\.targetLoss/],
    [{ model: { ...config.model, dmodel: 32 } }, /model\.dmodel/],
    [{ model: { ...config.model, nHeads: 0 } }, /model\.nHeads/],
    [{ model: { ...config.model, dModel: 10, nHeads: 4 } }, /model\.nHeads/],
    [{ hyper: { ...config.hyper, beta1: 1 } }, /hyper\.beta1/],
    [{ hyper: { ...config.hyper, warmupRatio: 5 } }, /hyper\.warmupRatio/],
    [{ model: { ...config.model, nHeads: 3 } }, /model\.nHeads/],
    [{ trainBudget: { maxSteps: null, targetLoss: 0.01 } }, /trainBudget\.maxSteps/],
    [{ backend: 'hf-peft', model: { ...config.model, modelId: '/models/m' }, trainBudget: { maxSteps: null, maxSeconds: 60 } }, /not supported by the hf-peft backend/],
  ];
  for (const [patch, expected] of cases) {
    await fs.writeFile(configFile, JSON.stringify({ ...config, ...patch }));
    const validate = await tmf(['config', 'validate', '-C', dir]);
    assert.notEqual(validate.code, 0, JSON.stringify(patch));
    assert.match(validate.stdout + validate.stderr, expected, JSON.stringify(patch));
  }
  // hf-peft's checkpoint cadence and worker bounds live in trainBudget and stay valid.
  for (const [checkpointEvery, maxMemoryMb, maxCpuSeconds, threads] of [[10, 8192, 600, 2], [0, 0, 0, 0]]) {
    await fs.writeFile(configFile, JSON.stringify({ ...config,
      trainBudget: { maxSteps: 40, checkpointEvery, maxMemoryMb, maxCpuSeconds, threads } }));
    const accepted = await tmf(['config', 'validate', '-C', dir]);
    assert.equal(accepted.code, 0, accepted.stdout + accepted.stderr);
  }
});

test('builtin-js has no hidden time cap and refuses a token cap below one batch', async () => {
  const { DEFAULT_BUDGET, default: backend } = await import('../src/train/backends/builtin-js.mjs');
  // hyper.steps is honoured; only the job's maxWallClockMs bounds time.
  assert.equal(DEFAULT_BUDGET.maxSeconds, null);
  const { buildTokenizer, encodeRecord } = await import('../src/train/dataset.mjs');
  const records = Array.from({ length: 8 }, (_, i) => ({ prompt: `ticket ${i}: `, completion: 'route to billing' }));
  const tokenizer = buildTokenizer(records, { maxVocab: 64 });
  const examples = records.map((record) => encodeRecord(record, tokenizer, { maxSeqLen: 32 }));
  const handle = await backend.createModel({ modelConfig: { dModel: 16, nHeads: 2, nLayers: 1, dFF: 32, maxSeqLen: 32 }, tokenizer, seed: 1 });
  await assert.rejects(backend.train({ handle, examples, mode: 'lora', hyper: { batchSize: 4 }, budget: { maxSteps: 5, maxTokens: 1 } }),
    /smaller than the first batch/);
});

test('an exported bundle runs its own inference.md recipe and describes its data honestly', async () => {
  const dir = await tmpdir('recipe');
  assert.equal((await tmf(['init', '-C', dir, '--count', '80'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  config.hyper = { ...(config.hyper ?? {}), steps: 6 };
  // Lenient project gates so a tiny run is exportable; the recipe is what is under test.
  config.eval = { ...(config.eval ?? {}), gates: [
    { id: 'loss_finite', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 1000 },
  ] };
  for (const dataset of config.data.datasets) { dataset.source = 'customer-export'; dataset.license = 'proprietary'; }
  await fs.writeFile(configFile, JSON.stringify(config));
  assert.equal((await tmf(['train', '-C', dir, '--job', 'r1', '--json'])).code, 0);
  const evaluate = await tmf(['evaluate', '-C', dir, '--job', 'r1', '--json']);
  assert.equal(evaluate.code, 0, evaluate.stdout + evaluate.stderr);
  const out = path.join(dir, 'bundle');
  const exported = await tmf(['export', '-C', dir, '--job', 'r1', '--out', out, '--json']);
  assert.equal(exported.code, 0, exported.stdout + exported.stderr);

  const recipe = await fs.readFile(path.join(out, 'inference.md'), 'utf8');
  const code = recipe.match(/```js\n([\s\S]*?)```/)[1]
    .replace("from 'taskforce-model-foundry'", `from ${JSON.stringify(path.join(repo, 'src', 'index.mjs'))}`)
    .replace("'<your prompt>'", "'hello'") + '\nconsole.log(JSON.stringify({ ok: typeof out === "string" }));';
  assert.match(code, new RegExp(`maxNewTokens: ${config.model.maxSeqLen}`));
  const ran = await run(process.execPath, ['--input-type=module', '-e', code], { cwd: out });
  assert.equal(JSON.parse(ran.stdout.trim().split('\n').pop()).ok, true);

  const card = await fs.readFile(path.join(out, 'model-card.md'), 'utf8');
  assert.doesNotMatch(card, /Synthetic, generated locally/);
  assert.match(card, /license: proprietary/);
  assert.match(card, /independence: `verified`/);
});

test('tmf export --report with malformed JSON is a usage error, not a stack trace', async () => {
  const dir = await tmpdir('badreport');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  await fs.writeFile(path.join(dir, 'report.json'), '{ not json');
  const exported = await tmf(['export', '-C', dir, '--job', 'x', '--report', 'report.json']);
  assert.equal(exported.code, 2, exported.stdout + exported.stderr);
  assert.match(exported.stderr, /not valid JSON/);
  assert.doesNotMatch(exported.stderr, /\n\s+at /);
});

test('a default tmf init project completes train, evaluate and export, flagged as demo gates', async () => {
  const dir = await tmpdir('demo');
  const init = await tmf(['init', '-C', dir]);
  assert.equal(init.code, 0, init.stderr);
  assert.match(init.stdout, /demo gates/);
  const doctor = JSON.parse((await tmf(['doctor', '-C', dir, '--json'])).stdout);
  assert.equal(doctor.ok, true);
  assert.ok(doctor.checks.some((c) => c.id === 'demo-gates' && c.level === 'optional' && !c.ok), 'doctor warns about demo gates');
  assert.equal((await tmf(['train', '-C', dir, '--job', 'first', '--json'])).code, 0);
  const evaluate = await tmf(['evaluate', '-C', dir, '--job', 'first', '--json']);
  assert.equal(evaluate.code, 0, evaluate.stdout + evaluate.stderr);
  const out = path.join(dir, 'bundle');
  const exported = await tmf(['export', '-C', dir, '--job', 'first', '--out', out, '--json']);
  assert.equal(exported.code, 0, exported.stdout + exported.stderr);
  const card = await fs.readFile(path.join(out, 'model-card.md'), 'utf8');
  assert.match(card, /\*\*Demo gates\.\*\*/);
  assert.match(card, /demo_holdout_loss_improvement/);
  const manifest = JSON.parse(await fs.readFile(path.join(out, 'manifest.json'), 'utf8'));
  assert.equal(manifest.lineage.evaluation.demoGates, true);
  // A campaign decides on its frozen gates, so the demo gates are refused there.
  await fs.writeFile(path.join(dir, 'campaign.json'), JSON.stringify({ format: 'tmf-campaign-v1', id: 'c1',
    candidates: [{ id: 'a', configFile: 'tmf.config.json' }],
    budget: { maxTrials: 1, maxTotalTrainSteps: 400, deadlineAt: '2099-12-01T00:00:00Z' },
    policy: { stopOnTechnicalPass: true, rankMetric: 'tuned.holdout.loss', direction: 'min' } }));
  const { loadCampaign } = await import('../src/controller/campaign.mjs');
  await assert.rejects(loadCampaign(path.join(dir, 'campaign.json')), /demo gates/);
  // A project too small to train is refused at init.
  const tiny = await tmf(['init', '-C', await tmpdir('tiny'), '--count', '40']);
  assert.equal(tiny.code, 2);
  assert.match(tiny.stderr, /at least 60/);
});

test('budget.maxSteps is refused with a pointer to the training step budget', async () => {
  const dir = await tmpdir('jobsteps');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  config.budget = { ...config.budget, maxSteps: 3 };
  await fs.writeFile(configFile, JSON.stringify(config));
  const validate = await tmf(['config', 'validate', '-C', dir]);
  assert.notEqual(validate.code, 0);
  assert.match(validate.stdout + validate.stderr, /budget\.maxSteps.*trainBudget\.maxSteps or hyper\.steps/s);
});

test('evaluate and export describe the job with the config it trained with', async () => {
  const dir = await tmpdir('lineage');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  config.hyper = { ...config.hyper, steps: 20 };
  await fs.writeFile(configFile, JSON.stringify(config));
  assert.equal((await tmf(['train', '-C', dir, '--job', 'j1', '--json'])).code, 0);
  assert.equal((await tmf(['evaluate', '-C', dir, '--job', 'j1', '--json'])).code, 0);
  // Editing the config for the next experiment must not relabel j1.
  const edited = path.join(dir, 'edited.json');
  await fs.writeFile(edited, JSON.stringify({ ...config, seed: 'other-seed', hyper: { ...config.hyper, lr: 0.5, steps: 999 } }));
  for (const args of [['evaluate', '--job', 'j1'], ['export', '--job', 'j1', '--out', path.join(dir, 'x')]]) {
    const run = await tmf([...args, '-C', dir, '-c', edited, '--json']);
    assert.equal(run.code, 2, `${args[0]}: ${run.stdout}${run.stderr}`);
    assert.equal(JSON.parse(run.stdout).code, 'JOB_INPUT_CHANGED');
  }
  // Dataset descriptors outside the digest (license) come from what the job recorded.
  await fs.writeFile(edited, JSON.stringify({ ...config,
    data: { ...config.data, datasets: config.data.datasets.map((d) => ({ ...d, license: 'CC-BY-4.0' })) } }));
  const out = path.join(dir, 'bundle');
  const exported = await tmf(['export', '-C', dir, '-c', edited, '--job', 'j1', '--out', out, '--json']);
  assert.equal(exported.code, 0, exported.stdout + exported.stderr);
  const manifest = JSON.parse(await fs.readFile(path.join(out, 'manifest.json'), 'utf8'));
  assert.ok(manifest.lineage.data.datasets.every((d) => d.license === 'synthetic'));
  assert.doesNotMatch(await fs.readFile(path.join(out, 'model-card.md'), 'utf8'), /CC-BY-4\.0/);
});

test('evaluate refuses a split file edited after training', async () => {
  const dir = await tmpdir('split');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  config.hyper = { ...config.hyper, steps: 10 };
  await fs.writeFile(configFile, JSON.stringify(config));
  assert.equal((await tmf(['train', '-C', dir, '--job', 's1', '--json'])).code, 0);
  const holdout = path.join(dir, '.tmf-run', 's1', 'data', 'holdout.jsonl');
  const lines = (await fs.readFile(holdout, 'utf8')).trim().split('\n');
  await fs.writeFile(holdout, lines.slice(0, -3).join('\n') + '\n');
  const evaluate = await tmf(['evaluate', '-C', dir, '--job', 's1', '--json']);
  assert.equal(evaluate.code, 1, evaluate.stdout + evaluate.stderr);
  assert.equal(JSON.parse(evaluate.stdout).code, 'SPLIT_CHANGED');
  // Expected refusals are clean JSON with stable codes, not stack traces.
  for (const [args, code] of [
    [['evaluate', '--job', 'nope'], 'JOB_NOT_FOUND'],
    [['export', '--job', 'nope', '--out', path.join(dir, 'o')], 'JOB_NOT_FOUND'],
  ]) {
    const run = await tmf([...args, '-C', dir, '--json']);
    assert.equal(run.code, 1, run.stdout + run.stderr);
    assert.equal(JSON.parse(run.stdout).code, code);
    assert.doesNotMatch(run.stderr, /\n\s+at /);
  }
  await fs.writeFile(path.join(dir, 'report.json'), JSON.stringify({ format: 'tmf-eval-report-v1', reportDigest: 'x' }));
  const bad = await tmf(['export', '-C', dir, '--job', 's1', '--report', 'report.json', '--out', path.join(dir, 'o'), '--json']);
  assert.equal(JSON.parse(bad.stdout).code, 'REPORT_INVALID', bad.stdout + bad.stderr);
});

test('init with a config in a subdirectory, and data.config / hyper.lora validation', async () => {
  const dir = await tmpdir('subconf');
  assert.equal((await tmf(['init', '-C', dir, '-c', 'conf/tmf.config.json', '--count', '60'])).code, 0);
  const doctor = await tmf(['doctor', '-C', dir, '-c', 'conf/tmf.config.json', '--json']);
  assert.equal(doctor.code, 0, doctor.stdout + doctor.stderr);
  const configFile = path.join(dir, 'conf', 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  for (const [patch, expected] of [
    [{ data: { ...config.data, config: { spilt: {} } } }, /data\.config\.spilt/],
    [{ data: { ...config.data, config: { pii: { policy: 'fail', blockSeverity: 'critcal' } } } }, /data\.config\.pii\.blockSeverity/],
    [{ hyper: { ...config.hyper, lora: { rank: 0 } } }, /hyper\.lora\.rank/],
    [{ hyper: { ...config.hyper, lora: { alpha: 'x' } } }, /hyper\.lora\.alpha/],
    [{ hyper: { ...config.hyper, lora: { rnak: 8 } } }, /hyper\.lora\.rnak/],
  ]) {
    await fs.writeFile(configFile, JSON.stringify({ ...config, ...patch }));
    const validate = await tmf(['config', 'validate', '-C', dir, '-c', 'conf/tmf.config.json']);
    assert.notEqual(validate.code, 0, JSON.stringify(patch));
    assert.match(validate.stdout + validate.stderr, expected, JSON.stringify(patch));
  }  // Values the pipeline accepts stay valid: normalisation off, a numeric split seed, no record limit.
  await fs.writeFile(configFile, JSON.stringify({ ...config,
    data: { ...config.data, config: { clean: { normalizeUnicode: false }, split: { seed: 42 }, maxRecords: 0 } } }));
  const accepted = await tmf(['config', 'validate', '-C', dir, '-c', 'conf/tmf.config.json']);
  assert.equal(accepted.code, 0, accepted.stdout + accepted.stderr);
  await fs.writeFile(configFile, JSON.stringify({ ...config, data: { ...config.data, config: { split: { train: null } } } }));
  assert.notEqual((await tmf(['config', 'validate', '-C', dir, '-c', 'conf/tmf.config.json'])).code, 0, 'null must not override a default');
});

test('a full-finetune bundle\'s inference.md recipe serves the tuned weights', async () => {
  const dir = await tmpdir('fullrecipe');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  config.mode = 'full-finetune';
  config.hyper = { ...config.hyper, steps: 15 };
  config.eval = { gates: [{ id: 'loss_finite', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 1000 }] };
  await fs.writeFile(configFile, JSON.stringify(config));
  assert.equal((await tmf(['train', '-C', dir, '--job', 'ff', '--json'])).code, 0);
  assert.equal((await tmf(['evaluate', '-C', dir, '--job', 'ff', '--json'])).code, 0);
  const out = path.join(dir, 'bundle');
  const exported = await tmf(['export', '-C', dir, '--job', 'ff', '--out', out, '--json']);
  assert.equal(exported.code, 0, exported.stdout + exported.stderr);
  const recipe = await fs.readFile(path.join(out, 'inference.md'), 'utf8');
  const entry = JSON.stringify(path.join(repo, 'src', 'index.mjs'));
  const code = recipe.match(/```js\n([\s\S]*?)```/)[1]
    .replace("from 'taskforce-model-foundry'", `from ${entry}`)
    .replace("'<your prompt>'", "'route\\nsubject: billing refund'")
    + `\nconst tuned = await backend.loadModel({ file: 'weights/tuned.json' });
const direct = await backend.generate({ handle: tuned, prompt: 'route\\nsubject: billing refund', maxNewTokens: ${config.model.maxSeqLen} });
console.log(JSON.stringify({ same: out === direct }));`;
  assert.match(code, /weights\/tuned\.json/);
  const ran = await run(process.execPath, ['--input-type=module', '-e', code], { cwd: out });
  assert.equal(JSON.parse(ran.stdout.trim().split('\n').pop()).same, true, 'the recipe serves the tuned checkpoint');
});

test('evaluate and export refuse a checkpoint or data report edited after training', async () => {
  const dir = await tmpdir('ckpt');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  config.hyper = { ...config.hyper, steps: 10 };
  await fs.writeFile(configFile, JSON.stringify(config));
  assert.equal((await tmf(['train', '-C', dir, '--job', 'c1', '--json'])).code, 0);
  const adapter = path.join(dir, '.tmf-run', 'c1', 'model', 'adapter.json');
  const original = await fs.readFile(adapter, 'utf8');
  await fs.writeFile(adapter, original.replace(/"meta":\{/, '"meta":{"edited":true,'));
  for (const args of [['evaluate', '--job', 'c1'], ['export', '--job', 'c1', '--out', path.join(dir, 'b')]]) {
    const run = await tmf([...args, '-C', dir, '--json']);
    assert.equal(run.code, 1, `${args[0]}: ${run.stdout}${run.stderr}`);
    assert.equal(JSON.parse(run.stdout).code, 'CHECKPOINT_CHANGED');
  }
  await fs.writeFile(adapter, original);
  const report = path.join(dir, '.tmf-run', 'c1', 'data', 'data-report.json');
  const data = JSON.parse(await fs.readFile(report, 'utf8'));
  data.report.accepted = (data.report.accepted ?? 0) + 1;
  await fs.writeFile(report, JSON.stringify(data));
  const evaluate = await tmf(['evaluate', '-C', dir, '--job', 'c1', '--json']);
  assert.equal(JSON.parse(evaluate.stdout).code, 'CHECKPOINT_CHANGED', evaluate.stdout + evaluate.stderr);
});

test('evaluate and export refuse a removed split, an edited data-report provenance and a forged verdict', async (t) => {
  const { sha256Json } = await import('../src/core/hash.mjs');
  const dir = await tmpdir('integrity');
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  config.hyper = { ...config.hyper, steps: 10 };
  // One gate that passes and one the forged report will fail.
  config.eval = { gates: [
    { id: 'loss_finite', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 1000 },
    { id: 'loss_small', metric: 'tuned.holdout.loss', comparator: 'lte', threshold: 900 },
  ] };
  await fs.writeFile(configFile, JSON.stringify(config));
  assert.equal((await tmf(['train', '-C', dir, '--job', 'i1', '--json'])).code, 0);
  const dataDir = path.join(dir, '.tmf-run', 'i1', 'data');

  // A removed train split must not make the independence check vacuous.
  for (const split of ['train', 'validation', 'holdout']) {
    const file = path.join(dataDir, `${split}.jsonl`);
    await fs.rename(file, file + '.moved');
    const missing = await tmf(['evaluate', '-C', dir, '--job', 'i1', '--json']);
    assert.equal(missing.code, 1, missing.stdout + missing.stderr);
    assert.equal(JSON.parse(missing.stdout).code, 'SPLIT_CHANGED');
    await fs.rename(file + '.moved', file);
  }

  // Export bundles the whole data-report.json, so its provenance is covered too.
  const reportFile = path.join(dataDir, 'data-report.json');
  const original = await fs.readFile(reportFile, 'utf8');
  const edited = JSON.parse(original);
  edited.provenance = { ...edited.provenance, licenses: ['edited'] };
  await fs.writeFile(reportFile, JSON.stringify(edited));
  const provenance = await tmf(['export', '-C', dir, '--job', 'i1', '--out', path.join(dir, 'b0'), '--json']);
  assert.equal(provenance.code, 1, provenance.stdout + provenance.stderr);
  assert.equal(JSON.parse(provenance.stdout).code, 'CHECKPOINT_CHANGED');
  await fs.writeFile(reportFile, original);

  // A report whose metrics fail a project gate cannot be exported by flipping
  // its verdict and recomputing the (unkeyed) digest.
  const evaluated = await tmf(['evaluate', '-C', dir, '--job', 'i1', '--json']);
  assert.equal(evaluated.code, 0, evaluated.stdout + evaluated.stderr);
  const report = JSON.parse(await fs.readFile(path.join(dir, '.tmf-run', 'i1', 'eval-report.json'), 'utf8'));
  report.metrics.tuned.holdout.loss = 950;
  report.reportDigest = sha256Json({ ...report, reportDigest: undefined });
  await fs.writeFile(path.join(dir, 'forged.json'), JSON.stringify(report));
  const forged = await tmf(['export', '-C', dir, '--job', 'i1', '--report', 'forged.json', '--out', path.join(dir, 'b1')]);
  assert.notEqual(forged.code, 0, forged.stdout + forged.stderr);
  assert.match(forged.stdout + forged.stderr, /do not pass the project gates/);

  // --max-new-tokens is an evaluate option; elsewhere it is a usage error.
  const flag = await tmf(['export', '-C', dir, '--job', 'i1', '--max-new-tokens', '4', '--out', path.join(dir, 'b2')]);
  assert.equal(flag.code, 2, flag.stdout + flag.stderr);
  assert.match(flag.stderr, /only applies to tmf evaluate/);
  // The `eval` alias takes it like `evaluate`.
  const alias = await tmf(['eval', '-C', dir, '--job', 'i1', '--max-new-tokens', '4', '--json']);
  assert.equal(alias.code, 0, alias.stdout + alias.stderr);
});

test('api.evaluate and both host paths reject invalid maxNewTokens before starting work', async (t) => {
  const { evaluate } = await import('../src/api.mjs');
  const { createOperationClient } = await import('../src/operations.mjs');
  const baseDir = await tmpdir('invalid-tokens');
  t.after(() => fs.rm(baseDir, { recursive: true, force: true }));
  const client = createOperationClient({ baseDir });
  for (const maxNewTokens of [0, -1, 1.5, '8', false, [], NaN, Infinity]) {
    await assert.rejects(evaluate({ baseDir, jobId: 'x', maxNewTokens }), { code: 'INVALID_ARGUMENT' });
    for (const background of [false, true]) {
      const response = await client.invoke('evaluate', { jobId: 'x', maxNewTokens, background });
      assert.equal(response.error?.code, 'INVALID_ARGUMENT');
    }
  }
  assert.deepEqual(await fs.readdir(baseDir), []);
});

test('CLI details: report objects, generation length, zero optimizer knobs, job id and status output', async () => {
  const dir = await tmpdir('details');
  assert.equal((await tmf(['init', '-C', dir, '--count', '60'])).code, 0);
  const configFile = path.join(dir, 'tmf.config.json');
  const config = JSON.parse(await fs.readFile(configFile, 'utf8'));
  // 0 turns weight decay, clipping and warmup off.
  config.hyper = { ...config.hyper, steps: 6, weightDecay: 0, clipNorm: 0, warmupRatio: 0 };
  await fs.writeFile(configFile, JSON.stringify(config));
  const validate = await tmf(['config', 'validate', '-C', dir]);
  assert.equal(validate.code, 0, validate.stdout + validate.stderr);
  assert.equal((await tmf(['train', '-C', dir, '--job', 'd1', '--json'])).code, 0);
  // Exact match generates up to model.maxSeqLen unless told otherwise.
  const evaluate = await tmf(['evaluate', '-C', dir, '--job', 'd1', '--json']);
  assert.equal(JSON.parse(evaluate.stdout).report.execution.maxNewTokens, config.model.maxSeqLen);
  const shorter = await tmf(['evaluate', '-C', dir, '--job', 'd1', '--max-new-tokens', '20', '--json']);
  assert.equal(JSON.parse(shorter.stdout).report.execution.maxNewTokens, 20);
  // A report file that is not an object is refused instead of re-evaluating.
  await fs.writeFile(path.join(dir, 'null.json'), 'null');
  const pinned = await tmf(['export', '-C', dir, '--job', 'd1', '--report', 'null.json', '--out', path.join(dir, 'b')]);
  assert.equal(pinned.code, 2, pinned.stdout + pinned.stderr);
  assert.match(pinned.stderr, /must be a JSON object/);
  // An unsafe job id is a usage error.
  const unsafe = await tmf(['status', '../x', '-C', dir, '--json']);
  assert.equal(unsafe.code, 2, unsafe.stdout + unsafe.stderr);
  assert.equal(JSON.parse(unsafe.stdout).code, 'JOB_ID_INVALID');
  // tmf status shows audit timestamps.
  const status = await tmf(['status', 'd1', '-C', dir]);
  assert.match(status.stdout, /\n  \d{4}-\d{2}-\d{2}T[^ ]+ \S+/);
});
