#!/usr/bin/env node
// The `tmf` command line.
//
// A thin, honest shell over src/api.mjs: it parses flags, prints human or JSON
// output, and maps outcomes to exit codes (0 ok, 1 failed check/invalid input,
// 2 usage error). It contains no training logic of its own.

import path from 'node:path';
import process from 'node:process';
import { doctor, synthesize, train, status, evaluate, exportModel } from '../src/api.mjs';
import {
  loadConfig, validateConfig, exampleConfig, formatConfigErrors, ConfigError,
  DEFAULT_CONFIG_FILES,
} from '../src/config.mjs';
import { writeJson, readJson, exists } from '../src/core/fsx.mjs';
import { readReferenceOutputs } from '../src/eval/reference-outputs.mjs';
import { assertJobIdConfined } from '../src/jobs/runner.mjs';
import { VERSION } from '../src/index.mjs';
import { startBackgroundEvaluation, backgroundEvaluationStatus } from '../src/jobs/async-evaluate.mjs';
import { startBackgroundTraining, backgroundTrainingStatus, cancelBackgroundTraining } from '../src/jobs/async-train.mjs';
import { runCampaign } from '../src/controller/campaign.mjs';
import { startCampaign, backgroundCampaignStatus, cancelCampaign } from '../src/controller/background.mjs';

const USAGE = `taskforce-model-foundry ${VERSION}

Usage: tmf <command> [options]

Commands:
  doctor                 Check environment, backends and config
  init                   Write a starter tmf.config.json (+ synthetic data)
  config validate [file] Validate a config file and print every problem
  backends               List trainer backends and availability
  synth                  Generate a synthetic corpus (no private data needed)
  train                  Run a real post-training job
  evaluate               Score a finished job on an independent holdout
  train-status <job> <requestId>     Read a background training receipt
  evaluate-status <job> <requestId>  Read a background evaluation receipt
  train-cancel <job> <requestId>     Cancel background training
  campaign run           Run a preapproved, bounded campaign
  campaign start         Start a campaign in an independent background worker
  campaign status        Read campaign and worker state
  campaign cancel        Request cancellation of its background worker
  export                 Package a deliverable bundle (gated on evaluation)
                         (see --report, --quality-report, --bundle-version, --out)
  status <jobId>         Show durable job state and recent audit events
  version                Print the version
  help                   Print this help

Options:
  -c, --config <file>    Config file (default: ${DEFAULT_CONFIG_FILES.join(' or ')})
  -C, --cwd <dir>        Base directory; command-line paths are relative to it (default: current directory)
      --json             Machine-readable JSON output
      --job <id>         Job id (train/evaluate/export/status)
      --out <dir>        Output directory (synth/init: default data; export: bundle dir)
      --report <file>    evaluate: write here; export: reuse this report instead of re-evaluating
      --reference-outputs <file>  foreground evaluate: JSON historical answers by model side
      --max-new-tokens <n>  evaluate: generation length for exact match (default: model.maxSeqLen)
      --quality-report <file>  export: predeclared external quality evidence
      --bundle-version <v>     export: version label written into the bundle
      --count <n>        Record count (synth/init, default: 160)
      --resume-cancelled Resume a job that an operator cancelled
      --no-resume        Refuse a job id that already has state (never overwrite it)
      --background       Run train/evaluate in an independent worker; return requestId
      --retry            Explicitly retry a failed/interrupted background request
      --plan <file>      Campaign manifest (required for campaign commands)

Exit codes:
  0 ok   1 the job ran and did not succeed   2 usage error
  130 train was cancelled by SIGINT/SIGTERM (resume with --resume-cancelled)
`;

function parseArgs(argv) {
  const opts = { _: [], json: false, resume: true, resumeCancelled: false, background: false, retry: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = () => {
      const value = argv[i + 1];
      // A negative number is a value (and is then validated), not an option.
      if (value === undefined || (value.startsWith('-') && !/^-\d/.test(value))) throw new UsageError(`${arg} requires a value`);
      i += 1;
      return value;
    };
    switch (arg) {
      case '-c': case '--config': opts.config = next(); break;
      case '-C': case '--cwd': opts.cwd = next(); break;
      case '--json': opts.json = true; break;
      case '--job': opts.job = next(); break;
      case '--out': opts.out = next(); break;
      case '--reference-outputs': opts.referenceOutputs = next(); break;
      case '--report': opts.report = next(); break;
      case '--max-new-tokens': {
        const raw = next();
        const value = Number(raw);
        if (!Number.isInteger(value) || value < 1) throw new UsageError(`--max-new-tokens must be a positive integer, got ${raw}`);
        opts.maxNewTokens = value;
        break;
      }
      case '--quality-report': opts.qualityReport = next(); break;
      case '--bundle-version': opts.bundleVersion = next(); break;
      case '--count': {
        const raw = next();
        const count = Number(raw);
        if (!Number.isInteger(count) || count < 1) throw new UsageError(`--count must be a positive integer, got ${raw}`);
        opts.count = count;
        break;
      }
      case '--resume-cancelled': opts.resumeCancelled = true; break;
      case '--no-resume': opts.resume = false; break;
      case '--background': opts.background = true; break;
      case '--retry': opts.retry = true; break;
      case '--plan': opts.plan = next(); break;
      case '-h': case '--help': opts.help = true; break;
      case '-v': case '--version': opts.version = true; break;
      default:
        if (arg.startsWith('-')) throw new UsageError(`unknown option: ${arg}`);
        opts._.push(arg);
    }
  }
  return opts;
}

class UsageError extends Error {}

// Runner step records are objects; older state files may hold bare names.
function stepNames(steps) {
  return (steps ?? []).map((step) => (typeof step === 'string' ? step : step?.name)).filter(Boolean);
}

function out(opts, payload, lines) {
  if (opts.json) console.log(JSON.stringify(payload, null, 2));
  else for (const line of lines) console.log(line);
}

async function cmdDoctor(opts, baseDir) {
  const report = await doctor({ baseDir, configFile: opts.config ?? null, requireConfig: false });
  out(opts, report, [
    `tmf doctor — ${report.ok ? 'OK' : 'FAILED'}`,
    `node ${report.node} on ${report.platform}`,
    ...report.checks.map((c) => `  [${c.ok ? 'ok ' : c.level === 'required' ? 'FAIL' : 'warn'}] ${c.id}: ${c.detail}`),
    ...(report.configErrors.length ? ['config problems:', formatConfigErrors(report.configErrors)] : []),
  ]);
  return report.ok ? 0 : 1;
}

const INIT_MIN_COUNT = 60;

async function cmdInit(opts, baseDir) {
  const file = path.resolve(baseDir, opts.config ?? DEFAULT_CONFIG_FILES[0]);
  if (await exists(file)) {
    console.error(`refusing to overwrite existing config: ${file}`);
    return 1;
  }
  // Fewer tasks leave the holdout below the minimum number of scorable pairs,
  // so the generated project could not train at all.
  if (opts.count !== undefined && opts.count < INIT_MIN_COUNT) {
    throw new UsageError(`tmf init needs --count of at least ${INIT_MIN_COUNT} so the holdout has enough scorable pairs (got ${opts.count})`);
  }
  const dataDir = opts.out ?? 'data';
  const config = exampleConfig({ project: path.basename(baseDir), dataDir });
  const corpus = await synthesize({ baseDir, outDir: dataDir, taskCount: opts.count ?? 160 });
  config.data.datasets = Object.entries(corpus.files ?? {}).map(([name, p]) => ({
    name,
    // Relative to the config file, which is how loadConfig resolves it
    // (tmf init -c sub/tmf.config.json used to write paths relative to -C).
    path: path.relative(path.dirname(file), p),
    format: 'jsonl',
    license: 'synthetic',
    source: 'tmf synth',
  }));
  if (config.data.datasets.length === 0) config.data.datasets = exampleConfig({ dataDir }).data.datasets;
  await writeJson(file, config);
  out(opts, { configFile: file, datasets: config.data.datasets }, [
    `wrote ${file}`,
    `synthetic corpus in ${corpus.outDir}`,
    'eval.gates are demo gates (ids demo_*): replace them with your own thresholds before real use',
    'next: tmf doctor, then tmf train',
  ]);
  return 0;
}

async function cmdConfig(opts, baseDir, rest) {
  if (rest[0] !== 'validate') throw new UsageError('usage: tmf config validate [file]');
  const file = rest[1] ?? opts.config ?? null;
  try {
    const loaded = await loadConfig({ file, baseDir });
    out(opts, { ok: true, file: loaded.file, config: loaded.config }, [`config OK: ${loaded.file}`]);
    return 0;
  } catch (err) {
    if (!(err instanceof ConfigError)) throw err;
    out(opts, { ok: false, errors: err.errors, message: err.message }, [err.message, formatConfigErrors(err.errors)]);
    return 1;
  }
}

async function cmdBackends(opts) {
  const report = await doctor({ baseDir: process.cwd() });
  out(opts, report.backends, report.backends.map(
    (b) => `${b.available ? 'available  ' : 'unavailable'} ${b.id} modes=${(b.capabilities?.modes ?? []).join('|')}${b.available ? '' : ` (${b.reason})`}`,
  ));
  return report.backends.some((b) => b.available) ? 0 : 1;
}

async function cmdSynth(opts, baseDir) {
  const corpus = await synthesize({ baseDir, outDir: opts.out ?? 'data', taskCount: opts.count ?? 160 });
  out(opts, corpus, [`synthetic corpus written to ${corpus.outDir}`,
    ...Object.entries(corpus.files ?? {}).map(([k, v]) => `  ${k}: ${v}`)]);
  return 0;
}

// Operator cancellation from the shell. Node's default SIGINT handling would
// tear the process down mid-step and leave the job record saying `running`
// forever, so `train` installs its own handlers and turns the signal into the
// cooperative abort the runner already understands: the current step finishes
// or throws, state is persisted as `cancelled`, and the written checkpoints
// stay valid input for `--resume-cancelled`. A second signal is taken as "I
// meant now" and exits immediately, accepting the loss of the in-flight step.
function installCancelHandlers(controller) {
  const signals = ['SIGINT', 'SIGTERM'];
  let armed = true;
  const handlers = signals.map((name) => {
    const handler = () => {
      if (!armed) {
        console.error(`\n${name} again: exiting now, the in-flight step is lost`);
        process.exit(130);
      }
      armed = false;
      console.error(`\n${name} received: cancelling after the current step, checkpoints are kept`);
      controller.abort(new Error(`operator cancelled with ${name}`));
    };
    process.on(name, handler);
    return [name, handler];
  });
  return () => { for (const [name, handler] of handlers) process.off(name, handler); };
}

async function cmdTrain(opts, baseDir) {
  const { file, config } = await loadConfig({ file: opts.config ?? null, baseDir });
  if (opts.background) {
    if (!opts.job) throw new UsageError('background training requires --job <stable-id>');
    if (!opts.resume) throw new UsageError('background training does not accept --no-resume');
    const receipt = await startBackgroundTraining({
      baseDir, configFile: file, jobId: opts.job, resumeCancelled: opts.resumeCancelled, retry: opts.retry,
    });
    out(opts, receipt, [`training request ${receipt.requestId}: ${receipt.state}`, `status: tmf train-status ${opts.job} ${receipt.requestId} --config ${file}`, `log: ${receipt.logFile ?? '(pending)'}`]);
    return receipt.state === 'failed' ? 1 : 0;
  }
  if (opts.retry) throw new UsageError('--retry requires --background');
  const controller = new AbortController();
  const disarm = installCancelHandlers(controller);
  const jobId = opts.job ?? `train-${config.project}`;
  const callStartedAt = new Date().toISOString();
  let job; let artifacts;
  try {
    ({ job, artifacts } = await train({
      config, baseDir, jobId: opts.job ?? null, resume: opts.resume, resumeCancelled: opts.resumeCancelled,
      signal: controller.signal,
    }));
  } catch (err) {
    // The runner persists the terminal state (cancelled, failed,
    // budget_exceeded) and then rethrows, so these arrive here as exceptions
    // even though the job record is intact. A stack trace would read like a
    // crash; report the durable state instead, as a replay of the job would.
    const cancelledRun = err?.name === 'JobCancelledError' || err?.code === 'JOB_CANCELLED';
    const record = await status({ config, baseDir, jobId }).catch(() => null);
    if (!cancelledRun) {
      // Only a state this call persisted: an older terminal record must not
      // mask a refusal such as JOB_EXISTS or a changed-input digest mismatch.
      const persistedNow = record?.found && ['failed', 'budget_exceeded'].includes(record.state?.state)
        && record.state.updatedAt >= callStartedAt;
      if (!persistedNow) throw err;
      job = record.state;
    } else {
      out(opts, { configFile: file, job: record?.state ?? null, cancelled: true }, [
        `job ${jobId}: ${record?.state?.state ?? 'cancelled'}`,
        `steps: ${stepNames(record?.state?.completedSteps).join(' -> ') || '(none)'}`,
        `cancelled: ${err.message}`,
        `resume with: tmf train --config ${file} --job ${jobId} --resume-cancelled`,
      ]);
      return 130;
    }
  } finally {
    disarm();
  }
  const ok = job.state === 'succeeded';
  const cancelled = job.state === 'cancelled';
  out(opts, { configFile: file, job, artifacts }, [
    `job ${job.jobId}: ${job.state}`,
    `steps: ${stepNames(job.completedSteps).join(' -> ') || '(none)'}`,
    ...(ok ? [
      `base checkpoint: ${artifacts.baseCheckpoint}`,
      `${artifacts.adapterCheckpoint ? 'adapter' : 'tuned'} checkpoint: ${artifacts.adapterCheckpoint ?? artifacts.tunedCheckpoint}`,
      `training steps: ${artifacts.metrics?.steps ?? '?'}  parameter L2 delta: ${artifacts.metrics?.parameterL2Delta ?? '?'}`,
    ] : cancelled ? [
      `cancelled: ${job.error?.message ?? 'operator cancelled'}`,
      `resume with: tmf train --config ${file} --job ${job.jobId} --resume-cancelled`,
    ] : [`error: ${job.error?.message ?? 'see audit log'}`]),
  ]);
  // A cancelled job is not a failed check: 130 keeps it distinguishable from
  // the exit 1 that means "the job ran and did not succeed".
  if (cancelled) return 130;
  return ok ? 0 : 1;
}

async function cmdEvaluate(opts, baseDir) {
  const { file, config } = await loadConfig({ file: opts.config ?? null, baseDir });
  if (opts.background) {
    if (!opts.job) throw new UsageError('background evaluation requires --job <stable-id>');
    const receipt = await startBackgroundEvaluation({
      baseDir, configFile: file, jobId: opts.job, reportFile: opts.report ? path.resolve(baseDir, opts.report) : null, retry: opts.retry,
      maxNewTokens: opts.maxNewTokens ?? null,
    });
    out(opts, receipt, [`evaluation request ${receipt.requestId}: ${receipt.state}`, `status: tmf evaluate-status ${opts.job} ${receipt.requestId} --config ${file}`]);
    return receipt.state === 'failed' ? 1 : 0;
  }
  if (opts.retry) throw new UsageError('--retry requires --background');
  const jobId = opts.job ?? `train-${config.project}`;
  // Pass the checked destination through unchanged, including the implicit path.
  const reportFile = opts.report ? path.resolve(baseDir, opts.report)
    : path.join(assertJobIdConfined(config.runRootAbsolute, jobId), 'eval-report.json');
  const referenceOutputs = opts.referenceOutputs
    ? await readReferenceOutputs(path.resolve(baseDir, opts.referenceOutputs), reportFile)
    : undefined;
  const { artifacts, report } = await evaluate({
    config, baseDir, jobId, reportFile, referenceOutputs,
    maxNewTokens: opts.maxNewTokens ?? null,
  });
  const ok = report.verdict.status === 'passed';
  out(opts, { configFile: file, artifacts, report }, [
    `evaluation ${report.verdict.status}: ${report.verdict.summary}`,
    `holdout records: ${report.inputs?.splits?.holdout ?? '?'}  independent of train: ${report.independence?.ok === true ? 'yes' : 'no'}`,
    ...report.evidence.warnings.map(code => '  [WARN] ' + code),
    ...report.gates.results.map((g) => `  [${g.ok ? 'ok ' : 'FAIL'}] ${g.id}: ${gateLine(g)}`),
    `report: ${report.reportFile ?? '(not written)'}`,
  ]);
  return ok ? 0 : 1;
}

// Gate results carry `reason` only when they fail; a passing gate still needs a
// readable line, so restate the metric it cleared.
function gateLine(g) {
  if (g.reason) return g.reason;
  const comparator = { gte: '>=', lte: '<=', gt: '>', lt: '<' }[g.comparator] ?? g.comparator;
  if (g.actual === null || g.actual === undefined) return `${g.metric} not measurable (needs ${comparator} ${g.threshold})`;
  return `${g.metric}=${g.actual} meets ${comparator} ${g.threshold}`;
}

async function cmdExport(opts, baseDir) {
  const { file, config } = await loadConfig({ file: opts.config ?? null, baseDir });
  let bundle;
  let report;
  // --report pins the bundle to an existing report instead of re-evaluating,
  // so the exported lineage carries the digest that was actually reviewed.
  let evalReport = null;
  if (opts.report) {
    const reportFile = path.resolve(baseDir, opts.report);
    if (!(await exists(reportFile))) throw new UsageError(`eval report not found: ${reportFile}`);
    try {
      evalReport = await readJson(reportFile);
    } catch (err) {
      throw new UsageError(`eval report ${reportFile} is not valid JSON: ${err.message}`);
    }
    // null/false/0 would otherwise read as "no report" and re-evaluate.
    if (!evalReport || typeof evalReport !== 'object' || Array.isArray(evalReport)) {
      throw new UsageError(`eval report ${reportFile} must be a JSON object`);
    }
  }
  try {
    ({ bundle, report } = await exportModel({
      // Every CLI path is relative to the working directory (-C), like
      // --report above; the API would otherwise resolve these two against the
      // config file's directory.
      config, baseDir, jobId: opts.job ?? null, outDir: opts.out ? path.resolve(baseDir, opts.out) : null,
      version: opts.bundleVersion ?? null, evalReport, evaluateIfMissing: !evalReport,
      qualityReport: opts.qualityReport ? path.resolve(baseDir, opts.qualityReport) : null,
    }));
  } catch (err) {
    // A blocked export is an expected outcome, not a crash: report the reason
    // and the failed gates instead of a stack trace.
    if (err?.code !== 'EXPORT_BLOCKED') throw err;
    // ExportBlockedError carries the evaluation status and failed gate ids.
    const failed = Array.isArray(err.failed) ? err.failed : [];
    out(opts, { ok: false, code: err.code, reason: err.message, status: err.status ?? null, failedGates: failed }, [
      err.message,
      ...failed.map((id) => `  [FAIL] ${id}`),
    ]);
    return 1;
  }
  out(opts, { configFile: file, bundle, verdict: report.verdict }, [
    `exported ${bundle.manifest.name} ${bundle.manifest.version} (${bundle.manifest.kind})`,
    `bundle: ${bundle.outDir}`,
    `digest: ${bundle.bundleDigest}`,
    `files: ${bundle.files.length}  verify: sha256sum -c checksums.txt`,
  ]);
  return 0;
}

async function cmdStatus(opts, baseDir, rest) {
  const jobId = rest[0] ?? opts.job;
  if (!jobId) throw new UsageError('usage: tmf status <jobId>');
  const { config } = await loadConfig({ file: opts.config ?? null, baseDir });
  const report = await status({ config, baseDir, jobId });
  if (!report.found) {
    out(opts, report, [`job ${jobId}: not found`]);
    return 1;
  }
  out(opts, report, [
    `job ${jobId}: ${report.state.state} (attempt ${report.state.attempt ?? 1})`,
    `steps: ${stepNames(report.state.completedSteps).join(' -> ') || '(none)'}`,
    `audit events: ${report.auditCount}`,
    ...report.audit.map((e) => `  ${e.ts ?? ''} ${e.event}`),
  ]);
  return 0;
}

async function cmdBackgroundStatus(opts, baseDir, rest, kind) {
  const [jobId, requestId] = rest;
  if (!jobId || !requestId) throw new UsageError(`usage: tmf ${kind}-status <jobId> <requestId>`);
  const receipt = kind === 'train'
    ? await backgroundTrainingStatus({ baseDir, configFile: opts.config ?? null, jobId, requestId })
    : await backgroundEvaluationStatus({ baseDir, configFile: opts.config ?? null, jobId, requestId });
  out(opts, receipt, [`${kind} request ${requestId}: ${receipt.state}`, `status: ${receipt.statusFile}`, ...(receipt.logFile ? [`log: ${receipt.logFile}`] : [])]);
  return ['failed', 'interrupted'].includes(receipt.state) ? 1 : 0;
}

async function cmdTrainCancel(opts, baseDir, rest) {
  const [jobId, requestId] = rest;
  if (!jobId || !requestId) throw new UsageError('usage: tmf train-cancel <jobId> <requestId>');
  const receipt = await cancelBackgroundTraining({ baseDir, configFile: opts.config ?? null, jobId, requestId });
  out(opts, receipt, [`training request ${requestId}: ${receipt.state}`]);
  return 0;
}

async function cmdCampaign(opts, baseDir, rest) {
  const action = rest[0];
  if (!['run', 'start', 'status', 'cancel'].includes(action)) {
    throw new UsageError('usage: tmf campaign <run|start|status|cancel> --plan <file>');
  }
  if (!opts.plan) throw new UsageError('campaign commands require --plan <file>');
  const planFile = path.resolve(baseDir, opts.plan);
  if (action === 'start') {
    const receipt = await startCampaign({ planFile, resumeCancelled: opts.resumeCancelled });
    out(opts, receipt, [`campaign ${receipt.campaignId}: ${receipt.state}`, `request: ${receipt.requestId}`]);
    return ['failed', 'budget_exceeded'].includes(receipt.state) ? 1 : 0;
  }
  if (action === 'status') {
    const receipt = await backgroundCampaignStatus({ planFile });
    out(opts, receipt, [`campaign ${receipt.campaignId}: ${receipt.state}`,
      ...(receipt.decision ? [`decision: ${receipt.decision.status}`] : [])]);
    return ['failed', 'budget_exceeded', 'interrupted'].includes(receipt.state) ? 1 : 0;
  }
  if (action === 'cancel') {
    const receipt = await cancelCampaign({ planFile });
    out(opts, receipt, [`campaign ${receipt.campaignId}: ${receipt.cancelRequested ? 'cancel requested' : receipt.state}`]);
    return 0;
  }
  const controller = new AbortController();
  const disarm = installCancelHandlers(controller);
  try {
    const state = await runCampaign({ planFile, signal: controller.signal, resumeCancelled: opts.resumeCancelled });
    out(opts, state, [`campaign ${state.jobId}: ${state.state}`,
      ...(state.result ? [`decision: ${state.result.status}`, `trials: ${state.result.trials.length}`] : [])]);
    // A replayed campaign comes back with its terminal state and no result:
    // only a succeeded run with a passing candidate is success.
    if (state.state === 'cancelled') return 130;
    if (state.state !== 'succeeded') return 1;
    return state.result?.status === 'no_candidate_passed' ? 1 : 0;
  } catch (err) {
    if (err?.code !== 'JOB_CANCELLED') throw err;
    out(opts, { state: 'cancelled', message: err.message }, ['campaign cancelled; use --resume-cancelled to continue']);
    return 130;
  } finally { disarm(); }
}

async function main(argv) {
  let opts;
  try {
    opts = parseArgs(argv);
  } catch (err) {
    console.error(err.message);
    console.error(USAGE);
    return 2;
  }
  // `-h/--help` and `-v/--version` short-circuit before dispatch so that
  // `tmf init --help` prints usage instead of actually writing files.
  if (opts.help) { console.log(USAGE); return 0; }
  if (opts.version) { console.log(VERSION); return 0; }
  const [command = 'help', ...rest] = opts._;
  if (opts.referenceOutputs !== undefined && (!['evaluate', 'eval'].includes(command) || opts.background || !opts.referenceOutputs)) {
    throw new UsageError('--reference-outputs requires a foreground evaluation');
  }
  if (opts.maxNewTokens !== undefined && command !== 'evaluate' && command !== 'eval') {
    throw new UsageError(`--max-new-tokens only applies to tmf evaluate, not tmf ${command}`);
  }
  const baseDir = path.resolve(opts.cwd ?? process.cwd());
  switch (command) {
    case 'help': console.log(USAGE); return 0;
    case 'version': console.log(VERSION); return 0;
    case 'doctor': return cmdDoctor(opts, baseDir);
    case 'init': return cmdInit(opts, baseDir);
    case 'config': return cmdConfig(opts, baseDir, rest);
    case 'backends': return cmdBackends(opts);
    case 'synth': return cmdSynth(opts, baseDir);
    case 'train': return cmdTrain(opts, baseDir);
    case 'evaluate': case 'eval': return cmdEvaluate(opts, baseDir);
    case 'train-status': return cmdBackgroundStatus(opts, baseDir, rest, 'train');
    case 'evaluate-status': return cmdBackgroundStatus(opts, baseDir, rest, 'evaluate');
    case 'train-cancel': return cmdTrainCancel(opts, baseDir, rest);
    case 'campaign': return cmdCampaign(opts, baseDir, rest);
    case 'export': return cmdExport(opts, baseDir);
    case 'status': return cmdStatus(opts, baseDir, rest);
    default:
      console.error(`unknown command: ${command}`);
      console.error(USAGE);
      return 2;
  }
}

main(process.argv.slice(2)).then((code) => process.exit(code), (err) => {
  // A usage error raised inside a command (missing argument, missing file) is
  // still a usage error: exit 2 with the message, not 1 with a stack trace.
  if (err instanceof UsageError) {
    console.error(err.message);
    console.error(USAGE);
    process.exit(2);
  }
  // Expected refusals get a clean message (JSON under --json) and a stable
  // exit code instead of a stack trace: reusing a job id or exporting into a
  // foreign directory is a usage problem (2); a job held by another runner is
  // an operational one (1).
  const KNOWN = {
    JOB_EXISTS: 2, JOB_INPUT_CHANGED: 2, EXPORT_TARGET_NOT_EMPTY: 2, JOB_TERMINAL: 2, REPORT_INVALID: 2, JOB_ID_INVALID: 2, INVALID_ARGUMENT: 2,
    JOB_LOCKED: 1, JOB_NOT_FOUND: 1, JOB_NOT_SUCCEEDED: 1, SPLIT_CHANGED: 1, CHECKPOINT_CHANGED: 1,
  };
  if (Object.hasOwn(KNOWN, err?.code ?? '')) {
    if (process.argv.includes('--json')) console.log(JSON.stringify({ ok: false, code: err.code, message: err.message }));
    else console.error(err.message);
    process.exit(KNOWN[err.code]);
  }
  if (err instanceof ConfigError) {
    console.error(err.message);
    console.error(formatConfigErrors(err.errors));
    process.exit(1);
  }
  console.error(err?.stack ?? String(err));
  process.exit(1);
});
