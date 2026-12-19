// Second trainer backend: Hugging Face transformers + PEFT via a local Python
// process.
//
// This backend exists to keep the registry interface honest. It is implemented
// against the same contract as the builtin trainer, discovers its dependencies
// at runtime, and reports precisely what is missing when they are absent. It
// never falls back to the builtin trainer and never fabricates metrics: if the
// environment cannot run it, `probe()` says so and callers record the
// capability as unverified rather than claiming a result.
//
// Execution goes through `hf_peft_runner.py`, a checked-in program, so the code
// that actually trains is reviewable rather than assembled from strings at call
// time. `renderTrainingScript()` is retained and now emits the exact spec and
// command line that will be executed.
//
// This is a local-execution backend only. It does not download models and does
// not call a hosted API, so it stays inside the project's "no paid training,
// no external data egress" constraints. A caller must point `modelId` at a
// model already present on local disk; the runner sets HF offline mode so a
// missing local model fails instead of silently fetching one.

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import crypto from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeFileAtomic, ensureDir, readJson } from '../../core/fsx.mjs';
import { sha256File, sha256Json } from '../../core/hash.mjs';
import { resolveStepBudget } from './builtin-js.mjs';
import { bundledWeightDir } from '../../core/weights.mjs';

// `datasets` and `accelerate` are imported by the training path, so a probe
// that omitted them would report "available" for an environment that cannot
// train. They are part of the required set.
export const REQUIRED_PYTHON_PACKAGES = ['torch', 'transformers', 'peft', 'datasets', 'accelerate'];
// Shared by checkpoint recovery and campaign scoring. Bump when the
// supervised token span changes in hf_peft_runner.py.
export const HF_LABEL_ENCODING = 2;

const RUNNER = path.join(path.dirname(fileURLToPath(import.meta.url)), 'hf_peft_runner.py');
const RESULT_PREFIX = '__TMF_RESULT__';

// Defaults kept small on purpose: this backend is expected to run on a CPU box
// next to the rest of the toolchain, not on a training cluster.
// This is a virtual-address-space cap, not resident RAM. Importing CUDA-enabled
// PyTorch can reserve more than 4 GiB of address space before model loading;
// keep the explicit caller override for tighter bounded jobs.
const DEFAULT_LIMITS = { maxMemoryMb: 65536, threads: 1, maxSeqLen: 128 };

function pythonBin() {
  return process.env.TMF_PYTHON || 'python3';
}

// Environment for a Python worker. Empty and relative PYTHONPATH entries
// resolve against the working directory, so Python would import from it at
// startup (sitecustomize.py runs before any script code): only absolute
// entries are kept. TMF_PARENT_PID arms the worker's parent-death guard.
function workerEnv() {
  const env = { ...process.env, TMF_PARENT_PID: String(process.pid) };
  if (env.PYTHONPATH !== undefined) {
    const kept = env.PYTHONPATH.split(path.delimiter).filter((entry) => entry && path.isAbsolute(entry));
    if (kept.length) env.PYTHONPATH = kept.join(path.delimiter); else delete env.PYTHONPATH;
  }
  return env;
}

function runPython(args, { timeoutMs = 600000, cwd, signal } = {}) {
  return new Promise((resolve) => {
    let child;
    try {
      // TMF_PARENT_PID lets the worker stop when this process dies, even if
      // it died before the worker could arm its own guard.
      child = spawn(pythonBin(), args, {
        cwd, stdio: ['ignore', 'pipe', 'pipe'], env: workerEnv(),
      });
    } catch (err) {
      resolve({ code: -1, stdout: '', stderr: err.message, spawnFailed: true });
      return;
    }
    let stdout = '';
    let stderr = '';
    let cancelled = false;
    let timedOut = false;
    // A null timeout means no wall-clock kill: a caller that set no time
    // budget must not be killed by a hidden default.
    const timer = timeoutMs == null ? null : setTimeout(() => {
      timedOut = true;
      child.kill('SIGKILL');
      stderr += `\ntimed out after ${timeoutMs}ms`;
    }, timeoutMs);
    // Cancellation is a SIGKILL of the worker process, not a request the
    // worker may ignore: the kernel tears it down. In-flight work is lost,
    // which is why the only recoverable state is the last written checkpoint.
    const onAbort = () => {
      cancelled = true;
      child.kill('SIGKILL');
    };
    if (signal) {
      if (signal.aborted) onAbort();
      else signal.addEventListener('abort', onAbort, { once: true });
    }
    child.stdout.on('data', (c) => { stdout += c; });
    child.stderr.on('data', (c) => { stderr += c; });
    child.on('error', (err) => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      resolve({ code: -1, stdout, stderr: `${stderr}${err.message}`, spawnFailed: true });
    });
    child.on('close', (code, closeSignal) => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      resolve({ code, signal: closeSignal, stdout, stderr, cancelled, timedOut });
    });
  });
}

// Run with python -c, which puts the working directory first on sys.path (an
// empty PYTHONPATH entry adds it again as an absolute path): drop it before any
// other import, or a json.py/torch.py in the directory the CLI was started
// from would be imported (and executed) by the probe.
const PROBE_SCRIPT = `
import os, sys
_cwd = os.getcwd()
sys.path = [p for p in sys.path if p not in ('', '.') and os.path.abspath(p) != _cwd]
import json, importlib
report = {}
for name in ${JSON.stringify(REQUIRED_PYTHON_PACKAGES)}:
    try:
        mod = importlib.import_module(name)
        report[name] = getattr(mod, "__version__", "unknown")
    except Exception as exc:
        report[name] = None
try:
    import torch
    report["_devices"] = ["cuda" if torch.cuda.is_available() else "cpu"]
except Exception:
    report["_devices"] = []
print(json.dumps(report))
`;

function unavailable(method, probe) {
  const err = new Error(
    `hf-peft backend cannot ${method}: ${probe?.reason ?? 'environment not available'}. `
    + 'Install the missing packages locally, or run with backend "builtin-js".',
  );
  err.code = 'BACKEND_UNAVAILABLE';
  err.backendProbe = probe;
  return err;
}

// Reads the worker's single result line. Every failure is coded: an uncoded
// SyntaxError reached callers as an operational crash (a campaign then failed
// as a whole instead of recording the trial).
export function parseResult(result, op) {
  const line = String(result.stdout ?? '').split('\n').reverse().find((l) => l.startsWith(RESULT_PREFIX));
  const tail = (result.stderr || '').trim().slice(-400);
  if (!line) {
    const err = new Error(`hf-peft ${op} produced no result line; last stderr: ${tail}`);
    err.code = 'BACKEND_BAD_RESULT';
    throw err;
  }
  let payload;
  try {
    payload = JSON.parse(line.slice(RESULT_PREFIX.length).trim());
  } catch (cause) {
    const err = new Error(`hf-peft ${op} printed an unparsable result line (${cause.message}); last stderr: ${tail}`);
    err.code = 'BACKEND_BAD_RESULT';
    throw err;
  }
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    const err = new Error(`hf-peft ${op} printed a result that is not a JSON object`);
    err.code = 'BACKEND_BAD_RESULT';
    throw err;
  }
  if (op === 'train' && payload.checkpointError) {
    throw Object.assign(new Error(`hf-peft invalid checkpoint: ${payload.checkpointError}`),
      { code: 'BACKEND_BAD_CHECKPOINT' });
  }
  // The worker reports NaN/Infinity as null plus their paths (strict JSON).
  // A non-finite loss or parameter displacement means training diverged:
  // the result is not a model, and the caller gets a coded failure it can
  // record as that run's outcome.
  if (Array.isArray(payload.nonFinite) && payload.nonFinite.length > 0) {
    const what = op === 'train' ? 'training diverged' : `${op} produced non-finite values`;
    const err = new Error(`hf-peft ${what} (non-finite ${payload.nonFinite.slice(0, 5).join(', ')}`
      + `${payload.nonFinite.length > 5 ? ', ...' : ''}); lower the learning rate or check the data`);
    err.code = 'BACKEND_NONFINITE';
    err.nonFinite = payload.nonFinite;
    throw err;
  }
  return payload;
}

// hf-peft trains this many steps when neither trainBudget.maxSteps nor
// hyper.steps is set; a CPU-sized default, unlike the builtin backend's.
const DEFAULT_HF_MAX_STEPS = 20;

// torch seeds are integers, while the job seed is a string label: derive a
// stable 31-bit integer from it so that changing the job seed changes the run.
export function numericSeed(value) {
  if (Number.isInteger(value) && value >= 0) return value;
  if (value === null || value === undefined) return 1;
  return crypto.createHash('sha256').update(String(value)).digest().readUInt32BE(0) & 0x7fffffff;
}

function trainSpec({ handle, examplesFile, hyper = {}, budget = {}, outDir, mode, resumeFrom = null, seed = null, attemptId = null }) {
  const limits = limitsFrom(budget, { ...hyper, maxSeqLen: handle?.modelConfig?.maxSeqLen ?? hyper.maxSeqLen });
  const steps = resolveStepBudget({ budget, hyper });
  return {
    op: 'train',
    modelId: handle?.modelId ?? 'MODEL_ID',
    adapterDir: handle?.adapterDir ?? null,
    mode: mode ?? handle?.mode ?? 'lora',
    hf: handle?.modelConfig?.hf ?? {},
    examplesFile,
    outDir,
    resumeFrom,
    // Ties train-progress.json to this attempt, so a job only charges tokens
    // an attempt really committed (never a stale sidecar of an earlier one).
    attemptId,
    batchSize: hyper.batchSize ?? 2,
    lr: hyper.lr ?? 1e-3,
    // An explicit hyper.seed wins; otherwise the job seed is honoured.
    seed: hyper.seed ?? numericSeed(seed),
    lora: hyper.lora ?? { rank: 8, alpha: 16, targets: ['q_proj', 'v_proj'] },
    // The optimizer knobs a campaign may vary (docs/campaign.md). Only keys
    // that are set are added: the run binding hashes the spec, so an added
    // undefined key would orphan the checkpoints of existing configs.
    ...Object.fromEntries(['weightDecay', 'clipNorm', 'warmupRatio', 'minLrRatio']
      .filter((key) => hyper[key] !== undefined && hyper[key] !== null).map((key) => [key, hyper[key]])),
    budget: {
      maxSteps: steps.source === 'default' ? DEFAULT_HF_MAX_STEPS : steps.maxSteps,
      stepBudgetSource: steps.source === 'default' ? 'hf-peft-default' : steps.source,
      // Soft cap: stop gracefully before a batch that would cross it.
      maxTokens: budget.maxTokens ?? null,
      // Hard cap (e.g. the job's remaining token budget): fail rather than cross it.
      hardMaxTokens: budget.hardMaxTokens ?? null,
      maxSeconds: budget.maxSeconds ?? null,
      // Hard wall-clock cap (the job's remaining budget): stop at a step
      // boundary, keep a checkpoint, and fail as budget exceeded.
      hardMaxSeconds: budget.hardMaxSeconds ?? null,
      // The same cap as an absolute epoch deadline, fixed before the worker
      // starts: process start and the torch imports count against it.
      // Callers (the training job) fix it before probing the backend; a
      // direct caller without one gets it from the moment the spec is built.
      hardDeadlineAt: budget.hardDeadlineAt ?? (budget.hardMaxSeconds == null ? null : Date.now() / 1000 + budget.hardMaxSeconds),
      checkpointEvery: budget.checkpointEvery ?? 0,
    },
    ...limits,
  };
}

// Classifies a failed worker exit. The timeout kills the worker with SIGKILL
// too, so it is checked before the signal; otherwise every timeout would read
// as a resource limit.
export function failureCode(result, stderr = '', memoryBound = false) {
  if (/TMF_TRAIN_TOKEN_BUDGET_EXCEEDED/.test(stderr)) return 'BACKEND_TOKEN_BUDGET';
  if (/TMF_TRAIN_TIME_BUDGET_EXCEEDED/.test(stderr)) return 'BACKEND_TIME_BUDGET';
  if (result.timedOut) return 'BACKEND_TIMEOUT';
  if (memoryBound) return 'BACKEND_MEMORY_LIMIT';
  if (result.signal === 'SIGKILL') return 'BACKEND_RESOURCE_LIMIT';
  return 'BACKEND_FAILED';
}

// A kill timer derived from the job's remaining wall clock (hardMaxSeconds)
// firing is the job budget running out, not a backend timeout.
export function timeoutCodeFor(code, budget = {}) {
  const hardIsBinding = budget.hardMaxSeconds != null && (budget.maxSeconds == null || budget.hardMaxSeconds <= budget.maxSeconds);
  return code === 'BACKEND_TIMEOUT' && hardIsBinding ? 'BACKEND_TIME_BUDGET' : code;
}

// Wall-clock kill for a training worker: none unless a time budget was set,
// plus a grace period for the cooperative in-worker stop and adapter save.
export function trainTimeoutMs(budget = {}, nowSeconds = Date.now() / 1000) {
  // The hard limit is measured to its absolute deadline when there is one:
  // time already spent before the worker starts is not given back.
  const hard = budget.hardDeadlineAt != null ? Math.max(0, budget.hardDeadlineAt - nowSeconds) : budget.hardMaxSeconds;
  const limits = [budget.maxSeconds, hard].filter((value) => value != null);
  return limits.length === 0 ? null : (Math.min(...limits) + 120) * 1000;
}

const BINDING_FILE = 'run-binding.json';

// Identity of a training run: everything that shapes the weights, plus the
// content of the examples. A checkpoint is only resumed by the run it belongs
// to, so a different run sharing an outDir cannot continue foreign weights.
export async function runBinding(spec) {
  return (await scheduleBindings(spec)).binding;
}

// Hash the dataset once, including when checking an earlier schedule.
async function scheduleBindings(spec) {
  // Stop conditions (token caps, wall clock, checkpoint cadence), resource
  // bounds (memory, CPU seconds, threads) and per-attempt ids do not change
  // the training trajectory, and a resume may legitimately change them; only
  // what shapes the weights (incl. maxSteps, which drives the LR schedule) binds.
  const {
    outDir, resumeFrom, examplesFile, op, attemptId, maxMemoryMb, maxCpuSeconds, threads,
    budget = {}, ...shape
  } = spec;
  const { maxTokens, hardMaxTokens, maxSeconds, hardMaxSeconds, hardDeadlineAt, checkpointEvery, stepBudgetSource, ...trajectory } = budget;
  // labelEncoding: the runner's prompt/completion label masking. v2 supervises
  // the whole completion when the prompt ends in whitespace; a checkpoint
  // trained with the old masking is moved aside, not continued.
  const recipe = { format: 'tmf-hf-run-binding-v1', labelEncoding: HF_LABEL_ENCODING, ...shape,
    examplesSha256: await sha256File(examplesFile) };
  function forSteps(maxSteps) {
    const schedule = { ...trajectory, maxSteps };
    const binding = sha256Json({ ...recipe, budget: schedule });
    // The source is diagnostic only. Accept old digests with the exact same
    // recipe and effective step count, including the former 20-step default.
    const sources = ['trainBudget.maxSteps', 'hyper.steps'];
    if (maxSteps === DEFAULT_HF_MAX_STEPS) sources.push('hf-peft-default');
    const matches = (recorded) => recorded === binding || sources.some((source) =>
      recorded === sha256Json({ ...recipe, budget: { ...schedule, stepBudgetSource: source } }));
    return { binding, matches };
  }
  return { ...forSteps(trajectory.maxSteps), forSteps };
}

function jsonObjectReadable(file) {
  try {
    const value = JSON.parse(fs.readFileSync(file, 'utf8'));
    return Boolean(value) && typeof value === 'object' && !Array.isArray(value) ? value : null;
  } catch {
    return null;
  }
}

// Must match CHECKPOINT_TOKENS_FILE in hf_peft_runner.py.
const CHECKPOINT_TOKENS_FILE = 'tmf_tokens.json';

// A checkpoint is complete only when both the Trainer's state and the
// runner's cumulative token record are readable. The Trainer writes
// trainer_state.json before the on_save callback writes tmf_tokens.json, so a
// kill in between leaves a checkpoint whose tokens are unknown; resuming it
// would restart the per-run token count from zero and overrun maxTokens.
function checkpointComplete(dir, state = jsonObjectReadable(path.join(dir, 'trainer_state.json'))) {
  if (!Number.isSafeInteger(state?.global_step) || state.global_step < 0
      || path.basename(dir) !== `checkpoint-${state.global_step}`) return false;
  const tokens = jsonObjectReadable(path.join(dir, CHECKPOINT_TOKENS_FILE));
  return Boolean(tokens) && [tokens.input, tokens.supervised].every((n) => Number.isSafeInteger(n) && n >= 0)
    && tokens.supervised <= tokens.input
    && (tokens.globalStep === undefined || tokens.globalStep === state.global_step);
}

// An explicit path selects a step, not a different dataset or label encoding.
// Check the source directory before touching the destination's binding.
function explicitCheckpoint(resume, spec, schedule) {
  const dir = path.resolve(resume);
  const state = jsonObjectReadable(path.join(dir, 'trainer_state.json'));
  const source = jsonObjectReadable(path.join(path.dirname(dir), BINDING_FILE));
  if (!checkpointComplete(dir, state) || !fs.lstatSync(dir).isDirectory() || state.global_step > spec.budget.maxSteps) {
    throw Object.assign(new Error(`incomplete or invalid hf-peft checkpoint: ${dir}`), { code: 'BACKEND_BAD_CHECKPOINT' });
  }
  if (schedule.matches(source?.binding) && (state.max_steps == null || state.max_steps === spec.budget.maxSteps)) {
    return { dir, step: state.global_step };
  }
  // The backend API also supports explicitly extending a finished run.
  // Reconstruct its original schedule and require the entire old digest.
  const steps = state.max_steps;
  if (Number.isSafeInteger(steps) && steps > 0 && steps === state.global_step && steps < spec.budget.maxSteps) {
    const original = schedule.forSteps(steps);
    if (original.matches(source?.binding)) return { dir, step: steps, extendFrom: original.binding };
  }
  throw Object.assign(new Error(`hf-peft checkpoint does not match this run or label encoding: ${dir}`),
    { code: 'JOB_INPUT_CHANGED' });
}

// An extension has a different LR schedule from both its source and a
// from-scratch run with the larger budget. Never relabel either directory.
// Repeating the same extension picks up its own committed steps.
export async function prepareTrainingRun(spec, expectedBinding) {
  let { outDir } = spec;
  // The binding-only helper can select an automatic checkpoint without a spec.
  const schedule = spec.examplesFile ? await scheduleBindings(spec)
    : { binding: expectedBinding, matches: (value) => value === expectedBinding };
  const { binding } = schedule;
  if (!binding || (spec.resumeFrom && !spec.examplesFile) || (expectedBinding && !schedule.matches(expectedBinding))) {
    throw Object.assign(new Error('hf-peft training inputs changed before resume'), { code: 'JOB_INPUT_CHANGED' });
  }
  const selected = spec.resumeFrom ? explicitCheckpoint(spec.resumeFrom, spec, schedule) : null;
  if (selected) {
    const parent = path.dirname(selected.dir);
    // An explicit step inside an extension belongs to that extension, even
    // when the caller passes the original output root again.
    if (!selected.extendFrom && path.dirname(parent) === path.resolve(outDir)
        && /^(extension|resume)-[a-f0-9]{24}$/.test(path.basename(parent))) outDir = parent;
    // A rewind or import must not overwrite later steps or claim the
    // destination's checkpoints before the worker validates the source.
    const isolate = selected.extendFrom || parent !== path.resolve(outDir)
      || fs.readdirSync(parent).some((name) => /^checkpoint-\d+$/.test(name) && Number(name.slice(11)) > selected.step);
    if (isolate) {
      const key = sha256Json({ source: selected.dir, from: selected.extendFrom ?? binding, to: binding });
      outDir = path.join(outDir, `${selected.extendFrom ? 'extension' : 'resume'}-${key.slice(0, 24)}`);
    }
    if (fs.existsSync(outDir) && !fs.lstatSync(outDir).isDirectory()) {
      throw Object.assign(new Error(`invalid hf-peft output directory: ${outDir}`), { code: 'BACKEND_BAD_CHECKPOINT' });
    }
  }
  await ensureDir(outDir);
  const bindingFile = path.join(outDir, BINDING_FILE);
  const recorded = jsonObjectReadable(bindingFile)?.binding;
  const checkpoints = fs.readdirSync(outDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && /^checkpoint-\d+$/.test(entry.name))
    .map((entry) => ({ step: Number(entry.name.slice('checkpoint-'.length)), name: entry.name, path: path.join(outDir, entry.name) }))
    .sort((a, b) => b.step - a.step);
  if (!schedule.matches(recorded)) {
    if (checkpoints.length > 0) {
      const stale = path.join(outDir, `stale-checkpoints-${Date.now()}`);
      await ensureDir(stale);
      for (const checkpoint of checkpoints) fs.renameSync(checkpoint.path, path.join(stale, checkpoint.name));
    }
    await writeFileAtomic(bindingFile, `${JSON.stringify({ binding })}\n`);
    return { outDir, resumeFrom: selected?.dir ?? null };
  }
  if (selected && !selected.extendFrom) return { outDir, resumeFrom: selected.dir };
  // A kill while a checkpoint is written can leave trainer_state.json
  // truncated or tmf_tokens.json missing; such a checkpoint is skipped in
  // favour of the previous one (its steps are replayed).
  const latest = checkpoints.find((checkpoint) => {
    const state = jsonObjectReadable(path.join(checkpoint.path, 'trainer_state.json'));
    return (!selected || checkpoint.step > selected.step) && checkpointComplete(checkpoint.path, state) && (spec.budget == null ||
      (checkpoint.step <= spec.budget.maxSteps && (state.max_steps == null || state.max_steps === spec.budget.maxSteps)));
  });
  return { outDir, resumeFrom: latest?.path ?? selected?.dir ?? null };
}

export async function bindResumeCheckpoint(outDir, binding, spec = {}) {
  return (await prepareTrainingRun({ ...spec, outDir }, binding)).resumeFrom;
}

// Scratch space for one evaluate/generate call. A caller-supplied outDir is
// used as is; otherwise every call gets its own directory, because a shared
// fixed path let two overlapping evaluations (two tools in one Gateway, two
// CLIs in one directory) read each other's spec, model and prompts. The
// private directory is always removed; a failure carries the worker's stderr.
async function scratchDir(outDir, op) {
  if (outDir) {
    await ensureDir(outDir);
    return { dir: outDir, done: async () => {} };
  }
  const dir = await mkdtemp(path.join(os.tmpdir(), `tmf-hf-peft-${op}-`));
  return { dir, done: () => rm(dir, { recursive: true, force: true }) };
}


async function writeSpec(spec, { outDir, op }) {
  await ensureDir(outDir);
  const file = path.join(outDir, `hf-peft-${op}-spec.json`);
  await writeFileAtomic(file, `${JSON.stringify(spec, null, 2)}\n`);
  return file;
}

function limitsFrom(budget = {}, overrides = {}) {
  const envMemory = process.env.TMF_HF_MAX_MEMORY_MB;
  if (envMemory !== undefined && (!Number.isInteger(Number(envMemory)) || Number(envMemory) <= 0)) {
    throw new Error('TMF_HF_MAX_MEMORY_MB must be a positive integer');
  }
  return {
    maxMemoryMb: overrides.maxMemoryMb ?? budget.maxMemoryMb ?? (envMemory ? Number(envMemory) : DEFAULT_LIMITS.maxMemoryMb),
    maxCpuSeconds: overrides.maxCpuSeconds ?? budget.maxCpuSeconds ?? null,
    threads: overrides.threads ?? budget.threads ?? DEFAULT_LIMITS.threads,
    maxSeqLen: overrides.maxSeqLen ?? DEFAULT_LIMITS.maxSeqLen,
  };
}

async function runOp(op, spec, { outDir, timeoutMs, signal }) {
  const specFile = await writeSpec({ op, ...spec }, { outDir, op });
  const result = await runPython([RUNNER, specFile], { timeoutMs, signal });
  if (result.cancelled) {
    const err = new Error(`hf-peft ${op} was cancelled (worker killed with SIGKILL)`);
    err.code = 'BACKEND_CANCELLED';
    err.specFile = specFile;
    throw err;
  }
  if (result.code !== 0) {
    // RLIMIT_AS surfaces as a MemoryError / allocation failure inside the
    // worker; RLIMIT_CPU kills it with SIGKILL. Both are reported as the
    // resource failure they are instead of a generic crash.
    const stderr = (result.stderr || '').trim();
    // A too-small RLIMIT_AS can bite before training starts: the framework's
    // own shared objects fail to mmap. That is still the memory bound doing
    // its job, so it is classified as one rather than as a generic crash.
    const memoryBound = /MemoryError|Cannot allocate memory|bad_alloc|DefaultCPUAllocator|failed to map segment|Cannot mmap|OutOfMemoryError/i.test(stderr);
    const err = new Error(
      `hf-peft ${op} failed (exit ${result.code}${result.signal ? `, signal ${result.signal}` : ''})`
      + `${memoryBound ? ' due to the configured memory limit' : ''}: ${stderr.slice(-500)}`,
    );
    err.code = failureCode(result, stderr, memoryBound);
    err.specFile = specFile;
    err.stderrTail = stderr.slice(-500);
    throw err;
  }
  return { payload: parseResult(result, op), specFile, stderr: result.stderr };
}

// Weight/config files a HF model or PEFT adapter directory is made of. Other
// files (trainer state, logs, tokenizer caches) are deliberately excluded: they
// move between runs that produce identical weights.
const FINGERPRINT_EXTENSIONS = ['.safetensors', '.bin', '.pt', '.json', '.model'];
const FINGERPRINT_MAX_DEPTH = 3;

function digestWeightDir(dir, depth = 0) {
  const out = [];
  let entries;
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    // A missing directory is a real state (a base-only handle), not an error:
    // it contributes nothing, and the modelId still distinguishes the handle.
    return out;
  }
  for (const entry of entries.sort((a, b) => (a.name < b.name ? -1 : 1))) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (depth >= FINGERPRINT_MAX_DEPTH) continue;
      for (const nested of digestWeightDir(full, depth + 1)) out.push(`${entry.name}/${nested}`);
      continue;
    }
    if (!entry.isFile()) continue;
    if (!FINGERPRINT_EXTENSIONS.includes(path.extname(entry.name))) continue;
    const { size, sha256 } = hashFileChunked(full);
    out.push(`${entry.name}:${size}:${sha256}`);
  }
  return out;
}

// Synchronous, bounded-memory file digest. fs.readFileSync refuses files over
// 2 GiB (ERR_FS_FILE_TOO_LARGE), and a full-finetune of a ~1B+ parameter model
// is saved as one shard larger than that. The digest equals sha256 of the
// whole content, so fingerprints of files that fit in one read are unchanged.
const HASH_CHUNK_BYTES = 4 * 1024 * 1024;
function hashFileChunked(file) {
  const hash = crypto.createHash('sha256');
  const buf = Buffer.allocUnsafe(HASH_CHUNK_BYTES);
  const fd = fs.openSync(file, 'r');
  let size = 0;
  try {
    for (;;) {
      const n = fs.readSync(fd, buf, 0, buf.length, null);
      if (n === 0) break;
      hash.update(n === buf.length ? buf : buf.subarray(0, n));
      size += n;
    }
  } finally {
    fs.closeSync(fd);
  }
  return { size, sha256: hash.digest('hex') };
}

const backend = {
  id: 'hf-peft',

  capabilities: {
    modes: ['lora', 'full-finetune'],
    // The tokenizer belongs to the model, not to the job: ids are produced by
    // the HF tokenizer inside the Python worker. A job-built JS vocabulary
    // would produce ids the model's embedding table cannot interpret, so the
    // job must not encode for this backend. See prepareDataset().
    ownsTokenizer: true,
    frameworks: ['torch', 'transformers', 'peft', 'datasets'],
    devices: ['cpu', 'cuda'],
    // Resume restarts from the last Trainer checkpoint directory written under
    // the run's output dir, which is step-granular only at `checkpointEvery`
    // boundaries. Steps after the last checkpoint are replayed, not recovered.
    supportsResume: true,
    resumeGranularity: 'checkpoint-step',
    // Cancel kills the worker process. It is forced at the process level, but
    // it is not a graceful mid-step save: only already-written checkpoints
    // survive.
    supportsCancel: true,
    cancelSemantics: 'sigkill-worker',
    // Hard, kernel-enforced per-process bounds. This is a bound on the worker
    // process, not a security sandbox: it does not isolate the filesystem or
    // network.
    resourceBounds: ['max-steps', 'max-seconds', 'max-memory-mb', 'max-cpu-seconds', 'threads'],
    isolation: 'process-rlimit',
    precision: 'float32,bfloat16,nf4',
    requiresLocalModelCache: true,
  },

  async probe() {
    // Run inline: a read-only check (doctor, backends) must not create files in
    // whatever directory it was started from.
    const result = await runPython(['-c', PROBE_SCRIPT], { timeoutMs: 120000 });
    if (result.spawnFailed || result.code !== 0) {
      return {
        available: false,
        reason: `python interpreter unusable (${(result.stderr || '').trim().split('\n').slice(-1)[0] || `exit ${result.code}`})`,
        details: { python: pythonBin() },
      };
    }
    let report;
    try {
      report = JSON.parse(result.stdout.trim().split('\n').slice(-1)[0]);
    } catch {
      return { available: false, reason: 'probe output was not valid json', details: { stdout: result.stdout.slice(0, 200) } };
    }
    const missing = REQUIRED_PYTHON_PACKAGES.filter((name) => !report[name]);
    if (missing.length > 0) {
      return {
        available: false,
        reason: `missing python packages: ${missing.join(', ')}`,
        details: { versions: report, missing, installHint: `pip install ${missing.join(' ')}` },
      };
    }
    return {
      available: true,
      reason: 'torch, transformers, peft, datasets and accelerate are importable',
      details: { versions: report, devices: report._devices, runner: RUNNER },
    };
  },

  // modelId may arrive either directly (direct backend callers) or inside
  // modelConfig (the training job passes one modelConfig through to whichever
  // backend is selected), so both spellings are accepted under one contract.
  async createModel({ modelId, outDir, modelConfig = {} } = {}) {
    const probe = await backend.probe();
    if (!probe.available) throw unavailable('create a model', probe);
    const resolvedId = modelId ?? modelConfig.modelId ?? modelConfig.baseModel ?? null;
    if (!resolvedId) {
      throw new Error('hf-peft requires modelId (or modelConfig.modelId) pointing at a locally cached model');
    }
    return {
      backend: backend.id,
      kind: 'base',
      modelId: resolvedId,
      mode: modelConfig.mode ?? 'lora',
      outDir: outDir ?? modelConfig.outDir ?? null,
      modelConfig,
      python: true,
    };
  },

  // Counterpart to builtin-js prepareDataset(): this backend keeps the records
  // as text and lets the Python worker tokenize them with the model's own
  // tokenizer. Records are validated and filtered here so an empty or
  // malformed split fails in Node with a readable error instead of inside the
  // worker. `tokens` is null on purpose: a real count needs the HF tokenizer,
  // and the worker reports the actual token count in its training metrics.
  prepareDataset({ records, maxSeqLen = 96 } = {}) {
    const examples = [];
    const skipped = [];
    for (const record of records ?? []) {
      const prompt = typeof record?.prompt === 'string' ? record.prompt : '';
      const completion = typeof record?.completion === 'string' ? record.completion : '';
      const text = typeof record?.text === 'string' ? record.text : '';
      // Whitespace is deliberately preserved: the worker conditions on exactly
      // the prompt ids generation feeds and supervises every completion token
      // (split_prompt_completion in hf_peft_runner.py), so where the space sits
      // (end of prompt or start of completion) is part of the training data.
      if (prompt.trim() && completion.trim()) {
        examples.push({ prompt, completion });
      } else if (text.trim()) {
        examples.push({ text });
      } else {
        skipped.push({ reason: 'record has neither prompt+completion nor text' });
      }
    }
    return { examples, skipped, tokens: null, tokenizer: 'model-owned', maxSeqLen, vocabSize: null };
  },

  // attachAdapter mirrors the builtin backend: the evaluation job loads the
  // base checkpoint and attaches the adapter checkpoint so baseline and tuned
  // are two separate handles over the same base. Without honouring it here the
  // "tuned" handle would silently be the untouched base model.
  // Inside an export bundle, serve the weights embedded next to the pointer
  // (see bundledWeightDir), not the original run's directory it still names.
  async loadModel({ file, attachAdapter = null } = {}) {
    const probe = await backend.probe();
    if (!probe.available) throw unavailable('load a checkpoint', probe);
    const payload = await readJson(file);
    if (payload.backend !== backend.id) throw new Error(`checkpoint backend "${payload.backend}" is not ${backend.id}`);
    if (attachAdapter) {
      const adapter = await readJson(attachAdapter);
      if (adapter.backend !== backend.id) {
        throw new Error(`adapter backend "${adapter.backend}" is not ${backend.id}`);
      }
      if (adapter.modelId !== payload.modelId) {
        throw new Error(`adapter base "${adapter.modelId}" does not match checkpoint base "${payload.modelId}"`);
      }
      const adapterDir = bundledWeightDir(attachAdapter) ?? adapter.adapterDir ?? adapter.dir ?? null;
      if (!adapterDir) throw new Error('adapter checkpoint has no adapter directory to attach');
      // Without the directory the runner would silently serve the base model.
      if (!fs.existsSync(adapterDir)) {
        throw new Error(`adapter directory ${adapterDir} named by ${attachAdapter} does not exist`);
      }
      return {
        backend: backend.id,
        kind: 'adapter',
        modelId: payload.modelId,
        dir: adapterDir,
        adapterDir,
        mode: adapter.mode ?? 'lora',
        modelConfig: adapter.modelConfig ?? payload.modelConfig ?? {},
        meta: { ...(adapter.meta ?? {}), attachedTo: file },
        file: attachAdapter,
      };
    }
    const embedded = bundledWeightDir(file);
    return {
      backend: backend.id,
      kind: payload.kind,
      modelId: payload.modelId,
      dir: embedded ?? payload.dir,
      adapterDir: embedded ?? payload.adapterDir ?? payload.dir ?? null,
      mode: payload.mode ?? 'lora',
      modelConfig: payload.modelConfig ?? {},
      meta: payload.meta ?? {},
      file,
    };
  },

  // Same contract as the builtin backend: a synchronous content digest of the
  // weights this handle points at, so callers can detect "adapter does not
  // belong to this base" without loading Python. Python weights live in
  // directories rather than one JSON file, so the digest is over the sorted
  // (relative path, size, sha256) triples of the weight/config files found
  // there. Directory walking is depth-bounded and extension-filtered so a
  // fingerprint cannot be turned into an unbounded scan of the filesystem.
  fingerprint(handle) {
    if (!handle?.modelId) throw new Error('hf-peft fingerprint() requires a handle with modelId');
    const hash = crypto.createHash('sha256');
    hash.update(`${backend.id}\u0000${handle.modelId}\u0000${handle.mode ?? 'lora'}`);
    const dirs = [];
    for (const dir of [handle.dir, handle.adapterDir]) {
      if (dir && !dirs.includes(dir)) dirs.push(dir);
    }
    // Positional label, not the directory name: identical weights must
    // fingerprint identically after a checkpoint directory is moved or copied.
    for (let i = 0; i < dirs.length; i += 1) {
      hash.update(`\u0000dir${i}`);
      for (const entry of digestWeightDir(dirs[i])) hash.update(`\u0000${entry}`);
    }
    return hash.digest('hex');
  },

  async saveModel({ handle, file, kind = 'adapter', meta = {} } = {}) {
    const probe = await backend.probe();
    if (!probe.available) throw unavailable('save a checkpoint', probe);
    const payload = {
      format: 'tmf-checkpoint-v1',
      backend: backend.id,
      kind,
      modelId: handle.modelId,
      dir: handle.dir ?? handle.adapterDir ?? null,
      adapterDir: handle.adapterDir ?? handle.dir ?? null,
      mode: handle.mode ?? 'lora',
      modelConfig: handle.modelConfig ?? {},
      meta,
    };
    await writeFileAtomic(file, `${JSON.stringify(payload)}\n`);
    return { file, sha256: await sha256File(file), kind };
  },

  // The spec and command are written to disk even when the backend is
  // unavailable, so the training recipe this backend would run is reviewable
  // without running it.
  async renderTrainingScript({ handle, examplesFile, hyper = {}, budget = {}, outDir, mode, resumeFrom = null, seed = null, attemptId = null }) {
    await ensureDir(outDir);
    const spec = trainSpec({ handle, examplesFile, hyper, budget, outDir, mode, resumeFrom, seed, attemptId });
    const specFile = path.join(outDir, 'hf-peft-train-spec.json');
    await writeFileAtomic(specFile, `${JSON.stringify(spec, null, 2)}\n`);
    const file = path.join(outDir, 'hf-peft-train.sh');
    await writeFileAtomic(file, `#!/bin/sh\n# exact command executed by the hf-peft backend\n${pythonBin()} ${RUNNER} ${specFile}\n`);
    return { file, specFile, runner: RUNNER, spec, sha256: await sha256File(file) };
  },

  async train({
    handle,
    examplesFile,
    examples,
    mode,
    hyper = {},
    budget = {},
    seed = null,
    resume = null,
    signal = null,
    attemptId = crypto.randomUUID(),
    outDir = path.join(process.cwd(), '.tmf-run', 'hf-peft'),
  } = {}) {
    const probe = await backend.probe();
    // The builtin backend takes in-memory examples; this one needs a file for
    // the Python worker. Accepting both keeps the two backends callable through
    // one parameter contract instead of making every caller branch on backend
    // id. The materialized file is written under the run's own outDir.
    let trainFile = examplesFile;
    if (!trainFile && examples?.length) {
      await ensureDir(outDir);
      // A rejected explicit request must not overwrite the original recipe's data.
      trainFile = path.join(outDir, resume ? `train-examples-${sha256Json(examples).slice(0, 24)}.jsonl` : 'train-examples.jsonl');
      await writeFileAtomic(trainFile, `${examples.map((e) => JSON.stringify(e)).join('\n')}\n`);
    }
    // Explicit and automatic resume both need a complete, compatible checkpoint.
    if (probe.available && trainFile) {
      const spec = trainSpec({ handle, examplesFile: trainFile, hyper, budget, outDir, mode, seed, resumeFrom: resume });
      ({ outDir, resumeFrom: resume } = await prepareTrainingRun(spec));
    }
    const rendered = await backend.renderTrainingScript({
      handle, examplesFile: trainFile, hyper, budget, outDir, mode, resumeFrom: resume, seed, attemptId,
    });
    if (!probe.available) {
      const err = unavailable('train', probe);
      err.renderedScript = rendered.file;
      err.renderedSpec = rendered.specFile;
      throw err;
    }
    if (!trainFile) throw new Error('hf-peft train() requires examplesFile or examples (prompt/completion records)');
    const { spec } = rendered;
    // No wall-clock kill unless a time budget was set; the grace period lets
    // the cooperative in-worker stop and the adapter save finish first.
    const timeoutMs = trainTimeoutMs(budget);
    let ran;
    try {
      ran = await runOp('train', spec, { outDir, timeoutMs, signal });
    } catch (err) {
      if (err?.code) err.code = timeoutCodeFor(err.code, budget);
      // Lets the caller find this attempt's committed-token sidecar.
      err.attemptId = attemptId;
      err.progressFile = path.join(outDir, 'train-progress.json');
      throw err;
    }
    const { payload, specFile } = ran;
    return {
      attemptId,
      metrics: payload.metrics,
      history: payload.history,
      stopReason: payload.metrics.stopReason,
      // There is no portable optimizer state to hand back: it lives in the
      // Trainer checkpoint directories, which are what resume consumes.
      optimizerState: null,
      checkpoints: payload.checkpoints,
      handle: { ...handle, mode: spec.mode, dir: payload.adapterDir, adapterDir: payload.adapterDir },
      script: rendered.file,
      specFile,
      limits: payload.limits,
    };
  },

  // Independent evaluation: this loads the base model (plus the adapter when
  // the handle has one) in a fresh process and scores the given examples. It
  // shares no state with train(), so a baseline and a tuned run are two
  // separate measurements rather than two reads of one training log.
  async evaluate({ handle, examplesFile, examples, hyper = {}, budget = {}, signal = null, outDir } = {}) {
    const probe = await backend.probe();
    if (!probe.available) throw unavailable('evaluate', probe);
    if (!handle?.modelId) throw new Error('hf-peft evaluate() requires a handle with modelId');
    const { dir, done } = await scratchDir(outDir, 'eval');
    try {
      let file = examplesFile;
      if (!file) {
        if (!examples?.length) throw new Error('evaluation needs at least one example');
        file = path.join(dir, 'eval-examples.jsonl');
        await writeFileAtomic(file, `${examples.map((e) => JSON.stringify(e)).join('\n')}\n`);
      }
      const spec = {
        modelId: handle.modelId,
        adapterDir: handle.adapterDir ?? handle.dir ?? null,
        mode: handle.mode ?? 'lora',
        hf: handle.modelConfig?.hf ?? {},
        examplesFile: file,
        ...limitsFrom(budget, {
          ...hyper,
          maxMemoryMb: handle.modelConfig?.hf?.maxMemoryMb ?? hyper.maxMemoryMb,
          maxSeqLen: handle.modelConfig?.maxSeqLen ?? hyper.maxSeqLen,
        }),
      };
      const { payload } = await runOp('evaluate', spec, {
        outDir: dir, timeoutMs: ((budget.maxSeconds ?? 600) + 120) * 1000, signal,
      });
      return {
        loss: payload.loss,
        perplexity: payload.perplexity,
        tokens: payload.tokens,
        examples: payload.examples,
        adapterLoaded: payload.adapterLoaded,
        device: payload.device,
        backend: backend.id,
        limits: payload.limits,
      };
    } finally {
      await done();
    }
  },

  // One offline model load scores both loss splits and generates the holdout
  // continuations. The evaluator keeps the same exact-match diagnostics and
  // gate logic; only the redundant Python/model startups are removed.
  async evaluateSplitSet({
    handle, holdoutExamples, validationExamples = [], prompts = [], maxNewTokens = 48,
    budget = {}, signal = null, outDir,
  } = {}) {
    const probe = await backend.probe();
    if (!probe.available) throw unavailable('evaluate split set', probe);
    if (!handle?.modelId || !Array.isArray(holdoutExamples) || !holdoutExamples.length) {
      throw new Error('hf-peft evaluateSplitSet needs a model and non-empty holdout examples');
    }
    const { dir, done } = await scratchDir(outDir, 'eval-bundle');
    try {
      const holdoutFile = path.join(dir, 'holdout-examples.jsonl');
      const validationFile = path.join(dir, 'validation-examples.jsonl');
      const promptsFile = path.join(dir, 'prompts.jsonl');
      await writeFileAtomic(holdoutFile, `${holdoutExamples.map((e) => JSON.stringify(e)).join('\n')}\n`);
      await writeFileAtomic(validationFile, `${validationExamples.map((e) => JSON.stringify(e)).join('\n')}${validationExamples.length ? '\n' : ''}`);
      await writeFileAtomic(promptsFile, `${prompts.map((prompt) => JSON.stringify({ prompt })).join('\n')}${prompts.length ? '\n' : ''}`);
      const hf = handle.modelConfig?.hf ?? {};
      const spec = {
        modelId: handle.modelId, adapterDir: handle.adapterDir ?? handle.dir ?? null,
        mode: handle.mode ?? 'lora', hf, holdoutFile, validationFile, promptsFile, maxNewTokens,
        ...limitsFrom(budget, {
          maxMemoryMb: hf.maxMemoryMb,
          maxSeqLen: handle.modelConfig?.maxSeqLen,
        }),
      };
      const maxSeconds = budget.maxSeconds ?? hf.evalMaxSeconds ?? 1800;
      const { payload } = await runOp('evaluate_bundle', spec, {
        outDir: dir, timeoutMs: (maxSeconds + 120) * 1000, signal,
      });
      if (!Array.isArray(payload.texts) || payload.texts.length !== prompts.length) {
        throw new Error(`hf-peft evaluate_bundle returned ${payload.texts?.length ?? 'invalid'} predictions for ${prompts.length} prompts`);
      }
      const metrics = (part) => part && ({
        loss: part.loss, perplexity: part.perplexity, tokens: part.tokens,
        examples: part.examples, adapterLoaded: payload.adapterLoaded,
        device: payload.device, backend: backend.id, limits: payload.limits,
        wallClockSeconds: payload.wallClockSeconds, peakRssMb: payload.peakRssMb,
        peakCudaAllocatedMb: payload.peakCudaAllocatedMb,
      });
      return { holdout: metrics(payload.holdout), validation: metrics(payload.validation), texts: payload.texts };
    } finally {
      await done();
    }
  },

  async generate({
    handle, prompt, maxNewTokens = 16, temperature = 0, seed = 1,
    hyper = {}, budget = {}, signal = null, outDir,
  } = {}) {
    const probe = await backend.probe();
    if (!probe.available) throw unavailable('generate', probe);
    if (!handle?.modelId) throw new Error('hf-peft generate() requires a handle with modelId');
    const { dir, done } = await scratchDir(outDir, 'gen');
    try {
      const spec = {
        modelId: handle.modelId,
        adapterDir: handle.adapterDir ?? handle.dir ?? null,
        mode: handle.mode ?? 'lora',
        hf: handle.modelConfig?.hf ?? {},
        prompt: prompt ?? '',
        maxNewTokens,
        temperature,
        seed,
        ...limitsFrom(budget, hyper),
      };
      const { payload } = await runOp('generate', spec, {
        outDir: dir, timeoutMs: ((budget.maxSeconds ?? 300) + 120) * 1000, signal,
      });
      // Same shape as the builtin backend: callers get the decoded continuation.
      return payload.text;
    } finally {
      await done();
    }
  },

  async generateBatch({
    handle, prompts, maxNewTokens = 16, temperature = 0, seed = 1,
    hyper = {}, budget = {}, signal = null, outDir,
  } = {}) {
    const probe = await backend.probe();
    if (!probe.available) throw unavailable('generate a batch', probe);
    if (!handle?.modelId) throw new Error('hf-peft generateBatch() requires a handle with modelId');
    if (!Array.isArray(prompts) || prompts.length === 0 || prompts.some((prompt) => typeof prompt !== 'string')) {
      throw new Error('hf-peft generateBatch() requires a non-empty array of string prompts');
    }
    const { dir, done } = await scratchDir(outDir, 'gen-batch');
    try {
      const promptsFile = path.join(dir, 'prompts.jsonl');
      await writeFileAtomic(promptsFile, `${prompts.map((prompt) => JSON.stringify({ prompt })).join('\n')}\n`);
      const spec = {
        modelId: handle.modelId,
        adapterDir: handle.adapterDir ?? handle.dir ?? null,
        mode: handle.mode ?? 'lora',
        hf: handle.modelConfig?.hf ?? {},
        promptsFile,
        maxNewTokens,
        temperature,
        seed,
        ...limitsFrom(budget, hyper),
      };
      const { payload } = await runOp('generate_batch', spec, {
        outDir: dir, timeoutMs: ((budget.maxSeconds ?? 600) + 120) * 1000, signal,
      });
      if (!Array.isArray(payload.texts) || payload.texts.length !== prompts.length) {
        throw new Error(`hf-peft generateBatch returned ${payload.texts?.length ?? 'invalid'} result(s) for ${prompts.length} prompt(s)`);
      }
      return payload.texts;
    } finally {
      await done();
    }
  },
};

export default backend;
