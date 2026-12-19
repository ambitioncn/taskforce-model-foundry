// Background evaluations use a transient user service when available, outside
// the Gateway cgroup. Every attempt owns its report; old output is never proof
// that a new attempt finished.
import { spawn, execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { open, mkdir } from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import { loadConfig } from '../config.mjs';
import { ensureDir, exists, readJsonIfExists, writeJson } from '../core/fsx.mjs';
import { sha256File, sha256Json } from '../core/hash.mjs';

const workerFile = fileURLToPath(new URL('./async-evaluate-worker.mjs', import.meta.url));
const execFileAsync = promisify(execFile);

export function requireJobId(jobId) {
  if (typeof jobId !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(jobId) || jobId === '..') {
    const err = new Error('background work requires a safe, explicit jobId');
    // A usage error (exit 2 in the CLI), like the runner's own job id check.
    err.code = 'JOB_ID_INVALID';
    throw err;
  }
  return jobId;
}

async function location({ baseDir, configFile, jobId, requestId }) {
  const { file, config } = await loadConfig({ file: configFile, baseDir });
  const root = path.join(config.runRootAbsolute, requireJobId(jobId), 'plugin-evaluations');
  const dir = path.join(root, requestId);
  return { file, root, dir, statusFile: path.join(dir, 'status.json') };
}

function reportMatches(report, status) {
  if (report?.backgroundRequest?.requestId !== status.requestId || report?.backgroundRequest?.attempt !== status.attempt) return false;
  return report.reportDigest === sha256Json({ ...report, reportDigest: undefined });
}

// How long a request may stay `queued` before a dead launch is treated as an
// interruption. A worker writes `running` within seconds of starting.
export const QUEUE_GRACE_MS = 60000;

/** True while the launched worker (systemd unit or detached pid) may still run. */
export async function launchMayBeAlive(launch) {
  if (launch?.launcher === 'systemd' && launch.unit) {
    try {
      const { stdout } = await execFileAsync('systemctl', ['--user', 'is-active', launch.unit], { timeout: 5000 });
      return ['active', 'activating', 'reloading'].includes(stdout.trim());
    } catch (err) {
      // is-active exits non-zero for inactive units; anything we cannot read
      // is treated as possibly alive rather than declared dead.
      return !['inactive', 'failed'].includes(String(err?.stdout ?? '').trim());
    }
  }
  if (launch?.pid) {
    try {
      process.kill(launch.pid, 0);
      return true;
    } catch (err) {
      return err?.code !== 'ESRCH';
    }
  }
  return true;
}

/**
 * A request whose worker died before writing `running` (crash at startup, OOM,
 * failed precondition) would otherwise stay `queued` forever and could never
 * be retried. After the grace period, a dead launch becomes `interrupted`.
 */
export async function queuedOutcome(status, launch, now = Date.now()) {
  if (!['queued', 'cancel_requested'].includes(status?.state)) return null;
  if (now - Date.parse(status.createdAt) < QUEUE_GRACE_MS) return null;
  // No launch record after the grace period: the caller died between writing
  // `queued` and recording the launch (a launch itself is bounded well below
  // the grace period). A worker that did start would have reported `running`
  // by now, and the job runner's lease still prevents a retry from training
  // alongside one that is somehow alive, so the request is made retryable.
  if (launch && await launchMayBeAlive(launch)) return null;
  // A cancel that landed while the request was queued, for a worker that never
  // started, is simply done: without this the request stayed cancel_requested
  // forever and its job id could not be used again.
  if (status.state === 'cancel_requested') {
    return { ...status, ...launch, state: 'cancelled', finishedAt: new Date(now).toISOString(),
      error: { code: 'CANCELLED_BEFORE_START', message: 'cancelled before the worker started' } };
  }
  return { ...status, ...launch, state: 'interrupted', finishedAt: new Date(now).toISOString(),
    error: launch
      ? { code: 'WORKER_NEVER_STARTED', message: 'worker exited before reporting running; retry the same request explicitly' }
      : { code: 'WORKER_NOT_LAUNCHED', message: 'no worker launch was recorded for this queued request; retry the same request explicitly' } };
}

export async function reconcileQueued(status, launch, statusFile, now = Date.now()) {
  const result = await queuedOutcome(status, launch, now);
  if (result) await writeJson(statusFile, result);
  return result;
}

// Whether systemd has this unit: loaded and running or starting, or with a
// start job still queued. (`is-active` exits non-zero for `activating`, which
// is exactly the state a unit is in when systemd-run times out on it.)
async function unitRunning(unit) {
  let stdout = '';
  try {
    ({ stdout } = await execFileAsync('systemctl', ['--user', 'show', '-p', 'LoadState', '-p', 'ActiveState', '-p', 'Job', unit], { timeout: 5000 }));
  } catch (err) {
    stdout = err.stdout ?? '';
  }
  const props = Object.fromEntries(String(stdout).split('\n').map((line) => line.split('=')).filter((kv) => kv.length >= 2)
    .map(([key, ...value]) => [key.trim(), value.join('=').trim()]));
  if (props.LoadState !== 'loaded') return false;
  return ['active', 'activating', 'reloading'].includes(props.ActiveState) || Boolean(props.Job);
}

// Variables that only say where Hugging Face finds models offline or in a
// custom cache (never credentials such as HF_TOKEN).
const HF_CACHE_SELECTORS = ['HF_HOME', 'HF_HUB_CACHE', 'TRANSFORMERS_CACHE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'];
// The cache selectors that name a directory. A worker does not run in the
// caller's directory (a systemd unit starts in the home directory, and every
// worker changes into its request directory), so a relative value is resolved
// against the caller's cwd, as TMF_PYTHON is.
const HF_PATH_SELECTORS = new Set(['HF_HOME', 'HF_HUB_CACHE', 'TRANSFORMERS_CACHE']);
// Runtime selectors forwarded to a worker. CUDA_VISIBLE_DEVICES picks the GPU
// the caller was given; a direct worker inherits it, and a systemd unit (which
// does not inherit the caller's environment) must get the same one.
const WORKER_SELECTORS = ['TMF_DEVICE', 'TMF_PYTHON', 'TMF_HF_MAX_MEMORY_MB', 'TMF_CUDA_MEMORY_FRACTION',
  'CUDA_VISIBLE_DEVICES', ...HF_CACHE_SELECTORS];

/**
 * The selector values a background worker gets, with path-valued ones made
 * absolute against the caller's cwd. The same values go to a systemd unit
 * and to a direct worker, so the two launchers agree.
 */
export function workerSelectorEnv(env = process.env) {
  const out = {};
  for (const key of WORKER_SELECTORS) {
    const value = env[key];
    if (value === undefined) continue;
    if (key === 'TMF_PYTHON') out[key] = workerPythonBin(value);
    else if (HF_PATH_SELECTORS.has(key) && value !== '') out[key] = absoluteHfPath(value);
    else out[key] = value;
  }
  return out;
}

// huggingface_hub expands `~` and `$VAR` in these itself; expand `~` here
// and leave a value with a variable to it, so neither is turned into a path
// under the caller's directory.
function absoluteHfPath(value) {
  if (value.includes('$')) return value;
  if (value === '~' || value.startsWith('~/')) return path.join(os.homedir(), value.slice(1));
  if (value.startsWith('~')) return value;
  return path.resolve(process.cwd(), value);
}

/**
 * The Python a background worker runs. A systemd unit starts in the user's
 * home directory, not the caller's, so a relative path (one with a directory
 * separator) is made absolute against the caller's cwd; a bare command name
 * is left to PATH lookup.
 */
export function workerPythonBin(value = process.env.TMF_PYTHON ?? 'python3') {
  return /[\\/]/.test(value) ? path.resolve(process.cwd(), value) : value;
}

/**
 * Start a detached worker. A rejection means no worker is running for this
 * launch, so callers may discard the attempt they prepared for it.
 */
export async function launchBackgroundWorker(workerPath, requestFile, statusFile, unit, logFile) {
  const launcher = process.env.TMF_BACKGROUND_LAUNCHER ?? process.env.TMF_EVAL_LAUNCHER;
  // Validated before a launcher is chosen: a bad value fails the start instead
  // of being swallowed by the fallback to a direct launch (which has no cap).
  const swapMax = process.env.TMF_BACKGROUND_MEMORY_SWAP_MAX;
  if (swapMax && !/^(?:\d+(?:\.\d+)?[KMGT]?|\d+(?:\.\d+)?%|infinity)$/.test(swapMax)) {
    throw new Error('TMF_BACKGROUND_MEMORY_SWAP_MAX must be a systemd size such as 0, 512M, 2G, 50% or infinity');
  }
  if (launcher !== 'direct' && process.platform === 'linux') {
    try {
      // Transient user units do not inherit the initiating process environment.
      // Propagate only the explicit runtime selectors needed by HF/PEFT and
      // the HF cache location; do not copy arbitrary environment variables
      // (which may include credentials).
      const envArgs = Object.entries(workerSelectorEnv()).map(([key, value]) => `--setenv=${key}=${value}`);
      await execFileAsync('systemd-run', ['--user', '--collect', '--unit=' + unit,
        ...(swapMax ? [`--property=MemorySwapMax=${swapMax}`] : []), ...envArgs,
        process.execPath, workerPath, requestFile, statusFile], { timeout: 10000 });
      return { launcher: 'systemd', unit, restartDurable: true };
    } catch (err) {
      // systemd-run can fail or time out after the unit was created. Starting
      // a direct worker then (or letting the caller retry) would run a second
      // worker on the same request, so a unit that is running is the launch.
      if (await unitRunning(unit)) return { launcher: 'systemd', unit, restartDurable: true };
      if (launcher === 'systemd') throw err;
    }
  }
  const log = await open(logFile, 'a');
  try {
    const child = spawn(process.execPath, [workerPath, requestFile, statusFile], {
      detached: true, stdio: ['ignore', log.fd, log.fd], env: { ...process.env, ...workerSelectorEnv() },
    });
    if (!child.pid) throw new Error('background evaluation worker did not start');
    child.unref();
    return { launcher: 'direct', restartDurable: false, pid: child.pid };
  } finally {
    await log.close();
  }
}

export async function startBackgroundEvaluation({ baseDir, configFile, jobId, gates = null, reportFile = null, maxNewTokens = null, retry = false }) {
  requireJobId(jobId);
  const { file, config } = await loadConfig({ file: configFile, baseDir });
  const output = path.resolve(config.baseDir, reportFile ?? path.join(config.runRootAbsolute, jobId, 'eval-report.json'));
  const device = process.env.TMF_DEVICE ?? 'cpu';
  if (!['cpu', 'cuda'].includes(device)) throw new Error('unsupported TMF_DEVICE=' + device);
  const request = {
    configFile: file, configDigest: await sha256File(file), jobId, gates, reportFile: output,
    maxNewTokens, device, pythonBin: process.env.TMF_PYTHON ?? 'python3',
    hfMaxMemoryMb: process.env.TMF_HF_MAX_MEMORY_MB ?? null,
  };
  const requestId = sha256Json(request).slice(0, 24);
  const loc = await location({ baseDir, configFile: file, jobId, requestId });
  await ensureDir(loc.root);
  let attempt = 1;
  try {
    await mkdir(loc.dir);
  } catch (err) {
    if (err.code !== 'EEXIST') throw err;
    const prior = await backgroundEvaluationStatus({ baseDir, configFile: file, jobId, requestId });
    if (!retry || !['interrupted', 'failed'].includes(prior.state)) return prior;
    attempt = (prior.attempt ?? 1) + 1;
  }
  const attemptDir = path.join(loc.dir, 'attempt-' + attempt);
  try {
    await mkdir(attemptDir);
  } catch (err) {
    if (err.code !== 'EEXIST') throw err;
    return backgroundEvaluationStatus({ baseDir, configFile: file, jobId, requestId });
  }
  const requestFile = path.join(attemptDir, 'request.json');
  // The request id keeps TMF_PYTHON as written (an existing request keeps its
  // identity); the worker gets it resolved against this process's cwd.
  await writeJson(requestFile, { ...request, pythonBin: workerPythonBin(request.pythonBin), requestId, attempt,
    stageReportFile: path.join(attemptDir, 'report.json') });
  const status = { requestId, jobId, state: 'queued', attempt, reportFile: output, createdAt: new Date().toISOString(), device };
  await writeJson(loc.statusFile, status);
  try {
    const launch = await launchBackgroundWorker(workerFile, requestFile, loc.statusFile, 'tmf-eval-' + requestId + '-' + attempt, path.join(attemptDir, 'worker.log'));
    const now = await readJsonIfExists(loc.statusFile);
    if (now?.state === 'queued' && now.attempt === attempt) await writeJson(loc.statusFile, { ...now, ...launch });
  } catch (err) {
    await writeJson(loc.statusFile, { ...status, state: 'failed', error: { code: 'WORKER_LAUNCH_FAILED', message: err.message }, finishedAt: new Date().toISOString() });
  }
  return backgroundEvaluationStatus({ baseDir, configFile: file, jobId, requestId });
}

export async function backgroundEvaluationStatus({ baseDir, configFile, jobId, requestId }) {
  requireJobId(jobId);
  if (typeof requestId !== 'string' || !/^[a-f0-9]{24}$/.test(requestId)) throw new Error('requestId must be a 24-character hex digest');
  const loc = await location({ baseDir, configFile, jobId, requestId });
  const status = await readJsonIfExists(loc.statusFile);
  if (!status) {
    if (!(await exists(loc.dir))) throw new Error('background evaluation not found: ' + requestId);
    return { requestId, jobId, state: 'initializing', statusFile: loc.statusFile };
  }
  const neverStarted = await reconcileQueued(status, status.launcher ? status : null, loc.statusFile);
  if (neverStarted) return { ...neverStarted, statusFile: loc.statusFile };
  if (status.state === 'running' && status.pid) {
    try {
      process.kill(status.pid, 0);
    } catch (err) {
      if (err.code === 'ESRCH') {
        const report = await readJsonIfExists(status.reportFile);
        if (reportMatches(report, status)) {
          const succeeded = { ...status, state: 'succeeded', finishedAt: report.finishedAt, reportDigest: report.reportDigest, verdict: report.verdict, gates: report.gates };
          delete succeeded.error;
          await writeJson(loc.statusFile, succeeded);
          return { ...succeeded, statusFile: loc.statusFile };
        }
        const interrupted = { ...status, state: 'interrupted', finishedAt: new Date().toISOString(), error: { code: 'WORKER_EXITED', message: 'worker exited without a matching final report; retry the same request explicitly' } };
        await writeJson(loc.statusFile, interrupted);
        return { ...interrupted, statusFile: loc.statusFile };
      }
    }
  }
  return { ...status, statusFile: loc.statusFile };
}
