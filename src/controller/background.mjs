// Optional process host for campaigns. It does not depend on an agent harness;
// systemd user units are preferred on Linux, with a detached-process fallback.
import path from 'node:path';
import { access, constants, open, mkdir, rm, stat, unlink, readFile } from 'node:fs/promises';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { ensureDir, readJsonIfExists, writeJson } from '../core/fsx.mjs';
import { sha256Json } from '../core/hash.mjs';
import { readJobState } from '../jobs/runner.mjs';
import { launchBackgroundWorker, launchMayBeAlive, workerPythonBin } from '../jobs/async-evaluate.mjs';
import { loadCampaign, locateCampaign, campaignStatus } from './campaign.mjs';

const workerFile = fileURLToPath(new URL('./campaign-worker.mjs', import.meta.url));
const execFileAsync = promisify(execFile);

async function active(launch) {
  if (!launch) return false;
  // The same liveness rule as background train/evaluate requests: a unit
  // that is activating or reloading is alive, and a state that cannot be read
  // is not declared dead (a second worker could otherwise be started).
  if (launch.launcher === 'systemd' && launch.unit) return launchMayBeAlive(launch);
  if (launch.pid) {
    try {
      process.kill(launch.pid, 0);
      if (process.platform === 'linux') {
        const cmdline = await readFile(`/proc/${launch.pid}/cmdline`, 'utf8');
        return cmdline.includes(workerFile);
      }
      return true;
    } catch { return false; }
  }
  return false;
}

function location(loaded) {
  const dir = path.join(loaded.runRoot, 'campaigns', loaded.plan.id);
  return { dir, launchFile: path.join(dir, 'controller-launch.json'), lockFile: path.join(dir, 'controller-start.lock') };
}

async function withStartLock(loc, fn) {
  await ensureDir(loc.dir);
  let lock;
  try { lock = await open(loc.lockFile, 'wx'); }
  catch (err) {
    if (err.code !== 'EEXIST') throw err;
    const age = Date.now() - (await stat(loc.lockFile)).mtimeMs;
    if (age > 30000) throw new Error('stale campaign start lock: inspect it before retrying');
    throw new Error('campaign start already in progress');
  }
  try { return await fn(); }
  finally { await lock.close(); await unlink(loc.lockFile); }
}

// Resolve bare commands here, before the worker inherits a different PATH.
// Preserve the venv's symlink path: its target may be the system interpreter.
async function campaignPython(command, required) {
  const bin = workerPythonBin(command);
  if (path.isAbsolute(bin)) return bin;
  const names = process.platform === 'win32' && !/\.(exe|com)$/i.test(bin)
    ? [bin + '.exe', bin + '.com'] : [bin];
  for (const dir of process.env.PATH?.split(path.delimiter) ?? []) {
    for (const name of names) {
      const candidate = path.resolve(dir, name);
      try {
        await access(candidate, constants.X_OK);
        if ((await stat(candidate)).isFile()) return candidate;
      } catch { /* continue searching PATH */ }
    }
  }
  if (required) throw new Error(`cannot find TMF_PYTHON=${command} on PATH; set an absolute interpreter path`);
  return bin; // builtin-js campaigns also work without Python installed.
}

async function campaignRuntime(backendId) {
  const device = process.env.TMF_DEVICE ?? 'cpu';
  if (!['cpu', 'cuda'].includes(device)) throw new Error('unsupported TMF_DEVICE=' + device);
  return { device, pythonBin: await campaignPython(process.env.TMF_PYTHON || 'python3', backendId === 'hf-peft') };
}

function assertSameRuntime(previous, runtime, campaignId) {
  // Launch records written before runtimes were recorded have none: such a
  // campaign stays resumable and is pinned from this start on.
  const recorded = previous?.runtime;
  if (!recorded) return;
  // Older launchers stored bare commands. Require the same command once,
  // then pin the resolved path in the new launch record.
  const legacyCommand = recorded.pythonBin && !/[\\/]/.test(recorded.pythonBin)
    && recorded.pythonBin === (process.env.TMF_PYTHON || 'python3');
  const changed = ['device', 'pythonBin'].filter((key) => recorded[key] !== runtime[key]
    && !(key === 'pythonBin' && legacyCommand));
  if (changed.length === 0) return;
  const name = { device: 'TMF_DEVICE', pythonBin: 'TMF_PYTHON' };
  const err = new Error(`campaign ${campaignId} was started with `
    + changed.map((key) => `${name[key]}=${recorded[key]}`).join(', ') + `, not `
    + changed.map((key) => `${name[key]}=${runtime[key]}`).join(', ')
    + '; resume it with the same values (or use a new campaign id)');
  // Like any other changed input of an existing job: a usage error (exit 2).
  err.code = 'JOB_INPUT_CHANGED';
  throw err;
}

/** Deduplicate starts; an interrupted worker can be restarted explicitly. */
export async function startCampaign({ planFile, resumeCancelled = false } = {}) {
  const loaded = await loadCampaign(planFile);
  const loc = location(loaded);
  return withStartLock(loc, async () => {
    const inputDigest = sha256Json(loaded.input);
    const state = await readJobState(path.join(loaded.runRoot, 'campaigns'), loaded.plan.id);
    if (state && state.inputDigest !== inputDigest) throw new Error('campaign inputs changed; use a new campaign id');
    const previous = await readJsonIfExists(loc.launchFile);
    if (state && ['succeeded', 'failed', 'budget_exceeded'].includes(state.state)) {
      return { campaignId: loaded.plan.id, requestId: inputDigest.slice(0, 24), state: state.state,
        launch: previous, reused: true };
    }
    // A worker stopped by the system (not by cancelCampaign) left the run in
    // `cancelled` but recorded `interrupted`; a plain start continues it.
    const previousResult = previous?.workerResultFile ? await readJsonIfExists(previous.workerResultFile) : null;
    if (state?.state === 'cancelled' && previousResult?.state === 'interrupted') resumeCancelled = true;
    if (state?.state === 'cancelled' && !resumeCancelled) {
      return { campaignId: loaded.plan.id, requestId: inputDigest.slice(0, 24), state: 'cancelled',
        launch: previous, reused: true };
    }
    // A worker that already wrote its result is finished, whatever its age.
    if (previous && !previousResult && (Date.now() - Date.parse(previous.startedAt) < 10000 || await active(previous))) {
      return { campaignId: loaded.plan.id, requestId: inputDigest.slice(0, 24), state: state?.state ?? 'starting',
        launch: previous, reused: true };
    }
    const runtime = await campaignRuntime(loaded.backendId);
    assertSameRuntime(previous, runtime, loaded.plan.id);
    const attempt = (previous?.attempt ?? 0) + 1;
    const attemptDir = path.join(loc.dir, `controller-attempt-${attempt}`);
    await mkdir(attemptDir);
    const requestFile = path.join(attemptDir, 'request.json');
    const statusFile = path.join(attemptDir, 'worker-result.json');
    // The worker runs with the recorded runtime (TMF_PYTHON already resolved
    // against this directory; a worker does not run here).
    await writeJson(requestFile, { planFile: loaded.file, inputDigest, attempt, resumeCancelled,
      device: runtime.device, pythonBin: runtime.pythonBin });
    const requestId = inputDigest.slice(0, 24);
    let launch;
    try {
      launch = await launchBackgroundWorker(workerFile, requestFile, statusFile,
        `tmf-campaign-${requestId}-${attempt}`, path.join(attemptDir, 'worker.log'));
    } catch (err) {
      // A rejected launch left no worker running (a unit that systemd-run
      // created before failing counts as launched), and no launch record
      // points at this attempt, so remove it: the next start reuses the
      // attempt number instead of failing on the leftover directory forever.
      await rm(attemptDir, { recursive: true, force: true });
      throw err;
    }
    const record = { ...launch, attempt, requestId, campaignId: loaded.plan.id, runtime,
      startedAt: new Date().toISOString(), workerResultFile: statusFile,
      logFile: path.join(attemptDir, 'worker.log') };
    await writeJson(loc.launchFile, record);
    return { campaignId: loaded.plan.id, requestId, state: 'starting', launch: record, reused: false };
  });
}

// Status and cancel locate the campaign without validating its inputs (see
// locateCampaign): an edited or broken plan input must not make a running
// worker impossible to inspect or stop.
export async function backgroundCampaignStatus({ planFile } = {}) {
  const loaded = await locateCampaign(planFile);
  const loc = location(loaded);
  const result = await campaignStatus({ planFile });
  const launch = await readJsonIfExists(loc.launchFile);
  const workerResult = launch ? await readJsonIfExists(launch.workerResultFile) : null;
  const workerActive = workerResult ? false : await active(launch);
  const state = result.state?.state ?? (launch ? 'starting' : 'not_started');
  const missingWorker = launch && !workerActive && !workerResult &&
    Date.now() - Date.parse(launch.startedAt) >= 10000;
  // A worker that wrote its result has exited. If the durable run still
  // reads non-terminal (a trial hit another runner's job lock and the worker
  // gave up), the worker's own outcome is the truth, not `running`.
  const nonTerminal = ['queued', 'running', 'starting'].includes(state);
  return { campaignId: loaded.plan.id,
    state: workerResult?.state === 'failed' ? 'failed'
      : workerResult?.state === 'interrupted' && state === 'cancelled' ? 'interrupted'
        : workerResult?.state && nonTerminal ? workerResult.state
          : nonTerminal && missingWorker ? 'interrupted' : state,
    run: result.state, decision: result.state?.state === 'succeeded'
      ? (await readJsonIfExists(path.join(loc.dir, 'result.json')))?.result ?? null : null,
    launch, workerResult, workerActive };
}

export async function cancelCampaign({ planFile } = {}) {
  const status = await backgroundCampaignStatus({ planFile });
  if (!status.workerActive || !['running', 'starting'].includes(status.state)) return status;
  const { launch } = status;
  await writeJson(path.join(path.dirname(launch.workerResultFile), 'cancel-requested.json'),
    { requestedAt: new Date().toISOString() });
  if (launch.launcher === 'systemd') {
    await execFileAsync('systemctl', ['--user', 'kill', '--signal=TERM', launch.unit], { timeout: 5000 });
  } else if (launch.pid) process.kill(launch.pid, 'SIGTERM');
  return { ...status, cancelRequested: true };
}
