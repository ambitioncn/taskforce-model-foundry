// Durable CLI/host training request, outside the caller's process lifetime.
import { stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadConfig } from '../config.mjs';
import { ensureDir, exists, readJsonIfExists, writeJson } from '../core/fsx.mjs';
import { sha256File, sha256Json } from '../core/hash.mjs';
import { status as trainingStatus } from '../api.mjs';
import { launchBackgroundWorker, requireJobId, queuedOutcome, workerPythonBin } from './async-evaluate.mjs';
import { updateTrainingAttempt, withTrainingStatus } from './training-status.mjs';

const workerFile = fileURLToPath(new URL('./async-train-worker.mjs', import.meta.url));

async function location({ baseDir, configFile, jobId, requestId }) {
  const { file, config } = await loadConfig({ file: configFile, baseDir });
  const root = path.join(config.runRootAbsolute, requireJobId(jobId), 'background-training');
  const dir = path.join(root, requestId);
  return { file, root, dir, statusFile: path.join(dir, 'status.json'),
    progressFile: path.join(config.runRootAbsolute, jobId, 'model', 'train-progress.json') };
}

async function liveProgress(loc, status) {
  if (!status.startedAt || status.state === 'queued') return null;
  try {
    const metadata = await stat(loc.progressFile);
    if (metadata.mtimeMs < Date.parse(status.startedAt)) return null;
    const progress = await readJsonIfExists(loc.progressFile);
    if (progress?.format !== 'tmf-train-progress-v1' ||
        !Number.isSafeInteger(progress.step) || progress.step < 0 ||
        !Number.isSafeInteger(progress.maxSteps) || progress.maxSteps < 1 ||
        progress.step > progress.maxSteps ||
        !Number.isSafeInteger(progress.checkpointStep) ||
        progress.checkpointStep < 0 || progress.checkpointStep > progress.step) return null;
    return { step: progress.step, maxSteps: progress.maxSteps,
      checkpointStep: progress.checkpointStep, updatedAt: progress.updatedAt };
  } catch (err) {
    if (err.code === 'ENOENT' || err instanceof SyntaxError) return null;
    throw err;
  }
}

export async function startBackgroundTraining({
  baseDir, configFile, jobId, resume = true, resumeCancelled = false, auditEveryStep = 10, retry = false,
} = {}) {
  requireJobId(jobId);
  const { file } = await loadConfig({ file: configFile, baseDir });
  const device = process.env.TMF_DEVICE ?? 'cpu';
  if (!['cpu', 'cuda'].includes(device)) throw new Error('unsupported TMF_DEVICE=' + device);
  const request = {
    kind: 'train', configFile: file, configDigest: await sha256File(file), jobId,
    resume, resumeCancelled, auditEveryStep, device, pythonBin: process.env.TMF_PYTHON ?? 'python3',
    hfMaxMemoryMb: process.env.TMF_HF_MAX_MEMORY_MB ?? null,
  };
  // Resume-cancelled changes the next attempt, not the identity of the job.
  // Otherwise the job-level ownership lock would reject a legitimate resume.
  const requestId = sha256Json({ ...request, resumeCancelled: undefined }).slice(0, 24);
  const loc = await location({ baseDir, configFile: file, jobId, requestId });
  await ensureDir(loc.root);
  const reservation = await withTrainingStatus(loc.statusFile, requestId, async (current, save) => {
    // The active binding outlives individual attempts. Serializing its creation
    // also prevents a duplicate caller seeing a half-written active.lock.
    const activeFile = path.join(loc.root, 'active.lock', 'request.json');
    const active = await readJsonIfExists(activeFile);
    if (!active) await writeJson(activeFile, { requestId });
    else if (active.requestId !== requestId) {
      throw new Error(`training job ${jobId} is bound to request ${active.requestId}; use a new jobId for changed inputs`);
    }
    if (current) {
      const prior = await readStatus(loc, current, save);
      const canResumeCancelled = prior.state === 'cancelled' && resumeCancelled;
      if (!canResumeCancelled && (!retry || !['failed', 'interrupted'].includes(prior.state))) return null;
      if (prior.state === 'failed') {
        const durable = await trainingStatus({ configFile: file, jobId });
        if (durable.found && ['failed', 'budget_exceeded'].includes(durable.state?.state)) {
          const err = new Error(`training job ${jobId} ended ${durable.state.state}; its durable state cannot be retried, use a new jobId`);
          err.code = 'JOB_TERMINAL';
          throw err;
        }
      }
      if (prior.state === 'interrupted') request.resumeCancelled = true;
    }
    const attempt = (current?.attempt ?? 0) + 1;
    const dir = path.join(loc.dir, `attempt-${attempt}`);
    const requestFile = path.join(dir, 'request.json');
    // Until queued is durable no worker can have launched for this attempt.
    // A crash during preparation can safely reuse its unfinished directory.
    await writeJson(requestFile, { ...request, pythonBin: workerPythonBin(request.pythonBin), requestId, attempt });
    const logFile = path.join(dir, 'worker.log');
    await save({ requestId, jobId, state: 'queued', attempt, createdAt: new Date().toISOString(), device, logFile });
    return { requestId, attempt, dir, requestFile, logFile };
  });
  if (reservation) await launchTraining(loc, reservation);
  return backgroundTrainingStatus({ baseDir, configFile: file, jobId, requestId });
}

async function launchTraining(loc, reservation) {
  const { requestId, attempt, dir, requestFile, logFile } = reservation;
  let launch;
  try {
    launch = await launchBackgroundWorker(workerFile, requestFile, loc.statusFile,
      `tmf-train-${requestId}-${attempt}`, logFile);
  } catch (err) {
    await updateTrainingAttempt(loc.statusFile, reservation, ['queued', 'cancel_requested'], (current) => ({
      ...current, state: current.state === 'cancel_requested' ? 'cancelled' : 'failed', finishedAt: new Date().toISOString(),
      error: { code: 'WORKER_LAUNCH_FAILED', message: err.message },
    }));
    return;
  }
  // The worker owns running and terminal states. Publish launch metadata
  // separately and join it on read, never write a queued snapshot back.
  try {
    await writeJson(path.join(dir, 'launch.json'), launch);
  } catch {
    // A launched worker can still be alive. Retain its liveness evidence
    // inline only if it hasn't advanced, without reporting a launch failure.
    await updateTrainingAttempt(loc.statusFile, reservation, ['queued', 'cancel_requested'],
      (current) => ({ ...current, ...launch }));
  }
}

async function readTrainingReceipt({ baseDir, configFile, jobId, requestId }) {
  requireJobId(jobId);
  if (typeof requestId !== 'string' || !/^[a-f0-9]{24}$/.test(requestId)) throw new Error('requestId must be a 24-character hex digest');
  const loc = await location({ baseDir, configFile, jobId, requestId });
  const status = await readJsonIfExists(loc.statusFile);
  if (!status && !(await exists(loc.dir))) throw new Error('background training not found: ' + requestId);
  return { loc, status };
}

export async function backgroundTrainingStatus(args) {
  const { jobId, requestId } = args;
  const { loc, status } = await readTrainingReceipt(args);
  if (!status) return { requestId, jobId, state: 'initializing', statusFile: loc.statusFile };
  // Normal polling stays read-only. If a worker appears dead, discard this
  // snapshot and repeat the decision under the writers' lease.
  const snapshot = await readStatus(loc, status);
  if (snapshot) return snapshot;
  return withTrainingStatus(loc.statusFile, requestId, (current, save) => readStatus(loc, current, save));
}

// Without a guarded save, null means that reconciliation needs the lease.
async function readStatus(loc, status, save) {
  const dir = path.join(loc.dir, `attempt-${status.attempt}`);
  const launch = status.launcher ? status : await readJsonIfExists(path.join(dir, 'launch.json'));
  // A canceller may have died between persisting the marker and publishing
  // cancel_requested. The worker consults that same marker before claiming.
  if (status.state === 'queued' && await exists(path.join(dir, 'cancel.json'))) {
    status = { ...status, state: 'cancel_requested' };
  }
  const withLaunch = { ...launch, ...status };
  const neverStarted = await queuedOutcome(status, launch);
  if (neverStarted) {
    if (!save) return null;
    await save(neverStarted);
    return { ...neverStarted, statusFile: loc.statusFile };
  }
  if (status.state === 'running' && status.pid) {
    try {
      process.kill(status.pid, 0);
    } catch (err) {
      if (err.code === 'ESRCH') {
        if (!save) return null;
        const durable = await trainingStatus({ configFile: loc.file, jobId: status.jobId });
        const fresh = durable.found && durable.state?.updatedAt >= status.startedAt;
        const jobState = fresh ? durable.state.state : null;
        // A system stop also leaves the durable job cancelled. Only an
        // operator's marker for this attempt means the request was cancelled.
        const cancelled = await exists(path.join(dir, 'cancel.json'));
        const state = ['succeeded', 'failed', 'budget_exceeded'].includes(jobState)
          ? jobState : cancelled ? 'cancelled' : 'interrupted';
        const result = {
          ...withLaunch, state, finishedAt: new Date().toISOString(), jobState,
        };
        if (state === 'interrupted') result.error = { code: 'WORKER_EXITED', message: 'worker exited without a matching durable job result; retry explicitly' };
        await save(result);
        return { ...result, statusFile: loc.statusFile };
      }
    }
  }
  const progress = await liveProgress(loc, status);
  return { ...withLaunch, statusFile: loc.statusFile, ...(progress ? { progress } : {}) };
}

export async function cancelBackgroundTraining(args) {
  // Pin the first receipt before any recovery read can observe a retry.
  const { loc, status } = await readTrainingReceipt(args);
  const cancellable = ['queued', 'running'];
  if (!cancellable.includes(status?.state)) return backgroundTrainingStatus(args);
  const target = { requestId: args.requestId, attempt: status.attempt };
  await updateTrainingAttempt(loc.statusFile, target, cancellable, async (current) => {
    // Recheck liveness under the lease. Leave dead workers and existing
    // queued cancellations for the final status poll to reconcile.
    const live = await readStatus(loc, current);
    if (!live || !cancellable.includes(live.state)) return;
    const dir = path.join(loc.dir, `attempt-${current.attempt}`);
    await writeJson(path.join(dir, 'cancel.json'), { requestedAt: new Date().toISOString() });
    if (current.state === 'queued') return { ...current, state: 'cancel_requested' };
    if (current.pid) {
      try { process.kill(current.pid, 'SIGTERM'); } catch (err) { if (err.code !== 'ESRCH') throw err; }
    }
  });
  return backgroundTrainingStatus(args);
}
