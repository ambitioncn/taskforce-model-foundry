import fs from 'node:fs';
import path from 'node:path';
import { readJson, exists } from '../core/fsx.mjs';
import { sha256File } from '../core/hash.mjs';
import { train, status as trainingStatus } from '../api.mjs';
import { updateTrainingAttempt } from './training-status.mjs';

const [, , requestFile, statusFile] = process.argv;
if (!requestFile || !statusFile) throw new Error('training worker requires request and status files');
const request = await readJson(requestFile);
const cancelFile = path.join(path.dirname(requestFile), 'cancel.json');
if (await sha256File(request.configFile) !== request.configDigest) {
  throw new Error('background training config changed since submission');
}
process.env.TMF_DEVICE = request.device;
process.env.TMF_PYTHON = request.pythonBin;
if (request.hfMaxMemoryMb !== null) process.env.TMF_HF_MAX_MEMORY_MB = request.hfMaxMemoryMb;
process.chdir(path.dirname(statusFile));
const controller = new AbortController();
// cancelBackgroundTraining writes cancel.json before it signals. A SIGTERM
// without it comes from the system (unit stop, logout, shutdown): that is an
// interruption to retry, not an operator cancel.
let stopKind = null;
for (const signal of ['SIGTERM', 'SIGINT']) {
  process.on(signal, () => {
    stopKind = signal === 'SIGINT' || fs.existsSync(cancelFile) ? 'cancelled' : 'interrupted';
    controller.abort(new Error(stopKind === 'cancelled' ? `operator cancelled with ${signal}` : `worker stopped by ${signal}`));
  });
}
const claim = await updateTrainingAttempt(statusFile, request, ['queued', 'cancel_requested'], async (current) => {
  if (current.state === 'cancel_requested' || await exists(cancelFile)) {
    return { ...current, state: 'cancelled', finishedAt: new Date().toISOString() };
  }
  return { ...current, state: 'running', pid: process.pid, startedAt: new Date().toISOString() };
});
if (!claim) throw new Error('background training attempt no longer owns the status file');
if (claim.state === 'cancelled') process.exit(130);
let outcome;
try {
  const result = await train({
    baseDir: path.dirname(request.configFile), configFile: request.configFile, jobId: request.jobId,
    resume: request.resume, resumeCancelled: request.resumeCancelled, auditEveryStep: request.auditEveryStep, signal: controller.signal,
  });
  outcome = {
    state: result.job.state,
    jobState: result.job.state, checkpoint: result.artifacts?.adapterCheckpoint ?? result.artifacts?.tunedCheckpoint ?? null,
  };
  if (result.job.state !== 'succeeded') process.exitCode = 1;
} catch (err) {
  const durable = await trainingStatus({ baseDir: path.dirname(request.configFile), configFile: request.configFile, jobId: request.jobId });
  // Another runner holding this job's lock is not a failure of the request:
  // it is retryable once that run ends, like the campaign worker's handling.
  const state = controller.signal.aborted ? (stopKind ?? 'cancelled')
    : err?.code === 'JOB_LOCKED' ? 'interrupted'
      : durable.state?.state === 'cancelled' ? 'cancelled' : 'failed';
  const cancelled = state !== 'failed';
  outcome = {
    state, jobState: durable.state?.state ?? null,
    error: { code: err?.code ?? 'action-failed', message: err?.message ?? String(err) },
  };
  process.exitCode = cancelled ? 130 : 1;
}
await updateTrainingAttempt(statusFile, request, ['running'], (current) => {
  if (current.pid !== process.pid) return null;
  return { ...current, ...outcome, finishedAt: new Date().toISOString() };
});
