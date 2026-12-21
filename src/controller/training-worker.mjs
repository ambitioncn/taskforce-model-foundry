import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const keys = ['PATH', 'TMF_PYTHON', 'TMF_DEVICE', 'CUDA_VISIBLE_DEVICES',
  'TMF_CUDA_MEMORY_FRACTION', 'TMF_HF_MAX_MEMORY_MB'];

// Call in the target service namespace, not on a different scheduler host.
export async function trainingWorkerEnv({ env = process.env, loadIn4Bit = false } = {}) {
  const worker = {};
  for (const key of keys) {
    if (env[key] === undefined) continue;
    if (typeof env[key] !== 'string' || env[key].includes('\0')) throw new Error('Invalid ' + key);
    worker[key] = env[key];
  }
  worker.TMF_DEVICE ??= 'cpu';
  worker.TMF_PYTHON ??= 'python3';
  if (!['cpu', 'cuda'].includes(worker.TMF_DEVICE)) throw new Error('Invalid TMF_DEVICE');
  if (loadIn4Bit && worker.TMF_DEVICE !== 'cuda') throw new Error('4-bit requires TMF_DEVICE=cuda');
  if (worker.TMF_DEVICE === 'cuda') {
    const probe = 'import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() else 1)';
    try {
      await promisify(execFile)(worker.TMF_PYTHON, ['-c', probe], { env: worker, timeout: 30000, killSignal: 'SIGKILL' });
    } catch (cause) {
      throw new Error('CUDA preflight failed for TMF_PYTHON', { cause });
    }
  }
  return worker;
}

export function matchesAttempt(flight, attemptId) {
  return attemptId === undefined || (typeof attemptId === 'string' && attemptId.trim().length > 0 &&
    (flight.attemptId === undefined || flight.attemptId === attemptId));
}

export function observeTraining(flight, result, watch, now) {
  const { progress: row, attemptId } = result;
  if (!matchesAttempt(flight, attemptId)) return { error: 'invalid training attempt' };
  if (row != null) {
    if (row.format !== 'tmf-train-progress-v1' || !attemptId || row.attemptId !== attemptId ||
        row.maxSteps !== watch.maxSteps || !Number.isSafeInteger(row.step) ||
        row.step < flight.step || row.step > watch.maxSteps ||
        !Number.isSafeInteger(row.checkpointStep) || row.checkpointStep < (flight.checkpointStep ?? 0) ||
        row.checkpointStep > row.step) return { error: 'invalid training progress' };
    flight.checkpointStep = row.checkpointStep;
  }
  // The trusted spec can arrive before the worker writes its first progress row.
  if (attemptId !== undefined) flight.attemptId = attemptId;
  if (row != null && row.step > flight.step) {
    flight.step = row.step;
    flight.progressAt = now;
    return { event: 'started', delay: Math.min(result.delayMs, watch.stallMs) };
  }
  const remaining = watch.stallMs - (now - flight.progressAt);
  return remaining <= 0
    ? { event: 'stalled', delay: Math.min(result.delayMs, watch.stallMs) }
    : { delay: Math.min(result.delayMs, remaining) };
}
