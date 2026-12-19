import path from 'node:path';
import { readJsonIfExists, writeJson } from '../core/fsx.mjs';
import { LOCK_TTL_MS, withJobLock } from './runner.mjs';

// One short-lived lease per job's background-training directory. It covers
// request binding, attempt allocation and receipt transitions across processes.
// Never hold it while launching a process or running the actual training job.
export function withTrainingStatus(statusFile, requestId, fn) {
  const root = path.dirname(path.dirname(statusFile));
  return withJobLock(root, requestId, async (assertHeld) => {
    const current = await readJsonIfExists(statusFile);
    if (current && current.requestId !== requestId) throw new Error('background training request mismatch');
    const save = async (status) => {
      await assertHeld();
      await writeJson(statusFile, status);
    };
    return fn(current, save);
  }, { waitMs: LOCK_TTL_MS + 5000 });
}

export function updateTrainingAttempt(statusFile, request, states, update) {
  return withTrainingStatus(statusFile, request.requestId, async (current, save) => {
    if (!current || current.attempt !== request.attempt || !states.includes(current.state)) return null;
    const next = await update(current);
    if (next) await save(next);
    return next;
  });
}
