// Render a read-only OpenClaw condition body; never interpolate paths into shell code.
export function renderContinuationGate(statePath, { recoveryMs = 3600000 } = {}) {
  if (typeof statePath !== 'string' || !statePath || statePath.includes('\0')) {
    throw new Error('An explicit state path is required');
  }
  if (!Number.isSafeInteger(recoveryMs) || recoveryMs <= 0) {
    throw new Error('recoveryMs must be a positive safe integer');
  }
  const quotedPath = "'" + statePath.replaceAll("'", "'\\''") + "'";
  return `
const result = await exec({ command: ${JSON.stringify('cat -- ' + quotedPath)} });
if (result.status !== 'completed' || result.exitCode !== 0) {
  throw new Error('Foundry continuation state is unreadable');
}
const current = JSON.parse(result.aggregated);
if (!current || !Number.isSafeInteger(current.revision) || current.revision < 0 ||
    typeof current.phase !== 'string' || !current.phase.trim() ||
    !['active', 'blocked', 'complete'].includes(current.status)) {
  throw new Error('Foundry continuation state is invalid');
}
const previous = trigger.state ?? {};
if (current.status !== 'active') return { fire: false, state: previous };
const now = Date.now();
const due = typeof current.nextDueAt === 'string' ? Date.parse(current.nextDueAt) : NaN;
if (!Number.isFinite(due)) throw new Error('Foundry continuation nextDueAt is invalid');
const changed = current.revision !== previous.revision;
const recoveryDue = now - (previous.firedAtMs ?? 0) >= ${recoveryMs};
const watchDue = Number.isSafeInteger(current.watchAt) && now >= current.watchAt &&
  (previous.firedAtMs ?? 0) < current.watchAt;
if (now < due || (!changed && !recoveryDue && !watchDue)) return { fire: false, state: previous };
return {
  fire: true,
  message: (!changed && recoveryDue ? 'NO_PROGRESS: reconcile before dispatch. ' : '') +
    'Foundry outer continuation phase=' + current.phase + ' revision=' + current.revision,
  state: { revision: current.revision, firedAtMs: now },
};`;
}
