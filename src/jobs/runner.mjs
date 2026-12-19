// Auditable job orchestration.
//
// Every long-running foundry job (data prep, training, evaluation, export) runs
// through this runner so the operator gets the same guarantees regardless of
// which job it is: a durable state machine, an append-only audit log that is
// safe to hand to a reviewer, resume after a crash, cooperative cancellation,
// hard budget caps, and replay that does not redo completed side effects.

import path from 'node:path';
import os from 'node:os';
import { mkdir, rm, readFile, rename, stat, writeFile } from 'node:fs/promises';
import { readFileSync, readlinkSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { appendJsonl, ensureDir, readJsonIfExists, readJsonl, writeJson } from '../core/fsx.mjs';
import { sha256Json } from '../core/hash.mjs';
import { redactPii } from '../data/pii.mjs';

export const JOB_STATES = ['pending', 'running', 'succeeded', 'failed', 'cancelled', 'budget_exceeded'];

const TERMINAL_STATES = new Set(['succeeded', 'failed', 'cancelled', 'budget_exceeded']);

// Only these transitions are legal. An illegal transition is a bug in a job
// implementation, so it throws rather than being recorded as job failure.
const TRANSITIONS = {
  pending: ['running', 'cancelled'],
  running: ['running', 'succeeded', 'failed', 'cancelled', 'budget_exceeded'],
  succeeded: [],
  failed: [],
  // Operator cancellation is a pause, not a verdict: the completed steps are
  // still valid, so an explicit `resumeCancelled` run continues the same job.
  cancelled: ['running'],
  budget_exceeded: [],
};

// Matched against the normalized key, exactly: a budget field named `tokens`
// or `maxTokens` must stay readable while an `accessToken` must not.
const SECRET_KEYS = new Set([
  'token', 'accesstoken', 'refreshtoken', 'idtoken', 'authtoken', 'sessiontoken',
  'secret', 'clientsecret', 'password', 'passwd', 'pwd', 'passphrase',
  'apikey', 'apisecret', 'credential', 'credentials', 'authorization', 'auth',
  'cookie', 'bearer', 'privatekey', 'sessionkey', 'signingkey',
]);
const REDACTED = '[REDACTED]';

export class JobCancelledError extends Error {
  constructor(message = 'job cancelled') {
    super(message);
    this.name = 'JobCancelledError';
    this.code = 'JOB_CANCELLED';
  }
}

export class BudgetExceededError extends Error {
  constructor(message, details = {}) {
    super(message);
    this.name = 'BudgetExceededError';
    this.code = 'JOB_BUDGET_EXCEEDED';
    this.details = details;
  }
}

export function assertTransition(from, to) {
  if (!JOB_STATES.includes(to)) throw new Error(`unknown job state: ${to}`);
  const allowed = TRANSITIONS[from] ?? [];
  if (!allowed.includes(to)) {
    throw new Error(`illegal job state transition: ${from} -> ${to}`);
  }
  return to;
}

export function isTerminal(state) {
  return TERMINAL_STATES.has(state);
}

// Redaction is applied to everything that reaches the audit log. Keys that name
// a credential are dropped wholesale (the value shape itself can leak); free
// text goes through the same PII rules the data pipeline uses.
export function isSecretKey(key) {
  return SECRET_KEYS.has(String(key).replace(/[^a-z0-9]/gi, '').toLowerCase());
}

const IDENTIFIER_VALUE = /^[A-Za-z0-9-]{1,128}$/;
function isIdentifierKey(key) {
  return /(?:Id|Digest|Sha256|sha256)$/.test(String(key));
}

export function redactForAudit(value, depth = 0) {
  if (depth > 8) return '[TRUNCATED]';
  if (value === null || value === undefined) return value ?? null;
  if (typeof value === 'string') return redactPii(value).text;
  if (typeof value === 'number' || typeof value === 'boolean') return value;
  if (Array.isArray(value)) return value.map((item) => redactForAudit(item, depth + 1));
  if (typeof value === 'object') {
    const out = {};
    for (const [key, item] of Object.entries(value)) {
      out[key] = isSecretKey(key) ? REDACTED
        // Machine identifiers (UUIDs, hex digests) are kept verbatim: the PII
        // rules can mistake their digit runs for a card number, and a rewritten
        // id breaks the lookups that rely on it (e.g. attempt token charging).
        : typeof item === 'string' && isIdentifierKey(key) && IDENTIFIER_VALUE.test(item) ? item
          : redactForAudit(item, depth + 1);
    }
    return out;
  }
  return String(value);
}

export class JobBudget {
  constructor({ maxSteps = null, maxWallClockMs = null, maxTokens = null, maxCostUsd = null } = {}) {
    this.limits = { maxSteps, maxWallClockMs, maxTokens, maxCostUsd };
    this.usage = { steps: 0, wallClockMs: 0, tokens: 0, costUsd: 0 };
    this.startedAt = null;
    this.priorWallClockMs = 0;
  }

  // Wall-clock time is cumulative across attempts: time spent before an
  // interruption still counts, so cancel+resume cannot reset the clock.
  start(now, priorWallClockMs = this.usage.wallClockMs ?? 0) {
    this.startedAt = now;
    this.priorWallClockMs = priorWallClockMs;
    return this;
  }

  elapsed(now) {
    return this.startedAt === null ? this.usage.wallClockMs : this.priorWallClockMs + (now - this.startedAt);
  }

  // Charged before a step runs so an over-budget job stops instead of spending.
  charge({ steps = 0, tokens = 0, costUsd = 0 } = {}, now = Date.now()) {
    const next = {
      steps: this.usage.steps + steps,
      tokens: this.usage.tokens + tokens,
      costUsd: this.usage.costUsd + costUsd,
      wallClockMs: this.elapsed(now),
    };
    const checks = [
      ['maxSteps', next.steps, 'steps'],
      ['maxTokens', next.tokens, 'tokens'],
      ['maxCostUsd', next.costUsd, 'costUsd'],
      ['maxWallClockMs', next.wallClockMs, 'wallClockMs'],
    ];
    for (const [limitKey, value, usageKey] of checks) {
      const limit = this.limits[limitKey];
      if (limit !== null && limit !== undefined && value > limit) {
        throw new BudgetExceededError(`budget exceeded: ${usageKey} ${value} > ${limit}`, {
          limit: limitKey,
          limitValue: limit,
          attempted: value,
          usage: { ...this.usage },
        });
      }
    }
    this.usage = next;
    return this.usage;
  }

  snapshot(now = Date.now()) {
    return {
      limits: { ...this.limits },
      usage: { ...this.usage, wallClockMs: this.elapsed(now) },
    };
  }
}

/**
 * A job id names one directory directly under the run root. Ids come from
 * configs, CLI flags and agent tool calls, so anything that could address a
 * different directory (separators, `.`/`..`, NUL) is rejected rather than
 * joined into a path.
 */
function jobIdInvalid(message) {
  const err = new Error(message);
  err.code = 'JOB_ID_INVALID';
  return err;
}

export function assertJobIdConfined(root, jobId) {
  if (typeof jobId !== 'string' || jobId.length === 0 || jobId.length > 200 ||
      jobId === '.' || jobId === '..' || /[/\\\0]/.test(jobId)) {
    throw jobIdInvalid(`unsafe jobId ${JSON.stringify(jobId)}: a job id must name a single directory under the run root`);
  }
  const base = path.resolve(root);
  const dir = path.resolve(base, jobId);
  if (path.dirname(dir) !== base) {
    throw jobIdInvalid(`unsafe jobId ${JSON.stringify(jobId)}: resolves outside the run root`);
  }
  return dir;
}

function jobPaths(root, jobId) {
  const dir = assertJobIdConfined(root, jobId);
  return {
    dir,
    state: path.join(dir, 'state.json'),
    audit: path.join(dir, 'audit.jsonl'),
    result: path.join(dir, 'result.json'),
  };
}

export async function readJobState(root, jobId) {
  return readJsonIfExists(jobPaths(root, jobId).state, null);
}

export async function readAuditLog(root, jobId) {
  const file = jobPaths(root, jobId).audit;
  const torn = [];
  try {
    const rows = await readJsonl(file, { tolerateTorn: true, onTorn: (line) => torn.push(line) });
    // A torn line (crash mid-append) is surfaced, never silently dropped
    // together with the rest of the log.
    for (const line of torn) rows.push({ event: 'audit.torn_line', line });
    return rows;
  } catch (err) {
    if (err?.code === 'ENOENT') return [];
    throw err;
  }
}

// A job is a declarative list of named steps. Each step's recorded output is the
// resume unit: on replay a step whose record already exists is skipped and its
// stored output is reused, so completed side effects are never repeated.
// One process runs a job at a time. A second runner on the same job id (a
// foreground train beside a background worker, two campaigns) would otherwise
// resume the same "running" state, train into the same directory and race on
// state.json.
//
// The lock is a directory (atomic mkdir) whose owner.json names the holder:
// a random token, pid, host, pid namespace and process start time, plus a
// heartbeat refreshed while the run lasts. Staleness is decided by evidence,
// not by heartbeat age alone:
//   - Same host and pid namespace: the lease is live exactly while a process
//     with that pid AND that start time exists. A live run is never taken over,
//     even if a synchronous training phase blocks its event loop past the TTL;
//     a reused pid (another start time) or a restarted container is stale.
//   - Otherwise (other host, unknown namespace, no owner file): the lease
//     expires LOCK_TTL_MS after its last heartbeat (or the directory mtime).
// Takeover moves the stale directory aside and only proceeds if what it moved
// is the lease it judged stale; every step boundary re-checks that the lease
// is still ours before committing.
export const LOCK_TTL_MS = 30000;
const LOCK_REFRESH_MS = 5000;
// Leases held by this process, by token: path-independent, so the same lock
// reached through a symlinked or relative run root is still recognised as ours.
const heldTokens = new Set();

function processAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return err?.code !== 'ESRCH';
  }
}

// Linux: start time (clock ticks since boot, /proc/<pid>/stat field 22) and the
// pid namespace identify a process instance. Elsewhere both are null and only
// pid liveness is available.
function processStartTime(pid) {
  try {
    const stat = readFileSync(`/proc/${pid}/stat`, 'utf8');
    return stat.slice(stat.lastIndexOf(')') + 2).split(' ')[19] ?? null;
  } catch {
    return null;
  }
}

function pidNamespace() {
  try { return readlinkSync('/proc/self/ns/pid'); } catch { return null; }
}

const SELF = { host: os.hostname(), pidNs: pidNamespace(), startTime: processStartTime(process.pid) };

async function readOwner(lockDir) {
  try { return JSON.parse(await readFile(path.join(lockDir, 'owner.json'), 'utf8')); } catch { return null; }
}

// Returns the evidence a takeover must still find, or null when the lease is live.
async function heartbeatExpired(lockDir, owner, ttlMs) {
  const now = Date.now();
  if (!owner?.heartbeatAt) {
    // Crash between mkdir and the owner write, or a torn owner file.
    try {
      const { mtimeMs } = await stat(lockDir);
      return now - mtimeMs > ttlMs;
    } catch {
      // A disappearing lock is not evidence that a replacement at the
      // same path is stale. A contender can retry the atomic mkdir.
      return false;
    }
  }
  return now - Date.parse(owner.heartbeatAt) > ttlMs;
}

// True when the lease in lockDir may be taken over.
async function leaseIsStale(lockDir, ttlMs) {
  const owner = await readOwner(lockDir);
  // An owner without pidNs (older format) on this host is checked by pid too.
  const sameMachine = owner && owner.host === SELF.host && (owner.pidNs == null || owner.pidNs === SELF.pidNs);
  if (sameMachine) {
    if (owner.pid === process.pid) {
      // Our own pid: either a lease this process holds, or one left by an
      // earlier process that had this pid (e.g. before a container restart).
      return !heldTokens.has(owner.token);
    }
    if (!processAlive(owner.pid)) return true;
    // With a recorded start time (Linux), a live pid with another start time
    // is a reused pid: stale. Without one (macOS, Windows) a live pid keeps its
    // lease: taking over a live run whose event loop is busy is worse than
    // waiting for a reused pid's process to exit.
    if (owner.startTime != null && SELF.startTime != null) return processStartTime(owner.pid) !== owner.startTime;
    return false;
  }
  return heartbeatExpired(lockDir, owner, ttlMs);
}

function lockedError(jobId, lockDir, ttlMs) {
  const error = new Error(`job ${jobId} is already being run by another process (lock ${lockDir}); `
    + `a lease left by a crashed runner is released automatically (at once on this host, within ${Math.round(ttlMs / 1000)}s from another host)`);
  error.code = 'JOB_LOCKED';
  return error;
}

// Takeovers are serialized by a second, short-lived mutex directory: only its
// holder may remove a stale lease, and it re-checks staleness while holding
// it. A lease is never moved back, so no contender can ever displace a live
// one. A mutex left by a crashed takeover expires after TAKEOVER_TTL_MS.
const TAKEOVER_TTL_MS = 10000;

async function withTakeoverMutex(lockDir, fn) {
  const mutex = `${lockDir}.takeover`;
  try {
    await mkdir(mutex);
  } catch (err) {
    if (err?.code !== 'EEXIST') throw err;
    const info = await stat(mutex).catch(() => null);
    if (!info || Date.now() - info.mtimeMs <= TAKEOVER_TTL_MS) return false;
    // Expired mutex from a crashed takeover: clear it; the next attempt retries.
    await rm(mutex, { recursive: true, force: true });
    return false;
  }
  try {
    await fn();
    return true;
  } finally {
    await rm(mutex, { recursive: true, force: true });
  }
}

async function acquireJobLock(dir, jobId, { ttlMs = LOCK_TTL_MS, refreshMs = LOCK_REFRESH_MS } = {}) {
  const lockDir = path.join(dir, 'run.lock');
  const ownerFile = path.join(lockDir, 'owner.json');
  const token = randomUUID();
  let createdIno = null;
  // Only ever written into the lock directory this runner created (same
  // inode), via temp file + rename, never creating it: a lease that was taken
  // over is not resurrected or overwritten.
  const ownsDirectory = async () => {
    const info = await stat(lockDir).catch(() => null);
    return info !== null && info.ino === createdIno;
  };
  const writeOwner = async () => {
    const tmp = `${ownerFile}.${token}.tmp`;
    await writeFile(tmp, JSON.stringify({ token, pid: process.pid, ...SELF, heartbeatAt: new Date().toISOString() }));
    await rename(tmp, ownerFile);
  };
  for (let attempt = 0; attempt < 4; attempt += 1) {
    try {
      await mkdir(lockDir);
    } catch (err) {
      if (err?.code !== 'EEXIST') throw err;
      if (!(await leaseIsStale(lockDir, ttlMs))) throw lockedError(jobId, lockDir, ttlMs);
      const removed = await withTakeoverMutex(lockDir, async () => {
        // Re-check under the mutex: the lease may have been replaced meanwhile.
        if (await leaseIsStale(lockDir, ttlMs)) await rm(lockDir, { recursive: true, force: true });
      });
      if (!removed) await new Promise((resolve) => setTimeout(resolve, 20 + Math.random() * 30));
      continue; // contend again with a plain mkdir: exactly one runner wins it
    }
    try {
      createdIno = (await stat(lockDir)).ino;
      // The token must be live for the entire time owner.json is visible,
      // including to concurrent acquisitions in this same process.
      heldTokens.add(token);
      await writeOwner();
    } catch (err) {
      heldTokens.delete(token);
      if (createdIno !== null && await ownsDirectory()) await rm(lockDir, { recursive: true, force: true });
      if (err?.code === 'ENOENT') throw lockedError(jobId, lockDir, ttlMs);
      throw err;
    }
    let inflight = Promise.resolve();
    const stillOurs = async () => (await ownsDirectory()) && (await readOwner(lockDir))?.token === token;
    const refresh = async () => { if (await stillOurs()) await writeOwner(); };
    const timer = refreshMs > 0 ? setInterval(() => { inflight = refresh().catch(() => {}); }, refreshMs) : null;
    timer?.unref?.();
    return {
      // Fencing: a run commits nothing once its lease is no longer its own.
      async assertHeld() {
        if (!(await stillOurs())) {
          const error = lockedError(jobId, lockDir, ttlMs);
          error.message = `job ${jobId} lost its run lease to another runner; stopping without committing`;
          throw error;
        }
      },
      async release() {
        if (timer) clearInterval(timer);
        await inflight; // never let an in-flight refresh land after release
        try {
          if (await stillOurs()) await rm(lockDir, { recursive: true, force: true });
        } finally {
          heldTokens.delete(token);
        }
      },
    };
  }
  throw lockedError(jobId, lockDir, ttlMs);
}

// A real training run fails fast on contention. Short status updates in a
// different directory can wait for the current writer, including recovery
// of an ownerless directory after a crash. Never retry the callback itself.
export async function withJobLock(dir, jobId, fn, { waitMs = 0, ...options } = {}) {
  const deadline = Date.now() + waitMs;
  let lease;
  let sharingRetries = 0;
  while (!lease) {
    try {
      lease = await acquireJobLock(dir, jobId, options);
    } catch (err) {
      // Windows can briefly deny mkdir/rename while another process closes
      // the previous lease. Bound retries for real permission errors.
      const sharing = process.platform === 'win32' && ['EPERM', 'EBUSY'].includes(err.code) && sharingRetries++ < 3;
      if ((!sharing && err.code !== 'JOB_LOCKED') || Date.now() >= deadline) throw err;
      await new Promise((resolve) => setTimeout(resolve, 10 + Math.random() * 20));
    }
  }
  try {
    return await fn(lease.assertHeld);
  } finally {
    await lease.release();
  }
}

export async function runJob(options = {}) {
  const { jobId, kind, root, steps, resume = true, resumeCancelled = false } = options;
  if (!jobId) throw new Error('runJob requires jobId');
  if (!kind) throw new Error('runJob requires kind');
  if (!root) throw new Error('runJob requires root');
  if (!Array.isArray(steps) || steps.length === 0) throw new Error('runJob requires at least one step');
  const dir = assertJobIdConfined(root, jobId);
  // A finished job only replays (or refuses a changed digest) and writes
  // nothing, so it does not need the run lock.
  const existing = await readJsonIfExists(path.join(dir, 'state.json'), null);
  if (resume && existing && isTerminal(existing.state) && !(existing.state === 'cancelled' && resumeCancelled)) {
    return runJobUnlocked(options);
  }
  await ensureDir(dir);
  return withJobLock(dir, jobId, (assertLease) => runJobUnlocked({ ...options, assertLease }), options.lock);
}

async function runJobUnlocked({
  jobId,
  kind,
  root,
  steps,
  input = {},
  budget = {},
  signal = null,
  now = () => Date.now(),
  resume = true,
  resumeCancelled = false,
  // While a step runs, its budget usage (wall clock, and tokens a step hook
  // charges) is persisted this often, so a hard kill (SIGKILL, OOM) cannot
  // erase the time spent inside that step.
  heartbeatMs = 5000,
  // Set by runJob: throws JOB_LOCKED once the run lease is no longer ours.
  assertLease = null,
} = {}) {
  if (!jobId) throw new Error('runJob requires jobId');
  if (!kind) throw new Error('runJob requires kind');
  if (!root) throw new Error('runJob requires root');
  if (!Array.isArray(steps) || steps.length === 0) throw new Error('runJob requires at least one step');

  const paths = jobPaths(root, jobId);
  await ensureDir(paths.dir);

  const inputDigest = sha256Json(input);
  const planDigest = sha256Json(steps.map((step) => ({ name: step.name, cost: step.cost ?? null })));

  const existing = await readJsonIfExists(paths.state, null);
  // A job id is immutable history. Not resuming must never mean overwriting:
  // that would erase a terminal state (e.g. budget_exceeded) together with
  // the digest and budget-limit checks that protect it.
  if (existing && !resume) {
    const err = new Error(`job ${jobId} already exists (state ${existing.state}); resume=false only starts a job id that is unused. Use a new jobId.`);
    err.code = 'JOB_EXISTS';
    throw err;
  }
  const prior = existing;
  if (prior) {
    if (prior.inputDigest !== inputDigest || prior.planDigest !== planDigest) {
      const err = new Error(
        `job ${jobId} already exists with a different input/plan digest; use a new jobId instead of mutating history`,
      );
      err.code = 'JOB_INPUT_CHANGED';
      throw err;
    }
    // Idempotency: a finished job is returned as-is, not re-executed. The one
    // exception is a cancelled job the caller explicitly asks to continue,
    // which picks up at the first step that never completed.
    const continuable = prior.state === 'cancelled' && resumeCancelled;
    if (isTerminal(prior.state) && !continuable) {
      const result = await readJsonIfExists(paths.result, null);
      return { ...prior, replayed: true, result: result?.result ?? null };
    }
  }

  // Limits recorded by an earlier attempt can be tightened on resume but never
  // raised or removed: a budget that was exceeded stays exceeded.
  const priorLimits = prior?.budget?.limits ?? {};
  for (const [key, limit] of Object.entries(priorLimits)) {
    if (limit === null || limit === undefined || !Object.hasOwn(budget, key)) continue;
    const next = budget[key] ?? null;
    if (next === null || next > limit) {
      throw new Error(`job ${jobId} was started with ${key}=${limit}; a resume cannot raise or remove it (got ${next}). Use a new jobId.`);
    }
  }
  const jobBudget = new JobBudget({ ...priorLimits, ...budget });
  jobBudget.usage = { ...jobBudget.usage, ...(prior?.budget?.usage ?? {}) };
  const startedAt = prior?.startedAt ?? new Date(now()).toISOString();
  jobBudget.start(now(), jobBudget.usage.wallClockMs ?? 0);

  let state = {
    version: 1,
    jobId,
    kind,
    state: prior?.state ?? 'pending',
    attempt: (prior?.attempt ?? 0) + 1,
    inputDigest,
    planDigest,
    startedAt,
    updatedAt: startedAt,
    completedSteps: prior?.completedSteps ?? [],
    budget: jobBudget.snapshot(now()),
    error: null,
  };

  const audit = async (event, payload = {}) => {
    await appendJsonl(paths.audit, {
      ts: new Date(now()).toISOString(),
      jobId,
      kind,
      attempt: state.attempt,
      event,
      ...redactForAudit(payload),
    });
  };

  // Every state write goes through one queue: a heartbeat can never land
  // after (and overwrite) a newer transition, nor race it on the temp file.
  // A failed write rejects only its own caller: the queue continues from a
  // settled promise, so one transient error (EMFILE, ENOSPC) cannot fail every
  // later transition and leave the job stuck in "running".
  let writes = Promise.resolve();
  const writeState = (snapshot) => {
    const next = writes.catch(() => {}).then(() => writeJson(paths.state, snapshot));
    writes = next;
    return next;
  };

  const persist = async (nextState, extra = {}) => {
    if (nextState && nextState !== state.state) assertTransition(state.state, nextState);
    // Fenced: a runner that lost its lease writes no state at all, on every
    // path (success, failure, cancel, budget), so it cannot overwrite the
    // new holder's state.
    await assertLease?.();
    state = {
      ...state,
      ...extra,
      state: nextState ?? state.state,
      budget: jobBudget.snapshot(now()),
      updatedAt: new Date(now()).toISOString(),
    };
    await writeState(state);
    return state;
  };

  let leaseLost = false;
  const heartbeat = async () => {
    if (leaseLost) return;
    try {
      await assertLease?.();
    } catch {
      leaseLost = true; // stop writing; the step's end re-checks and stops the run
      return;
    }
    state = { ...state, budget: jobBudget.snapshot(now()), updatedAt: new Date(now()).toISOString() };
    writeState(state).catch(() => {});
  };

  const checkCancel = async () => {
    if (signal?.aborted) {
      await audit('job.cancelled', { reason: signal.reason ? String(signal.reason) : 'signal aborted' });
      await persist('cancelled', { error: { code: 'JOB_CANCELLED', message: 'job cancelled' } });
      throw new JobCancelledError();
    }
  };

  await audit(prior ? 'job.resumed' : 'job.started', {
    inputDigest,
    planDigest,
    completedSteps: state.completedSteps.map((s) => s.name),
    budgetLimits: jobBudget.limits,
  });
  await checkCancel();
  await persist('running');

  const outputs = {};
  for (const done of state.completedSteps) outputs[done.name] = done.output ?? null;

  for (const step of steps) {
    if (!step?.name || typeof step.run !== 'function') {
      throw new Error('each step requires { name, run }');
    }
    const already = state.completedSteps.find((s) => s.name === step.name);
    if (already) {
      await audit('step.skipped', { step: step.name, reason: 'already completed in a prior attempt' });
      continue;
    }
    await checkCancel();
    try {
      jobBudget.charge({ steps: 1, ...(step.cost ?? {}) }, now());
    } catch (error) {
      if (error instanceof BudgetExceededError) {
        await audit('job.budget_exceeded', { step: step.name, ...error.details });
        await persist('budget_exceeded', { error: { code: error.code, message: error.message, details: error.details } });
        throw error;
      }
      throw error;
    }
    await assertLease?.();
    await audit('step.started', { step: step.name });
    let output;
    const beat = heartbeatMs > 0 ? setInterval(() => { heartbeat().catch(() => {}); }, heartbeatMs) : null;
    beat?.unref?.();
    try {
      // persistBudget lets a step make a usage change durable immediately
      // (before it records that the change happened), instead of waiting for
      // the next heartbeat or transition.
      const persistBudget = async () => {
        await assertLease?.();
        state = { ...state, budget: jobBudget.snapshot(now()), updatedAt: new Date(now()).toISOString() };
        await writeState(state);
      };
      output = await step.run({ input, outputs, signal, audit, budget: jobBudget, persistBudget });
    } catch (error) {
      if (beat) clearInterval(beat);
      if (error instanceof JobCancelledError || signal?.aborted) {
        await audit('job.cancelled', { step: step.name, reason: error.message });
        await persist('cancelled', { error: { code: 'JOB_CANCELLED', message: error.message } });
        throw error instanceof JobCancelledError ? error : new JobCancelledError(error.message);
      }
      if (error instanceof BudgetExceededError) {
        await audit('job.budget_exceeded', { step: step.name, ...error.details });
        await persist('budget_exceeded', { error: { code: error.code, message: error.message, details: error.details } });
        throw error;
      }
      // A step blocked by another runner's lock (e.g. a campaign trial whose
      // job is being trained elsewhere) is not a failure of this job: it
      // stays resumable, and the caller can simply run it again later.
      if (error?.code === 'JOB_LOCKED') {
        await audit('step.blocked', { step: step.name, error: error.message });
        throw error;
      }
      await audit('step.failed', { step: step.name, error: error.message });
      await persist('failed', { error: { code: error.code ?? 'STEP_FAILED', message: error.message, step: step.name } });
      throw error;
    }
    if (beat) clearInterval(beat);
    await assertLease?.();
    outputs[step.name] = output ?? null;
    state.completedSteps = [
      ...state.completedSteps,
      { name: step.name, completedAt: new Date(now()).toISOString(), output: output ?? null },
    ];
    await audit('step.succeeded', { step: step.name, outputDigest: sha256Json(output ?? null) });
    await persist(null, { completedSteps: state.completedSteps });
  }

  await checkCancel();
  await assertLease?.();
  const result = outputs[steps[steps.length - 1].name] ?? null;
  await writeJson(paths.result, { jobId, kind, result, resultDigest: sha256Json(result) });
  await audit('job.succeeded', { resultDigest: sha256Json(result) });
  await persist('succeeded');
  return { ...state, replayed: false, result };
}
