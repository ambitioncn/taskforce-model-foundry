// Opt-in, single-host continuation for trusted cooperating schedulers.
import { randomUUID } from 'node:crypto';
import { join } from 'node:path';
import { ensureDir, readJsonIfExists, writeJson } from '../core/fsx.mjs';
import { sha256Json } from '../core/hash.mjs';
import { withJobLock } from '../jobs/runner.mjs';
import { matchesAttempt, observeTraining } from './training-worker.mjs';
export { trainingWorkerEnv } from './training-worker.mjs';
export { renderContinuationGate } from './continuation-gate.mjs';

const positive = n => Number.isSafeInteger(n) && n > 0;
const named = s => typeof s === 'string' && s.trim().length > 0;
const iso = ms => new Date(ms).toISOString();
const notified = (s, event) => s.notices.some(n => n.index === s.index && n.event === event);

export function continuation(dir, policy) {
  const p = structuredClone(policy);
  if (!named(dir) || !named(p?.project) || !named(p.model) || !named(p.notifier) ||
      !positive(p.deadlineMs) || !positive(p.batchMs) || !positive(p.maxSteps) ||
      !positive(p.receiptMs) || !positive(p.computeMs) ||
      !Array.isArray(p.phases) || !p.phases.length ||
      new Set(p.phases.map(x => x.name)).size !== p.phases.length ||
      p.phases.some(x => !named(x.name) || !Number.isSafeInteger(x.reserveMs) || x.reserveMs < 0)) {
    throw new Error('Invalid continuation policy');
  }
  for (const { training, reserveMs } of p.phases) {
    if (training !== undefined && (!reserveMs || !positive(training?.stallMs) || !positive(training?.maxSteps))) {
      throw new Error('Invalid training phase');
    }
  }
  const digest = sha256Json(p);
  const file = join(dir, 'continuation.json');
  const route = job => job?.enabled === true && job.model === p.model &&
    Array.isArray(job.fallbacks) && !job.fallbacks.length;
  async function locked(fn) {
    await ensureDir(dir);
    return withJobLock(dir, 'continuation', async held => {
      const s = await readJsonIfExists(file);
      if (s && s.policy !== digest) throw new Error('Changed continuation policy');
      async function save(state) {
        await held();
        // A role that cannot dispatch must leave the request due for its owner.
        // Give the read-only gate a separate wake-up even if no revision changes.
        const watch = p.phases[state.index].training;
        if (watch && state.status === 'active') {
          const due = Date.parse(state.nextDueAt);
          if (!state.inFlight) state.handoffAt ??= due;
          const since = state.inFlight?.progressAt ?? state.handoffAt;
          const event = state.inFlight ? 'stalled' : 'handoff-stalled';
          state.watchAt = Math.min(p.deadlineMs, state.challenge?.until ?? Infinity,
            notified(state, event) ? Infinity : since + watch.stallMs);
          if (due > state.watchAt) state.nextDueAt = iso(state.watchAt);
        } else {
          delete state.watchAt;
        }
        await writeJson(file, state);
      }
      return fn(s, save, held);
    });
  }
  function init() {
    return locked(async (s, save) => {
      if (s) return s;
      const initial = { policy: digest, revision: 0, index: 0, phase: p.phases[0].name,
        status: 'active', nextDueAt: iso(Date.now()), remainingMs: p.computeMs, notices: [] };
      await save(initial);
      return initial;
    });
  }
  // The notifier reads only its own live scheduler record.
  function attest(nonce, job) {
    return locked(async (s, save) => {
      if (s?.status !== 'active' || !s.challenge || s.challenge.nonce !== nonce || s.challenge.confirmed ||
          Date.now() >= s.challenge.until || !route(job) || job.id !== p.notifier ||
          job.delivery?.mode !== 'announce' || job.delivery.target !== 'owner') {
        throw new Error('Invalid or stale attestation');
      }
      s.challenge.confirmed = true;
      s.nextDueAt = iso(Date.now());
      s.revision++;
      await save(s);
    });
  }
  async function tick(job, step, { prepareOnly = false } = {}) {
    if (!route(job) || typeof step !== 'function') throw new Error('Invalid route or step');
    return locked(async (s, save, held) => {
      if (!s) throw new Error('Call init first');
      const stop = Math.min(Date.now() + p.batchMs, p.deadlineMs);
      async function commit(event, delay = 0, advance = false) {
        s.revision++;
        if (s.status !== 'active') delete s.challenge;
        s.nextDueAt = s.status === 'active' ? iso(Math.min(Date.now() + delay, p.deadlineMs)) : null;
        if (event && !notified(s, event)) {
          s.notices.push({ index: s.index, phase: s.phase, event, revision: s.revision });
        }
        if (advance) s.phase = p.phases[++s.index].name;
        await save(s);
      }
      async function block(reason) {
        s.status = 'blocked';
        s.reason = reason;
        await commit('blocked');
      }
      for (let i = 0; i < p.maxSteps && s.status === 'active'; i++) {
        const now = Date.now();
        if (now >= p.deadlineMs) { await block('deadline'); break; }
        if (Date.parse(s.nextDueAt) > now) break;
        if (now >= stop) {
          // A due tick that made no progress still needs a new trigger revision.
          if (i === 0) await commit();
          break;
        }
        const { reserveMs, training } = p.phases[s.index];
        const recovering = Boolean(s.inFlight);
        // Preparation may report missing observations, never inspect or
        // redispatch the request. A quiet tick must not reset gate recovery.
        if (prepareOnly && reserveMs && recovering) {
          if (training && now - s.inFlight.progressAt >= training.stallMs && !notified(s, 'stalled')) {
            await commit('stalled');
          }
          break;
        }
        if (training && !recovering) {
          s.handoffAt ??= Date.parse(s.nextDueAt);
          if (now - s.handoffAt >= training.stallMs && !notified(s, 'handoff-stalled')) {
            await commit('handoff-stalled');
          }
        }
        let confirmedUntil = Infinity;
        if (!recovering && reserveMs) {
          if (reserveMs > s.remainingMs || reserveMs > p.deadlineMs - now) {
            await block('compute or deadline'); break;
          }
          if (!s.challenge || now >= s.challenge.until) {
            s.challenge = { nonce: randomUUID(), until: Math.min(now + p.receiptMs, p.deadlineMs) };
            await commit(); break;
          }
          if (!s.challenge.confirmed) { await commit(null, Math.min(30000, s.challenge.until - now)); break; }
          if (prepareOnly) break;
          confirmedUntil = s.challenge.until;
          delete s.challenge;
          s.remainingMs -= reserveMs;
        }
        if (!recovering) {
          s.inFlight = { requestId: randomUUID(), reservedMs: reserveMs };
          if (training) Object.assign(s.inFlight, { step: 0, checkpointStep: 0, progressAt: now });
          await commit(); // Consume once before any side effect.
        }
        await held();
        const dispatchAt = Date.now();
        const expired = dispatchAt >= p.deadlineMs;
        const cannotFit = !recovering && reserveMs > p.deadlineMs - dispatchAt;
        if (expired || cannotFit || dispatchAt >= stop || dispatchAt >= confirmedUntil) {
          // Only this invocation can prove its new request never reached step.
          // An earlier request may already be running, even after a crash.
          if (!recovering) {
            delete s.inFlight;
            s.remainingMs += reserveMs;
          }
          if (expired) await block('deadline');
          else if (cannotFit) await block('compute or deadline');
          else await commit(); // Yield. A new reservation needs a fresh attestation.
          break;
        }
        const result = await step({ ...s.inFlight, phase: s.phase, model: p.model,
          reconcileOnly: recovering, batchEndMs: stop, deadlineMs: p.deadlineMs });
        // A batch boundary only limits the next call. A late result cannot
        // advance the project. Retain the request for independent inspection.
        if (Date.now() >= p.deadlineMs) { await block('deadline'); break; }
        if (result?.status === 'waiting' && positive(result.delayMs)) {
          if (training) {
            const observation = observeTraining(s.inFlight, result, training, Date.now());
            if (observation.error) await block(observation.error);
            else await commit(observation.event, observation.delay);
            break;
          }
          await commit(result.started === true ? 'started' : null, result.delayMs);
          break;
        }
        if (result?.status !== 'passed') {
          await block(named(result?.reason) ? result.reason : 'unverified result'); break;
        }
        if (training && (result.requestId !== s.inFlight.requestId || result.terminal !== 'succeeded' ||
            !matchesAttempt(s.inFlight, result.attemptId))) {
          await block('missing successful training receipt'); break;
        }
        delete s.inFlight;
        delete s.handoffAt;
        if (s.index === p.phases.length - 1) {
          if (result.accepted !== true) await block('objective not accepted');
          else { s.status = 'complete'; await commit('accepted'); }
          break;
        }
        await commit(reserveMs || result.milestone === true ? 'passed' : null, 0, true);
      }
      return structuredClone(s);
    });
  }
  return { file, init, attest, tick };
}
