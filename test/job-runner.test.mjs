import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {
  runJob, readJobState, readAuditLog, assertTransition, isTerminal, redactForAudit,
  JobBudget, BudgetExceededError, JobCancelledError, JOB_STATES,
} from '../src/jobs/runner.mjs';

const ROOT = '.tmf-run/test-job-runner';

async function freshRoot(name) {
  const root = `${ROOT}/${name}`;
  await fs.rm(root, { recursive: true, force: true });
  return root;
}

function counterSteps(log) {
  return [
    { name: 'prepare', run: async () => { log.push('prepare'); return { records: 2 }; } },
    { name: 'train', run: async ({ outputs }) => { log.push('train'); return { steps: outputs.prepare.records * 2 }; } },
    { name: 'report', run: async ({ outputs }) => { log.push('report'); return { trained: outputs.train.steps }; } },
  ];
}

test('state machine only allows declared transitions', () => {
  assert.equal(assertTransition('pending', 'running'), 'running');
  assert.equal(assertTransition('running', 'budget_exceeded'), 'budget_exceeded');
  assert.throws(() => assertTransition('succeeded', 'running'), /illegal job state transition/);
  assert.throws(() => assertTransition('pending', 'succeeded'), /illegal job state transition/);
  assert.throws(() => assertTransition('running', 'paused'), /unknown job state/);
  assert.equal(isTerminal('running'), false);
  assert.ok(JOB_STATES.every((s) => typeof s === 'string'));
});

test('a job runs every step, persists state and writes an audit trail', async () => {
  const root = await freshRoot('happy');
  const log = [];
  const result = await runJob({ jobId: 'job-1', kind: 'train', root, steps: counterSteps(log), input: { seed: 7 } });

  assert.equal(result.state, 'succeeded');
  assert.equal(result.replayed, false);
  assert.deepEqual(result.result, { trained: 4 });
  assert.deepEqual(log, ['prepare', 'train', 'report']);

  const state = await readJobState(root, 'job-1');
  assert.equal(state.state, 'succeeded');
  assert.deepEqual(state.completedSteps.map((s) => s.name), ['prepare', 'train', 'report']);

  const audit = await readAuditLog(root, 'job-1');
  const events = audit.map((row) => row.event);
  assert.equal(events[0], 'job.started');
  assert.equal(events.at(-1), 'job.succeeded');
  assert.equal(events.filter((e) => e === 'step.succeeded').length, 3);
  assert.ok(audit.every((row) => typeof row.ts === 'string' && row.jobId === 'job-1'));
});

test('replaying a succeeded job reuses the stored result without redoing side effects', async () => {
  const root = await freshRoot('replay');
  const log = [];
  await runJob({ jobId: 'job-1', kind: 'train', root, steps: counterSteps(log), input: { seed: 7 } });
  const again = await runJob({ jobId: 'job-1', kind: 'train', root, steps: counterSteps(log), input: { seed: 7 } });

  assert.equal(again.replayed, true);
  assert.equal(again.state, 'succeeded');
  assert.deepEqual(again.result, { trained: 4 });
  assert.deepEqual(log, ['prepare', 'train', 'report'], 'no step re-executed on replay');
});

test('reusing a job id with different input is rejected instead of corrupting history', async () => {
  const root = await freshRoot('digest');
  const log = [];
  await runJob({ jobId: 'job-1', kind: 'train', root, steps: counterSteps(log), input: { seed: 7 } });
  await assert.rejects(
    runJob({ jobId: 'job-1', kind: 'train', root, steps: counterSteps(log), input: { seed: 8 } }),
    /different input\/plan digest/,
  );
});

test('a crashed job resumes from its last completed step', async () => {
  const root = await freshRoot('resume');
  const log = [];
  const failing = [
    { name: 'prepare', run: async () => { log.push('prepare'); return { records: 2 }; } },
    { name: 'train', run: async () => { log.push('train-boom'); throw new Error('disk full'); } },
    { name: 'report', run: async () => { log.push('report'); return { ok: true }; } },
  ];
  await assert.rejects(runJob({ jobId: 'job-2', kind: 'train', root, steps: failing, input: {} }), /disk full/);

  let failed = await readJobState(root, 'job-2');
  assert.equal(failed.state, 'failed');
  assert.equal(failed.error.step, 'train');
  assert.deepEqual(failed.completedSteps.map((s) => s.name), ['prepare']);

  const fixed = [
    failing[0],
    { name: 'train', run: async ({ outputs }) => { log.push('train-ok'); return { steps: outputs.prepare.records }; } },
    { name: 'report', run: async ({ outputs }) => { log.push('report'); return { trained: outputs.train.steps }; } },
  ];
  // The failed state is terminal, so resuming is a fresh attempt over the same
  // job directory: completed steps are skipped, the rest runs.
  await fs.writeFile(`${root}/job-2/state.json`, JSON.stringify({ ...failed, state: 'pending' }));
  const resumed = await runJob({ jobId: 'job-2', kind: 'train', root, steps: fixed, input: {} });

  assert.equal(resumed.state, 'succeeded');
  assert.equal(resumed.attempt, 2);
  assert.deepEqual(resumed.result, { trained: 2 });
  assert.deepEqual(log, ['prepare', 'train-boom', 'train-ok', 'report'], 'prepare was not re-run');
  const audit = await readAuditLog(root, 'job-2');
  assert.ok(audit.some((row) => row.event === 'job.resumed'));
  assert.ok(audit.some((row) => row.event === 'step.skipped' && row.step === 'prepare'));
});

test('cancellation stops the job at a step boundary and records it', async () => {
  const root = await freshRoot('cancel');
  const controller = new AbortController();
  const log = [];
  const steps = [
    { name: 'prepare', run: async () => { log.push('prepare'); controller.abort('operator cancelled'); return { records: 1 }; } },
    { name: 'train', run: async () => { log.push('train'); return { steps: 1 }; } },
  ];
  await assert.rejects(
    runJob({ jobId: 'job-3', kind: 'train', root, steps, signal: controller.signal }),
    (err) => err instanceof JobCancelledError && err.code === 'JOB_CANCELLED',
  );
  assert.deepEqual(log, ['prepare'], 'no step started after cancellation');
  const state = await readJobState(root, 'job-3');
  assert.equal(state.state, 'cancelled');
  assert.deepEqual(state.completedSteps.map((s) => s.name), ['prepare']);
  const audit = await readAuditLog(root, 'job-3');
  assert.ok(audit.some((row) => row.event === 'job.cancelled'));
});

test('budget caps stop a job before the over-budget step spends anything', async () => {
  const root = await freshRoot('budget');
  const log = [];
  const steps = [
    { name: 'a', cost: { tokens: 400 }, run: async () => { log.push('a'); return 1; } },
    { name: 'b', cost: { tokens: 400 }, run: async () => { log.push('b'); return 2; } },
    { name: 'c', cost: { tokens: 400 }, run: async () => { log.push('c'); return 3; } },
  ];
  await assert.rejects(
    runJob({ jobId: 'job-4', kind: 'train', root, steps, budget: { maxTokens: 900 } }),
    (err) => err instanceof BudgetExceededError && err.details.limit === 'maxTokens',
  );
  assert.deepEqual(log, ['a', 'b'], 'the step that would exceed the cap never ran');
  const state = await readJobState(root, 'job-4');
  assert.equal(state.state, 'budget_exceeded');
  assert.equal(state.budget.usage.tokens, 800);
  const audit = await readAuditLog(root, 'job-4');
  assert.ok(audit.some((row) => row.event === 'job.budget_exceeded' && row.limit === 'maxTokens'));
});

test('step count and cost caps are enforced independently', () => {
  const budget = new JobBudget({ maxSteps: 2, maxCostUsd: 1 }).start(0);
  budget.charge({ steps: 1, costUsd: 0.4 }, 0);
  budget.charge({ steps: 1, costUsd: 0.4 }, 0);
  assert.throws(() => budget.charge({ steps: 1 }, 0), /steps 3 > 2/);
  const wall = new JobBudget({ maxWallClockMs: 50 }).start(0);
  assert.throws(() => wall.charge({ steps: 1 }, 100), /wallClockMs 100 > 50/);
});

test('audit payloads are redacted: credential keys dropped, PII masked', async () => {
  const redacted = redactForAudit({
    apiKey: 'sk-live-123456',
    nested: { authorization: 'Bearer abc', note: 'contact alice@example.com now' },
    list: ['token ok', 'ring 4111 1111 1111 1111'],
    count: 3,
  });
  assert.equal(redacted.apiKey, '[REDACTED]');
  assert.equal(redacted.nested.authorization, '[REDACTED]');
  assert.ok(!redacted.nested.note.includes('alice@example.com'));
  assert.ok(!redacted.list[1].includes('4111 1111 1111 1111'));
  assert.equal(redacted.count, 3);

  const root = await freshRoot('redact');
  const steps = [{
    name: 'leaky',
    run: async ({ audit }) => {
      await audit('step.note', { password: 'hunter2', email: 'bob@example.com' });
      return { ok: true };
    },
  }];
  await runJob({ jobId: 'job-5', kind: 'train', root, steps });
  const raw = await fs.readFile(`${root}/job-5/audit.jsonl`, 'utf8');
  assert.ok(!raw.includes('hunter2'));
  assert.ok(!raw.includes('bob@example.com'));
  assert.ok(raw.includes('[REDACTED]'));
});

test('runJob validates its own contract', async () => {
  const root = await freshRoot('validate');
  await assert.rejects(runJob({ kind: 'train', root, steps: [{ name: 'a', run: async () => 1 }] }), /requires jobId/);
  await assert.rejects(runJob({ jobId: 'j', kind: 'train', root, steps: [] }), /at least one step/);
  await assert.rejects(runJob({ jobId: 'j', kind: 'train', root, steps: [{ name: 'a' }] }), /requires \{ name, run \}/);
});

test('wall-clock budget accumulates across cancel and resume', async () => {
  const root = await freshRoot('wallclock-resume');
  let clock = 0;
  const now = () => clock;
  // Four 80 ms steps against a 200 ms budget. Uninterrupted, the charge before
  // the fourth step (at 240 ms) exceeds it; pausing between steps must not
  // reset the clock and let the job finish.
  const steps = ['a', 'b', 'c', 'd'].map((name) => ({ name, cost: { steps: 1 }, run: async () => { clock += 80; return name; } }));
  const runOnce = async () => {
    const controller = new AbortController();
    // Cancel right after the next step completes, as an operator would.
    const wrapped = steps.map((step) => ({ ...step, run: async (ctx) => { const out = await step.run(ctx); controller.abort('pause'); return out; } }));
    return runJob({ jobId: 'j', kind: 'test', root, steps: wrapped, budget: { maxWallClockMs: 200 },
      signal: controller.signal, now, resumeCancelled: true }).catch((err) => err);
  };
  let outcome;
  for (let attempt = 0; attempt < 6; attempt++) {
    outcome = await runOnce();
    const state = await readJobState(root, 'j');
    if (['budget_exceeded', 'succeeded'].includes(state.state)) break;
  }
  const state = await readJobState(root, 'j');
  assert.equal(state.state, 'budget_exceeded', JSON.stringify(state.budget));
  assert.equal(state.budget.usage.wallClockMs, 240, 'every attempt\'s time is counted');
  assert.ok(outcome instanceof Error);
});

test('a resume cannot raise or remove a recorded budget limit', async () => {
  const root = await freshRoot('frozen-limits');
  const controller = new AbortController();
  const steps = [
    { name: 'a', run: async () => { controller.abort('pause'); return 1; } },
    { name: 'b', run: async () => 2 },
  ];
  await runJob({ jobId: 'j', kind: 'test', root, steps, budget: { maxSteps: 5 }, signal: controller.signal }).catch(() => null);
  assert.equal((await readJobState(root, 'j')).state, 'cancelled');
  for (const budget of [{ maxSteps: 50 }, { maxSteps: null }]) {
    await assert.rejects(() => runJob({ jobId: 'j', kind: 'test', root, steps, budget, resumeCancelled: true }), /cannot raise or remove/);
  }
  const done = await runJob({ jobId: 'j', kind: 'test', root, steps, budget: { maxSteps: 4 }, resumeCancelled: true });
  assert.equal(done.state, 'succeeded');
});

test('a torn audit line is reported without hiding the rest of the log, and later appends stay readable', async () => {
  const root = await freshRoot('torn-audit');
  await runJob({ jobId: 'j', kind: 'test', root, steps: [{ name: 'a', run: async () => 1 }] });
  const file = `${root}/j/audit.jsonl`;
  const before = (await readAuditLog(root, 'j')).length;
  assert.ok(before > 0);
  await fs.appendFile(file, '{"event":"half-writ'); // crash mid-append
  const { appendJsonl } = await import('../src/core/fsx.mjs');
  await appendJsonl(file, { event: 'after.crash' });
  const rows = await readAuditLog(root, 'j');
  assert.equal(rows.filter((row) => row.event !== 'audit.torn_line').length, before + 1);
  assert.ok(rows.some((row) => row.event === 'after.crash'));
  assert.equal(rows.filter((row) => row.event === 'audit.torn_line').length, 1);
});

test('resume=false refuses an existing job id instead of overwriting its history', async () => {
  const root = await freshRoot('no-resume');
  const steps = [{ name: 'a', run: async () => 1 }, { name: 'b', run: async () => 2 }];
  await assert.rejects(() => runJob({ jobId: 'j', kind: 'test', root, steps, budget: { maxSteps: 1 } }), BudgetExceededError);
  assert.equal((await readJobState(root, 'j')).state, 'budget_exceeded');
  await assert.rejects(
    () => runJob({ jobId: 'j', kind: 'test', root, steps, input: { changed: true }, budget: {}, resume: false }),
    (err) => err.code === 'JOB_EXISTS',
  );
  const state = await readJobState(root, 'j');
  assert.equal(state.state, 'budget_exceeded', 'history is untouched');
  assert.equal(state.attempt, 1);
  // A fresh id still runs with resume=false.
  assert.equal((await runJob({ jobId: 'fresh', kind: 'test', root, steps, resume: false })).state, 'succeeded');
});

test('time spent inside a step survives a hard kill of the worker', async () => {
  const { spawn } = await import('node:child_process');
  const root = await freshRoot('hard-kill');
  const fixture = new URL('./fixtures/long-step-job.mjs', import.meta.url).pathname;
  const child = spawn(process.execPath, [fixture, root, '100'], { stdio: 'ignore' });
  await new Promise((resolve) => setTimeout(resolve, 1500));
  child.kill('SIGKILL');
  await new Promise((resolve) => child.on('exit', resolve));
  const state = await readJobState(root, 'j');
  assert.equal(state.state, 'running', 'a SIGKILLed worker leaves the job running');
  assert.ok(state.budget.usage.wallClockMs >= 900, `recorded wall clock ${state.budget.usage.wallClockMs}ms of ~1500ms`);
});

test('one failed state write does not poison every later state write', async () => {
  const root = await freshRoot('write-queue');
  const jobDir = `${root}/j`;
  // A step that makes the job dir briefly unwritable while heartbeats fire.
  const steps = [{ name: 'flaky', run: async () => {
    await fs.rename(jobDir, `${jobDir}.away`);
    await fs.writeFile(jobDir, 'not a directory'); // heartbeat writes now fail
    await new Promise((resolve) => setTimeout(resolve, 120));
    await fs.rm(jobDir);
    await fs.rename(`${jobDir}.away`, jobDir);
    return 'done';
  } }];
  const result = await runJob({ jobId: 'j', kind: 'test', root, steps, heartbeatMs: 20 });
  assert.equal(result.state, 'succeeded');
  const state = await readJobState(root, 'j');
  assert.equal(state.state, 'succeeded');
  assert.deepEqual(state.completedSteps.map((s) => s.name), ['flaky']);
});

test('a job id can only be run by one process at a time; a dead owner\'s lock is taken over', async () => {
  const root = await freshRoot('job-lock');
  let release;
  const blocked = new Promise((resolve) => { release = resolve; });
  const first = runJob({ jobId: 'j', kind: 'test', root, steps: [{ name: 'a', run: () => blocked }] });
  await new Promise((resolve) => setTimeout(resolve, 50));
  await assert.rejects(() => runJob({ jobId: 'j', kind: 'test', root, steps: [{ name: 'a', run: async () => 1 }] }),
    (err) => err.code === 'JOB_LOCKED');
  release('done');
  assert.equal((await first).state, 'succeeded');
  // A lock left behind by a process that no longer exists is stale.
  const { spawnSync } = await import('node:child_process');
  const deadPid = spawnSync(process.execPath, ['-e', '0']).pid;
  const os = await import('node:os');
  await fs.mkdir(`${root}/k/run.lock`, { recursive: true });
  await fs.writeFile(`${root}/k/run.lock/owner.json`, JSON.stringify({ pid: deadPid, host: os.hostname() }));
  assert.equal((await runJob({ jobId: 'k', kind: 'test', root, steps: [{ name: 'a', run: async () => 1 }] })).state, 'succeeded');
  await assert.rejects(fs.access(`${root}/k/run.lock`), 'the lock is released after the run');
});

test('lease lock: owner-less, foreign-host and own-pid leftovers expire; a live lease is respected and refreshed', async () => {
  const os = await import('node:os');
  const steps = [{ name: 'a', run: async () => 1 }];
  const root = await freshRoot('lease');
  const lock = (job) => `${root}/${job}/run.lock`;
  const ttl = { ttlMs: 200, refreshMs: 50 };
  const old = new Date(Date.now() - 1000);
  // 1. Crash between mkdir and the owner write: no owner.json.
  await fs.mkdir(lock('ownerless'), { recursive: true });
  await assert.rejects(() => runJob({ jobId: 'ownerless', kind: 't', root, steps, lock: ttl }), (e) => e.code === 'JOB_LOCKED');
  await fs.utimes(lock('ownerless'), old, old);
  assert.equal((await runJob({ jobId: 'ownerless', kind: 't', root, steps, lock: ttl })).state, 'succeeded');
  // 2. A restarted container: same pid as this process, or another hostname.
  for (const [job, owner] of [['ownpid', { pid: process.pid, host: os.hostname() }], ['otherhost', { pid: 1, host: 'previous-pod' }]]) {
    await fs.mkdir(lock(job), { recursive: true });
    await fs.writeFile(`${lock(job)}/owner.json`, JSON.stringify({ ...owner, heartbeatAt: old.toISOString() }));
    assert.equal((await runJob({ jobId: job, kind: 't', root, steps, lock: ttl })).state, 'succeeded', job);
  }
  // 3. A live holder keeps its lease alive past the TTL by refreshing it.
  let release;
  const blocked = new Promise((resolve) => { release = resolve; });
  const holder = runJob({ jobId: 'live', kind: 't', root, steps: [{ name: 'a', run: () => blocked }], lock: ttl });
  await new Promise((resolve) => setTimeout(resolve, 500));
  await assert.rejects(() => runJob({ jobId: 'live', kind: 't', root, steps, lock: ttl }), (e) => e.code === 'JOB_LOCKED');
  release(1);
  assert.equal((await holder).state, 'succeeded');
  // 4. Replaying a finished job needs no lock, even if a stray one exists.
  await fs.mkdir(lock('live'), { recursive: true });
  assert.equal((await runJob({ jobId: 'live', kind: 't', root, steps, lock: ttl })).replayed, true);
});


test('audit redaction keeps machine identifiers verbatim but still redacts PII in other fields', () => {
  const id = '59989148-7549-4549-8618-308047360571'; // its digit run passes the card checksum
  const out = redactForAudit({ attemptId: id, requestId: 'a'.repeat(24), reportDigest: 'f'.repeat(64), note: `card 4111 1111 1111 1111 for ${id}` });
  assert.equal(out.attemptId, id);
  assert.equal(out.requestId, 'a'.repeat(24));
  assert.equal(out.reportDigest, 'f'.repeat(64));
  assert.match(out.note, /\[REDACTED:CARD\]/);
  // An "Id" key whose value is free text (not an identifier shape) is still redacted.
  assert.doesNotMatch(redactForAudit({ ownerId: 'alice@corp.com' }).ownerId, /alice@corp\.com/);
});

const contender = new URL('./fixtures/lock-contender.mjs', import.meta.url).pathname;
async function runContender(args) {
  const { spawn } = await import('node:child_process');
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [contender, ...args.map(String)], { stdio: ['ignore', 'pipe', 'inherit'] });
    let out = '';
    child.stdout.on('data', (chunk) => { out += chunk; });
    child.on('exit', () => resolve(JSON.parse(out.trim().split('\n').pop())));
  });
}

test('a live holder whose event loop is blocked past the TTL keeps its lock', async () => {
  const root = await freshRoot('busy-holder');
  const holder = runContender([root, 'j', 'busy', 2000, 300]);
  await new Promise((resolve) => setTimeout(resolve, 1200)); // holder's heartbeat is now > TTL old
  const second = await runContender([root, 'j', 'race', 10, 300]);
  assert.equal(second.code, 'JOB_LOCKED', 'a live run on this host is never taken over');
  assert.equal((await holder).state, 'succeeded');
});

test('processes racing to take over one stale lock never run the step together', async () => {
  const root = await freshRoot('takeover-race');
  const os = await import('node:os');
  const { spawnSync } = await import('node:child_process');
  for (let trial = 0; trial < 20; trial += 1) {
    const job = `t${trial}`;
    const deadPid = spawnSync(process.execPath, ['-e', '0']).pid;
    await fs.mkdir(`${root}/${job}/run.lock`, { recursive: true });
    await fs.writeFile(`${root}/${job}/run.lock/owner.json`, JSON.stringify({ token: 'dead', pid: deadPid, host: os.hostname() }));
    const results = await Promise.all(Array.from({ length: 8 }, () => runContender([root, job, 'race', 150, 30000])));
    // A contender that starts after the winner finished replays the finished
    // job (ok, replayed) without running it; exactly one contender runs it.
    assert.equal(results.filter((r) => r.ok && !r.replayed).length, 1, `trial ${trial}: exactly one runner (${JSON.stringify(results)})`);
    const started = (await readAuditLog(root, job)).filter((row) => row.event === 'step.started').length;
    assert.equal(started, 1, `trial ${trial}: the step ran exactly once`);
    for (const r of results.filter((r) => !r.ok)) assert.equal(r.code, 'JOB_LOCKED', `trial ${trial}: ${r.message}`);
    // Nothing is left behind: no lease, no takeover mutex, no moved-aside copies.
    const leftovers = (await fs.readdir(`${root}/${job}`)).filter((name) => name.startsWith('run.lock'));
    assert.deepEqual(leftovers, [], `trial ${trial}: leftover lock entries`);
  }
  await assert.rejects(fs.access(`${root}/overlaps`), 'no two contenders were ever inside the step together');
});

test('a run whose lease is taken over commits nothing further', async () => {
  const root = await freshRoot('fenced');
  const steps = [{ name: 'a', run: async () => {
    // Simulate a takeover by another runner while this step runs.
    const file = `${root}/j/run.lock/owner.json`;
    const owner = JSON.parse(await fs.readFile(file, 'utf8'));
    await fs.writeFile(file, JSON.stringify({ ...owner, token: 'someone-else' }));
    return 1;
  } }];
  await assert.rejects(() => runJob({ jobId: 'j', kind: 'test', root, steps }), (err) => err.code === 'JOB_LOCKED');
  const state = await readJobState(root, 'j');
  assert.deepEqual(state.completedSteps, [], 'the step result was not committed');
});

test('a runner that lost its lease writes no terminal state on the failure path either', async () => {
  const root = await freshRoot('fenced-failure');
  await runJob({ jobId: 'j', kind: 'test', root, steps: [{ name: 'a', run: async () => 1 }], resume: true })
    .catch(() => null);
  const root2 = await freshRoot('fenced-failure-2');
  const steps = [{ name: 'a', run: async () => {
    const file = `${root2}/j/run.lock/owner.json`;
    const owner = JSON.parse(await fs.readFile(file, 'utf8'));
    await fs.writeFile(file, JSON.stringify({ ...owner, token: 'new-holder' }));
    throw new Error('step failed after losing the lease');
  } }];
  await assert.rejects(() => runJob({ jobId: 'j', kind: 'test', root: root2, steps }), (err) => err.code === 'JOB_LOCKED');
  const state = await readJobState(root2, 'j');
  assert.equal(state.state, 'running', 'the fenced-out runner did not record failed over the new holder');
});

test('the same job reached through a symlinked run root is still locked within one process', async () => {
  const root = await freshRoot('symlink-lock');
  await fs.mkdir(root, { recursive: true });
  const alias = `${root}-alias`;
  await fs.rm(alias, { force: true, recursive: true });
  await fs.symlink(fs.realpath ? await fs.realpath(root) : root, alias);
  let release;
  const blocked = new Promise((resolve) => { release = resolve; });
  const first = runJob({ jobId: 'j', kind: 'test', root, steps: [{ name: 'a', run: () => blocked }] });
  await new Promise((resolve) => setTimeout(resolve, 50));
  await assert.rejects(() => runJob({ jobId: 'j', kind: 'test', root: alias, steps: [{ name: 'a', run: async () => 1 }] }),
    (err) => err.code === 'JOB_LOCKED');
  release(1);
  assert.equal((await first).state, 'succeeded');
  await fs.rm(alias, { force: true });
});

test('without a recorded process start time, a live owner keeps its lease', async () => {
  const os = await import('node:os');
  const { spawn } = await import('node:child_process');
  const root = await freshRoot('no-start-time');
  const sleeper = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 20000)'], { stdio: 'ignore' });
  try {
    await fs.mkdir(`${root}/j/run.lock`, { recursive: true });
    const stale = new Date(Date.now() - 60000).toISOString();
    await fs.writeFile(`${root}/j/run.lock/owner.json`, JSON.stringify({ token: 't', pid: sleeper.pid, host: os.hostname(), startTime: null, heartbeatAt: stale }));
    await assert.rejects(() => runJob({ jobId: 'j', kind: 't', root, steps: [{ name: 'a', run: async () => 1 }], lock: { ttlMs: 1000 } }),
      (err) => err.code === 'JOB_LOCKED');
  } finally {
    sleeper.kill();
  }
});
