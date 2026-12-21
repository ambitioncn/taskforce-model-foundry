import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { renderContinuationGate } from './outer-continuation-gate.mjs';
const scriptSource = renderContinuationGate('/fixture/controller-state.json');
const HOUR = 60 * 60 * 1000;

async function evaluate({ stateFile, previous, nowMs }) {
  const exec = async () =>
    stateFile === null
      ? { status: "completed", exitCode: 1, aggregated: "cat: no such file" }
      : { status: "completed", exitCode: 0, aggregated: stateFile };
  const trigger = { state: previous };
  const realNow = Date.now;
  Date.now = () => nowMs;
  try {
    const fn = new Function("exec", "trigger", `return (async () => { ${scriptSource} })();`);
    return await fn(exec, trigger);
  } finally {
    Date.now = realNow;
  }
}

const now = Date.parse("2026-12-07T06:30:00Z");
const due = "2026-12-07T06:25:00Z"; // already due
const notDue = "2026-12-07T06:45:00Z";
const active = (over = {}) =>
  JSON.stringify({ revision: 6, status: "active", phase: "preflight", nextDueAt: due, ...over });

const cases = [];
function check(name, fn) {
  cases.push({ name, fn });
}

check("fires on first evaluation when active and due (no previous state)", async () => {
  const r = await evaluate({ stateFile: active(), previous: undefined, nowMs: now });
  assert(r.fire === true, "expected fire");
  assert(r.state.revision === 6 && r.state.firedAtMs === now, "state must record revision+firedAtMs");
  assert(/phase=preflight revision=6/.test(r.message), "message names phase/revision");
});

check("fires when revision advanced since last fire", async () => {
  const r = await evaluate({ stateFile: active(), previous: { revision: 5, firedAtMs: now - 5 * 60 * 1000 }, nowMs: now });
  assert(r.fire === true, "expected fire on changed revision");
});

check("does not fire before nextDueAt", async () => {
  const r = await evaluate({ stateFile: active({ nextDueAt: notDue }), previous: { revision: 5, firedAtMs: 0 }, nowMs: now });
  assert(r.fire === false, "must stay quiet before due");
  assert(r.state.revision === 5, "previous state preserved on quiet tick");
});

check("stays quiet when revision unchanged and under one hour since last fire", async () => {
  const r = await evaluate({ stateFile: active(), previous: { revision: 6, firedAtMs: now - 59 * 60 * 1000 }, nowMs: now });
  assert(r.fire === false, "unchanged state within an hour must not fire");
});

check("recovery fire when revision unchanged for one hour (forgotten cursor advance)", async () => {
  const r = await evaluate({ stateFile: active(), previous: { revision: 6, firedAtMs: now - HOUR }, nowMs: now });
  assert(r.fire === true, "hourly recovery must fire");
  assert.match(r.message, /^NO_PROGRESS/);
  assert(r.state.firedAtMs === now, "recovery fire resets firedAtMs");
});

check("failed payload semantics: uncommitted state keeps old revision so next tick refires", async () => {
  // OpenClaw applyTriggerRunResult() only commits trigger.state when the run status is ok.
  // Simulate: run at T fired for revision 6 but failed, so previous still holds revision 5.
  const r = await evaluate({ stateFile: active(), previous: { revision: 5, firedAtMs: now - 5 * 60 * 1000 }, nowMs: now });
  assert(r.fire === true, "retry on next tick after a failed payload");
});

check("silent when status is blocked", async () => {
  const r = await evaluate({ stateFile: active({ status: "blocked" }), previous: { revision: 5, firedAtMs: 0 }, nowMs: now });
  assert(r.fire === false, "blocked controller must not fire");
});

check("silent when status is complete", async () => {
  const r = await evaluate({ stateFile: active({ status: "complete" }), previous: { revision: 5, firedAtMs: 0 }, nowMs: now });
  assert(r.fire === false, "complete controller must not fire");
});

check("throws when state file is unreadable (scheduler records error, retries)", async () => {
  let threw = false;
  try {
    await evaluate({ stateFile: null, previous: {}, nowMs: now });
  } catch (e) {
    threw = /unreadable/.test(String(e.message));
  }
  assert(threw, "unreadable state must throw");
});

check("throws when state JSON lacks revision/phase/status", async () => {
  let threw = false;
  try {
    await evaluate({ stateFile: JSON.stringify({ status: "active" }), previous: {}, nowMs: now });
  } catch (e) {
    threw = /invalid/.test(String(e.message));
  }
  assert(threw, "invalid state must throw");
});

check("throws when nextDueAt is not parseable", async () => {
  let threw = false;
  try {
    await evaluate({ stateFile: active({ nextDueAt: "soon" }), previous: {}, nowMs: now });
  } catch (e) {
    threw = /nextDueAt/.test(String(e.message));
  }
  assert(threw, "invalid nextDueAt must throw");
});

check("path rendering treats shell metacharacters as literal filename", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'foundry-gate-'));
  try {
    const file = path.join(dir, "state ' $() `literal` file.json");
    writeFileSync(file, active());
    const exec = async ({ command }) => {
      // Only the deployment host needs a POSIX shell. Check the literal
      // command on Windows and additionally execute it on POSIX CI.
      assert.equal(command, "cat -- '" + dir.replaceAll("'", "'\\''") + path.sep + "state '\\'' $() `literal` file.json'");
      const aggregated = process.platform === 'win32' ? readFileSync(file, 'utf8')
        : execFileSync('/bin/sh', ['-c', command], { encoding: 'utf8' });
      return { status: 'completed', exitCode: 0, aggregated };
    };
    const fn = new Function('exec', 'trigger', `return (async () => { ${renderContinuationGate(file)} })();`);
    const result = await fn(exec, { state: {} });
    assert.equal(result.fire, true);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
check("rejects invalid renderer configuration", () => {
  for (const p of ['', null, 'bad\0path']) assert.throws(() => renderContinuationGate(p));
  for (const recoveryMs of [0, -1, NaN, Infinity]) {
    assert.throws(() => renderContinuationGate('/fixture/state', { recoveryMs }));
  }
});
check("rejects malformed JSON and unknown status", async () => {
  await assert.rejects(evaluate({ stateFile: '{', previous: {}, nowMs: now }));
  await assert.rejects(evaluate({ stateFile: active({ status: 'typo' }), previous: {}, nowMs: now }));
});

let failed = 0;
const results = [];
for (const c of cases) {
  try {
    const note = await c.fn();
    results.push({ name: c.name, passed: true, note: note ?? null });
  } catch (e) {
    failed += 1;
    results.push({ name: c.name, passed: false, error: String(e.message) });
  }
}
console.log(JSON.stringify({ passed: cases.length - failed, failed, cases: results }, null, 2));
process.exit(failed === 0 ? 0 : 1);
