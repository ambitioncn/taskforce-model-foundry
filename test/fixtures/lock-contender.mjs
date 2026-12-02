// Test fixture: runs one job under the run lock. mode "busy" blocks the event
// loop synchronously (like builtin training); mode "race" records whether any
// other contender was inside the step at the same time.
import fs from 'node:fs';
import path from 'node:path';
import { runJob } from '../../src/jobs/runner.mjs';

const [root, jobId, mode, ms, ttlMs] = process.argv.slice(2);
const insideDir = path.join(root, 'inside');
const step = mode === 'busy'
  ? async () => { const end = Date.now() + Number(ms); while (Date.now() < end) { /* synchronous work */ } return 'busy-done'; }
  : async () => {
    fs.mkdirSync(insideDir, { recursive: true });
    const me = path.join(insideDir, String(process.pid));
    fs.writeFileSync(me, '');
    if (fs.readdirSync(insideDir).length > 1) fs.appendFileSync(path.join(root, 'overlaps'), `${process.pid}\n`);
    await new Promise((resolve) => setTimeout(resolve, Number(ms)));
    fs.rmSync(me);
    return 'raced';
  };
try {
  const job = await runJob({ jobId, kind: 'test', root, steps: [{ name: 'a', run: step }], lock: { ttlMs: Number(ttlMs), refreshMs: 50 } });
  console.log(JSON.stringify({ ok: true, state: job.state, replayed: job.replayed === true }));
} catch (err) {
  console.log(JSON.stringify({ ok: false, code: err.code ?? null, message: err.message }));
}
