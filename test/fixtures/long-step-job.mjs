// Test fixture: a job whose only step never finishes. The test SIGKILLs this
// process mid-step to check that time spent inside a step is still recorded.
import { runJob } from '../../src/jobs/runner.mjs';

const [root, heartbeatMs] = process.argv.slice(2);
await runJob({
  jobId: 'j', kind: 'test', root, heartbeatMs: Number(heartbeatMs), budget: { maxWallClockMs: 600000 },
  steps: [{ name: 'forever', run: () => new Promise(() => { setInterval(() => {}, 1000); }) }],
});
