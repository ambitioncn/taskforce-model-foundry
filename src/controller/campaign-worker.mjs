import fs from 'node:fs';
import path from 'node:path';
import { readJson, writeJson } from '../core/fsx.mjs';
import { sha256Json } from '../core/hash.mjs';
import { loadCampaign, runCampaign } from './campaign.mjs';

const [, , requestFile, resultFile] = process.argv;
if (!requestFile || !resultFile) throw new Error('campaign worker requires request and result paths');
const request = await readJson(requestFile);
// The device and interpreter recorded when the campaign was started (absent
// in requests written before they were recorded: the environment then wins).
if (request.device) process.env.TMF_DEVICE = request.device;
if (request.pythonBin) process.env.TMF_PYTHON = request.pythonBin;
const controller = new AbortController();
// cancelCampaign leaves this marker before signalling. A SIGTERM without it
// comes from the system (unit stop, logout, shutdown): that is an
// interruption to continue with a plain start, not an operator cancel.
const cancelMarker = path.join(path.dirname(resultFile), 'cancel-requested.json');
let stopKind = null;
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    stopKind = signal === 'SIGINT' || fs.existsSync(cancelMarker) ? 'cancelled' : 'interrupted';
    controller.abort(new Error(stopKind === 'cancelled' ? `operator cancelled with ${signal}` : `worker stopped by ${signal}`));
  });
}
try {
  const loaded = await loadCampaign(request.planFile);
  if (sha256Json(loaded.input) !== request.inputDigest) throw new Error('campaign inputs changed after submission');
  const state = await runCampaign({ planFile: request.planFile, signal: controller.signal,
    resumeCancelled: request.resumeCancelled });
  await writeJson(resultFile, { state: state.state, attempt: request.attempt,
    resultDigest: sha256Json(state.result), finishedAt: new Date().toISOString() });
} catch (err) {
  // A trial blocked by another runner's job lock leaves the campaign resumable.
  const blocked = err?.code === 'JOB_LOCKED';
  await writeJson(resultFile, { state: controller.signal.aborted ? (stopKind ?? 'cancelled') : blocked ? 'interrupted' : 'failed',
    attempt: request.attempt, error: { code: err?.code ?? 'CAMPAIGN_WORKER_FAILED', message: err?.message ?? String(err) },
    finishedAt: new Date().toISOString() });
  process.exitCode = controller.signal.aborted ? 130 : 1;
}
