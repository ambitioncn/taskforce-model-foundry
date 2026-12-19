import { readJson } from '../core/fsx.mjs';
import { sha256File, sha256Json } from '../core/hash.mjs';

function changed(what, file) {
  const err = new Error(`${what} ${file ?? '<missing>'} changed after training (its digest differs from the one the job recorded)`);
  err.code = 'CHECKPOINT_CHANGED';
  return err;
}

async function checkFile(what, file, recorded, actual) {
  if (recorded == null) return; // Older jobs did not record every digest.
  if (!file) throw changed(what, file);
  try {
    if ((actual ?? await sha256File(file)) !== recorded) throw changed(what, file);
  } catch (err) {
    if (err.code === 'ENOENT') throw changed(what, file);
    throw err;
  }
}

// The packager passes the staged file and its already computed digest. Never
// re-read the source to decide whether the bytes being published are valid.
export async function assertDataReportAsRecorded(artifacts, file = artifacts.dataReportFile, actual) {
  if (artifacts.dataReportSha256 != null) {
    return checkFile('data report', file, artifacts.dataReportSha256, actual);
  }
  if (artifacts.dataReportDigest == null) return;
  // Legacy jobs recorded only the inner report, without the outer provenance.
  let report;
  try {
    report = (await readJson(file))?.report;
  } catch {
    throw changed('data report', file);
  }
  if (report == null || sha256Json(report) !== artifacts.dataReportDigest) throw changed('data report', file);
}

export async function assertArtifactsAsRecorded(artifacts) {
  // For hf-peft these are pointers. The packager separately checks the
  // embedded weights against the evaluation's weightsDigest.
  await checkFile('base checkpoint', artifacts.baseCheckpoint, artifacts.baseSha256);
  await checkFile('trained checkpoint', artifacts.adapterCheckpoint ?? artifacts.tunedCheckpoint, artifacts.checkpointSha256);
  await assertDataReportAsRecorded(artifacts);
}
