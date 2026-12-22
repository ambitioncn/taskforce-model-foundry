import { stat } from 'node:fs/promises';
import { readJson } from '../core/fsx.mjs';

function invalid(message) {
  return Object.assign(new Error(message), { code: 'INVALID_ARGUMENT' });
}

export const normalizeAnswer = text => text.trim().replace(/<turn\|>$/u, '').trimEnd();

// Keep error messages independent of caller-supplied keys and answer text.
export function assertReferenceOutputs(sources) {
  if (!sources || typeof sources !== 'object' || Array.isArray(sources) ||
      Object.keys(sources).some(k => !['baseline', 'tuned'].includes(k))) {
    throw invalid('Expected a reference object with baseline or tuned answer arrays');
  }
  for (const side of ['baseline', 'tuned']) {
    if (!Object.hasOwn(sources, side)) continue;
    const outputs = sources[side];
    if (!Array.isArray(outputs)) throw invalid('Expected an array of reference answers for ' + side);
    for (const output of outputs) {
      if (typeof output !== 'string' || !normalizeAnswer(output)) {
        throw invalid('Expected nonempty reference answer strings for ' + side);
      }
    }
  }
}

export async function readReferenceOutputs(file, reportFile) {
  // stat follows symlinks and also detects hard links and case aliases.
  let sources;
  try {
    const input = await stat(file, { bigint: true });
    if (!input.isFile()) throw invalid('--reference-outputs must name a regular file');
    const report = await stat(reportFile, { bigint: true }).catch(err => {
      if (err.code !== 'ENOENT') throw err;
      return null;
    });
    if (file === reportFile || (report && input.dev === report.dev && input.ino === report.ino)) {
      throw invalid('--reference-outputs and the evaluation report must be different files');
    }
    sources = await readJson(file);
  } catch (err) {
    if (err.code === 'INVALID_ARGUMENT') throw err;
    // JSON.parse diagnostics can include excerpts of private answers.
    throw invalid('Cannot read --reference-outputs as JSON');
  }
  assertReferenceOutputs(sources);
  return sources;
}
