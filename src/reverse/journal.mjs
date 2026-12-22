import { join } from 'node:path';
import { ensureDir, readJsonIfExists, writeJson } from '../core/fsx.mjs';
import { sha256Json as digest } from '../core/hash.mjs';
import { withJobLock } from '../jobs/runner.mjs';

// Replay the same program, never replay an ambiguous adapter invocation.
export async function journal(dir, input, { maxCalls, signal }, run) {
  if (!Number.isSafeInteger(maxCalls) || maxCalls < 0) throw Error('Invalid call budget');
  await ensureDir(dir);
  return withJobLock(dir, 'reverse', async held => {
    const file = join(dir, 'journal.json');
    const fingerprint = digest(input);
    const missing = Symbol();
    const saved = await readJsonIfExists(file, missing);
    const state = saved === missing ? { fingerprint, calls: 0, entries: [] } : saved?.state;
    if (saved !== missing && (!state || saved.checksum !== digest(state))) throw Error('Damaged journal');
    if (state.pending) throw Error('Unresolved invocation: ' + state.pending.id);
    if (state.fingerprint !== fingerprint) throw Error('Run identity changed');
    const save = async () => {
      await held();
      await writeJson(file, { state, checksum: digest(state) });
    };
    let cursor = 0;
    async function step(stage, request, fn, metered = true) {
      const id = digest([fingerprint, cursor, stage, request]);
      const entry = state.entries[cursor++];
      if (entry) {
        if (entry.id !== id) throw Error('Replay diverged');
        return structuredClone(entry.result);
      }
      if (signal?.aborted || (metered && state.calls >= maxCalls)) {
        state.status = signal?.aborted ? 'stopped' : 'budget';
        await save();
        throw Error(state.status);
      }
      if (metered) {
        state.calls++;
        state.pending = { stage, id };
        state.status = 'running';
        await save();
        // Cancellation can arrive during the durable reservation. Only here
        // do we know for certain that the adapter has never been entered.
        if (signal?.aborted) {
          state.calls--;
          delete state.pending;
          state.status = 'stopped';
          await save();
          throw Error('stopped');
        }
      }
      let result;
      try {
        result = JSON.parse(JSON.stringify(await fn(structuredClone(request), { id, signal })));
      } catch (err) {
        state.status = 'failed';
        await save();
        throw err;
      }
      state.entries.push({ stage, id, result });
      delete state.pending;
      await save();
      return structuredClone(result);
    }
    let report;
    try {
      report = await run(step, fingerprint);
    } catch (err) {
      // Invalid evidence or incomplete scores are terminal for this transcript.
      if (!state.pending && state.status === 'running') {
        state.status = 'failed';
        await save();
      }
      throw err;
    }
    if (cursor !== state.entries.length) throw Error('Replay truncated');
    if (state.status !== 'complete') {
      state.status = 'complete';
      await save();
    }
    return { ...report, calls: state.calls, fingerprint };
  });
}
