// Training job: data preparation, base checkpoint, and post-training run as
// one auditable job.
//
// The point of routing training through `runJob` is that the operator gets the
// same guarantees as every other foundry job -- durable state, a reviewable
// audit log, resume at step granularity, cooperative cancellation and hard
// budget caps -- without the training code having to re-implement any of it.
//
// Each step persists its real artifacts to disk and returns only small
// references (paths, digests, counts). That is deliberate: a resumed attempt
// reloads from those artifacts instead of trusting in-memory trainer state,
// so "resume" is the same code path as "load a checkpoint someone else wrote".

import path from 'node:path';
import crypto from 'node:crypto';
import { runJob, readAuditLog, JobCancelledError, BudgetExceededError } from './runner.mjs';
import { runDataPipeline } from '../data/pipeline.mjs';
import { buildTokenizer, encodeRecords } from '../train/dataset.mjs';
import { ensureDir, readJsonl, writeJson, readJsonIfExists, exists } from '../core/fsx.mjs';
import { sha256Json, sha256File } from '../core/hash.mjs';

export const TRAIN_JOB_KIND = 'train';

export const DEFAULT_TRAIN_JOB_OPTIONS = {
  mode: 'lora',
  seed: 'tmf-train',
  maxVocab: 256,
  maxSeqLen: 96,
};

function splitFile(dataDir, name) {
  return path.join(dataDir, `${name}.jsonl`);
}

// Charging tokens as they are actually consumed is what makes `maxTokens` a
// real cap: the throw lands inside the training loop and the runner records
// state=budget_exceeded instead of discovering the overspend afterwards.
// Refuses a batch before it trains when its tokens would cross the job's
// token cap, so an over-budget batch never reaches the weights.
function makeBeforeStepHook({ budget }) {
  return async ({ tokens }) => {
    const limit = budget.limits.maxTokens;
    if (limit === null || limit === undefined) return;
    const attempted = budget.usage.tokens + tokens;
    if (attempted > limit) {
      throw new BudgetExceededError(`budget exceeded: next batch would use tokens ${attempted} > ${limit}`, {
        limit: 'maxTokens', limitValue: limit, attempted, usage: { ...budget.usage },
      });
    }
  };
}

// Tokens an hf-peft attempt committed before it stopped without a result
// (cancel, kill, budget stop). They were spent, so they are recorded even when
// they already exceed the limit; otherwise cancel+resume would hand the next
// attempt a fresh token budget.
async function recordUnfinishedAttemptTokens({ err, budget, audit, persistBudget }) {
  if (!err?.progressFile || !err.attemptId) return 0;
  const progress = await readJsonIfExists(err.progressFile, null).catch(() => null);
  if (progress?.attemptId !== err.attemptId) return 0;
  return chargeAttemptTokens({ attemptId: err.attemptId, tokens: progress.attemptTokensSeen, reason: err.code ?? 'failed', budget, audit, persistBudget });
}

// Every attempt's tokens are charged exactly once and durably: the usage is
// persisted before the audit event that marks the attempt charged, so a crash
// in between can only over-charge (on the next reconcile), never lose tokens.
async function chargeAttemptTokens({ attemptId, tokens, reason, budget, audit, persistBudget }) {
  if (!Number.isSafeInteger(tokens) || tokens <= 0) return 0;
  budget.usage = { ...budget.usage, tokens: budget.usage.tokens + tokens };
  await persistBudget?.();
  await audit('train.attempt_tokens_charged', { attemptId, tokens, reason });
  return tokens;
}

// An attempt whose Node process was killed (SIGKILL, OOM, reboot) never reached
// the charge above. Its worker's progress file is still on disk: charge it
// before the next attempt starts, unless the audit log shows it was charged.
async function reconcileOrphanedAttempt({ progressFile, root, jobId, budget, audit, persistBudget }) {
  const progress = await readJsonIfExists(progressFile, null).catch(() => null);
  if (!progress?.attemptId) return 0;
  const charged = (await readAuditLog(root, jobId))
    .some((row) => row.event === 'train.attempt_tokens_charged' && row.attemptId === progress.attemptId);
  if (charged) return 0;
  return chargeAttemptTokens({ attemptId: progress.attemptId, tokens: progress.attemptTokensSeen, reason: 'orphaned_attempt', budget, audit, persistBudget });
}

function makeStepHook({ signal, audit, budget, auditEveryStep }) {
  let lastCharged = 0;
  return async (entry) => {
    if (signal?.aborted) throw new JobCancelledError('cancelled during training step');
    const delta = Math.max(0, entry.tokens - lastCharged);
    lastCharged = entry.tokens;
    budget.charge({ tokens: delta });
    if (auditEveryStep > 0 && entry.step % auditEveryStep === 0) {
      await audit('train.step', { step: entry.step, loss: entry.loss, lr: entry.lr, tokens: entry.tokens });
    }
  };
}

/**
 * The input a training job's digest binds: the same configuration always
 * yields the same digest, so evaluate/export can check that a config still
 * describes the job they read (and refuse when it was edited since).
 */
export function trainJobInput({
  backendId, datasets, dataConfig = {}, modelConfig = {}, hyper = {}, trainBudget = {}, externalQuality = null,
  mode = DEFAULT_TRAIN_JOB_OPTIONS.mode, seed = DEFAULT_TRAIN_JOB_OPTIONS.seed,
  maxVocab = DEFAULT_TRAIN_JOB_OPTIONS.maxVocab, maxSeqLen = DEFAULT_TRAIN_JOB_OPTIONS.maxSeqLen,
}) {
  return {
    kind: TRAIN_JOB_KIND,
    backend: backendId,
    datasets: datasets.map((d) => ({ name: d.name, path: d.path, format: d.format ?? null })),
    dataConfig,
    modelConfig,
    hyper,
    trainBudget,
    mode,
    seed,
    maxVocab,
    maxSeqLen,
    ...(externalQuality ? { externalQuality } : {}),
  };
}

/**
 * Run a full data -> base -> post-training job under the auditable runner.
 *
 * Returns the runner's job record; `result` holds the artifact references the
 * evaluation and export jobs consume (data report, base checkpoint, adapter
 * or tuned checkpoint, and the real training metrics).
 */
export async function runTrainingJob({
  jobId,
  root,
  backend,
  datasets,
  baseDir = process.cwd(),
  dataConfig = {},
  modelConfig = {},
  hyper = {},
  trainBudget = {},
  externalQuality = null,
  mode = DEFAULT_TRAIN_JOB_OPTIONS.mode,
  seed = DEFAULT_TRAIN_JOB_OPTIONS.seed,
  maxVocab = DEFAULT_TRAIN_JOB_OPTIONS.maxVocab,
  maxSeqLen = DEFAULT_TRAIN_JOB_OPTIONS.maxSeqLen,
  budget = {},
  signal = null,
  auditEveryStep = 1,
  resume = true,
  resumeCancelled = false,
  now = () => Date.now(),
} = {}) {
  if (!jobId) throw new Error('runTrainingJob requires jobId');
  if (!root) throw new Error('runTrainingJob requires root');
  if (!backend) throw new Error('runTrainingJob requires a backend');
  if (!Array.isArray(datasets) || datasets.length === 0) {
    throw new Error('runTrainingJob requires at least one dataset');
  }
  if (!backend.capabilities?.modes?.includes(mode)) {
    throw new Error(`backend "${backend.id}" does not support mode "${mode}"`);
  }

  // Artifacts live in the same directory the runner uses for this job's state
  // and audit log, so one directory is the whole durable record of the job.
  const jobDir = path.join(root, jobId);
  const dataDir = path.join(jobDir, 'data');
  const modelDir = path.join(jobDir, 'model');

  // The input digest binds this jobId to its configuration: the runner refuses
  // to resume a job whose inputs changed, which is what stops a "resume" from
  // silently becoming a different experiment.
  const input = trainJobInput({
    backendId: backend.id, datasets, dataConfig, modelConfig, hyper, trainBudget, mode, seed,
    maxVocab, maxSeqLen, externalQuality,
  });

  const steps = [
    {
      name: 'data',
      run: async ({ audit }) => {
        await ensureDir(dataDir);
        const { report, splits, provenance } = await runDataPipeline({
          datasets,
          outDir: dataDir,
          baseDir,
          config: dataConfig,
        });
        const reportFile = path.join(dataDir, 'data-report.json');
        await writeJson(reportFile, { report, provenance });
        await audit('data.prepared', {
          splits: Object.fromEntries(Object.entries(splits).map(([k, v]) => [k, v.length])),
          accepted: report.accepted ?? null,
        });
        return {
          dataDir,
          reportFile,
          // The full descriptors (license, classification, source, …) this
          // job trained on: export reports these, not whatever the config
          // says when the bundle is built.
          datasets: datasets.map((d) => ({ ...d })),
          reportDigest: sha256Json(report),
          // The whole file (report and provenance) as export bundles it.
          reportFileSha256: await sha256File(reportFile),
          // Evaluation re-reads these files; their digests let it refuse a
          // split that was edited after training.
          splitDigests: Object.fromEntries(await Promise.all(Object.keys(splits).map(async (name) => {
            const file = splitFile(dataDir, name);
            return [name, (await exists(file)) ? await sha256File(file) : null];
          }))),
          splits: Object.fromEntries(Object.entries(splits).map(([k, v]) => [k, v.length])),
        };
      },
    },
    {
      name: 'base',
      run: async ({ outputs, audit }) => {
        const trainRecords = await readJsonl(splitFile(outputs.data.dataDir, 'train'));
        if (trainRecords.length === 0) throw new Error('data step produced an empty train split');
        // Tokenizer ownership is a backend capability, not a job assumption: a
        // backend whose model carries its own tokenizer (hf-peft) must not be
        // handed a vocabulary built from this split, because ids from a JS
        // vocabulary mean nothing to that model's embedding table.
        const ownsTokenizer = backend.capabilities?.ownsTokenizer === true;
        const tokenizer = ownsTokenizer ? null : buildTokenizer(trainRecords, { maxVocab });
        const handle = await backend.createModel({
          modelConfig,
          tokenizer,
          seed: 1,
          modelId: modelConfig.modelId ?? modelConfig.baseModel ?? null,
          outDir: modelDir,
        });
        const file = path.join(modelDir, 'base.json');
        const saved = await backend.saveModel({
          handle,
          file,
          kind: 'base',
          meta: { jobId, dataReportDigest: outputs.data.reportDigest },
        });
        const fingerprint = backend.fingerprint(handle);
        const vocabSize = tokenizer ? tokenizer.size : null;
        await audit('base.saved', {
          file: saved.file,
          sha256: saved.sha256,
          vocabSize,
          tokenizerOwner: ownsTokenizer ? 'backend' : 'job',
          fingerprint,
        });
        return { file: saved.file, sha256: saved.sha256, fingerprint, vocabSize, tokenizerOwner: ownsTokenizer ? 'backend' : 'job' };
      },
    },
    {
      name: 'train',
      run: async ({ outputs, audit, budget: jobBudget, persistBudget }) => {
        const trainRecords = await readJsonl(splitFile(outputs.data.dataDir, 'train'));
        // Reloading the base from disk (rather than reusing the handle built in
        // the previous step) is what makes a resumed attempt equivalent to a
        // fresh process picking the job up.
        const handle = await backend.loadModel({ file: outputs.base.file });
        // One call for both backends: prepareDataset() is the single place that
        // knows whether ids come from a job-built vocabulary or from the
        // model's own tokenizer. The fallback keeps older backends working.
        const prepared = typeof backend.prepareDataset === 'function'
          ? await backend.prepareDataset({ handle, records: trainRecords, maxSeqLen, outDir: modelDir })
          : { ...encodeRecords(trainRecords, handle.tokenizer, { maxSeqLen }), tokens: null, tokenizer: 'job-built' };
        const examples = prepared.examples ?? [];
        const skipped = prepared.skipped ?? [];
        if (examples.length === 0) throw new Error('no train examples survived encoding');
        const beforeFingerprint = backend.fingerprint(handle);
        await audit('train.started', {
          mode,
          examples: examples.length,
          skipped: skipped.length,
          tokens: prepared.tokens ?? null,
          tokenizer: prepared.tokenizer ?? 'job-built',
          baseFingerprint: beforeFingerprint,
        });

        let trained;
        if (backend.id === 'hf-peft') {
          await reconcileOrphanedAttempt({ progressFile: path.join(modelDir, 'train-progress.json'), root, jobId,
            budget: jobBudget, audit, persistBudget });
        }
        const attemptId = crypto.randomUUID();
        // The job's remaining wall-clock is a hard limit for an hf-peft worker
        // (builtin-js is charged per step through onStep instead).
        const wallClock = jobBudget.snapshot().usage.wallClockMs;
        const hardMaxSeconds = jobBudget.limits.maxWallClockMs == null
          ? null
          : Math.max(0, (jobBudget.limits.maxWallClockMs - wallClock) / 1000);
        try {
          trained = await backend.train({
            handle,
            examples,
            examplesFile: prepared.examplesFile ?? null,
            mode,
            hyper,
            // trainBudget.maxTokens stays a graceful per-run stop on both
            // backends. The job's remaining token budget is a separate hard
            // cap: hf-peft enforces it in the worker, builtin-js through the
            // beforeStep hook, and neither trains a batch that would cross it.
            budget: backend.id === 'hf-peft' ? {
              ...trainBudget,
              hardMaxTokens: jobBudget.limits.maxTokens == null ? null : jobBudget.limits.maxTokens - jobBudget.usage.tokens,
              hardMaxSeconds,
              // Fixed now, before the backend probes Python and imports torch,
              // so that start-up time counts against the job's wall clock.
              hardDeadlineAt: hardMaxSeconds == null ? null : Date.now() / 1000 + hardMaxSeconds,
            } : trainBudget,
            attemptId,
            seed,
            outDir: modelDir,
            signal,
            resume: null,
            hooks: {
              beforeStep: makeBeforeStepHook({ budget: jobBudget }),
              onStep: makeStepHook({ signal, audit, budget: jobBudget, auditEveryStep }),
            },
          });
        } catch (err) {
          await recordUnfinishedAttemptTokens({ err, budget: jobBudget, audit, persistBudget });
          if (err?.code === 'BACKEND_TOKEN_BUDGET') {
            throw new BudgetExceededError(err.message, { limit: 'maxTokens', limitValue: jobBudget.limits.maxTokens });
          }
          if (err?.code === 'BACKEND_TIME_BUDGET') {
            throw new BudgetExceededError(err.message, { limit: 'maxWallClockMs', limitValue: jobBudget.limits.maxWallClockMs });
          }
          throw err;
        }
        const { metrics, history, stopReason } = trained;
        // HF runs outside Node, so its per-batch count returns at job-step end.
        // The Python worker already refuses a batch that would exceed the hard
        // cap; charging here records the verified consumption durably.
        if (backend.id === 'hf-peft') {
          if (!Number.isSafeInteger(metrics.tokensSeen) || metrics.tokensSeen < 0) {
            throw new Error('hf-peft did not report a valid consumed-token count');
          }
          // Record what was really trained before checking the limit: a
          // wall-clock overrun found here must not drop the attempt's tokens.
          await chargeAttemptTokens({ attemptId, tokens: metrics.tokensSeen, reason: 'completed',
            budget: jobBudget, audit, persistBudget });
          jobBudget.charge({});
        }
        // A backend may return a moved handle (hf-peft points it at the adapter
        // directory the worker just wrote); saving the pre-train handle would
        // persist a checkpoint that does not reference the trained weights.
        const trainedHandle = trained.handle ?? handle;

        const historyFile = path.join(modelDir, 'train-history.json');
        await writeJson(historyFile, { jobId, mode, metrics, history });
        const isAdapter = mode === 'lora';
        const file = path.join(modelDir, isAdapter ? 'adapter.json' : 'tuned.json');
        const saved = await backend.saveModel({
          handle: trainedHandle,
          file,
          kind: isAdapter ? 'adapter' : 'base',
          meta: {
            jobId,
            mode,
            baseCheckpoint: outputs.base.file,
            baseFingerprint: beforeFingerprint,
            metrics,
          },
        });
        await audit('train.finished', {
          file: saved.file,
          sha256: saved.sha256,
          stopReason,
          steps: metrics.steps,
          finalLoss: metrics.finalLoss,
          parameterL2Delta: metrics.parameterL2Delta,
        });
        // A resumed run that had nothing left to train (its checkpoint already
        // reached maxSteps, or its per-run token cap) legitimately moves no
        // weights in this attempt; every other zero displacement is a failure.
        const nothingLeft = metrics.steps === 0 && metrics.startStep > 0
          && ['already_complete', 'max_tokens'].includes(stopReason);
        if (!(metrics.parameterL2Delta > 0) && !nothingLeft) {
          throw new Error('training reported zero parameter displacement; weights did not change');
        }
        return {
          checkpoint: saved.file,
          sha256: saved.sha256,
          kind: saved.kind,
          historyFile,
          baseFingerprint: beforeFingerprint,
          metrics,
          stopReason,
        };
      },
    },
    {
      // The runner's `result` is the last step's output, so the job ends with a
      // step whose only work is to collect the artifact references and write
      // them down as a manifest a downstream job can consume directly.
      name: 'finalize',
      run: async ({ outputs, audit }) => {
        const manifest = {
          jobId,
          kind: TRAIN_JOB_KIND,
          backend: backend.id,
          mode,
          data: outputs.data,
          base: outputs.base,
          train: outputs.train,
          ...(externalQuality ? { externalQuality } : {}),
        };
        const manifestFile = path.join(jobDir, 'train-manifest.json');
        await writeJson(manifestFile, manifest);
        await audit('train.manifest', { manifestFile, digest: sha256Json(manifest) });
        return { ...manifest, manifestFile };
      },
    },
  ];

  return runJob({ jobId, kind: TRAIN_JOB_KIND, root, steps, input, budget, signal, resume, resumeCancelled, now });
}

/**
 * Artifact references a downstream evaluation or export job needs. Throws when
 * the job did not actually finish, so a caller cannot mistake a cancelled or
 * over-budget job for a trained model.
 */
export function trainingArtifacts(job) {
  if (job?.state !== 'succeeded') {
    const err = new Error(`training job ${job?.jobId ?? '<unknown>'} is ${job?.state ?? 'missing'}, not succeeded`);
    err.code = 'JOB_NOT_SUCCEEDED';
    throw err;
  }
  const { data, base, train } = job.result ?? {};
  if (!data || !base || !train) throw new Error('training job result is missing step outputs');
  return {
    jobId: job.jobId,
    dataDir: data.dataDir,
    dataReportFile: data.reportFile,
    baseCheckpoint: base.file,
    adapterCheckpoint: train.kind === 'adapter' ? train.checkpoint : null,
    tunedCheckpoint: train.kind === 'adapter' ? null : train.checkpoint,
    metrics: train.metrics,
    externalQuality: job.result.externalQuality ?? null,
    // Recorded by jobs trained since this field was added; null for older ones.
    datasets: data.datasets ?? null,
    splitDigests: data.splitDigests ?? null,
    // What the steps recorded about their outputs, so evaluate/export can
    // refuse files edited after training.
    baseSha256: base.sha256 ?? null,
    checkpointSha256: train.sha256 ?? null,
    dataReportDigest: data.reportDigest ?? null,
    dataReportSha256: data.reportFileSha256 ?? null,
  };
}
