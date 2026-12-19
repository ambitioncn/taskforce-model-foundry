// Bounded, harness-independent experiment controller. The operator freezes a
// campaign before execution. A proposal mode may generate hyperparameter
// candidates, but never invents data/gates or exports/publishes a model.
import path from 'node:path';
import { copyFile, rename, rm } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { readJson, writeJson, ensureDir, exists } from '../core/fsx.mjs';
import { sha256File, sha256Json } from '../core/hash.mjs';
import { loadConfig, usesDemoGates } from '../config.mjs';
import { train, evaluate, qualityContext } from '../api.mjs';
import { verifyExternalQuality } from '../eval/external-quality.mjs';
import { readMetric } from '../eval/gates.mjs';
import { assertReportIntegrity } from '../jobs/evaluate.mjs';
import { runJob, readJobState, readAuditLog } from '../jobs/runner.mjs';
import { HF_LABEL_ENCODING } from '../train/backends/hf-peft.mjs';
import { buildProposalPool, chooseNextProposal, chooseReflectiveProposal, reflectOnFailedTrial, gateFailureSeverity, campaignSteps } from './proposals.mjs';

export const CAMPAIGN_FORMAT = 'tmf-campaign-v1';
const ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const RANK_DIRECTIONS = new Set(['min', 'max']);
export const CAMPAIGN_REPORT_FILE = 'campaign-eval-report.json';
// Training failures that are a property of the candidate (its hyperparameters
// diverged), recorded as a `trial_failed` outcome; every other error is
// operational and stops the campaign (it stays resumable or failed).
const TRIAL_FAILURE_CODES = new Set(['BACKEND_NONFINITE']);

function exactKeys(value, allowed, where) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${where} must be an object`);
  for (const key of Object.keys(value)) if (!allowed.includes(key)) throw new Error(`${where}.${key} is not supported`);
}

function positiveInt(value, where) {
  if (!Number.isInteger(value) || value <= 0) throw new Error(`${where} must be a positive integer`);
  return value;
}

function confinedFile(baseDir, relative, where) {
  if (typeof relative !== 'string' || !relative || path.isAbsolute(relative)) throw new Error(`${where} must be a relative file path`);
  const full = path.resolve(baseDir, relative);
  if (full === baseDir || path.relative(baseDir, full).startsWith('..')) throw new Error(`${where} must remain under the campaign directory`);
  return full;
}

/** Validate and fingerprint all inputs before the first training step. */
export async function loadCampaign(planFile) {
  const file = path.resolve(planFile);
  const baseDir = path.dirname(file);
  const plan = await readJson(file);
  exactKeys(plan, ['format', 'id', 'candidates', 'proposal', 'budget', 'policy', 'qualityRunner'], 'campaign');
  if (plan.format !== CAMPAIGN_FORMAT) throw new Error(`campaign.format must be ${CAMPAIGN_FORMAT}`);
  if (!ID.test(plan.id ?? '')) throw new Error('campaign.id must be a safe identifier');
  const hasCandidates = plan.candidates !== undefined;
  if (hasCandidates === (plan.proposal !== undefined)) throw new Error('campaign requires exactly one of candidates or proposal');
  if (hasCandidates && (!Array.isArray(plan.candidates) || plan.candidates.length === 0)) throw new Error('campaign.candidates must be a nonempty array');
  if (!hasCandidates && (!plan.proposal || typeof plan.proposal !== 'object' || Array.isArray(plan.proposal))) {
    throw new Error('campaign.proposal must be an object');
  }
  exactKeys(plan.budget, ['maxTrials', 'maxTotalTrainSteps', 'deadlineAt'], 'campaign.budget');
  const maxTrials = positiveInt(plan.budget.maxTrials, 'campaign.budget.maxTrials');
  const maxTotalTrainSteps = positiveInt(plan.budget.maxTotalTrainSteps, 'campaign.budget.maxTotalTrainSteps');
  if (hasCandidates && maxTrials > plan.candidates.length) throw new Error('campaign.budget.maxTrials exceeds candidate count');
  const deadline = Date.parse(plan.budget.deadlineAt);
  if (!Number.isFinite(deadline) || !/Z$/.test(plan.budget.deadlineAt)) throw new Error('campaign.budget.deadlineAt must be a UTC ISO timestamp');
  exactKeys(plan.policy, ['stopOnTechnicalPass', 'rankMetric', 'direction'], 'campaign.policy');
  if (typeof plan.policy.stopOnTechnicalPass !== 'boolean') throw new Error('campaign.policy.stopOnTechnicalPass must be boolean');
  if (typeof plan.policy.rankMetric !== 'string' || !/^[a-zA-Z][a-zA-Z0-9.]*$/.test(plan.policy.rankMetric)) throw new Error('campaign.policy.rankMetric must be a metric path');
  if (!RANK_DIRECTIONS.has(plan.policy.direction)) throw new Error('campaign.policy.direction must be min or max');
  let qualityRunner = null;
  if (plan.qualityRunner) {
    exactKeys(plan.qualityRunner, ['moduleFile'], 'campaign.qualityRunner');
    const moduleFile = confinedFile(baseDir, plan.qualityRunner.moduleFile, 'campaign.qualityRunner.moduleFile');
    if (!(await exists(moduleFile))) throw new Error('campaign.qualityRunner.moduleFile is missing');
    qualityRunner = { moduleFile, moduleSha256: await sha256File(moduleFile) };
  }

  const seen = new Set();
  const snapshots = [];
  let comparableDigest = null;
  let backendId;
  let runRoot = null;
  for (const [index, candidate] of (plan.candidates ?? []).entries()) {
    exactKeys(candidate, ['id', 'configFile'], `campaign.candidates[${index}]`);
    if (!ID.test(candidate.id ?? '') || seen.has(candidate.id)) throw new Error(`candidate id must be safe and unique: ${candidate.id}`);
    seen.add(candidate.id);
    const configFile = confinedFile(baseDir, candidate.configFile, `campaign.candidates[${index}].configFile`);
    const { config } = await loadConfig({ file: configFile, baseDir });
    if (!Array.isArray(config.eval?.gates) || config.eval.gates.length === 0) throw new Error(`${candidate.id}: eval.gates must be predeclared, not defaults`);
    // The demo gates tmf init writes only show the pipeline works; a campaign
    // decides on its frozen gates, so they must be the project's own.
    if (usesDemoGates(config.eval.gates)) throw new Error(`${candidate.id}: eval.gates are the tmf init demo gates; declare the project's own gates before a campaign`);
    const steps = campaignSteps(config, candidate.id);
    const datasetDigests = [];
    for (const dataset of config.data.datasets) {
      const datasetFile = path.resolve(config.baseDir, dataset.path);
      if (!(await exists(datasetFile))) throw new Error(`${candidate.id}: missing dataset ${dataset.path}`);
      datasetDigests.push({ name: dataset.name, path: dataset.path, sha256: await sha256File(datasetFile) });
    }
    const comparable = sha256Json({ project: config.project, backend: config.backend, mode: config.mode,
      model: config.model, data: config.data, datasets: datasetDigests, gates: config.eval.gates,
      externalQuality: config.eval.externalQuality ?? null });
    if (comparableDigest && comparableDigest !== comparable) throw new Error(`${candidate.id}: candidates must share project, base model, datasets and frozen gates`);
    if (runRoot && runRoot !== config.runRootAbsolute) throw new Error(`${candidate.id}: candidates must share runRoot`);
    comparableDigest = comparable;
    backendId = config.backend;
    runRoot = config.runRootAbsolute;
    snapshots.push({ id: candidate.id, configFile, configSha256: await sha256File(configFile),
      datasetDigests, steps, jobId: `${plan.id}--${candidate.id}`,
      gatesDigest: sha256Json(config.eval.gates),
      qualityDigest: config.eval.externalQuality ? sha256Json(config.eval.externalQuality) : null,
      externalQualityRequired: Boolean(config.eval.externalQuality) });
  }
  let proposalPool = null;
  let baseConfigSha256 = null;
  if (plan.proposal) {
    const baseConfigFile = confinedFile(baseDir, plan.proposal.baseConfigFile, 'campaign.proposal.baseConfigFile');
    const baseRaw = await readJson(baseConfigFile);
    const { config } = await loadConfig({ file: baseConfigFile, baseDir });
    if (!Array.isArray(config.eval?.gates) || config.eval.gates.length === 0) throw new Error('proposal base: eval.gates must be predeclared');
    if (usesDemoGates(config.eval.gates)) throw new Error("proposal base: eval.gates are the tmf init demo gates; declare the project's own gates before a campaign");
    campaignSteps(config, 'proposal base');
    const datasetDigests = [];
    for (const dataset of config.data.datasets) {
      const datasetFile = path.resolve(config.baseDir, dataset.path);
      if (!(await exists(datasetFile))) throw new Error(`proposal base: missing dataset ${dataset.path}`);
      datasetDigests.push({ name: dataset.name, path: dataset.path, sha256: await sha256File(datasetFile) });
    }
    // Candidates are resolved like the base config itself: against its own
    // directory (as loadConfig does), not the plan's, or data paths and
    // runRoot differ between the campaign and the trials it runs.
    proposalPool = buildProposalPool({ proposal: plan.proposal, baseRaw, baseDir: path.dirname(baseConfigFile) });
    backendId = config.backend;
    if (maxTrials > proposalPool.pool.length) throw new Error('campaign.budget.maxTrials exceeds proposal combinations');
    runRoot = config.runRootAbsolute;
    comparableDigest = sha256Json({ project: config.project, backend: config.backend, mode: config.mode,
      model: config.model, data: config.data, datasets: datasetDigests, gates: config.eval.gates,
      externalQuality: config.eval.externalQuality ?? null });
    baseConfigSha256 = await sha256File(baseConfigFile);
    for (const item of proposalPool.pool) {
      for (const generatedFile of [generatedConfigFile(baseConfigFile, plan.id, item.id),
        legacyGeneratedConfigFile(runRoot, plan.id, item.id)]) {
        if (await exists(generatedFile) && sha256Json(await readJson(generatedFile)) !== item.configSha256) {
          throw staleGeneratedConfig(item.id, plan.id, generatedFile);
        }
      }
      snapshots.push({ ...item, jobId: `${plan.id}--${item.id}`,
        datasetDigests, gatesDigest: sha256Json(config.eval.gates),
        qualityDigest: config.eval.externalQuality ? sha256Json(config.eval.externalQuality) : null,
        externalQualityRequired: Boolean(config.eval.externalQuality) });
    }
  }
  if (snapshots[0].steps > maxTotalTrainSteps) throw new Error('campaign budget cannot fund the first candidate');
  if (qualityRunner && snapshots.some((item) => !item.externalQualityRequired)) {
    throw new Error('qualityRunner requires a frozen eval.externalQuality contract for every candidate');
  }
  if (qualityRunner) {
    const config = (await loadConfig({ file: proposalPool ? confinedFile(baseDir, plan.proposal.baseConfigFile,
      'campaign.proposal.baseConfigFile') : snapshots[0].configFile, baseDir })).config;
    if (config.eval.externalQuality.scorerSha256 !== qualityRunner.moduleSha256) {
      throw new Error('qualityRunner module SHA-256 must match frozen eval.externalQuality.scorerSha256');
    }
  }
  const planSha256 = await sha256File(file);
  const input = proposalPool
    ? { planSha256, baseConfigSha256, snapshots: snapshots.map(({ raw, config, ...item }) => item), comparableDigest, qualityRunner }
    : { planSha256, snapshots, comparableDigest, qualityRunner };
  // Completed trial scores are replayed without re-evaluation. Refuse to
  // mix losses measured over different labels, including in proposal search.
  if (backendId === 'hf-peft') input.hfLabelEncoding = HF_LABEL_ENCODING;
  return { file, baseDir, plan, snapshots, proposalPool, runRoot, input, qualityRunner, backendId,
    baseConfigFile: proposalPool ? confinedFile(baseDir, plan.proposal.baseConfigFile, 'campaign.proposal.baseConfigFile') : null };
}

/**
 * Where a generated proposal config is written: next to the base config, so
 * loadConfig resolves runRoot, dataset and every other relative path exactly
 * as it does for the base config. The file is byte-for-byte the candidate the
 * campaign trained (dataset paths as written, so the training input digest
 * matches), which makes the recorded configFile usable with tmf status,
 * evaluate and export.
 */
// "+" cannot appear in a campaign or candidate id, so the last two "+"-fields
// name them unambiguously: two base configs or campaigns can never map to the
// same file (ids may contain ".", so a "."-separated name could collide).
export function generatedConfigFile(baseConfigFile, campaignId, candidateId) {
  const name = path.basename(baseConfigFile).replace(/\.json$/i, '');
  return path.join(path.dirname(baseConfigFile), `${name}+${campaignId}+${candidateId}.json`);
}

// Campaigns started before generatedConfigFile wrote proposals under the run
// root, where their relative paths resolve to the wrong place. Such files are
// still verified (tampering is still refused) but no longer used.
// A generated config that differs from the candidate it should hold: most
// often it is left from an earlier run of the same campaign id (run root
// deleted, base config edited since), not tampering. It is never overwritten,
// since it may be the record of that earlier run.
function staleGeneratedConfig(candidateId, campaignId, file) {
  return new Error(`${candidateId}: generated candidate file ${file} does not match this proposal; `
    + `it is from an earlier run of campaign ${campaignId} (or was edited since). `
    + 'Remove it if that run is no longer needed, or use a new campaign id');
}

function legacyGeneratedConfigFile(runRoot, campaignId, candidateId) {
  return path.join(runRoot, 'campaigns', campaignId, 'proposals', `${candidateId}.json`);
}

function previousCandidateOutputs(outputs, snapshots, index) {
  return snapshots.slice(0, index).map((item) => outputs[`candidate-${item.id}`]).filter(Boolean);
}

// Campaigns before CAMPAIGN_REPORT_FILE wrote trial reports to the canonical
// eval-report.json. A trial interrupted after its quality evidence was moved
// into place (bound to that report's digest) but before it was recorded would
// be re-evaluated on resume; the new report has a new digest, the evidence no
// longer verifies, and the campaign failed. Adopt the earlier report instead,
// but only when quality evidence exists and the report is intact and carries
// this campaign's frozen gates and quality contract (an operator's own
// evaluation with other gates is never adopted).
async function adoptLegacyTrialReport({ runRoot, candidate, reportFile }) {
  const jobDir = path.join(runRoot, candidate.jobId);
  const legacyFile = path.join(jobDir, 'eval-report.json');
  if (!(await exists(path.join(jobDir, 'quality-report.json'))) || !(await exists(legacyFile))) return null;
  let legacy;
  try {
    legacy = assertReportIntegrity(await readJson(legacyFile), { jobId: candidate.jobId });
  } catch {
    return null;
  }
  if (legacy.lineage?.gateDefinitionsDigest !== candidate.gatesDigest ||
      legacy.lineage?.externalQualityContractDigest !== candidate.qualityDigest) return null;
  await copyFile(legacyFile, reportFile);
  return legacy;
}

async function materializeProposal(loaded, candidate) {
  if (!candidate.raw) return candidate.configFile;
  const file = generatedConfigFile(loaded.baseConfigFile, loaded.plan.id, candidate.id);
  await ensureDir(path.dirname(file));
  if (await exists(file)) {
    if (sha256Json(await readJson(file)) !== candidate.configSha256) {
      throw staleGeneratedConfig(candidate.id, loaded.plan.id, file);
    }
  } else await writeJson(file, candidate.raw);
  return file;
}

// The config a trial runs with must be the one hashed at submission. Proposal
// candidates carry it in memory; explicit candidates are re-read and re-hashed.
async function loadFrozenConfig(candidate, configFile, baseDir) {
  if (candidate.config) return candidate.config;
  if (await sha256File(configFile) !== candidate.configSha256) {
    throw new Error(`${candidate.id}: config ${configFile} changed after campaign submission`);
  }
  const { config } = await loadConfig({ file: configFile, baseDir });
  if (await sha256File(configFile) !== candidate.configSha256) {
    throw new Error(`${candidate.id}: config ${configFile} changed after campaign submission`);
  }
  return config;
}

async function assertDatasetsFrozen(candidate, config) {
  for (const dataset of candidate.datasetDigests ?? []) {
    const file = path.resolve(config.baseDir, dataset.path);
    if (!(await exists(file)) || await sha256File(file) !== dataset.sha256) {
      throw new Error(`${candidate.id}: dataset ${dataset.path} changed after campaign submission`);
    }
  }
}

/** Runs a frozen, bounded campaign; replay skips every completed trial. */
export async function runCampaign({ planFile, signal = null, resumeCancelled = false } = {}) {
  const loaded = await loadCampaign(planFile);
  const { plan, snapshots, proposalPool, runRoot, input, qualityRunner } = loaded;

  async function runTrial(candidate, previous) {
    // A skipped candidate is recorded with its id, so proposal selection
    // counts it as tried: it is never picked (and charged) again.
    const skipped = (state, extra = {}) => ({ id: candidate.id, jobId: candidate.jobId, state, ...extra });
    if (plan.policy.stopOnTechnicalPass && previous.some((item) => item.state === (qualityRunner ? 'quality_passed' : 'technical_passed'))) {
      return skipped('skipped_goal_reached');
    }
    const spent = previous.reduce((sum, item) => sum + (item.stepsCharged ?? 0), 0);
    if (spent + candidate.steps > plan.budget.maxTotalTrainSteps) return skipped('skipped_step_budget');
    if (Date.now() >= Date.parse(plan.budget.deadlineAt)) {
      // The deadline stops *starting* a candidate. One whose training already
      // finished in an interrupted attempt is still evaluated and recorded;
      // one whose training is partial is skipped but its spend is charged.
      const started = await readJobState(runRoot, candidate.jobId);
      if (!started) return skipped('skipped_deadline');
      if (started.state !== 'succeeded') return skipped('skipped_deadline', { stepsCharged: candidate.steps });
    }
    const configFile = await materializeProposal(loaded, candidate);
    // Train, evaluate and decide strictly on the snapshot taken at submission:
    // the verified config object is passed on (never re-read from disk), and
    // the datasets are re-hashed at every phase boundary.
    const frozenConfig = await loadFrozenConfig(candidate, configFile, loaded.baseDir);
    await assertDatasetsFrozen(candidate, frozenConfig);
    // A candidate that exceeds its *own* job budget is that trial's outcome,
    // not the campaign's: it is recorded (spend charged) and the campaign goes
    // on to the next candidate instead of ending as budget_exceeded.
    // Likewise a trial whose training diverged (non-finite loss or weights,
    // BACKEND_NONFINITE) is a failed trial, not a broken campaign.
    const trialOutcome = (state, reason) => ({ id: candidate.id, jobId: candidate.jobId, configFile,
      state, reason,
      externalQualityRequired: candidate.externalQualityRequired,
      proposal: candidate.parameters ? { strategy: plan.proposal.strategy, parameters: candidate.parameters,
        parentId: candidate.parentId } : null,
      reflection: null, score: null, gateSeverity: null, stepsCharged: candidate.steps });
    let trainResult;
    try {
      trainResult = await train({ config: frozenConfig, configFile, baseDir: loaded.baseDir,
        jobId: candidate.jobId, signal, resume: true, resumeCancelled });
    } catch (err) {
      if (err?.code === 'JOB_BUDGET_EXCEEDED') return trialOutcome('trial_budget_exceeded', err.message);
      if (TRIAL_FAILURE_CODES.has(err?.code)) return trialOutcome('trial_failed', `${err.code}: ${err.message}`);
      throw err;
    }
    // On replay a budget-exceeded or diverged job is returned (not thrown)
    // with its state.
    if (trainResult.job.state === 'budget_exceeded') return trialOutcome('trial_budget_exceeded', trainResult.job.error?.message ?? 'job budget exceeded');
    if (trainResult.job.state === 'failed' && TRIAL_FAILURE_CODES.has(trainResult.job.error?.code)) {
      return trialOutcome('trial_failed', `${trainResult.job.error.code}: ${trainResult.job.error.message}`);
    }
    if (trainResult.job.state !== 'succeeded') throw new Error(`${candidate.id}: training did not succeed`);
    // The campaign's own report file, never the canonical eval-report.json:
    // an operator's `tmf evaluate` (for example with a gates override) writes
    // that one, and reusing it would either fail the frozen-lineage check
    // (ending the campaign as failed) or require overwriting the operator's
    // evidence. A report here was written by this campaign under its frozen
    // gates, so a lineage mismatch still means tampering and still throws.
    const reportFile = path.join(runRoot, candidate.jobId, CAMPAIGN_REPORT_FILE);
    let report = await exists(reportFile) ? await readJson(reportFile) : null;
    if (!report) report = await adoptLegacyTrialReport({ runRoot, candidate, reportFile });
    let artifacts = trainResult.artifacts;
    if (report) {
      assertReportIntegrity(report, { jobId: candidate.jobId });
    } else {
      await assertDatasetsFrozen(candidate, frozenConfig);
      ({ report, artifacts } = await evaluate({ config: frozenConfig, configFile, baseDir: loaded.baseDir,
        jobId: candidate.jobId, reportFile }));
    }
    if (report.lineage?.externalQualityContractDigest !== candidate.qualityDigest ||
        report.lineage?.gateDefinitionsDigest !== candidate.gatesDigest) {
      throw new Error(`${candidate.id}: evaluation report has incompatible frozen gates or quality lineage`);
    }
    await assertDatasetsFrozen(candidate, frozenConfig);
    const technicalPassed = Boolean(report.verdict?.deliveryEligible);
    let quality = null;
    if (technicalPassed && qualityRunner) {
      if (await sha256File(qualityRunner.moduleFile) !== qualityRunner.moduleSha256) {
        throw new Error('quality runner changed after campaign submission');
      }
      const context = await qualityContext({ config: frozenConfig, configFile, baseDir: loaded.baseDir,
        jobId: candidate.jobId, evalReport: report });
      const qualityReportFile = path.join(runRoot, candidate.jobId, 'quality-report.json');
      const verifyQuality = (evidence) => verifyExternalQuality({ contract: context.contract, evidence,
        artifacts, evalReport: report, baseDir: loaded.baseDir, requirePass: false });
      if (!(await exists(qualityReportFile))) {
        // The runner writes to a staging file. Only verified evidence is moved
        // into place, so a worker killed mid-write leaves no partial final
        // report and the resumed trial simply runs the scorer again.
        const stagingFile = path.join(runRoot, candidate.jobId, 'quality-report.partial.json');
        await rm(stagingFile, { force: true });
        const module = await import(`${pathToFileURL(qualityRunner.moduleFile).href}?sha256=${qualityRunner.moduleSha256}`);
        if (typeof module.runQuality !== 'function') throw new Error('quality runner must export runQuality(context)');
        await module.runQuality({ ...context, configFile, reportFile: stagingFile,
          runRoot, baseDir: loaded.baseDir, jobId: candidate.jobId, signal });
        await verifyQuality(stagingFile);
        await rename(stagingFile, qualityReportFile);
      }
      quality = await verifyQuality(qualityReportFile);
    }
    const measured = quality?.report ?? report;
    // With a quality runner the campaign optimizes domain quality: rank by the
    // quality report's metrics. A trial without quality evidence has no score.
    const score = qualityRunner
      ? (quality ? readMetric(quality.report.metrics, plan.policy.rankMetric) : null)
      : readMetric(report.metrics, plan.policy.rankMetric);
    const passed = technicalPassed && (!qualityRunner || quality.gates.passed);
    if (passed && (typeof score !== 'number' || !Number.isFinite(score))) {
      throw new Error(`${candidate.id}: rank metric ${plan.policy.rankMetric} missing or nonfinite`);
    }
    const scoreValue = typeof score === 'number' && Number.isFinite(score) ? score : null;
    const gateSeverity = gateFailureSeverity((quality && !quality.gates.passed ? quality.gates : report.gates)?.results);
    const reflection = !passed && plan.proposal?.strategy === 'reflective'
      ? reflectOnFailedTrial({ pool: snapshots, previous, current: { ...candidate, score: scoreValue, gateSeverity },
        report: { ...measured, gates: quality && !quality.gates.passed ? quality.gates : report.gates },
        direction: plan.policy.direction }) : null;
    return { id: candidate.id, jobId: candidate.jobId, configFile,
      state: passed ? (qualityRunner ? 'quality_passed' : 'technical_passed') : (technicalPassed ? 'quality_failed' : 'technical_failed'),
      externalQualityRequired: candidate.externalQualityRequired,
      proposal: candidate.parameters ? { strategy: plan.proposal.strategy, parameters: candidate.parameters,
        parentId: candidate.parentId } : null,
      reflection,
      reportFile, reportDigest: report.reportDigest,
      qualityReportFile: quality?.file ?? null, qualityReportDigest: quality?.report.reportDigest ?? null,
      score: scoreValue, gateSeverity,
      stepsCharged: candidate.steps };
  }

  const steps = proposalPool
    ? Array.from({ length: plan.budget.maxTrials }, (_, index) => ({
      name: `trial-${index + 1}`,
      run: async ({ outputs }) => {
        const previous = Array.from({ length: index }, (_, i) => outputs[`trial-${i + 1}`]).filter(Boolean);
        if (plan.policy.stopOnTechnicalPass && previous.some((item) => item.state === (qualityRunner ? 'quality_passed' : 'technical_passed'))) {
          return { state: 'skipped_goal_reached' };
        }
        const candidate = plan.proposal.strategy === 'reflective'
          ? chooseReflectiveProposal({ pool: snapshots, baselineIndices: proposalPool.baselineIndices, previous })
          : chooseNextProposal({ pool: snapshots, baselineIndices: proposalPool.baselineIndices,
            previous, direction: plan.policy.direction });
        if (!candidate) return { state: [...previous].reverse().find((item) => item?.id)?.reflection?.action.method === 'stop_unactionable'
          ? 'skipped_unactionable_evidence' : 'skipped_exhausted' };
        return runTrial(candidate, previous);
      },
    }))
    : snapshots.map((candidate, index) => ({
      name: `candidate-${candidate.id}`,
      run: async ({ outputs }) => {
        const previous = previousCandidateOutputs(outputs, snapshots, index);
        if (index >= plan.budget.maxTrials) return { id: candidate.id, state: 'skipped_trial_limit' };
        return runTrial(candidate, previous);
      },
    }));
  steps.push({ name: 'decision', run: async ({ outputs }) => {
    let trials = proposalPool
      ? Array.from({ length: plan.budget.maxTrials }, (_, i) => outputs[`trial-${i + 1}`])
      : snapshots.map((candidate) => outputs[`candidate-${candidate.id}`]);
    if (proposalPool) {
      // A trial recorded by an earlier version names the legacy proposals/
      // file; report the usable file next to the base config instead (same
      // verified content).
      trials = await Promise.all(trials.map(async (item) => {
        const candidate = item?.id && item.configFile && snapshots.find((entry) => entry.id === item.id);
        if (!candidate || item.configFile !== legacyGeneratedConfigFile(runRoot, plan.id, item.id)) return item;
        return { ...item, configFile: await materializeProposal(loaded, candidate) };
      }));
    }
    const passed = trials.filter((item) => item.state === (qualityRunner ? 'quality_passed' : 'technical_passed'));
    const ordered = passed.sort((a, b) => plan.policy.direction === 'min' ? a.score - b.score : b.score - a.score);
    const selected = ordered[0] ?? null;
    return { status: selected ? (qualityRunner ? 'quality_passed' : selected.externalQualityRequired ? 'awaiting_external_quality' : 'technical_passed') : 'no_candidate_passed',
      selected, trials, stepsCharged: trials.reduce((sum, item) => sum + (item.stepsCharged ?? 0), 0),
      technicalOnly: !qualityRunner, exported: false };
  }});
  return runJob({ jobId: plan.id, kind: 'campaign', root: path.join(runRoot, 'campaigns'), steps,
    input, signal, resume: true, resumeCancelled });
}

/**
 * Find a campaign's run directory from the plan id and the runRoot its
 * configs name, without validating candidates, datasets or gates. Status and
 * cancel must keep working after a plan input was edited or broken, or a
 * running worker could no longer be inspected or stopped. Every config the
 * plan names is a possible runRoot (one may have been edited since the
 * start); the first that already holds this campaign wins.
 */
export async function locateCampaign(planFile) {
  const file = path.resolve(planFile);
  const baseDir = path.dirname(file);
  const plan = await readJson(file);
  if (!plan || typeof plan !== 'object' || Array.isArray(plan)) throw new Error('campaign must be an object');
  if (!ID.test(plan.id ?? '')) throw new Error('campaign.id must be a safe identifier');
  const configFiles = [];
  for (const [index, candidate] of (Array.isArray(plan.candidates) ? plan.candidates : []).entries()) {
    configFiles.push(confinedFile(baseDir, candidate?.configFile, `campaign.candidates[${index}].configFile`));
  }
  if (plan.proposal && typeof plan.proposal === 'object') {
    configFiles.push(confinedFile(baseDir, plan.proposal.baseConfigFile, 'campaign.proposal.baseConfigFile'));
  }
  const runRoots = [];
  for (const configFile of configFiles) {
    let raw = null;
    try { raw = await readJson(configFile); } catch { raw = null; }
    // Same resolution as loadConfig: relative to the config's own directory,
    // with the config default when unset (or unreadable).
    const runRoot = typeof raw?.runRoot === 'string' && raw.runRoot ? raw.runRoot : '.tmf-run';
    const absolute = path.resolve(path.dirname(configFile), runRoot);
    if (!runRoots.includes(absolute)) runRoots.push(absolute);
  }
  if (runRoots.length === 0) throw new Error('campaign names no candidate or proposal config');
  for (const runRoot of runRoots) {
    if (await exists(path.join(runRoot, 'campaigns', plan.id))) return { file, plan, runRoot };
  }
  return { file, plan, runRoot: runRoots[0] };
}

export async function campaignStatus({ planFile } = {}) {
  const located = await locateCampaign(planFile);
  const root = path.join(located.runRoot, 'campaigns');
  const state = await readJobState(root, located.plan.id);
  return { found: Boolean(state), state, audit: state ? await readAuditLog(root, located.plan.id) : [] };
}
