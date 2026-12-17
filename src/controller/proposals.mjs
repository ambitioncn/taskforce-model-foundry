// Deterministic, result-guided candidate proposals. The controller can create
// new hyperparameter configurations but cannot change data, model or gates.
import { validateConfig } from '../config.mjs';
import { sha256Json } from '../core/hash.mjs';
import { resolveStepBudget } from '../train/backends/builtin-js.mjs';

/**
 * The optimizer steps a candidate will actually train: backends take
 * trainBudget.maxSteps before hyper.steps, so the campaign must charge the
 * same number. An unbounded (null) or implicit default step count cannot be
 * charged honestly and is refused.
 */
export function campaignSteps(config, where) {
  const { maxSteps, source } = resolveStepBudget({ budget: config.trainBudget ?? {}, hyper: config.hyper ?? {} });
  if (source === 'default') throw new Error(`${where}: declare hyper.steps (or trainBudget.maxSteps) so the campaign can charge it`);
  if (!Number.isInteger(maxSteps) || maxSteps <= 0) throw new Error(`${where}: ${source} must be a positive integer in a campaign, got ${maxSteps}`);
  return maxSteps;
}

const ALLOWED_PATHS = new Set([
  'hyper.lr', 'hyper.batchSize', 'hyper.weightDecay', 'hyper.clipNorm',
  'hyper.warmupRatio', 'hyper.minLrRatio', 'hyper.lora.rank', 'hyper.lora.alpha',
]);
// 0 turns these off (weight decay, gradient clipping, warmup), as in hyper.
const ZERO_ALLOWED_PATHS = new Set(['hyper.weightDecay', 'hyper.clipNorm', 'hyper.warmupRatio']);
const INTEGER_PATHS = new Set(['hyper.batchSize', 'hyper.lora.rank']);
const MAX_DIMENSIONS = 4;
const MAX_COMBINATIONS = 64;

function plain(value) { return value && typeof value === 'object' && !Array.isArray(value); }
function atPath(value, dotted) { return dotted.split('.').reduce((obj, key) => obj?.[key], value); }
function setPath(value, dotted, next) {
  const keys = dotted.split('.');
  let obj = value;
  for (const key of keys.slice(0, -1)) obj = obj[key];
  obj[keys.at(-1)] = next;
}

export function buildProposalPool({ proposal, baseRaw, baseDir }) {
  if (!plain(proposal) || Object.keys(proposal).some((key) => !['baseConfigFile', 'strategy', 'parameters'].includes(key))) {
    throw new Error('campaign.proposal must contain only baseConfigFile, strategy and parameters');
  }
  if (!['best-neighbor', 'reflective'].includes(proposal.strategy)) {
    throw new Error('campaign.proposal.strategy must be best-neighbor or reflective');
  }
  if (!Array.isArray(proposal.parameters) || proposal.parameters.length < 1 || proposal.parameters.length > MAX_DIMENSIONS) {
    throw new Error(`campaign.proposal.parameters must contain 1-${MAX_DIMENSIONS} dimensions`);
  }
  const seen = new Set();
  const dimensions = proposal.parameters.map((entry, index) => {
    if (!plain(entry) || Object.keys(entry).some((key) => !['path', 'values'].includes(key))) {
      throw new Error(`campaign.proposal.parameters[${index}] must contain only path and values`);
    }
    if (!ALLOWED_PATHS.has(entry.path) || seen.has(entry.path)) throw new Error(`proposal path not allowed or duplicated: ${entry.path}`);
    seen.add(entry.path);
    const values = entry.values;
    if (!Array.isArray(values) || values.length < 2 || values.length > 16 ||
        values.some((value, i) => typeof value !== 'number' || !Number.isFinite(value) ||
          (ZERO_ALLOWED_PATHS.has(entry.path) ? value < 0 : value <= 0) ||
          (INTEGER_PATHS.has(entry.path) && !Number.isInteger(value)) || (i && value <= values[i - 1]))) {
      throw new Error(`${entry.path}: values must be 2-16 strictly increasing valid numbers`);
    }
    const baseValue = atPath(baseRaw, entry.path);
    const baselineIndex = values.indexOf(baseValue);
    if (baselineIndex < 0) throw new Error(`${entry.path}: base config value must appear in values`);
    return { path: entry.path, values, baselineIndex };
  });
  const count = dimensions.reduce((total, item) => total * item.values.length, 1);
  if (count > MAX_COMBINATIONS) throw new Error(`proposal grid has ${count} combinations, above ${MAX_COMBINATIONS}`);
  const pool = [];
  function visit(indices) {
    if (indices.length < dimensions.length) {
      for (let i = 0; i < dimensions[indices.length].values.length; i++) visit([...indices, i]);
      return;
    }
    const raw = structuredClone(baseRaw);
    const parameters = {};
    dimensions.forEach((dimension, index) => {
      const value = dimension.values[indices[index]];
      setPath(raw, dimension.path, value);
      parameters[dimension.path] = value;
    });
    const validated = validateConfig(raw, { baseDir });
    if (!validated.ok) throw new Error(`generated candidate invalid: ${validated.errors.map((item) => `${item.at}: ${item.message}`).join('; ')}`);
    pool.push({ id: `p-${indices.join('-')}`, indices, parameters, raw,
      config: validated.config, configSha256: sha256Json(raw), steps: campaignSteps(validated.config, `proposal ${indices.join('-')}`) });
  }
  visit([]);
  return { pool, dimensions, baselineIndices: dimensions.map((item) => item.baselineIndex) };
}

function distance(left, right) { return left.reduce((sum, value, i) => sum + Math.abs(value - right[i]), 0); }
function byId(a, b) { return a.id < b.id ? -1 : a.id > b.id ? 1 : 0; }

export function chooseNextProposal({ pool, baselineIndices, previous, direction }) {
  const tried = new Set(previous.filter((item) => item?.id).map((item) => item.id));
  const scored = previous.filter((item) => item?.id && typeof item.score === 'number' && Number.isFinite(item.score));
  scored.sort((a, b) => (direction === 'min' ? a.score - b.score : b.score - a.score) || byId(a, b));
  const anchor = pool.find((item) => item.id === scored[0]?.id);
  const center = anchor?.indices ?? baselineIndices;
  const remaining = pool.filter((item) => !tried.has(item.id));
  remaining.sort((a, b) => distance(a.indices, center) - distance(b.indices, center) ||
    distance(a.indices, baselineIndices) - distance(b.indices, baselineIndices) ||
    byId(a, b));
  const chosen = remaining[0] ?? null;
  return chosen ? { ...chosen, parentId: anchor?.id ?? null } : null;
}

function untried(pool, previous) {
  const tried = new Set(previous.map((item) => item?.id));
  return pool.filter((item) => !tried.has(item.id));
}

function mostNovel(remaining, previous, anchor, pool) {
  const tried = previous.map((item) => item.indices ?? pool.find((candidate) => candidate.id === item.id)?.indices).filter(Boolean);
  return [...remaining].sort((a, b) => {
    const novelty = (item) => Math.min(...tried.map((indices) => distance(item.indices, indices)));
    return novelty(b) - novelty(a) || distance(b.indices, anchor) - distance(a.indices, anchor) || byId(a, b);
  })[0] ?? null;
}

export function gateFailureSeverity(results) {
  if (!Array.isArray(results) || !results.length) return null;
  let severity = 0;
  for (const gate of results) {
    if (gate.ok) continue;
    if (!['gte', 'gt', 'lte', 'lt'].includes(gate.comparator) ||
        typeof gate.actual !== 'number' || !Number.isFinite(gate.actual) ||
        typeof gate.threshold !== 'number' || !Number.isFinite(gate.threshold) ||
        (gate.minSamples && (!Number.isFinite(gate.samples) || gate.samples < gate.minSamples))) return null;
    const deficit = ['gte', 'gt'].includes(gate.comparator)
      ? Math.max(0, gate.threshold - gate.actual)
      : Math.max(0, gate.actual - gate.threshold);
    severity += Math.max(deficit / Math.max(1, Math.abs(gate.threshold)), Number.EPSILON);
  }
  return severity;
}

/**
 * A recorded evidence -> diagnosis -> action loop. This is a deliberately
 * bounded heuristic, not a claim that a gate failure proves causation.
 */
export function reflectOnFailedTrial({ pool, previous, current, report, direction }) {
  const failedGates = (report.gates?.results ?? []).filter((gate) => !gate.ok).map((gate) => ({
    id: gate.id, metric: gate.metric, actual: gate.actual ?? null,
    comparator: gate.comparator, threshold: gate.threshold,
    samples: gate.samples ?? null, minSamples: gate.minSamples ?? null,
    reason: gate.reason ?? null,
  }));
  const severity = gateFailureSeverity(report.gates?.results);
  const actionable = severity !== null && failedGates.length > 0 && failedGates.every((gate) =>
    typeof gate.actual === 'number' && Number.isFinite(gate.actual) &&
    (gate.minSamples === null || gate.samples >= gate.minSamples));
  const earlier = previous.filter((item) => typeof item.gateSeverity === 'number' ||
    (typeof item.score === 'number' && Number.isFinite(item.score)));
  const bestPrior = [...earlier].sort((a, b) => {
    if (typeof a.gateSeverity === 'number' && typeof b.gateSeverity === 'number' && a.gateSeverity !== b.gateSeverity) {
      return a.gateSeverity - b.gateSeverity;
    }
    return (direction === 'min' ? a.score - b.score : b.score - a.score) || byId(a, b);
  })[0] ?? null;
  const observation = { reportDigest: report.reportDigest, failedGates,
    gateSeverity: severity, rankMetricScore: current.score ?? null,
    bestPrior: bestPrior ? { id: bestPrior.id, gateSeverity: bestPrior.gateSeverity ?? null, score: bestPrior.score } : null };
  const remaining = untried(pool, [...previous, current]);
  let method = 'contrast';
  let candidate = null;
  let hypothesis = 'No earlier comparison supports a direction; test a distant permitted configuration to gather contrastive evidence.';
  if (!actionable) {
    method = 'stop_unactionable';
    hypothesis = 'A metric is missing, the sample floor failed, or gate evidence is unavailable. Hyperparameter search cannot validate this result.';
  } else if (remaining.length === 0) {
    method = 'stop_exhausted';
    hypothesis = 'Every preapproved configuration has already been tried.';
  } else if (bestPrior && (typeof bestPrior.gateSeverity === 'number'
    ? severity < bestPrior.gateSeverity
    : current.score !== null && (direction === 'min' ? current.score < bestPrior.score : current.score > bestPrior.score))) {
    const priorPoint = pool.find((item) => item.id === bestPrior.id);
    const delta = current.indices.map((value, i) => value - priorPoint.indices[i]);
    const forward = remaining.map((item) => ({ item,
      projection: item.indices.reduce((sum, value, i) => sum + (value - current.indices[i]) * Math.sign(delta[i]), 0) }))
      .filter((entry) => entry.projection > 0)
      .sort((a, b) => b.projection - a.projection || distance(b.item.indices, current.indices) - distance(a.item.indices, current.indices) || byId(a.item, b.item));
    if (forward.length) {
      method = 'extrapolate';
      candidate = forward[0].item;
      hypothesis = 'The latest trial reduced frozen-gate failure severity against the previous best; test a farther permitted point in that direction.';
    } else {
      method = 'pivot';
      hypothesis = 'The latest trial improved, but no untried point extends that direction; test a different permitted combination.';
    }
  } else if (bestPrior) {
    method = 'pivot';
    hypothesis = 'The latest trial did not reduce frozen-gate failure severity against the previous best; test a contrasting permitted combination.';
  }
  if (actionable && !candidate && remaining.length) candidate = mostNovel(remaining, [...previous, current], current.indices, pool);
  const changes = candidate ? Object.fromEntries(Object.entries(candidate.parameters).filter(
    ([key, value]) => value !== current.parameters[key]).map(([key, value]) => [key, { from: current.parameters[key], to: value }])) : {};
  return { observation, diagnosis: { category: actionable ? 'measured_quality_failure' : 'unactionable_evidence', hypothesis },
    action: { method, nextCandidateId: candidate?.id ?? null, changes },
    caveat: 'This is a bounded experiment hypothesis, not a causal proof or a business-quality verdict.' };
}

export function chooseReflectiveProposal({ pool, baselineIndices, previous }) {
  if (!previous.length) {
    return { ...pool.find((item) => item.indices.every((value, i) => value === baselineIndices[i])), parentId: null };
  }
  const last = [...previous].reverse().find((item) => item?.id);
  if (!last) return null;
  if (last.reflection) {
    const selected = pool.find((item) => item.id === last.reflection.action.nextCandidateId);
    return selected ? { ...selected, parentId: last.id } : null;
  }
  // Continuing after a passing trial is optional, but never reuses a config.
  const remaining = untried(pool, previous);
  const selected = remaining.length ? mostNovel(remaining, previous, pool.find((item) => item.id === last.id)?.indices ?? baselineIndices, pool) : null;
  return selected ? { ...selected, parentId: last.id } : null;
}
