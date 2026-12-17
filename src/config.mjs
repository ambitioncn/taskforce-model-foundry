// Configuration schema and validation.
//
// The foundry runs long, expensive jobs, so a bad config must fail here --
// before a single training step -- with a message that names the exact path.
// Validation is therefore total: every field is checked, unknown keys are
// reported rather than silently ignored, and the returned config is the
// normalized object the rest of the product consumes.

import path from 'node:path';
import { readJson, exists } from './core/fsx.mjs';
import { COMPARATORS } from './eval/gates.mjs';
import { ALLOWED_CLASSIFICATIONS } from './data/provenance.mjs';
import { DEFAULT_CLEAN_CONFIG, DEFAULT_QUALITY_CONFIG } from './data/clean.mjs';
import { DEFAULT_DEDUPE_CONFIG } from './data/dedupe.mjs';
import { DEFAULT_SPLIT_CONFIG } from './data/split.mjs';
import { DATASET_FORMATS } from './data/ingest.mjs';

export const CONFIG_FORMAT = 'tmf-config-v1';
export const DEFAULT_CONFIG_FILES = ['tmf.config.json', '.tmfrc.json'];

export const CONFIG_DEFAULTS = {
  format: CONFIG_FORMAT,
  project: 'tmf-project',
  runRoot: '.tmf-run',
  backend: 'builtin-js',
  mode: 'lora',
  seed: 'tmf-train',
  model: { maxVocab: 256, maxSeqLen: 96 },
  data: { datasets: [], config: {} },
  hyper: {},
  budget: {},
  trainBudget: {},
  eval: {},
};

const TOP_LEVEL = new Set([
  'format', 'project', 'runRoot', 'backend', 'mode', 'seed',
  'model', 'data', 'hyper', 'budget', 'trainBudget', 'eval',
]);
// Mode names must match what a trainer backend advertises in
// capabilities.modes; anything else can never pass doctor's mode check.
export const MODES = new Set(['lora', 'pretrain', 'full-finetune']);

class Errors {
  constructor() { this.list = []; }
  add(at, message) { this.list.push({ at, message }); }
  get ok() { return this.list.length === 0; }
}

function isPlainObject(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function requireString(errors, at, value, fallback) {
  if (value === undefined) return fallback;
  if (typeof value !== 'string' || value.trim() === '') {
    errors.add(at, 'must be a non-empty string');
    return fallback;
  }
  return value;
}

function requirePositiveInt(errors, at, value, fallback) {
  if (value === undefined) return fallback;
  if (!Number.isInteger(value) || value <= 0) {
    errors.add(at, 'must be a positive integer');
    return fallback;
  }
  return value;
}

function requireObject(errors, at, value, fallback) {
  if (value === undefined) return fallback;
  if (!isPlainObject(value)) {
    errors.add(at, 'must be an object');
    return fallback;
  }
  return value;
}

const DATASET_STRING_KEYS = ['format', 'license', 'licenseUrl', 'source', 'owner', 'classification',
  'collectedAt', 'consentRef', 'promptField', 'completionField', 'textField'];
const DATASET_KEYS = new Set(['name', 'path', ...DATASET_STRING_KEYS, 'tags']);

function validateDatasets(errors, raw) {
  if (!Array.isArray(raw)) {
    errors.add('data.datasets', 'must be an array of { name, path } entries');
    return [];
  }
  const seen = new Set();
  return raw.map((entry, i) => {
    const at = `data.datasets[${i}]`;
    if (!isPlainObject(entry)) {
      errors.add(at, 'must be an object with name and path');
      return null;
    }
    const name = requireString(errors, `${at}.name`, entry.name, null);
    const file = requireString(errors, `${at}.path`, entry.path, null);
    if (name === null) errors.add(`${at}.name`, 'is required');
    if (file === null) errors.add(`${at}.path`, 'is required');
    if (name && seen.has(name)) errors.add(`${at}.name`, `duplicate dataset name "${name}"`);
    if (name) seen.add(name);
    // Every descriptor field provenance and ingest understand is validated and
    // kept: dropping one silently (classification above all) would let
    // restricted data be trained as "internal" and lose custom field names.
    for (const key of Object.keys(entry)) {
      if (!DATASET_KEYS.has(key)) errors.add(`${at}.${key}`, `unknown dataset key (allowed: ${[...DATASET_KEYS].join(', ')})`);
    }
    const out = { name, path: file };
    for (const key of DATASET_STRING_KEYS) {
      if (entry[key] !== undefined) out[key] = requireString(errors, `${at}.${key}`, entry[key], null);
    }
    if (out.format && !DATASET_FORMATS.includes(out.format)) {
      errors.add(`${at}.format`, `must be one of ${DATASET_FORMATS.join(', ')}`);
    }
    if (out.classification && !ALLOWED_CLASSIFICATIONS.includes(out.classification)) {
      errors.add(`${at}.classification`, `must be one of ${ALLOWED_CLASSIFICATIONS.join(', ')}`);
    }
    if (entry.tags !== undefined) {
      if (!Array.isArray(entry.tags) || entry.tags.some((tag) => typeof tag !== 'string')) errors.add(`${at}.tags`, 'must be an array of strings');
      else out.tags = [...entry.tags];
    }
    return out;
  }).filter(Boolean);
}

function validateBudget(errors, at, raw) {
  const budget = requireObject(errors, at, raw, {});
  const out = {};
  for (const [key, value] of Object.entries(budget)) {
    // No backend reports spend, so a cost cap could never trigger; accepting
    // it would promise a limit that is not enforced.
    if (key === 'maxCostCny' || key === 'maxCostUsd') {
      errors.add(`${at}.${key}`, 'cost budgets are not enforced (no backend reports cost); bound the job with maxTokens or maxWallClockMs');
      continue;
    }
    // budget.maxSteps capped the job's pipeline steps (data, base, train,
    // finalize), not training steps: below 4 it failed a job after training,
    // above 4 it capped nothing. Training steps are a run budget.
    if (key === 'maxSteps') {
      errors.add(`${at}.${key}`, 'is no longer supported (it counted job steps, not training steps); cap training with trainBudget.maxSteps or hyper.steps');
      continue;
    }
    if (!['maxTokens', 'maxWallClockMs'].includes(key)) {
      errors.add(`${at}.${key}`, 'unknown budget key (allowed: maxTokens, maxWallClockMs)');
      continue;
    }
    if (typeof value !== 'number' || !(value > 0)) {
      errors.add(`${at}.${key}`, 'must be a number greater than 0');
      continue;
    }
    out[key] = value;
  }
  return out;
}

// Gate thresholds are project policy, not a toolkit constant: what counts as
// an acceptable holdout loss depends on the model and the task, and the
// built-in defaults were tuned against the builtin-js demo. They stayed
// unreachable until now -- api.mjs already read `eval.gates`, but `eval` was
// not an allowed top-level key, so no config could ever set it. Declaring a
// gate list replaces the defaults wholesale rather than merging, because a
// half-overridden gate set is the kind of thing that silently drops a check.
const GATE_KEYS = new Set(['id', 'metric', 'comparator', 'threshold', 'sampleMetric', 'minSamples', 'description']);

function validateGate(errors, at, raw) {
  if (!isPlainObject(raw)) {
    errors.add(at, 'must be an object');
    return null;
  }
  for (const key of Object.keys(raw)) {
    if (!GATE_KEYS.has(key)) errors.add(`${at}.${key}`, `unknown gate key (allowed: ${[...GATE_KEYS].join(', ')})`);
  }
  const gate = {
    id: requireString(errors, `${at}.id`, raw.id, ''),
    metric: requireString(errors, `${at}.metric`, raw.metric, ''),
    comparator: requireString(errors, `${at}.comparator`, raw.comparator, ''),
  };
  // Own keys only: "toString" or "constructor" must not pass as a comparator.
  if (gate.comparator && !Object.hasOwn(COMPARATORS, gate.comparator)) {
    errors.add(`${at}.comparator`, `must be one of ${Object.keys(COMPARATORS).join(', ')}`);
  }
  // Finite only: an infinite threshold turns a gate into one that can never fail.
  if (typeof raw.threshold !== 'number' || !Number.isFinite(raw.threshold)) {
    errors.add(`${at}.threshold`, 'must be a finite number');
  } else {
    gate.threshold = raw.threshold;
  }
  if (raw.sampleMetric !== undefined) gate.sampleMetric = requireString(errors, `${at}.sampleMetric`, raw.sampleMetric, '');
  if (raw.minSamples !== undefined) gate.minSamples = requirePositiveInt(errors, `${at}.minSamples`, raw.minSamples, 1);
  if (raw.minSamples !== undefined && raw.sampleMetric === undefined) {
    errors.add(`${at}.sampleMetric`, 'is required when minSamples is set, otherwise the sample floor cannot be read');
  }
  if (raw.description !== undefined) gate.description = requireString(errors, `${at}.description`, raw.description, '');
  return gate;
}

function validateEval(errors, at, raw) {
  const evalRaw = requireObject(errors, at, raw, {});
  for (const key of Object.keys(evalRaw)) {
    if (!['gates', 'externalQuality'].includes(key)) errors.add(`${at}.${key}`, 'unknown eval key (allowed: gates, externalQuality)');
  }
  const result = {};
  if (evalRaw.externalQuality !== undefined) {
    const quality = requireObject(errors, `${at}.externalQuality`, evalRaw.externalQuality, {});
    for (const key of Object.keys(quality)) {
      if (!['suiteSha256', 'scorerSha256', 'gates', 'profile', 'references'].includes(key)) errors.add(`${at}.externalQuality.${key}`, 'unknown external quality key');
    }
    for (const key of ['suiteSha256', 'scorerSha256']) {
      if (typeof quality[key] !== 'string' || !/^[a-f0-9]{64}$/.test(quality[key])) errors.add(`${at}.externalQuality.${key}`, 'must be a lowercase SHA-256 digest');
    }
    if (!Array.isArray(quality.gates) || quality.gates.length === 0) {
      errors.add(`${at}.externalQuality.gates`, 'must contain at least one predeclared gate');
    } else {
      const gates = quality.gates.map((gate, i) => validateGate(errors, `${at}.externalQuality.gates[${i}]`, gate)).filter(Boolean);
      if (new Set(gates.map((gate) => gate.id)).size !== gates.length) errors.add(`${at}.externalQuality.gates`, 'duplicate gate id');
      result.externalQuality = { suiteSha256: quality.suiteSha256, scorerSha256: quality.scorerSha256, gates };
      if (quality.profile !== undefined) result.externalQuality.profile = requireString(errors, `${at}.externalQuality.profile`, quality.profile, null);
      if (quality.references !== undefined) {
        const refs = requireObject(errors, `${at}.externalQuality.references`, quality.references, {});
        for (const [name, digest] of Object.entries(refs)) {
          if (!/^[a-zA-Z][a-zA-Z0-9]*$/.test(name) || typeof digest !== 'string' || !/^[a-f0-9]{64}$/.test(digest)) {
            errors.add(`${at}.externalQuality.references.${name}`, 'must be a named lowercase SHA-256 digest');
          }
        }
        result.externalQuality.references = refs;
      }
    }
  }
  if (evalRaw.gates === undefined) return result;
  if (!Array.isArray(evalRaw.gates)) {
    errors.add(`${at}.gates`, 'must be an array of gate objects');
    return result;
  }
  if (evalRaw.gates.length === 0) {
    errors.add(`${at}.gates`, 'must declare at least one gate; omit `eval.gates` to use the built-in defaults');
    return result;
  }
  const gates = evalRaw.gates.map((gate, i) => validateGate(errors, `${at}.gates[${i}]`, gate)).filter(Boolean);
  const seen = new Set();
  for (const gate of gates) {
    if (!gate.id) continue;
    if (seen.has(gate.id)) errors.add(`${at}.gates`, `duplicate gate id "${gate.id}"`);
    seen.add(gate.id);
  }
  return { ...result, gates };
}

// Hyperparameters are a whitelist rather than a free-form bag: an unknown key
// here used to be accepted and then silently dropped by the trainer, which is
// how a misspelled `steps` could look like it had been applied.
const HYPER_NUMBER_KEYS = ['steps', 'lr', 'batchSize', 'beta1', 'beta2', 'eps', 'weightDecay', 'clipNorm', 'warmupRatio', 'minLrRatio'];
const HYPER_OBJECT_KEYS = ['lora'];
const HYPER_KEYS = [...HYPER_NUMBER_KEYS, ...HYPER_OBJECT_KEYS];

function validateHyper(errors, at, raw, { backend = null, mode = null } = {}) {
  const hyper = requireObject(errors, at, raw, {});
  const out = {};
  for (const [key, value] of Object.entries(hyper)) {
    if (!HYPER_KEYS.includes(key)) {
      errors.add(`${at}.${key}`, `unknown hyper key (allowed: ${HYPER_KEYS.join(', ')})`);
      continue;
    }
    if (HYPER_OBJECT_KEYS.includes(key)) {
      if (!isPlainObject(value)) {
        errors.add(`${at}.${key}`, 'must be an object');
        continue;
      }
      out[key] = validateLora(errors, `${at}.${key}`, value, { backend, mode });
      continue;
    }
    // 0 turns weight decay, gradient clipping or warmup off.
    const zeroAllowed = ['weightDecay', 'clipNorm', 'warmupRatio'].includes(key);
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || (value === 0 && !zeroAllowed)) {
      errors.add(`${at}.${key}`, zeroAllowed ? 'must be a finite number of at least 0' : 'must be a finite number greater than 0');
      continue;
    }
    if ((key === 'steps' || key === 'batchSize') && !Number.isInteger(value)) {
      errors.add(`${at}.${key}`, 'must be an integer');
      continue;
    }
    // Adam's moment decays must stay below 1 (1 divides by zero in the bias
    // correction: NaN from the second step); ratios are fractions of a run.
    if ((key === 'beta1' || key === 'beta2') && value >= 1) {
      errors.add(`${at}.${key}`, 'must be less than 1');
      continue;
    }
    if ((key === 'warmupRatio' || key === 'minLrRatio') && value > 1) {
      errors.add(`${at}.${key}`, 'must be at most 1');
      continue;
    }
    out[key] = value;
  }
  return out;
}

// The run budget handed to the backend: stop conditions for every backend,
// plus hf-peft's checkpoint cadence and worker resource bounds (the only
// config path for them in a training job).
// LoRA options: a typo or a non-numeric rank/alpha used to pass and fail the
// job at its train step (alpha "x" made a NaN scaling and "zero parameter
// displacement"). Target names are backend-specific, so only their shape is
// checked here.
const LORA_KEYS = ['rank', 'alpha', 'dropout', 'targets'];

// The linear layers the builtin-js transformer can carry a LoRA adapter on
// (TransformerBlock.linears() in src/model/transformer.mjs).
export const BUILTIN_LORA_TARGETS = ['attn.q', 'attn.k', 'attn.v', 'attn.o', 'ffn.in', 'ffn.out'];

function validateLora(errors, at, lora, { backend = null, mode = null } = {}) {
  for (const [key, value] of Object.entries(lora)) {
    if (!LORA_KEYS.includes(key)) errors.add(`${at}.${key}`, `unknown LoRA key (allowed: ${LORA_KEYS.join(', ')})`);
    else if (key === 'rank' && !(Number.isInteger(value) && value > 0)) errors.add(`${at}.rank`, 'must be a positive integer');
    else if (key === 'alpha' && !(typeof value === 'number' && Number.isFinite(value) && value > 0)) errors.add(`${at}.alpha`, 'must be a finite number greater than 0');
    else if (key === 'dropout' && !(typeof value === 'number' && value >= 0 && value < 1)) errors.add(`${at}.dropout`, 'must be a number in [0, 1)');
    else if (key === 'targets' && !((typeof value === 'string' && value.trim()) || (Array.isArray(value) && value.length > 0 && value.every((t) => typeof t === 'string' && t.trim())))) {
      errors.add(`${at}.targets`, 'must be a non-empty regex string or array of module names');
    } else if (key === 'targets' && backend === 'builtin-js') {
      // builtin-js attaches adapters by exact layer name, and only reads
      // hyper.lora in lora mode (a leftover block in another mode is unused).
      if (mode !== 'lora') continue;
      if (typeof value === 'string') {
        errors.add(`${at}.targets`, `builtin-js needs an array of layer names (${BUILTIN_LORA_TARGETS.join(', ')}), not a regex string`);
      } else {
        const unknown = value.filter((t) => !BUILTIN_LORA_TARGETS.includes(t));
        if (unknown.length) errors.add(`${at}.targets`, `unknown builtin-js LoRA target(s) ${unknown.join(', ')} (valid: ${BUILTIN_LORA_TARGETS.join(', ')})`);
      }
    } else if (key === 'targets' && typeof value === 'string') {
      // PEFT treats a string as a regex that must match the whole module path
      // (model.layers.0.self_attn.q_proj): a plain name like "q_proj" matches
      // nothing and an invalid pattern fails, both only at the train step.
      if (!/[\\^$.*+?()[\]{}|]/.test(value)) {
        errors.add(`${at}.targets`, `a string is a regex over the full module path; use an array for module names (["${value.trim()}"])`);
      } else if (!/\(\?P[<=]/.test(value)) {
        // Python-only syntax ((?P<name>…), (?P=name)) is left to PEFT; any
        // other pattern must also compile as a JavaScript regex.
        try {
          new RegExp(value); // eslint-disable-line no-new
        } catch (err) {
          errors.add(`${at}.targets`, `is not a valid regex: ${err.message}`);
        }
      }
    }
  }
  return lora;
}

// data.config tunes the data pipeline. Every key is checked against the
// pipeline's own defaults, so a typo (spilt, pii.blockSeverity "critcal")
// is a config error instead of a setting that is silently ignored.
const DATA_SECTIONS = {
  clean: DEFAULT_CLEAN_CONFIG,
  quality: DEFAULT_QUALITY_CONFIG,
  dedupe: DEFAULT_DEDUPE_CONFIG,
  split: DEFAULT_SPLIT_CONFIG,
  pii: { policy: 'redact', blockSeverity: 'critical' },
};
const PII_POLICIES = ['redact', 'drop', 'fail'];
const PII_SEVERITIES = ['low', 'medium', 'high', 'critical'];

function validateDataConfig(errors, raw, datasets = []) {
  const config = requireObject(errors, 'data.config', raw, {});
  const allowed = [...Object.keys(DATA_SECTIONS), 'allowedClassifications', 'failOnLeakage', 'maxRecords'];
  for (const [key, value] of Object.entries(config)) {
    const at = `data.config.${key}`;
    if (!allowed.includes(key)) {
      errors.add(at, `unknown data.config key (allowed: ${allowed.join(', ')})`);
    } else if (DATA_SECTIONS[key]) {
      if (!isPlainObject(value)) { errors.add(at, 'must be an object'); continue; }
      for (const [sub, subValue] of Object.entries(value)) {
        const defaults = DATA_SECTIONS[key];
        if (key === 'split' && sub === 'datasetAssignments') {
          if (!isPlainObject(subValue) || Object.keys(subValue).length === 0 ||
              Object.values(subValue).some((v) => !['train', 'validation', 'holdout'].includes(v))) {
            errors.add(`${at}.${sub}`, 'must be a non-empty map of dataset names to train, validation or holdout');
          } else if (datasets.length > 0) {
            const actual = new Set(datasets.map((dataset) => dataset.name));
            const assigned = new Set(Object.keys(subValue));
            if (actual.size !== assigned.size || [...actual].some((name) => !assigned.has(name))) {
              errors.add(`${at}.${sub}`, 'must assign each declared dataset exactly once, without unknown names');
            }
          }
          // The pipeline refuses an empty holdout unless told otherwise; say
          // so here instead of after the data step has run.
          if (isPlainObject(subValue) && value.requireNonEmptyHoldout !== false &&
              !Object.values(subValue).includes('holdout')) {
            errors.add(`${at}.${sub}`, 'assigns no dataset to holdout (set split.requireNonEmptyHoldout: false to allow that)');
          }
          // Training needs a train split; without one the job would fail at
          // the base step, after the data step has already run.
          if (isPlainObject(subValue) && Object.keys(subValue).length > 0 &&
              !Object.values(subValue).includes('train')) {
            errors.add(`${at}.${sub}`, 'assigns no dataset to train');
          }
          continue;
        }
        if (!Object.hasOwn(defaults, sub)) {
          errors.add(`${at}.${sub}`, `unknown key (allowed: ${Object.keys(defaults).join(', ')})`);
          continue;
        }
        const expected = Array.isArray(defaults[sub]) ? 'array' : typeof defaults[sub];
        const actual = Array.isArray(subValue) ? 'array' : typeof subValue;
        // A few keys take more than their default's type: normalizeUnicode
        // false turns normalisation off, and a split seed may be a number.
        const alsoAllowed = { 'clean.normalizeUnicode': ['boolean'], 'split.seed': ['number'] }[`${key}.${sub}`] ?? [];
        if (subValue === null || (actual !== expected && !alsoAllowed.includes(actual))) {
          errors.add(`${at}.${sub}`, `must be ${expected === 'array' ? 'an array' : `a ${expected}`}`);
        }
      }
      if (key === 'pii') {
        if (value.policy !== undefined && !PII_POLICIES.includes(value.policy)) errors.add(`${at}.policy`, `must be one of ${PII_POLICIES.join(', ')}`);
        if (value.blockSeverity !== undefined && !PII_SEVERITIES.includes(value.blockSeverity)) errors.add(`${at}.blockSeverity`, `must be one of ${PII_SEVERITIES.join(', ')}`);
      }
    } else if (key === 'allowedClassifications') {
      if (!Array.isArray(value) || value.some((c) => !ALLOWED_CLASSIFICATIONS.includes(c))) errors.add(at, `must be an array of ${ALLOWED_CLASSIFICATIONS.join(', ')}`);
    } else if (key === 'failOnLeakage' && typeof value !== 'boolean') {
      errors.add(at, 'must be a boolean');
    } else if (key === 'maxRecords' && value !== null && !(Number.isInteger(value) && value >= 0)) {
      // 0 and null both mean "no limit", as in the pipeline.
      errors.add(at, 'must be a non-negative integer (0 = no limit) or null');
    }
  }
  return config;
}

const TRAIN_BUDGET_KEYS = ['maxSteps', 'maxSeconds', 'maxTokens', 'targetLoss',
  'checkpointEvery', 'maxMemoryMb', 'maxCpuSeconds', 'threads'];
const TRAIN_BUDGET_INT_KEYS = ['maxSteps', 'maxTokens', 'checkpointEvery', 'maxMemoryMb', 'maxCpuSeconds', 'threads'];

// The per-run training budget is passed straight to the backend, so a typo or
// a string here used to pass validation and fail the job at its train step,
// after the data and base steps had already run.
function validateTrainBudget(errors, at, raw) {
  const budget = requireObject(errors, at, raw, {});
  const out = {};
  for (const [key, value] of Object.entries(budget)) {
    if (!TRAIN_BUDGET_KEYS.includes(key)) {
      errors.add(`${at}.${key}`, `unknown trainBudget key (allowed: ${TRAIN_BUDGET_KEYS.join(', ')})`);
      continue;
    }
    if (value === null) {
      out[key] = null;
      continue;
    }
    // hf-peft gives 0 a meaning for its own keys: checkpointEvery 0 = no
    // checkpoints (its default), maxMemoryMb/maxCpuSeconds 0 = no limit,
    // threads 0 = one thread. Stop conditions must be positive.
    const zeroAllowed = ['checkpointEvery', 'maxMemoryMb', 'maxCpuSeconds', 'threads'].includes(key);
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || (value === 0 && !zeroAllowed)) {
      errors.add(`${at}.${key}`, zeroAllowed
        ? 'must be a non-negative integer, or null'
        : 'must be a finite number greater than 0, or null');
      continue;
    }
    if (TRAIN_BUDGET_INT_KEYS.includes(key) && !Number.isInteger(value)) {
      errors.add(`${at}.${key}`, 'must be an integer');
      continue;
    }
    out[key] = value;
  }
  // An explicit maxSteps: null removes the step cap; without another stop
  // condition the run would only fail at its train step.
  if (out.maxSteps === null && out.maxSeconds == null && out.maxTokens == null) {
    errors.add(`${at}.maxSteps`, 'null (no step cap) needs trainBudget.maxSeconds or trainBudget.maxTokens');
  }
  return out;
}

const MODEL_INT_KEYS = ['dModel', 'nLayers', 'nHeads', 'dFF', 'maxVocab', 'maxSeqLen'];
const MODEL_STRING_KEYS = ['modelId', 'baseModel'];
const MODEL_KEYS = [...MODEL_INT_KEYS, 'initStd', ...MODEL_STRING_KEYS, 'hf'];

function validateModel(errors, raw) {
  const modelRaw = requireObject(errors, 'model', raw, {});
  const model = {};
  for (const [key, value] of Object.entries(modelRaw)) {
    if (!MODEL_KEYS.includes(key)) {
      errors.add(`model.${key}`, `unknown model key (allowed: ${MODEL_KEYS.join(', ')})`);
    } else if (MODEL_INT_KEYS.includes(key)) {
      const checked = requirePositiveInt(errors, `model.${key}`, value, undefined);
      if (checked !== undefined) model[key] = checked;
    } else if (key === 'initStd') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) errors.add('model.initStd', 'must be a finite number greater than 0');
      else model.initStd = value;
    } else if (MODEL_STRING_KEYS.includes(key)) {
      const checked = requireString(errors, `model.${key}`, value, null);
      if (checked) model[key] = checked;
    } else if (key === 'hf') {
      model.hf = validateHfOptions(errors, value);
    }
  }
  model.maxVocab ??= CONFIG_DEFAULTS.model.maxVocab;
  model.maxSeqLen ??= CONFIG_DEFAULTS.model.maxSeqLen;
  // Checked against the builtin defaults (dModel 64, nHeads 4) when only one
  // of the two is set.
  if ((model.dModel !== undefined || model.nHeads !== undefined)
    && (model.dModel ?? 64) % (model.nHeads ?? 4) !== 0) {
    errors.add('model.nHeads', `must divide model.dModel (${model.dModel ?? 64})`);
  }
  return model;
}

const HF_OPTIONS = new Set([
  'loadIn4Bit', 'quantType', 'doubleQuant', 'dtype', 'gradientCheckpointing',
  'gradientAccumulationSteps', 'lrScheduler', 'warmupSteps', 'optimizer', 'maxGradNorm',
  'maxMemoryMb', 'evalMaxSeconds',
]);

function validateHfOptions(errors, raw) {
  const hf = requireObject(errors, 'model.hf', raw, {});
  for (const [key, value] of Object.entries(hf)) {
    if (!HF_OPTIONS.has(key)) {
      errors.add(`model.hf.${key}`, 'unknown HF option');
    } else if (['loadIn4Bit', 'doubleQuant', 'gradientCheckpointing'].includes(key) && typeof value !== 'boolean') {
      errors.add(`model.hf.${key}`, 'must be boolean');
    } else if (['quantType', 'dtype', 'lrScheduler', 'optimizer'].includes(key) &&
      (typeof value !== 'string' || !value.trim())) {
      errors.add(`model.hf.${key}`, 'must be a non-empty string');
    } else if (['gradientAccumulationSteps', 'warmupSteps', 'maxMemoryMb', 'evalMaxSeconds'].includes(key) &&
      (!Number.isInteger(value) || value < (key === 'warmupSteps' ? 0 : 1))) {
      errors.add(`model.hf.${key}`, 'must be a non-negative or positive integer');
    } else if (key === 'maxGradNorm' && (typeof value !== 'number' || value <= 0)) {
      errors.add(`model.hf.${key}`, 'must be a positive number');
    }
  }
  if (hf.quantType !== undefined && hf.quantType !== 'nf4') errors.add('model.hf.quantType', 'only nf4 is supported');
  if (hf.dtype !== undefined && !['float32', 'bfloat16'].includes(hf.dtype)) {
    errors.add('model.hf.dtype', 'must be float32 or bfloat16');
  }
  return hf;
}

/**
 * Validate and normalize a raw config object.
 *
 * Returns { ok, config, errors } -- never throws on bad input, so callers can
 * render every problem at once instead of one per run.
 */
export function validateConfig(raw, { baseDir = process.cwd() } = {}) {
  const errors = new Errors();
  if (!isPlainObject(raw)) {
    errors.add('<root>', 'config must be a JSON object');
    return { ok: false, config: null, errors: errors.list };
  }

  for (const key of Object.keys(raw)) {
    if (!TOP_LEVEL.has(key)) errors.add(key, `unknown config key (allowed: ${[...TOP_LEVEL].join(', ')})`);
  }

  const format = requireString(errors, 'format', raw.format, CONFIG_FORMAT);
  if (format !== CONFIG_FORMAT) errors.add('format', `must be "${CONFIG_FORMAT}"`);

  const mode = requireString(errors, 'mode', raw.mode, CONFIG_DEFAULTS.mode);
  if (!MODES.has(mode)) errors.add('mode', `must be one of ${[...MODES].join(', ')}`);

  const model = validateModel(errors, raw.model);

  const dataRaw = requireObject(errors, 'data', raw.data, {});
  // Only an absent key falls back to []; an explicit null is a config error.
  const datasets = validateDatasets(errors, dataRaw.datasets === undefined ? [] : dataRaw.datasets);
  if (datasets.length === 0 && Array.isArray(dataRaw.datasets)) {
    errors.add('data.datasets', 'at least one dataset is required to train');
  }

  const runRoot = requireString(errors, 'runRoot', raw.runRoot, CONFIG_DEFAULTS.runRoot);

  const config = {
    format: CONFIG_FORMAT,
    project: requireString(errors, 'project', raw.project, CONFIG_DEFAULTS.project),
    runRoot,
    runRootAbsolute: path.resolve(baseDir, runRoot),
    baseDir: path.resolve(baseDir),
    backend: requireString(errors, 'backend', raw.backend, CONFIG_DEFAULTS.backend),
    mode,
    seed: requireString(errors, 'seed', raw.seed, CONFIG_DEFAULTS.seed),
    model,
    data: { datasets, config: validateDataConfig(errors, dataRaw.config, datasets) },
    hyper: validateHyper(errors, 'hyper', raw.hyper, {
      // Only a valid backend name selects backend-specific checks.
      backend: raw.backend === undefined ? CONFIG_DEFAULTS.backend : (typeof raw.backend === 'string' ? raw.backend : null),
      mode,
    }),
    budget: validateBudget(errors, 'budget', raw.budget),
    trainBudget: validateTrainBudget(errors, 'trainBudget', raw.trainBudget),
    eval: validateEval(errors, 'eval', raw.eval),
  };

  // The HF trainer always runs a fixed number of steps; an uncapped run is
  // only meaningful for builtin-js.
  if (config.backend !== 'builtin-js' && config.trainBudget.maxSteps === null) {
    errors.add('trainBudget.maxSteps', `null (no step cap) is not supported by the ${config.backend} backend`);
  }
  return { ok: errors.ok, config: errors.ok ? config : null, errors: errors.list };
}

export function formatConfigErrors(errors) {
  return errors.map((e) => `  - ${e.at}: ${e.message}`).join('\n');
}

export class ConfigError extends Error {
  constructor(message, errors = []) {
    super(message);
    this.name = 'ConfigError';
    this.code = 'TMF_CONFIG_INVALID';
    this.errors = errors;
  }
}

export async function findConfigFile(baseDir = process.cwd()) {
  for (const name of DEFAULT_CONFIG_FILES) {
    const file = path.join(baseDir, name);
    if (await exists(file)) return file;
  }
  return null;
}

/**
 * Load, validate and normalize a config file. Throws ConfigError carrying the
 * full error list so a CLI can print all problems and exit non-zero.
 */
export async function loadConfig({ file = null, baseDir = process.cwd() } = {}) {
  const resolved = file ? path.resolve(baseDir, file) : await findConfigFile(baseDir);
  if (!resolved) {
    throw new ConfigError(
      `no config file found in ${baseDir} (looked for ${DEFAULT_CONFIG_FILES.join(', ')})`,
      [{ at: '<file>', message: 'missing config file; run `tmf init` to create one' }],
    );
  }
  if (!(await exists(resolved))) {
    throw new ConfigError(`config file not found: ${resolved}`, [{ at: '<file>', message: 'missing config file' }]);
  }
  let raw;
  try {
    raw = await readJson(resolved);
  } catch (err) {
    throw new ConfigError(`config file is not valid JSON: ${resolved}`, [{ at: '<file>', message: err.message }]);
  }
  const { ok, config, errors } = validateConfig(raw, { baseDir: path.dirname(resolved) });
  if (!ok) throw new ConfigError(`invalid config: ${resolved}`, errors);
  return { file: resolved, config };
}

export function exampleConfig({ project = 'tmf-project', dataDir = 'data' } = {}) {
  return {
    format: CONFIG_FORMAT,
    project,
    runRoot: '.tmf-run',
    backend: 'builtin-js',
    mode: 'lora',
    seed: 'tmf-train',
    model: { maxVocab: 256, maxSeqLen: 96 },
    data: {
      datasets: [{ name: 'tasks', path: `${dataDir}/tasks.jsonl`, format: 'jsonl', license: 'internal', source: 'synthetic' }],
      config: {},
    },
    // A conservative starting point: on the generated corpus 120 steps at
    // lr 0.005 cut holdout loss from about 4.81 to 3.0.
    hyper: { steps: 120, lr: 0.005, batchSize: 4 },
    budget: { maxTokens: 2000000, maxWallClockMs: 900000 },
    // Demo gates, so a first run can complete init -> train -> evaluate ->
    // export. They still require a real holdout improvement without a
    // validation regression, but not the absolute loss or exact match the
    // default gates demand, which a two-minute CPU run cannot reach. The
    // demo_ prefix is flagged by doctor, the model card and the CLI.
    eval: { gates: DEMO_GATES.map((gate) => ({ ...gate })) },
  };
}

export const DEMO_GATE_PREFIX = 'demo_';

export const DEMO_GATES = [
  { id: 'demo_holdout_loss_improvement', metric: 'improvement.holdoutLossRelative', comparator: 'gte', threshold: 0.2,
    description: 'DEMO ONLY: holdout loss must drop by at least 20% relative to the baseline. Replace these gates with your own before real use.' },
  { id: 'demo_no_validation_regression', metric: 'improvement.validationLossRelative', comparator: 'gte', threshold: -0.05,
    description: 'DEMO ONLY: validation loss must not regress by more than 5% relative. Replace these gates with your own before real use.' },
];

export function usesDemoGates(gates) {
  return Array.isArray(gates) && gates.some((gate) => String(gate?.id ?? '').startsWith(DEMO_GATE_PREFIX));
}
