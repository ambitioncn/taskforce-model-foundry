// Advisory evidence, never a replacement for technical or external quality gates.
import { randomInt, randomUUID } from 'node:crypto';
import { sha256, sha256Json } from '../core/hash.mjs';

const named = value => typeof value === 'string' && value.trim().length > 0;
const normalize = text => text.trim().replace(/<turn\|>$/u, '').trimEnd();

export function auditReferences(records, sources = {}) {
  if (!sources || typeof sources !== 'object' || Array.isArray(sources) ||
      Object.keys(sources).some(k => !['baseline', 'tuned'].includes(k))) {
    throw new Error('Expected baseline or tuned reference sources');
  }
  const audit = {};
  for (const side of ['baseline', 'tuned']) {
    const outputs = sources[side] ?? [];
    if (!Array.isArray(outputs)) throw new Error('Expected historical answer strings');
    const hashes = new Set();
    for (const output of outputs) {
      if (!named(output) || !normalize(output)) throw new Error('Invalid historical answer');
      hashes.add(sha256(normalize(output)));
    }
    const splits = {};
    for (const split of ['holdout', 'validation']) {
      const rows = records[split] ?? [];
      const matchedRows = [];
      let comparable = 0;
      rows.forEach((row, i) => {
        if (!named(row.completion) || !normalize(row.completion)) return;
        comparable++;
        if (hashes.has(sha256(normalize(row.completion)))) matchedRows.push(i);
      });
      const status = !hashes.size || !comparable ? 'unknown' :
        matchedRows.length ? 'overlap' : 'no-exact-match';
      splits[split] = { status, total: rows.length, comparable, matchedRows };
    }
    audit[side] = { distinctOutputs: hashes.size, ...splits };
  }
  return audit;
}

export function technicalEvidence(metrics, references) {
  const warnings = [];
  for (const side of ['baseline', 'tuned']) {
    for (const split of ['holdout', 'validation']) {
      if (references[side][split].status === 'overlap') warnings.push(side + '-' + split + '-reference-overlap');
    }
  }
  const h = metrics.baseline?.holdout?.loss;
  const v = metrics.baseline?.validation?.loss;
  if (Number.isFinite(h) && Number.isFinite(v) && v > 0 && h >= 0 && h < v / 4) {
    warnings.push('low-baseline-holdout-relative-to-validation');
  }
  const delta = metrics.improvement;
  if (delta?.holdoutLossRelative * delta?.validationLossRelative < 0) warnings.push('opposing-loss-trends');
  return { tier: 'technical', references, warnings };
}

function unique(values, min) {
  return Array.isArray(values) && values.length >= min && values.every(named) &&
    new Set(values.map(v => v.trim())).size === values.length;
}

// Randomize each prompt independently. The evaluator must receive only packet.
export function blindReview({ prompts, dimensions, candidates, minPrompts = 50 }) {
  if (!unique(prompts, 1) || !unique(dimensions, 1) || !Array.isArray(candidates) ||
      !unique(candidates.map(c => c.id), 2) || !Number.isSafeInteger(minPrompts) || minPrompts < 1 ||
      candidates.some(c => !Array.isArray(c.outputs) || c.outputs.length !== prompts.length ||
        !Array.from(c.outputs).every(named))) throw new Error('Invalid paired review');
  const labels = [];
  const items = prompts.map((prompt, index) => {
    const answers = candidates.map(({ id, outputs }) => {
      const token = randomUUID();
      labels.push({ token, id });
      return { token, text: outputs[index] };
    });
    for (let i = answers.length - 1; i > 0; i--) {
      const j = randomInt(i + 1);
      [answers[i], answers[j]] = [answers[j], answers[i]];
    }
    return { prompt, answers };
  });
  const packet = { dimensions: [...dimensions], items };
  const key = { packetDigest: sha256Json(packet), labels, minPrompts };
  return { packet, key, commitment: sha256Json(key) };
}

export function rankCheckpoints({ packet, key, commitment }, scores) {
  if (sha256Json(key) !== commitment || sha256Json(packet) !== key.packetDigest) {
    throw new Error('Review changed');
  }
  const pending = new Map(key.labels.map(row => [row.token, row.id]));
  const totals = new Map();
  if (!Array.isArray(scores)) throw new Error('Expected scores');
  for (const { token, values } of scores) {
    const id = pending.get(token);
    if (!pending.delete(token) || !Array.isArray(values) || values.length !== packet.dimensions.length ||
        !Array.from(values).every(x => Number.isInteger(x) && x >= 0 && x <= 2)) {
      throw new Error('Invalid or duplicate score');
    }
    const sums = totals.get(id) ?? values.map(() => 0);
    values.forEach((v, i) => { sums[i] += v; });
    totals.set(id, sums);
  }
  if (pending.size) throw new Error('Incomplete paired review');
  const ranking = Array.from(totals, ([id, sums]) => ({
    id, sums, total: sums.reduce((a, b) => a + b, 0),
  })).sort((a, b) => b.total - a.total);
  const count = packet.items.length;
  const pilot = count < key.minPrompts;
  return { tier: pilot ? 'pilot' : 'development', count, ranking,
    recommendedForRetest: pilot || ranking[0].total === ranking[1].total ? null : ranking[0].id,
    scoresDigest: sha256Json(scores) };
}
