// Advisory evidence, never a replacement for technical or external quality gates.
import { randomInt, randomUUID } from 'node:crypto';
import { sha256, sha256Json } from '../core/hash.mjs';
import { assertReferenceOutputs, normalizeAnswer } from './reference-outputs.mjs';

const named = value => typeof value === 'string' && value.trim().length > 0;

export function auditReferences(records, sources = {}) {
  assertReferenceOutputs(sources);
  const audit = {};
  for (const side of ['baseline', 'tuned']) {
    const outputs = Object.hasOwn(sources, side) ? sources[side] : [];
    const hashes = new Set(outputs.map(output => sha256(normalizeAnswer(output))));
    const splits = {};
    for (const split of ['holdout', 'validation']) {
      const rows = records[split] ?? [];
      const matchedRows = [];
      let comparable = 0;
      rows.forEach((row, i) => {
        const answer = typeof row.completion === 'string' && normalizeAnswer(row.completion);
        if (!answer) return;
        comparable++;
        if (hashes.has(sha256(answer))) matchedRows.push(i);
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
  // A zero baseline can yield infinity in memory and null in the saved report.
  const { holdoutLossRelative: dh, validationLossRelative: dv } = metrics.improvement ?? {};
  if (Number.isFinite(dh) && Number.isFinite(dv) && ((dh < 0 && dv > 0) || (dh > 0 && dv < 0))) {
    warnings.push('opposing-loss-trends');
  }
  return { tier: 'technical', references, warnings };
}

function unique(values, min) {
  if (!Array.isArray(values) || values.length < min) return false;
  const seen = new Set();
  // Array.every and Array.map skip empty slots. A missing prompt must never
  // count towards the minimum, even when every supplied answer has a score.
  for (const value of values) {
    if (!named(value) || seen.has(value.trim())) return false;
    seen.add(value.trim());
  }
  return true;
}

// Randomize each prompt independently. The evaluator must receive only packet.
export function blindReview({ prompts, dimensions, candidates, minPrompts = 50 }) {
  if (!unique(prompts, 1) || !unique(dimensions, 1) || !Array.isArray(candidates) ||
      !unique(candidates.map(c => c?.id), 2) || !Number.isSafeInteger(minPrompts) || minPrompts < 1 ||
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

// Review packets may come from disk, including older producers that skipped
// empty array slots. Count a prompt only if every candidate occurs once.
function pairedLabels(packet, key) {
  if (!Array.isArray(packet.items) || !unique(packet.items.map(item => item?.prompt), 1) ||
      !unique(packet.dimensions, 1) || !Number.isSafeInteger(key.minPrompts) || key.minPrompts < 1 ||
      !Array.isArray(key.labels)) throw new Error('Invalid paired review');
  const labels = new Map();
  for (const row of key.labels) {
    if (!named(row?.token) || !named(row.id) || labels.has(row.token)) throw new Error('Invalid paired review');
    labels.set(row.token, row.id);
  }
  const ids = new Set(labels.values());
  if (!unique([...ids], 2)) throw new Error('Invalid paired review');
  const used = new Set();
  for (const { answers } of packet.items) {
    if (!Array.isArray(answers) || answers.length !== ids.size) throw new Error('Invalid paired review');
    const remaining = new Set(ids);
    for (const answer of answers) {
      if (!named(answer?.text) || used.has(answer.token) || !remaining.delete(labels.get(answer.token))) {
        throw new Error('Invalid paired review');
      }
      used.add(answer.token);
    }
  }
  if (used.size !== labels.size) throw new Error('Invalid paired review');
  return labels;
}

export function rankCheckpoints({ packet, key, commitment }, scores) {
  if (sha256Json(key) !== commitment || sha256Json(packet) !== key.packetDigest) {
    throw new Error('Review changed');
  }
  const pending = pairedLabels(packet, key);
  const totals = new Map();
  if (!Array.isArray(scores)) throw new Error('Expected scores');
  for (const score of scores) {
    const { token, values } = score ?? {};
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
