import { sha256Json as digest } from '../core/hash.mjs';
import { blindReview, rankCheckpoints } from '../eval/evidence.mjs';
import { sourceRecord, DEFAULT_TRAINABLE_CLASSIFICATIONS } from '../data/provenance.mjs';
import { journal } from './journal.mjs';

const named = x => typeof x === 'string' && x.trim();
const norm = x => x.normalize('NFKC').replace(/\s/g, '').toLowerCase();
function list(xs, key = x => x) {
  if (!Array.isArray(xs) || !xs.length) return false;
  const seen = new Set();
  for (const x of xs) {
    if (!named(x) || seen.has(key(x))) return false;
    seen.add(key(x));
  }
  return true;
}

// Conservative matching is for isolation and equivalence, never restoration.
function holdoutGuard(holdout) {
  const answers = [], prompts = [];
  for (const row of holdout) {
    if (!named(row.answer)) throw Error('Mask leakage');
    answers.push(norm(row.answer));
    prompts.push(norm(row.text));
  }
  if (prompts.some(p => answers.some(a => p.includes(a)))) throw Error('Mask leakage');
  const protectedText = [...answers, ...prompts];
  return value => {
    const text = norm(value);
    return protectedText.some(part => text.includes(part));
  };
}

function gain(trial, candidate, control) {
  if (norm(trial.outputs[candidate]) === norm(trial.outputs[control])) return 0;
  return trial.totals[candidate] - trial.totals[control];
}

function partition(rows, profile) {
  const sets = { learn: [], dev: [], holdout: [], transfer: [] };
  const works = new Map(), texts = new Set();
  if (!named(profile?.id) || !list(profile.dimensions, x => x.trim()) || !named(profile.instructions) ||
      !Array.isArray(rows)) throw Error('Invalid profile or rows');
  for (const r of rows) {
    if (!named(r?.split) || !Object.hasOwn(sets, r.split) || !named(r.work) || !named(r.text)) throw Error('Invalid row');
    const work = norm(r.work);
    if (works.has(work) && works.get(work) !== r.split || texts.has(norm(r.text))) throw Error('Leakage');
    works.set(work, r.split);
    texts.add(norm(r.text));
    sets[r.split].push(r);
  }
  if (new Set(sets.learn.map(r => norm(r.work))).size < 2 ||
      !sets.dev.length || !sets.holdout.length || !sets.transfer.length) throw Error('Missing split or works');
  const leaks = holdoutGuard(sets.holdout);
  if (leaks(profile.instructions) || profile.dimensions.some(leaks) ||
      rows.some(r => r.split !== 'holdout' && (leaks(r.text) || leaks(r.work)))) throw Error('Mask leakage');
  return { ...sets, leaks };
}

function eligible(row, leaks) {
  // Inspect the caller-provided provenance fields, not generated hashes or line numbers.
  return row.train === true && named(row.license) &&
    DEFAULT_TRAINABLE_CLASSIFICATIONS.includes(row.classification) &&
    [row.work, row.license, row.licenseUrl, row.owner, row.classification, row.collectedAt, row.consentRef]
      .every(x => x == null || (typeof x === 'string' && !leaks(x)));
}

function lineage(row, i) {
  return sourceRecord({ ...row, name: row.work }, {
    file: 'inline', line: i + 1, rawSha256: digest(row),
  });
}

export function reverseLearning({ dir, profile, rows, model, judge, maxCalls = 100, signal }) {
  if (!named(dir) || !named(model?.id) || !named(judge?.id) ||
      typeof model.run !== 'function' || typeof judge.run !== 'function') throw Error('Invalid adapters or dir');
  // Older materialized reports used weaker gates. Never replay them as v2 results.
  const input = structuredClone({ version: 2, profile, rows, model: model.id, judge: judge.id });
  const { learn, dev, holdout, transfer, leaks } = partition(input.rows, input.profile);
  const { instructions, dimensions } = input.profile;
  return journal(dir, input, { maxCalls, signal }, async (step, fingerprint) => {
    const ask = (stage, data) => step(stage, { stage, instructions, ...data }, model.run.bind(model));
    const hypotheses = [];
    for (const { work, text } of learn) {
      const parts = await ask('analyze', { text });
      if (!list(parts) || parts.some(p => !text.includes(p))) throw Error('Invalid evidence');
      const h = await ask('infer', { parts });
      if (!named(h.claim) || !named(h.prediction) || !parts.includes(h.quote)) throw Error('Unsupported hypothesis');
      if (leaks(h.claim) || leaks(h.prediction)) throw Error('Hypothesis leakage');
      hypotheses.push({ work, claim: h.claim, prediction: h.prediction, quote: h.quote });
    }
    const distilled = await ask('distill', { hypotheses });
    if (!Array.isArray(distilled) || !list(distilled.map(r => r.rule)) ||
        distilled.some(r => !Array.isArray(r.support) ||
          r.support.some(i => !Number.isSafeInteger(i) || !hypotheses[i]) ||
          new Set(r.support.map(i => norm(hypotheses[i].work))).size < 2)) throw Error('Insufficient support');
    let rules = distilled.map(r => r.rule);
    if (rules.some(leaks)) throw Error('Rule leakage');

    async function compare(prompt, arms) {
      const outputs = {};
      for (const [id, guidance] of Object.entries(arms)) {
        const output = await ask('transfer', { prompt, rules: guidance });
        if (!named(output)) throw Error('Missing output');
        outputs[id] = output;
      }
      // Persist random assignment before judging. The judge never receives the key.
      const review = await step('blind', { prompt, outputs }, () => blindReview({
        prompts: [prompt], dimensions,
        candidates: Object.entries(outputs).map(([id, text]) => ({ id, outputs: [text] })),
      }), false);
      const scores = await step('lock', review.packet, judge.run.bind(judge));
      const { ranking, scoresDigest } = rankCheckpoints(review, scores);
      const totals = Object.fromEntries(ranking.map(x => [x.id, x.total]));
      return { prompt, outputs, totals, scoresDigest, commitment: review.commitment };
    }

    const history = [];
    for (const { text } of dev) {
      const proposal = await ask('refine', { rules, feedback: history.at(-1) ?? null });
      if (!list(proposal) || proposal.length !== rules.length) throw Error('Invalid refinement');
      if (proposal.some(leaks)) throw Error('Rule leakage');
      const trial = await compare(text, { current: rules, proposed: proposal });
      if (Object.values(trial.outputs).some(leaks)) throw Error('Development feedback leakage');
      const accepted = gain(trial, 'proposed', 'current') > 0;
      history.push({ rules, proposal, trial, accepted });
      if (accepted) rules = proposal;
    }
    // Freeze new-question outputs before exposing any held-out prompt.
    const comparisons = [];
    for (const row of transfer) {
      comparisons.push(await compare(row.text, { baseline: [], guided: rules }));
    }
    const verification = [];
    for (const { text, answer } of holdout) {
      const arms = { baseline: [], guided: rules };
      rules.forEach((_, i) => { arms['without' + i] = rules.filter((_, j) => i !== j); });
      const trial = await compare(text, arms);
      const ablation = rules.map((_, i) => gain(trial, 'guided', 'without' + i));
      const restored = trial.outputs.guided === answer;
      verification.push({ ...trial, ablation, restored,
        passed: restored && gain(trial, 'guided', 'baseline') > 0 && ablation.every(delta => delta > 0) });
    }
    const verified = verification.every(v => v.passed);
    const sft = [], dpo = [];
    const shared = [...learn, ...dev];
    const canExport = verified && shared.every(row => eligible(row, leaks));
    const sources = shared.map(r => lineage(r, input.rows.indexOf(r)));
    for (const [i, row] of transfer.entries()) {
      const result = comparisons[i];
      const { guided, baseline } = result.outputs;
      if (!canExport || !eligible(row, leaks) || gain(result, 'guided', 'baseline') <= 0 ||
          [row.text, guided, baseline].some(leaks)) continue;
      const meta = { prompt: row.text, source: lineage(row, input.rows.indexOf(row)),
        sources, fingerprint, scoresDigest: result.scoresDigest };
      sft.push({ ...meta, completion: guided });
      dpo.push({ ...meta, chosen: guided, rejected: baseline });
    }
    return step('materialize', { sft, dpo }, () => ({
      hypotheses, distilled, rules, history, verification, verified, comparisons, sft, dpo,
    }), false);
  });
}
