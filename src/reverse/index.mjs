import { sha256Json as digest } from '../core/hash.mjs';
import { blindReview, rankCheckpoints } from '../eval/evidence.mjs';
import { sourceRecord, DEFAULT_TRAINABLE_CLASSIFICATIONS } from '../data/provenance.mjs';
import { journal } from './journal.mjs';

const named = x => typeof x === 'string' && x.trim();
const norm = x => x.normalize('NFKC').replace(/\s/g, '').toLowerCase();
const list = xs => Array.isArray(xs) && xs.length && xs.every(named) && new Set(xs).size === xs.length;

function partition(rows, profile) {
  const sets = { learn: [], dev: [], holdout: [], transfer: [] };
  const works = new Map(), texts = new Set();
  if (!named(profile.id) || !list(profile.dimensions) || !named(profile.instructions) ||
      !Array.isArray(rows)) throw Error('Invalid profile or rows');
  for (const r of rows) {
    if (!Object.hasOwn(sets, r.split) || !named(r.work) || !named(r.text)) throw Error('Invalid row');
    const work = norm(r.work);
    if (works.has(work) && works.get(work) !== r.split || texts.has(norm(r.text))) throw Error('Leakage');
    works.set(work, r.split);
    texts.add(norm(r.text));
    sets[r.split].push(r);
  }
  if (new Set(sets.learn.map(r => norm(r.work))).size < 2 ||
      !sets.dev.length || !sets.holdout.length || !sets.transfer.length) throw Error('Missing split or works');
  for (const r of sets.holdout) {
    if (!named(r.answer) || norm(r.text).includes(norm(r.answer)) ||
        rows.some(x => x !== r && norm(x.text).includes(norm(r.answer)))) throw Error('Mask leakage');
  }
  return sets;
}

function eligible(row) {
  return row.train === true && named(row.license) &&
    DEFAULT_TRAINABLE_CLASSIFICATIONS.includes(row.classification);
}

function lineage(row, i) {
  return sourceRecord({ ...row, name: row.work }, {
    file: 'inline', line: i + 1, rawSha256: digest(row),
  });
}

export function reverseLearning({ dir, profile, rows, model, judge, maxCalls = 100, signal }) {
  if (!named(dir) || !named(model?.id) || !named(judge?.id) ||
      typeof model.run !== 'function' || typeof judge.run !== 'function') throw Error('Invalid adapters or dir');
  const input = structuredClone({ version: 1, profile, rows, model: model.id, judge: judge.id });
  const { learn, dev, holdout, transfer } = partition(input.rows, input.profile);
  const { instructions, dimensions } = input.profile;
  return journal(dir, input, { maxCalls, signal }, async (step, fingerprint) => {
    const ask = (stage, data) => step(stage, { stage, instructions, ...data }, model.run.bind(model));
    const hypotheses = [];
    for (const { work, text } of learn) {
      const parts = await ask('analyze', { text });
      if (!list(parts) || parts.some(p => !text.includes(p))) throw Error('Invalid evidence');
      const h = await ask('infer', { parts });
      if (!named(h.claim) || !named(h.prediction) || !parts.includes(h.quote)) throw Error('Unsupported hypothesis');
      hypotheses.push({ work, claim: h.claim, prediction: h.prediction, quote: h.quote });
    }
    const distilled = await ask('distill', { hypotheses });
    if (!Array.isArray(distilled) || !list(distilled.map(r => r.rule)) ||
        distilled.some(r => !Array.isArray(r.support) ||
          r.support.some(i => !Number.isSafeInteger(i) || !hypotheses[i]) ||
          new Set(r.support.map(i => norm(hypotheses[i].work))).size < 2)) throw Error('Insufficient support');
    let rules = distilled.map(r => r.rule);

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
      const trial = await compare(text, { current: rules, proposed: proposal });
      const accepted = trial.totals.proposed > trial.totals.current;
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
      const { guided, baseline } = trial.totals;
      const ablation = rules.map((_, i) => guided - trial.totals['without' + i]);
      const restored = norm(trial.outputs.guided) === norm(answer);
      verification.push({ ...trial, ablation, restored,
        passed: restored && guided > baseline && ablation.every(delta => delta > 0) });
    }
    const verified = verification.every(v => v.passed);
    const sft = [], dpo = [];
    const sources = [...learn, ...dev].map(r => lineage(r, input.rows.indexOf(r)));
    for (const [i, row] of transfer.entries()) {
      const result = comparisons[i];
      const { guided, baseline } = result.outputs;
      if (!verified || !learn.every(eligible) || !dev.every(eligible) || !eligible(row) ||
          result.totals.guided <= result.totals.baseline || norm(guided) === norm(baseline) ||
          holdout.some(h => [guided, baseline].some(x =>
            norm(x).includes(norm(h.answer)) || norm(x).includes(norm(h.text))))) continue;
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
