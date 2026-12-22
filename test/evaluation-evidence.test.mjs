import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluationEvidence as evidence } from 'taskforce-model-foundry';
import { assembleMetrics } from '../src/eval/evaluator.mjs';
import { sha256Json } from '../src/core/hash.mjs';

test('only complete answers match, with minimal serialization normalization', () => {
  const rows = { holdout: [{ prompt: 'other', completion: 'secret<turn|>\n' },
    { prompt: 'secret', completion: 'secret extra' }, { text: 'secret' }] };
  const audit = evidence.auditReferences(rows, { baseline: ['secret', ' secret '], tuned: ['other'] });
  assert.deepEqual(audit.baseline.holdout, { status: 'overlap', total: 3, comparable: 2, matchedRows: [0] });
  assert.equal(audit.tuned.holdout.status, 'no-exact-match');
  assert.equal(audit.baseline.validation.status, 'unknown');
  assert.equal(evidence.auditReferences(rows).baseline.holdout.status, 'unknown');
  assert.ok(!JSON.stringify(audit).includes('secret'));
  assert.throws(() => evidence.auditReferences(rows, { baseline: [{ prompt: 'secret' }] }));
});

test('opposing trends and relative low loss are warnings, not verdicts', () => {
  const refs = evidence.auditReferences({ holdout: [{ completion: 'a' }] }, { baseline: ['a'] });
  const metrics = { baseline: { holdout: { loss: 0.3 }, validation: { loss: 3 } },
    improvement: { holdoutLossRelative: -2, validationLossRelative: 0.4 } };
  const report = evidence.technicalEvidence(metrics, refs);
  assert.equal(report.tier, 'technical');
  assert.deepEqual(report.warnings, ['baseline-holdout-reference-overlap',
    'low-baseline-holdout-relative-to-validation', 'opposing-loss-trends']);
  assert.deepEqual(evidence.technicalEvidence({ baseline: {} }, evidence.auditReferences({})).warnings, []);
});

const suite = { prompts: ['one', 'two'], dimensions: ['craft', 'logic'], candidates: [
  { id: 'early-checkpoint', outputs: ['a', 'b'] },
  { id: 'last-checkpoint', outputs: ['c', 'd'] },
] };

test('omitted sources and empty arrays are unknown, malformed sources fail without quoting answers', () => {
  const records = { holdout: [{ completion: 'example' }] };
  for (const input of [undefined, {}, { baseline: [], tuned: [] }]) {
    assert.equal(evidence.auditReferences(records, input).baseline.holdout.status, 'unknown');
  }
  for (const input of [null, [], { baseline: null }, { tuned: 'PRIVATE' }, { PRIVATE: [] },
    { tuned: ['PRIVATE', 1] }, { baseline: [' <turn|> '] }, { baseline: Array(1) }]) {
    assert.throws(() => evidence.auditReferences(records, input),
      err => err.code === 'INVALID_ARGUMENT' && !err.message.includes('PRIVATE'));
  }
});

test('opposing trends require finite nonzero changes and survive a JSON round trip', () => {
  const refs = evidence.auditReferences({});
  for (const [h, v, expected] of [[0, 2, false], [2, 0, false], [2, 2, true]]) {
    const metrics = assembleMetrics({
      baseline: { holdout: { loss: h }, validation: { loss: v } },
      tuned: { holdout: { loss: h ? 1 : 2 }, validation: { loss: 3 } },
    });
    const ev = evidence.technicalEvidence(metrics, refs);
    assert.equal(ev.warnings.includes('opposing-loss-trends'), expected);
    assert.deepEqual(evidence.technicalEvidence(JSON.parse(JSON.stringify(metrics)), refs), ev);
  }
  for (const value of [null, undefined, NaN, Infinity, '1', 0, -0]) {
    const metrics = { improvement: { holdoutLossRelative: value, validationLossRelative: -1 } };
    assert.deepEqual(evidence.technicalEvidence(metrics, refs).warnings, []);
  }
  const tiny = { improvement: { holdoutLossRelative: -1e-200, validationLossRelative: 1e-200 } };
  assert.deepEqual(evidence.technicalEvidence(tiny, refs).warnings, ['opposing-loss-trends']);
});

test('review input rejects holes in every aligned array', () => {
  for (const key of ['prompts', 'dimensions', 'candidates', 'outputs']) {
    const input = structuredClone(suite);
    const array = key === 'outputs' ? input.candidates[0].outputs : input[key];
    delete array[0];
    assert.throws(() => evidence.blindReview(input), /Invalid paired review/, key);
  }
});

test('the default threshold counts complete pairs only, including after serialization', () => {
  for (const n of [49, 50]) {
    const input = {
      prompts: Array.from({ length: n }, (_, i) => 'prompt ' + i),
      dimensions: suite.dimensions,
      candidates: suite.candidates.map((c, i) => ({ id: c.id, outputs: Array(n).fill(i ? 'c' : 'a') })),
    };
    const review = JSON.parse(JSON.stringify(evidence.blindReview(input)));
    const result = evidence.rankCheckpoints(review, rate(review).reverse());
    assert.equal(result.count, n);
    assert.equal(result.tier, n === 49 ? 'pilot' : 'development');
    assert.equal(result.recommendedForRetest, n === 49 ? null : 'early-checkpoint');
    delete input.prompts[18];
    assert.throws(() => evidence.blindReview(input), /Invalid paired review/);
  }
});
function rate({ packet }) {
  return packet.items.flatMap(item => item.answers.map(({ token, text }) =>
    ({ token, values: [1, 'ab'.includes(text) ? 2 : 1] })));
}

test('blind packet has no identities and pilot cannot recommend', () => {
  const review = evidence.blindReview(suite);
  assert.ok(!JSON.stringify(review.packet).includes('checkpoint'));
  const pilot = evidence.rankCheckpoints(review, rate(review));
  assert.equal(pilot.tier, 'pilot');
  assert.equal(pilot.recommendedForRetest, null);
  assert.throws(() => evidence.blindReview({ ...suite, prompts: ['one', 'one'] }));
});

test('paired ranking selects earlier checkpoint, abstains on ties', () => {
  const review = evidence.blindReview({ ...suite, minPrompts: 2 });
  const scores = rate(review);
  const result = evidence.rankCheckpoints(review, scores);
  assert.equal(result.recommendedForRetest, 'early-checkpoint');
  assert.deepEqual(result.ranking[0].sums, [2, 4]);
  for (const row of scores) row.values = [1, 1];
  assert.equal(evidence.rankCheckpoints(review, scores).recommendedForRetest, null);
});

test('ranking rejects incomplete pairings even in previously saved review packets', () => {
  for (const change of [
    r => { delete r.packet.items[0]; },
    r => { r.packet.items[0] = null; },
    r => { r.packet.items[0].answers.pop(); },
    r => { r.key.labels[1].id = r.key.labels[0].id; },
    r => { r.key.minPrompts = 0; },
    r => { r.packet.dimensions[0] = null; },
  ]) {
    const review = evidence.blindReview({ ...suite, minPrompts: 2 });
    const scores = rate(review);
    change(review);
    // A matching receipt alone does not establish a valid paired design.
    review.key.packetDigest = sha256Json(review.packet);
    review.commitment = sha256Json(review.key);
    assert.throws(() => evidence.rankCheckpoints(review, scores), /Invalid paired review/);
  }
});

test('tampering and incomplete, foreign, duplicate or invalid ratings rejected', () => {
  const review = evidence.blindReview(suite);
  const scores = rate(review);
  for (const bad of [scores.slice(1), [...scores, scores[0]], rate(evidence.blindReview(suite)),
    scores.map(r => ({ ...r, values: [1, 3] }))]) {
    assert.throws(() => evidence.rankCheckpoints(review, bad));
  }
  const altered = structuredClone(review);
  altered.key.minPrompts = 1;
  assert.throws(() => evidence.rankCheckpoints(altered, scores));
  review.packet.items[0].answers[0].text = 'replacement';
  assert.throws(() => evidence.rankCheckpoints(review, scores));
});
