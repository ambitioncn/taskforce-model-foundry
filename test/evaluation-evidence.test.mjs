import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluationEvidence as evidence } from 'taskforce-model-foundry';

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
