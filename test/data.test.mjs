import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import { mkdtemp, writeFile, mkdir } from 'node:fs/promises';
import { cleanText, canonicalKey, qualityReport } from '../src/data/clean.mjs';
import { scanPii, redactPii, applyPiiPolicy, applyRecordPiiPolicy } from '../src/data/pii.mjs';
import { NearDuplicateIndex, jaccard, exactKey, minhashSignature, signatureSimilarity } from '../src/data/dedupe.mjs';
import { ingestAll, parseDelimited } from '../src/data/ingest.mjs';
import { normalizeDatasetDescriptor, summarizeProvenance, assertTrainableClassification } from '../src/data/provenance.mjs';
import { splitRecords, checkLeakage, assertNoLeakage, MIN_SCORABLE_HOLDOUT } from '../src/data/split.mjs';
import { runDataPipeline } from '../src/data/pipeline.mjs';
import { writeSyntheticCorpus, generateTaskRecords, expectedRouting } from '../src/data/synth.mjs';
import { readJsonl } from '../src/core/fsx.mjs';
import { Rng } from '../src/core/rng.mjs';

async function tmp(prefix = 'tmf-data-') {
  return mkdtemp(path.join(os.tmpdir(), prefix));
}

const SECRETS = ['ops.lead@contoso.example', '13800138000', 'sk-abcdefghijklmnopqrstuvwx', '4111111111111111'];
const ZWSP = String.fromCharCode(0x200b);
const CONTROL = String.fromCharCode(1, 2, 3);

test('cleanText normalises whitespace, unicode and control characters', () => {
  const noisy = `  Ticket:\tRefund  request \n\n\n next ${ZWSP} `;
  const { text, applied } = cleanText(noisy);
  assert.equal(text, 'Ticket: Refund request\n\nnext');
  assert.ok(applied.includes('control_chars'));
  assert.ok(applied.includes('whitespace'));
  assert.ok(applied.includes('trim'));
  assert.equal(cleanText('ABC', { lowercase: true }).text, 'abc');
});

test('canonicalKey ignores case and punctuation differences', () => {
  assert.equal(canonicalKey('Hello, World!!'), canonicalKey('  hello   world  '));
  assert.notEqual(canonicalKey('billing refund'), canonicalKey('billing invoice'));
});

test('qualityReport rejects short, repetitive, placeholder and low-signal text', () => {
  assert.ok(!qualityReport('hi').ok);
  assert.match(qualityReport('hi').reasons[0], /too_short/);
  assert.match(qualityReport('ab'.repeat(40)).reasons.join(','), /repetitive/);
  assert.ok(!qualityReport('lorem ipsum dolor sit amet body text').ok);
  assert.ok(!qualityReport('x'.repeat(5000)).ok);
  assert.ok(!qualityReport('!!! ??? ... ,,, ;;; ::: --- +++').ok, 'punctuation-only text has a low alnum ratio');
  assert.ok(!qualityReport('').ok);
  const good = qualityReport('the quarterly invoice was approved by finance on monday');
  assert.ok(good.ok);
  assert.ok(good.score > 0.4 && good.score <= 1);
});

test('non-printable characters are counted without a stateful regex bug', () => {
  const report = qualityReport(`ab${CONTROL}cd`, { minChars: 1 });
  assert.ok(report.metrics.nonPrintableRatio > 0.4, `expected a high ratio, got ${report.metrics.nonPrintableRatio}`);
  assert.match(report.reasons.join(','), /non_printable/);
});

test('sensitive information is detected across all supported kinds', () => {
  const text = [
    'contact ops.lead@contoso.example',
    'phone 13800138000',
    'token sk-abcdefghijklmnopqrstuvwx',
    'card 4111111111111111',
    'host 10.0.0.7',
    'api_key: hunter2secret',
    'id 11010519491231002X',
  ].join(' | ');
  const kinds = new Set(scanPii(text).map((f) => f.kind));
  for (const expected of ['email', 'phone', 'credential', 'bank_card', 'ip', 'cn_id']) {
    assert.ok(kinds.has(expected), `expected to detect ${expected}`);
  }
  assert.equal(scanPii('route subject billing refund routine').length, 0);
});

test('redaction removes the sensitive value and keeps the surrounding text', () => {
  const { text } = redactPii('mail ops@corp.example about card 4111111111111111 today');
  assert.match(text, /\[REDACTED:EMAIL\]/);
  assert.match(text, /\[REDACTED:CARD\]/);
  assert.ok(!text.includes('ops@corp.example'));
  assert.ok(!text.includes('4111111111111111'));
  assert.match(text, /^mail .* about card .* today$/);
});

test('card and national id detection validate checksums instead of matching digits', () => {
  assert.equal(scanPii('card 4111111111111112').filter((f) => f.kind === 'bank_card').length, 0, 'a failing Luhn check is not a card');
  assert.equal(scanPii('card 4111111111111111').filter((f) => f.kind === 'bank_card').length, 1);
  assert.equal(scanPii('id 11010519491231002A').filter((f) => f.kind === 'cn_id').length, 0);
  assert.equal(scanPii('id 11010519491231002X').filter((f) => f.kind === 'cn_id').length, 1);
});

test('pii policies keep, redact, drop or fail as configured', () => {
  assert.equal(applyPiiPolicy('route subject billing refund routine').action, 'keep');
  const dirty = 'owner ops@corp.example handles the billing refund';
  assert.equal(applyPiiPolicy(dirty, { policy: 'redact' }).action, 'redact');
  assert.equal(applyPiiPolicy(dirty, { policy: 'drop' }).action, 'drop');
  // 'fail' aborts only at or above blockSeverity, which defaults to critical:
  // an address is redacted, a credential stops the job.
  assert.doesNotThrow(() => applyPiiPolicy(dirty, { policy: 'fail' }));
  assert.doesNotThrow(() => applyPiiPolicy('host 10.0.0.7 is up', { policy: 'fail' }));
  assert.throws(() => applyPiiPolicy('token sk-abcdefghijklmnopqrstuvwx leaked', { policy: 'fail' }), /pii policy "fail"/);
  assert.throws(() => applyPiiPolicy(dirty, { policy: 'fail', blockSeverity: 'high' }), /pii policy "fail"/);
});

test('near-duplicate index finds typo re-submissions and ignores unrelated text', () => {
  const long = 'the finance team reviewed the billing refund escalation this week and the compliance team documented the legal audit';
  const index = new NearDuplicateIndex();
  index.add('a', long);
  const hit = index.query(long.replace('documented', 'documentd'));
  assert.ok(hit.match, 'a one-character typo should still be a near duplicate');
  assert.ok(hit.match.similarity >= 0.85);
  assert.equal(index.query('deploy the hermes gateway to staging tonight').match, null);
  assert.equal(index.size, 1);
});

test('minhash similarity approximates jaccard', () => {
  const a = 'the platform team escalated the outage incident before the audit window closed';
  const b = 'the platform team escalated the outage incident before the audit window closes';
  const approx = signatureSimilarity(minhashSignature(a), minhashSignature(b));
  const exact = jaccard(a, b);
  assert.ok(Math.abs(approx - exact) < 0.2, `approx=${approx} exact=${exact}`);
  assert.equal(exactKey('Hello  World!'), exactKey('hello world'));
});

test('dedupe index rejects an inconsistent band configuration', () => {
  assert.throws(() => new NearDuplicateIndex({ numHashes: 64, bands: 7 }), /must be divisible/);
});

test('ingestion reads jsonl, csv, tsv, json and text with provenance attached', async () => {
  const dir = await tmp();
  await writeFile(path.join(dir, 'a.jsonl'), '{"prompt":"p1","completion":"c1"}\n{"text":"free form document"}\nnot-json\n');
  await writeFile(path.join(dir, 'b.csv'), 'prompt,completion\n"route x","queue=finance"\n');
  await writeFile(path.join(dir, 'c.tsv'), 'text\nthe tab separated document\n');
  await writeFile(path.join(dir, 'd.json'), '[{"text":"from a json array"}]');
  await writeFile(path.join(dir, 'e.txt'), 'first document\n\nsecond document\n');
  const result = await ingestAll([{ name: 'mixed', path: dir, license: 'CC0-1.0' }], { baseDir: dir });
  const texts = result.records.map((r) => r.text);
  for (const expected of ['p1c1', 'free form document', 'route xqueue=finance', 'the tab separated document', 'from a json array', 'first document', 'second document']) {
    assert.ok(texts.includes(expected), `expected to ingest "${expected}"`);
  }
  assert.equal(result.errors.length, 1, 'the malformed jsonl line is reported, not silently dropped');
  for (const record of result.records) {
    assert.equal(record.source.license, 'CC0-1.0');
    assert.ok(record.source.file && record.source.rawSha256);
  }
});

test('ingestion surfaces a missing path and an unusable record shape', async () => {
  await assert.rejects(ingestAll([{ name: 'gone', path: '/definitely/not/here', license: 'CC0-1.0' }]), /path is unreadable/);
  const dir = await tmp();
  await writeFile(path.join(dir, 'x.jsonl'), '{"question":"no usable field"}\n');
  const result = await ingestAll([{ name: 'bad', path: dir, license: 'CC0-1.0' }], { baseDir: dir });
  assert.equal(result.records.length, 0);
  assert.match(result.errors[0].reason, /missing usable fields/);
  await assert.rejects(ingestAll([]), /at least one dataset descriptor/);
});

test('delimited parser handles quotes, embedded delimiters and newlines', () => {
  const rows = parseDelimited('a,b\n"x,1","he said ""hi"""\n"multi\nline",2\n', ',');
  assert.deepEqual(rows[1], ['x,1', 'he said "hi"']);
  assert.deepEqual(rows[2], ['multi\nline', '2']);
});

test('dataset descriptors require a licence and a known classification', () => {
  assert.throws(() => normalizeDatasetDescriptor({ path: 'x' }), /missing a license/);
  assert.throws(() => normalizeDatasetDescriptor({ license: 'MIT' }), /missing a path/);
  assert.throws(() => normalizeDatasetDescriptor({ path: 'x', license: 'MIT', classification: 'secret' }), /unknown classification/);
  assert.equal(normalizeDatasetDescriptor({ path: 'x', license: 'MIT' }).classification, 'internal');
});

test('restricted classifications are refused for training', () => {
  const records = [
    { source: { dataset: 'ok', classification: 'internal', license: 'MIT', file: 'a' } },
    { source: { dataset: 'locked', classification: 'restricted', license: 'MIT', file: 'b' } },
  ];
  assert.throws(() => assertTrainableClassification(records), /not permitted for training/);
  assert.doesNotThrow(() => assertTrainableClassification([records[0]]));
  const summary = summarizeProvenance(records);
  assert.equal(summary.totalRecords, 2);
  assert.deepEqual(summary.licenses, ['MIT']);
  assert.deepEqual(summary.classifications, ['internal', 'restricted']);
});

test('splits are deterministic, order-independent and ratio-checked', () => {
  const records = Array.from({ length: 300 }, (_, i) => ({ id: `r${i}`, text: `ticket ${i} about the billing refund case ${i}` }));
  const a = splitRecords(records);
  const b = splitRecords(records.slice().reverse());
  const ids = (s) => [...new Set(s.map((r) => r.id))].sort();
  for (const name of ['train', 'validation', 'holdout']) {
    assert.deepEqual(ids(a[name]), ids(b[name]), `${name} must not depend on input order`);
  }
  assert.ok(a.train.length > a.validation.length && a.holdout.length > 0);
  assert.throws(() => splitRecords(records, { train: 0.8, validation: 0.3, holdout: 0.1 }), /must sum to 1/);
  assert.throws(() => splitRecords(records, { train: 1, validation: 0, holdout: 0 }), /holdout split is empty/);
});

test('dataset assignments preserve pre-registered train, validation and holdout', () => {
  const names = ['script-train', 'script-validation', 'script-holdout'];
  const records = names.flatMap((name, group) => Array.from({ length: 12 }, (_, i) => ({
    id: `${group}-${i}`, text: `distinct story ${group} item ${i}`,
    prompt: `prompt ${group} ${i}`, completion: `answer ${group} ${i}`,
    source: { dataset: name },
  })));
  const config = { datasetAssignments: Object.fromEntries(names.map((name, i) => [name, ['train', 'validation', 'holdout'][i]])) };
  const splits = splitRecords(records, config);
  assert.deepEqual(Object.fromEntries(Object.entries(splits).map(([key, values]) => [key, values.length])), {
    train: 12, validation: 12, holdout: 12,
  });
  assert.ok(splits.holdout.every((row) => row.source.dataset === 'script-holdout'));
  assert.throws(() => splitRecords([...records, { id: 'unmapped', text: 'unmapped', source: { dataset: 'other' } }], config), /no valid assignment/);
});

// Records built from a shared template are near-duplicates of each other by
// construction, which would make the leakage gate fire on the baseline corpus.
// These fixtures sample a vocabulary instead, so any hit is the injected one.
const LEAKAGE_VOCAB = (
  'billing outage access hiring legal shipping refund invoice incident review renewal audit '
  + 'critical urgent routine later monday friday weekend emea apac latam nordics benelux '
  + 'finance platform security people compliance logistics escalation handoff approval '
  + 'rejection backlog roadmap vendor contract'
).split(' ');

function variedRecord(i) {
  const rng = new Rng(`leakage-doc-${i}`);
  return { id: `r${i}`, text: Array.from({ length: 14 }, () => rng.pick(LEAKAGE_VOCAB)).join(' ') };
}

// negative:1 from the acceptance plan.
test('leakage check blocks a holdout sample injected into the training set', () => {
  const records = Array.from({ length: 120 }, (_, i) => variedRecord(i));
  const splits = splitRecords(records);
  assert.ok(checkLeakage(splits).ok);

  splits.train.push({ ...splits.holdout[0], split: 'train' });
  const result = checkLeakage(splits);
  assert.equal(result.ok, false);
  assert.equal(result.counts.exact, 1);
  assert.equal(result.counts.near, 1, 'the same text is also a near-duplicate hit');
  assert.throws(() => assertNoLeakage(splits), /leakage check failed/);
  try {
    assertNoLeakage(splits);
    assert.fail('expected assertNoLeakage to throw');
  } catch (err) {
    assert.deepEqual(err.leakage.exact[0].splits, ['holdout', 'train']);
  }
});

test('leakage check catches a lightly edited holdout record', () => {
  const records = Array.from({ length: 120 }, (_, i) => variedRecord(i));
  const splits = splitRecords(records);
  assert.ok(checkLeakage(splits).ok, 'the fixture corpus must start clean');
  const target = splits.holdout[0];
  splits.train.push({ ...target, id: 'paraphrase', text: `${target.text} followup`, split: 'train' });
  const result = checkLeakage(splits);
  assert.equal(result.counts.exact, 0, 'the canonical keys differ');
  assert.equal(result.counts.near, 1, 'the near-duplicate path must still catch it');
  assert.ok(result.near[0].similarity >= 0.85);
});

test('the full pipeline cleans, redacts, dedupes, splits and reports without leaking values', async () => {
  const dir = await tmp('tmf-pipeline-');
  const corpus = await writeSyntheticCorpus(path.join(dir, 'corpus'));
  const out = path.join(dir, 'data');
  const { report, splits } = await runDataPipeline({ datasets: corpus.datasets, outDir: out, baseDir: dir });

  assert.ok(report.stageCounts.ingested > 240);
  assert.ok(report.stageCounts.exactDuplicates >= 6, 'injected exact duplicates must be removed');
  assert.ok(report.stageCounts.nearDuplicates >= 1, 'the injected typo re-submission must be removed');
  assert.ok(report.stageCounts.qualityDropped >= 3, 'junk records must be removed');
  assert.ok(report.stageCounts.piiRedacted >= 4, 'records with sensitive data must be redacted');
  assert.equal(report.stageCounts.piiDropped, 0);
  assert.ok(report.leakage.ok);
  assert.deepEqual(report.provenance.licenses, ['CC0-1.0']);
  assert.equal(report.sensitiveInfo.policy, 'redact');
  assert.ok(report.sensitiveInfo.byKind.email >= 1 && report.sensitiveInfo.byKind.credential >= 1);

  // The report is an audit artifact: it must not restate the sensitive values.
  const serialized = JSON.stringify(report);
  for (const secret of SECRETS) assert.ok(!serialized.includes(secret), `report leaked ${secret}`);
  const written = await readJsonl(path.join(out, 'train.jsonl'));
  const trainSerialized = JSON.stringify(written);
  for (const secret of SECRETS) assert.ok(!trainSerialized.includes(secret), `training data leaked ${secret}`);
  assert.equal(written.length, splits.train.length);
  assert.ok(splits.holdout.length > 10);
});

test('the pipeline is idempotent for a fixed corpus and seed', async () => {
  const dir = await tmp('tmf-idem-');
  const corpus = await writeSyntheticCorpus(path.join(dir, 'corpus'), { taskCount: 80, pretrainCount: 20 });
  const first = await runDataPipeline({ datasets: corpus.datasets, baseDir: dir });
  const second = await runDataPipeline({ datasets: corpus.datasets, baseDir: dir });
  assert.equal(first.report.configDigest, second.report.configDigest);
  assert.deepEqual(first.report.stageCounts, second.report.stageCounts);
  assert.deepEqual(first.report.splits, second.report.splits);
  assert.deepEqual(first.splits.holdout.map((r) => r.id), second.splits.holdout.map((r) => r.id));
});

test('the pipeline aborts when the policy is fail and the corpus carries secrets', async () => {
  const dir = await tmp('tmf-fail-');
  await mkdir(path.join(dir, 'raw'), { recursive: true });
  await writeFile(
    path.join(dir, 'raw', 'leaky.jsonl'),
    '{"text":"the deployment key is sk-abcdefghijklmnopqrstuvwx and must be rotated"}\n',
  );
  await assert.rejects(
    runDataPipeline({
      datasets: [{ name: 'leaky', path: path.join(dir, 'raw'), license: 'CC0-1.0' }],
      baseDir: dir,
      config: { pii: { policy: 'fail' }, split: { requireNonEmptyHoldout: false } },
    }),
    /pii policy "fail"/,
  );
});

test('the pipeline removes duplicates before splitting and the gate still catches contamination', async () => {
  const dir = await tmp('tmf-leak-');
  await mkdir(path.join(dir, 'raw'), { recursive: true });
  const rows = Array.from({ length: 60 }, (_, i) => JSON.stringify({ text: `incident ${i} about the platform outage review and handoff` }));
  rows.push(rows[0]);
  await writeFile(path.join(dir, 'raw', 'a.jsonl'), `${rows.join('\n')}\n`);
  const datasets = [{ name: 'raw', path: path.join(dir, 'raw'), license: 'CC0-1.0' }];

  const deduped = await runDataPipeline({ datasets, baseDir: dir });
  assert.ok(deduped.report.leakage.ok, 'with dedupe on, the duplicate is removed before splitting');
  assert.ok(deduped.report.stageCounts.exactDuplicates >= 1);

  // Force the contamination the gate exists for.
  deduped.splits.train.push({ ...deduped.splits.holdout[0], split: 'train' });
  assert.throws(() => assertNoLeakage(deduped.splits), /leakage check failed/);
});

test('synthetic task records are internally consistent with the routing rules', () => {
  const records = generateTaskRecords(60, 'seed-a');
  assert.equal(records.length, 60);
  assert.equal(new Set(records.map((r) => r.meta.subject)).size, 60, 'subjects must be unique');
  for (const record of records) {
    const expected = expectedRouting(record.meta.subject);
    assert.equal(expected.queue, record.meta.queue);
    assert.equal(expected.priority, record.meta.priority);
    assert.equal(record.completion, `\nqueue=${expected.queue}\npriority=${expected.priority}\n`);
  }
  assert.deepEqual(generateTaskRecords(5, 'seed-a'), generateTaskRecords(5, 'seed-a'));
  assert.notDeepEqual(generateTaskRecords(5, 'seed-a'), generateTaskRecords(5, 'seed-b'));
});

// train-ws-full put 2 of ~40 supervised pairs into a 25-record holdout, so
// exact match was estimated on two samples. Stratified allocation is what
// stops that: the pair population gets its own proportional split.
test('holdout keeps its proportional share of supervised pairs', () => {
  const pairs = Array.from({ length: 40 }, (_, i) => ({
    id: `p${i}`,
    text: `instruction ${i}\nqueue=q${i} priority=p${i % 3}`,
    prompt: `instruction ${i}`,
    completion: `queue=q${i} priority=p${i % 3}`,
  }));
  const docs = Array.from({ length: 160 }, (_, i) => ({ id: `d${i}`, text: `handbook section ${i} covering escalation policy ${i}` }));
  const records = [...pairs, ...docs];

  // This case is about the allocation arithmetic, not sample sufficiency: 40
  // pairs cannot fill the default scorable-holdout minimum, so opt out of it.
  const quotaOnly = { minScorableHoldout: 0 };
  const stratified = splitRecords(records, quotaOnly);
  const heldOutPairs = stratified.holdout.filter((r) => r.stratum === 'pair');
  assert.equal(heldOutPairs.length, 6, '15% of 40 pairs must be held out');
  assert.equal(stratified.holdout.length, 6 + 24);
  assert.equal(stratified.train.filter((r) => r.stratum === 'pair').length, 28);

  // Still order-independent and still deterministic.
  const reversed = splitRecords(records.slice().reverse(), quotaOnly);
  const ids = (s) => s.map((r) => r.id).sort();
  for (const name of ['train', 'validation', 'holdout']) {
    assert.deepEqual(ids(reversed[name]), ids(stratified[name]), `${name} must not depend on input order`);
  }

  // The unstratified path is the behaviour that produced the defect: the pair
  // count in holdout is binomial there, so it is only an escape hatch and
  // carries no quota guarantee.
  const unstratified = splitRecords(records, { ...quotaOnly, stratify: false });
  assert.ok(unstratified.holdout.length > 0);
});

test('a holdout with no supervised pair is rejected rather than scored', () => {
  const records = [
    { id: 'p0', text: 'instruction 0\nqueue=q0', prompt: 'instruction 0', completion: 'queue=q0' },
    ...Array.from({ length: 40 }, (_, i) => ({ id: `d${i}`, text: `handbook section ${i} about refunds ${i}` })),
  ];
  // One pair cannot fill a 15% quota, so the pair stratum has no holdout slot.
  assert.throws(() => splitRecords(records), /no supervised pair/);
  assert.ok(splitRecords(records, { requireScorableHoldout: false }).holdout.length > 0);
});

test('a holdout too small to score exact match is rejected at data time', () => {
  const docs = Array.from({ length: 160 }, (_, i) => ({ id: `d${i}`, text: `handbook section ${i} covering escalation policy ${i}` }));
  const pairsFor = (n) => Array.from({ length: n }, (_, i) => ({
    id: `p${i}`,
    text: `instruction ${i}\nqueue=q${i} priority=p${i % 3}`,
    prompt: `instruction ${i}`,
    completion: `queue=q${i} priority=p${i % 3}`,
  }));

  // 48 pairs is what the CLI first run used to generate: a 15% share is 7
  // scorable records, below eval's minimum, so the job must fail here rather
  // than train and then report an exact-match rate over 7 samples.
  assert.equal(MIN_SCORABLE_HOLDOUT, 10, 'the data minimum must track eval MIN_EXACT_MATCH_SAMPLES');
  assert.throws(
    () => splitRecords([...pairsFor(48), ...docs]),
    (err) => /below the minimum 10/.test(err.message) && /at least 67 supervised pair/.test(err.message),
  );

  // Enough pairs and the same config passes untouched, with the quota intact.
  const ok = splitRecords([...pairsFor(80), ...docs]);
  assert.equal(ok.holdout.filter((r) => r.stratum === 'pair').length, 12);

  // The minimum is a guard, not a silent clamp: an explicit opt-out still
  // yields the same assignment, it just accepts the smaller sample.
  const accepted = splitRecords([...pairsFor(48), ...docs], { minScorableHoldout: 0 });
  assert.equal(accepted.holdout.filter((r) => r.stratum === 'pair').length, 7);
});

test('record PII policy scans prompt and completion separately and drops boundary-spanning secrets', () => {
  // The join loses the word boundary after the phone number, so only a
  // per-field scan finds it; training reads the fields, so they must be clean.
  const split = applyRecordPiiPolicy({ prompt: 'call me at 13812345678', completion: '9 times', text: 'call me at 138123456789 times' });
  assert.equal(split.action, 'redact');
  assert.equal(split.prompt, 'call me at [REDACTED:PHONE]');
  assert.doesNotMatch(split.text, /13812345678/);
  assert.equal(applyRecordPiiPolicy({ prompt: 'call me at 13812345678', completion: '9 times', text: 'x' }, { policy: 'drop' }).action, 'drop');
  // A key split across the two fields cannot be redacted field by field.
  const spanning = { prompt: 'key sk-ABCDEFGH', completion: 'IJKLMNOPQRST ok', text: 'key sk-ABCDEFGHIJKLMNOPQRST ok' };
  const dropped = applyRecordPiiPolicy(spanning);
  assert.equal(dropped.action, 'drop');
  assert.equal(dropped.reason, 'boundary');
  assert.throws(() => applyRecordPiiPolicy(spanning, { policy: 'fail' }), /spans the prompt\/completion boundary/);
  // Clean records are untouched.
  const clean = applyRecordPiiPolicy({ prompt: 'route ticket', completion: ' billing', text: 'route ticket billing' });
  assert.equal(clean.action, 'keep');
});

test('PII rules cover hyphenated provider keys, bearer tokens, JWTs, GitLab tokens and NANP phones', () => {
  const cases = {
    'key sk-proj-AbCdEfGhIjKlMnOpQrSt_uv-9 end': 'key [REDACTED:CREDENTIAL] end',
    'Authorization: Bearer abcdefghijklmnopqrstuvwx': 'Authorization: Bearer [REDACTED:CREDENTIAL]',
    'jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U': 'jwt [REDACTED:CREDENTIAL]',
    'token glpat-abcdefghijklmnopqrstu': 'token [REDACTED:CREDENTIAL]',
    'call 415-555-0123 or (415) 555-0123': 'call [REDACTED:PHONE] or [REDACTED:PHONE]',
  };
  for (const [input, expected] of Object.entries(cases)) assert.equal(redactPii(input).text, expected, input);
  // No separators, dates, versions and amounts are not phone numbers.
  const benign = 'order 4155550123 date 2026-12-01 v1.2.3 total 199.99';
  assert.equal(redactPii(benign).text, benign);
});

test('the data pipeline drops a record whose secret spans prompt and completion', async () => {
  const dir = await tmp();
  const file = path.join(dir, 'pairs.jsonl');
  const rows = [
    { prompt: 'key sk-ABCDEFGH', completion: 'IJKLMNOPQRST then route to billing' },
    ...Array.from({ length: 30 }, (_, i) => ({ prompt: `ticket ${i} about invoice number ${i * 7}`, completion: ` billing team ${i}` })),
  ];
  await writeFile(file, rows.map((row) => JSON.stringify(row)).join('\n'));
  const { report } = await runDataPipeline({
    datasets: [{ name: 'pairs', path: file, format: 'jsonl', license: 'synthetic' }], baseDir: dir,
    config: { split: { minScorableHoldout: 1 } },
  });
  assert.equal(report.stageCounts.piiDropped, 1);
});

test('key=value credentials are redacted and kept, not dropped as boundary secrets', () => {
  const r = applyRecordPiiPolicy({ prompt: 'Set password: hunter22 in config', completion: ' Done', text: 'Set password: hunter22 in config Done' });
  assert.equal(r.action, 'redact');
  assert.equal(r.prompt, 'Set password=[REDACTED:CREDENTIAL] in config');
  assert.equal(r.findings.length, 1);
  // A redaction placeholder is never matched again.
  assert.deepEqual(redactPii('password=[REDACTED:CREDENTIAL]').applied, []);
});

test('a secret whose head matches inside the prompt is still dropped when its tail continues in the completion', () => {
  for (const [prompt, completion] of [
    ['Use key sk-proj-ABCDEFGHIJKLMNOP', 'QRSTUVWXYZ0123456789 for prod'],
    ['id AKIAABCDEFGHIJKL', 'MNOP is the key'],
    ['mail a@b.co', 'm.evil now'],
  ]) {
    const r = applyRecordPiiPolicy({ prompt, completion, text: `${prompt}${completion}` });
    assert.equal(r.action, 'drop', prompt);
    assert.equal(r.reason, 'boundary', prompt);
  }
});

test('each sensitive item is counted once in the pipeline report', async () => {
  const dir = await tmp();
  const file = path.join(dir, 'pairs.jsonl');
  const rows = [
    // Trailing space: the cleaned text is not the plain join, which used to
    // make the text field count every finding a second time.
    { prompt: 'mail me a@b.com ', completion: 'password: hunter22' },
    ...Array.from({ length: 30 }, (_, i) => ({ prompt: `ticket ${i} about invoice number ${i * 7}`, completion: ` billing team ${i}` })),
  ];
  await writeFile(file, rows.map((row) => JSON.stringify(row)).join('\n'));
  const { report } = await runDataPipeline({
    datasets: [{ name: 'pairs', path: file, format: 'jsonl', license: 'synthetic' }], baseDir: dir,
    config: { split: { minScorableHoldout: 1 } },
  });
  assert.deepEqual(report.sensitiveInfo.byKind, { email: 1, credential: 1 });
  assert.equal(report.stageCounts.piiDropped, 0);
  assert.equal(report.stageCounts.piiRedacted, 1);
});

test('phone and email rules avoid false positives and stay fast on adversarial input', () => {
  for (const benign of ['batch sizes 256 512 1024', 'counts 300 400 5000', 'ratio 415-555.0123']) {
    assert.equal(redactPii(benign).text, benign, benign);
  }
  assert.equal(redactPii('call 415.555.0123 now').text, 'call [REDACTED:PHONE] now');
  assert.equal(redactPii('write to first.last+tag@mail.example.com').text, 'write to [REDACTED:EMAIL]');
  const adversarial = 'a.'.repeat(40000);
  const started = Date.now();
  redactPii(adversarial);
  assert.ok(Date.now() - started < 1000, `email scan took ${Date.now() - started}ms on 80 KB`);
});

test('key=value credentials are redacted in full even when another rule matches part of the value', () => {
  for (const [input, expected] of [
    ['api_key: alice@corp.com:Hunter2Tail', 'api_key=[REDACTED:CREDENTIAL]'],
    ['secret=AKIAABCDEFGHIJKLMNOP/wJalrXUtnFEMI+K7MDENG', 'secret=[REDACTED:CREDENTIAL]'],
  ]) {
    assert.equal(redactPii(input).text, expected, input);
    const record = applyRecordPiiPolicy({ prompt: input, completion: ' ok', text: `${input} ok` });
    assert.doesNotMatch(record.prompt, /Hunter2Tail|wJalrXUtn/, input);
  }
  assert.deepEqual(redactPii('password=[REDACTED:CREDENTIAL]').applied, [], 'already-redacted input is not counted again');
});

test('emails with long local parts are redacted, and the scan stays linear', () => {
  for (const email of [`${'x'.repeat(70)}@corp.com`, `john.${'y'.repeat(70)}@corp.com`]) {
    assert.equal(redactPii(`to ${email} now`).text, 'to [REDACTED:EMAIL] now', email);
  }
  const started = Date.now();
  redactPii('a.'.repeat(40000));
  redactPii('a@'.repeat(40000));
  redactPii(`${'a'.repeat(80000)}@`);
  assert.ok(Date.now() - started < 1000, `adversarial email scans took ${Date.now() - started}ms`);
});

test('the boundary coverage check stays fast on a huge record full of findings', () => {
  const emails = Array.from({ length: 10000 }, (_, i) => `u${i}@corp.com`).join(' ');
  const key = `sk-${'A'.repeat(200000)}`;
  const started = Date.now();
  applyRecordPiiPolicy({ prompt: `${emails} ${key.slice(0, 100000)}`, completion: `${key.slice(100000)} done`, text: 'x' });
  assert.ok(Date.now() - started < 8000, `record policy took ${Date.now() - started}ms`);
});

test('a credential whose value is a Bearer token or a private-key block is redacted in full', () => {
  const cases = [
    'api_key: Bearer abcdefghijklmnopqrstuvwxyz0123',
    'access_token: Bearer opaque-token-value-0123456789',
    'secret = Bearer abcdefghijklmnopqrstuvwxyz0123',
    'private_key: -----BEGIN RSA PRIVATE KEY-----\nMIIEsecretbodyline\n-----END RSA PRIVATE KEY-----',
    'private_key="-----BEGIN PRIVATE KEY-----\nMIIEsecretbodyline\n-----END PRIVATE KEY-----"',
  ];
  for (const input of cases) {
    const { text } = redactPii(input);
    assert.doesNotMatch(text, /abcdefghijklmnop|opaque-token|MIIEsecret/, input);
    const record = applyRecordPiiPolicy({ prompt: input, completion: ' ok', text: `${input} ok` });
    assert.equal(record.action, 'redact', input);
    assert.doesNotMatch(record.prompt, /abcdefghijklmnop|opaque-token|MIIEsecret/, input);
  }
});

test('scan and redaction agree: every scanned character is removed by redaction', () => {
  const samples = [
    'api_key: Bearer abcdefghijklmnopqrstuvwxyz0123 and a@b.com',
    'secret=AKIAABCDEFGHIJKLMNOP/wJalrXUtnFEMI+K7MDENG then call 415-555-0123',
    'password: alice@corp.com:Hunter2Tail; token Bearer zyxwvutsrqponmlkjihg',
  ];
  for (const input of samples) {
    const redacted = redactPii(input).text;
    for (const finding of scanPii(input)) {
      const secret = input.slice(finding.start, finding.start + finding.length);
      for (const piece of secret.match(/[A-Za-z0-9]{8,}/g) ?? []) {
        if (/^(password|private|access|Bearer|secret)/i.test(piece)) continue;
        assert.ok(!redacted.includes(piece), `"${piece}" from a scanned ${finding.kind} survived redaction of: ${input}`);
      }
    }
  }
});

test('truncated and PGP private keys, quoted passphrases and comma values are redacted; BEGIN floods stay fast', () => {
  for (const [input, leak] of [
    ['key -----BEGIN RSA PRIVATE KEY-----\nMIIEtruncatedbodywithoutend', /MIIEtruncated/],
    ['-----BEGIN PGP PRIVATE KEY BLOCK-----\nlQOYBsecretmaterial\n-----END PGP PRIVATE KEY BLOCK-----', /lQOYBsecret/],
    ['password="correct horse battery staple" next', /horse|battery|staple/],
    ["secret='two words here' next", /two words/],
    ['password=ab,cdefghij next', /cdefghij/],
  ]) {
    assert.doesNotMatch(redactPii(input).text, leak, input);
  }
  const started = Date.now();
  redactPii('-----BEGIN RSA PRIVATE KEY-----\n'.repeat(30000));
  applyRecordPiiPolicy({ prompt: '-----BEGIN RSA PRIVATE KEY-----\n'.repeat(15000), completion: 'x', text: 'y' });
  assert.ok(Date.now() - started < 8000, `BEGIN flood took ${Date.now() - started}ms`);
});

test('credential keys in JSON and with prefixes or suffixes are redacted; prose about tokens is not', () => {
  for (const [input, expected] of [
    ['{"password": "Sup3rS3cretValue"}', /Sup3rS3cret/],
    ['{"api_key":"abcdef123456"}', /abcdef123456/],
    ['DB_PASSWORD=Sup3rS3cretValue', /Sup3rS3cret/],
    ['client_secret=Sup3rS3cretValue', /Sup3rS3cret/],
    ['aws_secret_access_key=wJalrXUtnFEMIK7MDENG', /wJalrXUtn/],
    // Token-like keys need a secret-like value (letters and digits), so that
    // tokenizer code such as next_token: argmax is left alone.
    ['refresh_token: a1b2c3d4e5f6g7', /a1b2c3d4e5f6g7/],
    ['token=Sup3rS3cretValue', /Sup3rS3cret/],
    ['call +86 138 0013 8000 today', /138 0013/],
  ]) {
    assert.doesNotMatch(redactPii(input).text, expected, input);
  }
  for (const prose of ['the token: generation step', 'tokenizer: bpe-vocab', 'secretary=Margaret_Smith']) {
    assert.equal(redactPii(prose).text, prose, prose);
  }
});

test('the PII rules stay linear on adversarial key, header and quote floods', () => {
  for (const [name, input] of [
    ['private-key header flood', `-----BEGIN ${'PRIVATE KEY '.repeat(87000)}`],
    ['key prefix flood', `${'a_'.repeat(400000)}=x`],
    ['credential prefix flood', 'password_'.repeat(100000)],
    ['assignment flood', 'password='.repeat(100000)],
    ['quote flood', 'password:"'.repeat(80000)],
  ]) {
    const started = Date.now();
    redactPii(input);
    assert.ok(Date.now() - started < 8000, `${name} took ${Date.now() - started}ms`);
  }
});

test('a rejected candidate never hides a real secret inside or after it', () => {
  for (const [input, leak] of [
    ['user=admin,password=hunter2xyz', /hunter2xyz/],
    ['https://x.com/login?user=bob&password=hunter2xyz', /hunter2xyz/],
    ['curl https://x.io/v1?api_key=abcdef123456', /abcdef123456/],
    ['4111 1111 1111 1111 12/27', /4111 1111 1111 1111/],
    ['4111111111111111 123', /4111111111111111/],
    ['Card: 12 4111 1111 1111 1111', /4111 1111 1111 1111/],
  ]) {
    assert.doesNotMatch(redactPii(input).text, leak, input);
  }
});

test('camelCase and run-together keys, pwd/passphrase, connection URLs and Basic auth are redacted', () => {
  for (const [input, leak] of [
    ['{"dbPassword": "Sup3rS3cretValue"}', /Sup3rS3cret/],
    ['clientSecret=Sup3rS3cretValue', /Sup3rS3cret/],
    ['awsSecretAccessKey: wJalrXUtnFEMIK7MDENG', /wJalrXUtn/],
    ['PGPASSWORD=Sup3rS3cretValue', /Sup3rS3cret/],
    ['pwd=Sup3rS3cret', /Sup3rS3cret/],
    ['passphrase: Sup3rS3cretValue', /Sup3rS3cret/],
    ['postgres://admin:SuperS3cret@localhost:5432/db', /SuperS3cret/],
    ['amqp://guest:guestguest@rabbitmq:5672', /guestguest/],
    ['redis://:pw@redis', /:pw@/],
    ['Authorization: Basic dXNlcjpwYXNzd29yZA==', /dXNlcjpw/],
    ['refresh_token: 1a2b3c4d5e6f7g8h', /1a2b3c4d/],
  ]) {
    assert.doesNotMatch(redactPii(input).text, leak, input);
  }
});

test('tokenizer code and prose about tokens are not redacted', () => {
  for (const text of ['pad_token=tokenizer.eos_token', 'cls_token: [CLS]', 'next_token: argmax', 'special_token: <|endoftext|>',
    'the token: generation step', 'tokenizer: bpe-vocab', 'secretary=Margaret_Smith']) {
    assert.equal(redactPii(text).text, text, text);
  }
});

test('retrying rejected candidates stays linear on adversarial input', () => {
  for (const [name, input] of [
    ['assignment flood', 'x='.repeat(400000)],
    ['key flood', 'a=b'.repeat(300000)],
    ['spaced digit flood', '1 '.repeat(500000)],
    ['userinfo flood', `postgres://${'a:'.repeat(300000)}`],
  ]) {
    const started = Date.now();
    redactPii(input);
    assert.ok(Date.now() - started < 8000, `${name} took ${Date.now() - started}ms`);
  }
});

test('regressions from bounded values and new rules stay fixed', () => {
  const long = 'A'.repeat(300);
  for (const [input, leak] of [
    [`api_key=${long}TAILSECRET`, /TAILSECRET/],
    [`{"password": "${long}TAIL"}`, /TAIL/],
    ['access_token=abcdefghijklmnop', /abcdefghijklmnop/],
    ['?access_token=EAAB%2Bxyz%2F123abc', /EAAB/],
  ]) {
    assert.doesNotMatch(redactPii(input).text, leak, input.slice(0, 40));
  }
  for (const text of ['Basic Authentication is covered in chapter 3', 'Basic Concepts', 'PWD=/home/alice/project',
    'pwd: /usr/src/app', 'secretName: db-credentials', 'password_file=/run/secrets/db']) {
    assert.equal(redactPii(text).text, text, text);
  }
  assert.deepEqual(redactPii('postgres://[REDACTED:CREDENTIAL]@db').applied, [], 'a placeholder is not re-matched');
  // Card numbers are only cut from a run at a separator: long ids are not mined.
  let flagged = 0;
  for (let i = 0; i < 2000; i += 1) {
    const id = Array.from({ length: 22 }, () => Math.floor(Math.random() * 10)).join('');
    if (redactPii(id).applied.length) flagged += 1;
  }
  assert.equal(flagged, 0, 'unseparated 22-digit ids are never treated as cards');
});

test('extending accepted values stays linear', () => {
  for (const [name, input] of [
    ['one long value', `api_key=${'A'.repeat(1000000)}`],
    ['many long quoted values', `password: "${'B'.repeat(300)}" `.repeat(3000)],
  ]) {
    const started = Date.now();
    redactPii(input);
    assert.ok(Date.now() - started < 8000, `${name} took ${Date.now() - started}ms`);
  }
});

test('ordinary numbers and configuration settings are not redacted', () => {
  for (const text of [
    'seq 3 5 7 9 11 13 15 17 19 21 23', 'strides 512 768 1024 2048 4096 8192 16384', 'sizes 160 1024 2048',
    'ticket 190-2023-0001', 'scores 172 1999 2001', 'password_policy: strict', 'require_password: always',
    'has_password: enabled', 'password_reset: enabled_by_default', 'secret_rotation: monthly', 'top_secret: classified_info',
  ]) {
    assert.equal(redactPii(text).text, text, text);
  }
  let flagged = 0;
  for (let i = 0; i < 1000; i += 1) {
    const ids = Array.from({ length: 20 }, () => Math.floor(Math.random() * 50000)).join(' ');
    if (redactPii(`input_ids: ${ids}`).applied.length) flagged += 1;
  }
  assert.ok(flagged <= 10, `token-id lists flagged as cards: ${flagged}/1000`);
  // Real cards in their usual layouts are still redacted.
  for (const card of ['4111 1111 1111 1111', '4111-1111-1111-1111', '3782 822463 10005', '4111111111111111']) {
    assert.equal(redactPii(card).text, '[REDACTED:CARD]', card);
  }
});

test('everything the original key and card rules redacted is still redacted', () => {
  for (const [input, leak] of [
    ['--db-password=changeme', /changeme/],
    ['db-password: letmeinplease', /letmeinplease/],
    ['client-secret: changeme', /changeme/],
    ['x-api-key: correct-horse-battery-staple', /correct-horse/],
    ['String passWord = "zhangsan123";', /zhangsan123/],
    ['card 3056 9309 0259 04', /3056 9309/],
    ['card 3714 4963 5398 431', /3714 4963/],
    ['card 3782 8224 6310 005', /3782 8224/],
    ['card 4222 2222 2222 2', /4222 2222/],
    [`${'x'.repeat(65)}-password=hunter22`, /hunter22/],
  ]) {
    assert.doesNotMatch(redactPii(input).text, leak, input.slice(0, 40));
  }
});

test('long hyphenated keys, variable-name settings and uncommon card layouts', () => {
  assert.doesNotMatch(redactPii(`my-service-${'component-'.repeat(12)}password=Hunter2xyz`).text, /Hunter2xyz/);
  assert.doesNotMatch(redactPii(`${'k'.repeat(129)}-secret: Zq8vK2mN4pLxx`).text, /Zq8vK2mN4pLxx/);
  for (const text of ['api_key_env: OPENAI_API_KEY', 'api_key_header: X-API-Key', 'apiKeyEnvVar=OPENAI_API_KEY']) {
    assert.equal(redactPii(text).text, text, text);
  }
  for (const card of ['41111111 11111111', '4111 11111111 1111', '3782 82246 310005']) {
    assert.equal(redactPii(`card ${card} ok`).text, 'card [REDACTED:CARD] ok', card);
  }
  // The tail of a list of numbers is not a standalone card.
  for (const list of ['ids=32 271 6 13574 10202 372 451608', 'tokens 77 120 284923 2 447 333 351720 665']) {
    assert.equal(redactPii(list).text, list, list);
  }
});

test('an unquoted credential value that swallows the next key does not hide its secret', () => {
  for (const [input, secret] of [
    ['db_password:abcdef,password: hunter22', 'hunter22'],
    ['confirm_password: secret: hunter22', 'hunter22'],
    ['DB_PASSWORD=abcdef,api_key= sk_live_value99', 'sk_live_value99'],
    // A quoted value nested in an unquoted one must not skip what follows.
    [`password=abcdef,k_secret= "aaa password='hun"ter 22'`, 'ter 22'],
    [`password=abcdef,k_secret= 'aaa password="hun'ter 22"`, 'ter 22'],
  ]) {
    const { text } = redactPii(input);
    assert.ok(!text.includes(secret), `${input} -> ${text}`);
    assert.ok(scanPii(input).length > 0);
  }
  // Still linear when every value contains another key.
  const flood = 'a_password:'.repeat(100_000);
  const started = Date.now();
  redactPii(flood);
  // The same content again as a different string object (duplicate records).
  redactPii(JSON.parse(JSON.stringify(flood)));
  assert.ok(Date.now() - started < 8000);
});

test('placeholder filtering matches whole words and long text does not overflow', () => {
  for (const ok of ['Post this update to our Mastodon account before the outbound shipment leaves.',
    'Los métodos de pago aceptados son tarjeta y transferencia bancaria.']) {
    assert.ok(!qualityReport(ok).reasons.some((r) => r.startsWith('placeholder')), `${ok}: ${qualityReport(ok).reasons}`);
  }
  for (const bad of ['Customer reply: TODO fill in the refund policy here later on.',
    'Our TODOs: finish the refund policy section before the next release.',
    'Customer account number xxxxxxxx was charged twice for the same order.',
    'Lorem  ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod.',
    '中文待办 todo中文的内容已经很长了需要检查一下这个段落的质量']) {
    assert.ok(qualityReport(bad).reasons.some((r) => r.startsWith('placeholder(')), bad);
  }
  // A long, varied text has ~n distinct 4-grams: spreading them into Math.max overflowed the stack.
  const long = Array.from({ length: 300_000 }, (_, i) => String.fromCharCode(0x4e00 + (i * 7919) % 20000)).join('');
  assert.doesNotThrow(() => qualityReport(long));
});

test('ingest treats JSON null fields as absent, not as the string "null"', async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'tmf-null-'));
  const file = path.join(dir, 'rows.jsonl');
  await writeFile(file, [
    { prompt: null, completion: null, text: 'a plain document about routing tickets' },
    { prompt: 'Route: refund', completion: ' billing' },
  ].map((row) => JSON.stringify(row)).join('\n') + '\n');
  const { records } = await ingestAll([{ name: 'rows', path: file, format: 'jsonl', license: 'synthetic' }], { baseDir: dir });
  assert.equal(records.length, 2);
  const doc = records.find((r) => r.text?.includes('plain document'));
  assert.ok(doc, JSON.stringify(records));
  assert.equal(doc.prompt ?? null, null);
  assert.ok(!records.some((r) => r.prompt === 'null' || r.completion === 'null'));
});

test('ingest errors never record the offending input text', async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'tmf-ingest-err-'));
  const file = path.join(dir, 'rows.jsonl');
  await writeFile(file, '{"text": "fine row about tickets"}\n{"text": "x", "apiKey": sk-live-abcdefghijklmnop}\n');
  const { errors } = await ingestAll([{ name: 'rows', path: file, format: 'jsonl', license: 'synthetic' }], { baseDir: dir });
  assert.equal(errors.length, 1);
  assert.match(errors[0].reason, /invalid JSON/);
  assert.doesNotMatch(JSON.stringify(errors), /sk-live|apiKey/);
});
