# Evaluation evidence

A holdout can have disjoint prompts and still use one competitor's generations
as targets. Every new evaluation report includes a digest-bound
`evidence` section (tier `technical`). It does not certify authorship.
Historical reports remain readable. The existing gates and exit codes are
unchanged. Warnings cannot override a failed gate. A technical pass alone
cannot establish creative superiority.

## Reference audit

Run the audit in the foreground or pass `referenceOutputs` to the JS
`evaluate` API. Use a separate report file and pin it when exporting.

```sh
tmf evaluate --job demo --reference-outputs historical.json --report reviewed.json
tmf export --job demo --report reviewed.json --out dist/demo
```

Without `--report`, export evaluates again without the historical answers.
This writes the default `<runRoot>/<jobId>/eval-report.json` and can replace
an earlier audit there. In JS, pass `evalReport: 'reviewed.json'` to
`exportModel`. The reviewed report must still satisfy the export gates.

The input is a JSON object. Omit an unavailable side or use an empty array.
Each supplied side must be an array of nonempty answer strings.

    { "baseline": ["one complete answer"], "tuned": ["another answer"] }

Supply authorized answer strings only, never whole transcripts, prompts, or
sealed test material. Model attribution is supplied by the caller. No files are
discovered automatically. The reference audit adds counts, statuses and
zero-based matched row indices. Existing evaluation samples can contain
prompts, targets and generated text, so treat the full report as private.
Matching trims surrounding whitespace and a final `<turn|>` marker. It
preserves punctuation, case and internal whitespace. Text-only
records are not compared. Missing history or no comparable answers means
unknown. Even with no exact match, inspect coverage and common boilerplate
before claiming independence. Both models can match. Explicit CLI paths use `--cwd`.
Background requests reject this option. The input must be a regular file
distinct from the explicit or default report, including filesystem aliases.
Unreadable or malformed input and path collisions exit with code 2. Use
`--json` for an `INVALID_ARGUMENT` response without input excerpts.

The technical report flags opposite signs only when both relative loss changes
are finite and nonzero. An infinite change from a zero baseline becomes
`null` in JSON and is excluded in both live and replayed diagnostics.
The low-loss warning separately checks whether baseline holdout loss falls
below one quarter of positive baseline validation loss. These heuristics
help triage results. Inspect split composition, tokenization and source
before drawing conclusions. You can inspect an existing report in memory.

```js
import { evaluationEvidence as ev } from 'taskforce-model-foundry';
const audit = ev.auditReferences({ holdout, validation }, { baseline: answers });
const diagnostic = ev.technicalEvidence(report.metrics, audit);
```

## Blind development comparison

Use the same prompts, decoding policy and output limits for all candidates.
Include the base. Use immutable checkpoint identifiers (prefer weight digests).
The caller supplies aligned output arrays and keeps the key private.

```js
const review = ev.blindReview({
  prompts, dimensions: ['coherence', 'constraints'], minPrompts: 50,
  candidates: [{ id: baseDigest, outputs: baseAnswers },
    { id: earlyDigest, outputs: earlyAnswers }, { id: lastDigest, outputs: lastAnswers }],
});
// Store this value separately before scoring. Send only review.packet to the judge.
const archivedCommitment = review.commitment;
// Collect [{token, values: [2, 1]}, ...] in dimension order for every answer.
// Freeze scores before opening the key. Verify against the archived commitment.
const comparison = ev.rankCheckpoints({ ...review, commitment: archivedCommitment }, scores);
```

Answer order is randomized per prompt. Remove identifying text beforehand.
Use dense arrays with one answer per candidate per prompt. Prompts, candidate
IDs and dimension names must each be unique after trimming. Ranking checks
that every prompt has the same candidates, each answer has a unique token,
and every token has exactly one complete rating. Missing entries fail validation.
Each dimension is scored 0/1/2 (absent/partial/met), equally weighted. Publish
the rubric before collecting scores. The commitment detects changes only if
the original digest is retained separately. It is not a signature or proof
of independent judging. A tie for first or a below-minimum pilot yields no
recommendation. With the default minimum, 49 complete prompts remain a pilot
and 50 qualify for development ranking. This threshold sets a sampling policy
and does not establish statistical significance.

Development ranking recommends a checkpoint for retest only. Never reuse its
prompts for independent acceptance. For that separate step use the predeclared
[external quality contract](external-quality.md) and independent custody.
