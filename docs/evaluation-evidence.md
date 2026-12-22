# Evaluation evidence

A holdout can have disjoint prompts and still use one competitor's generations
as targets. Every new evaluation report includes a digest-bound
`evidence` section (tier `technical`). It does not certify authorship.
Historical reports remain readable. The existing gates and exit codes are
unchanged; an advisory warning cannot override a failed gate. A technical pass
is not a claim of creative superiority.

## Reference audit

Run `tmf evaluate --job demo --reference-outputs historical.json` in the foreground
or pass `referenceOutputs` to the JS evaluate API. The input is a JSON object:

    { "baseline": ["one complete answer"], "tuned": ["another answer"] }

Supply authorized answer strings only, never whole transcripts, prompts, or
sealed test material. Model attribution is supplied by the caller. No files are
discovered automatically. Only counts and zero-based matched row indices are
added to the report. Matching trims surrounding whitespace and a final
Gemma turn marker, not punctuation, case or internal whitespace. Text-only
records are not compared. Missing history or no comparable answers means
unknown. No exact match does not establish independence; inspect coverage and
common boilerplate. Both models can match. Foreground CLI paths use --cwd;
background requests reject this option rather than silently dropping it.

The technical report also flags opposite nonzero relative loss trends and
baseline holdout loss below one quarter of positive baseline validation loss.
These are triage heuristics, not statistical tests. Inspect split composition,
tokenization and source before drawing conclusions. For an existing report,
without rerunning training or modifying the report:

```js
import { evaluationEvidence as ev } from 'taskforce-model-foundry';
const audit = ev.auditReferences({ holdout, validation }, { baseline: answers });
const diagnostic = ev.technicalEvidence(report.metrics, audit);
```

## Blind development comparison

Use the same prompts, decoding policy and output limits for all candidates.
Include the base. Use immutable checkpoint identifiers (prefer weight digests).
The caller supplies aligned output arrays and keeps the key private:

```js
const review = ev.blindReview({
  prompts, dimensions: ['coherence', 'constraints'], minPrompts: 50,
  candidates: [{ id: baseDigest, outputs: baseAnswers },
    { id: earlyDigest, outputs: earlyAnswers }, { id: lastDigest, outputs: lastAnswers }],
});
// Archive review.commitment before scoring. Send only review.packet to the judge.
// Collect [{token, values: [2, 1]}, ...] in dimension order for every answer.
// Freeze scores before opening the key. Verify against the archived commitment.
const comparison = ev.rankCheckpoints(review, scores);
```

Packet order is randomized per prompt. Remove identifying text beforehand.
Each dimension is scored 0/1/2 (absent/partial/met), equally weighted. Publish
the rubric before collecting scores. The commitment detects changes only if
the original digest is retained separately. It is not a signature or proof
of independent judging. A tie for first or a below-minimum pilot yields no
recommendation. The minimum is a sampling policy, not a significance test.
Development ranking recommends a checkpoint for retest only. Never reuse its
prompts for independent acceptance. For that separate step use the predeclared
[external quality contract](external-quality.md) and independent custody.
