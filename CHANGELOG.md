# Changelog

All notable changes to this project are recorded here. Releases before
0.5.0 are described in their [GitHub releases](https://github.com/ambitioncn/taskforce-model-foundry/releases).

## 0.5.0 - 2026-12-03

This release adds quality-feedback campaigns and closes the findings of three
full code reviews. Several fixes make checks stricter, so read **Breaking
changes** before upgrading.

### New

- **Campaigns continue after external quality failures (#9).** A campaign can
  run a frozen, local quality scorer after the technical gates pass, reflect on
  a quality-gate failure and try another candidate within the approved search
  space and budget. With a quality runner, candidates are ranked by the quality
  report's `rankMetric`, and the result reports `technicalOnly: false`. Quality
  evidence is staged and verified before it becomes the trial's report.
- **OpenClaw continuation examples (#13).** Project-neutral, read-only helpers
  for terminal-state alerts and bounded review progress
  (`examples/openclaw/`), with their tests run in CI.

### Delivery and gate integrity

- Export only accepts a report evaluated with the project's own `eval.gates`
  for the job being exported. The checkpoints it packages must be
  byte-identical to the ones evaluated, including an hf-peft adapter's weight
  directory. The bundled `eval-report.json` must be the verified report. These
  checks apply to every export entry point, including the package root
  `exportModel` and the low-level packager.
- Export is atomic: it builds in a staging directory, leaves nothing behind
  when blocked, and never deletes a directory that is not a previous bundle.
- The model card shows the real gate values and results.
- Campaigns train, evaluate and decide on the configs and datasets hashed at
  submission, and charge the steps a candidate actually trains.

### Safety and compliance

- Dataset descriptors keep their compliance metadata (`classification`,
  `owner`, `consentRef`, …) and custom field names, so `restricted` data is
  refused for training instead of being treated as `internal`.
- Agent-facing path parameters are confined to the mounted workspace, symlinks
  included. A mount whose workspace is the filesystem root, or an unconfigured
  one that falls back to the home directory, refuses every action.
- PII handling scans prompt and completion separately. A secret split across
  the two fields is dropped, and so is one whose tail would otherwise survive.
  New rules cover hyphenated provider keys, Bearer tokens, JWTs, GitLab tokens
  and North American phone numbers. Detection and redaction share the same
  merged match spans, so a credential value is redacted in full even when it
  is a Bearer token or a private-key block. Credential keys are recognised in
  JSON, camelCase and with prefixes (`dbPassword`, `DB_PASSWORD`,
  `client_secret`, `pwd`, `passphrase`); connection-URL passwords
  (`postgres://user:pass@host`) and Basic auth are redacted; token-named keys
  need a secret-like value, so tokenizer code (`pad_token=…`) is left intact;
  and every rule is linear on adversarial input. Detection is pattern-based and therefore not
  exhaustive: review and classify real data before training.
- Known limits of the PII rules: lists of numbers are no longer mistaken for
  card numbers, so a card written in an uncommon grouping (for example
  `4172 4648 8621 7204 88`) and directly followed by more digits is not
  redacted; standard layouts (4-4-4-4, 4-6-5, 4-6-4, 4-4-4-4-3 and unbroken
  13–19 digits) are. Code that names a credential variable, such as
  `SECRET_KEY = os.environ.get("SECRET_KEY")`, is redacted as a credential
  assignment, as `password = os.getenv(…)` already was.

### Budgets, resume and durability

- Job budgets survive interruptions: wall-clock time is cumulative and
  persisted during a step, a resume cannot raise a recorded limit, and hf-peft
  tokens are charged once even when an attempt or its Node process is killed.
- hf-peft honours `hyper.steps`, the job seed and the job's remaining time
  (stopping at a step boundary with a checkpoint). Resume metrics cover the
  current attempt only. Plain-text datasets train instead of crashing.
- A system stop of a background worker (unit stop, logout) is recorded as
  `interrupted` and can be continued. A dead worker no longer leaves a request
  `queued` forever. A job id is run by one process at a time.
- State writes are fsynced and serialized, and audit logs survive a torn line.

### Breaking changes

| Change | What to do |
| --- | --- |
| Unknown dataset keys, an unknown `format`, or an invalid `classification` are config errors | Fix the config; `tmf config validate` names each problem by path. |
| `budget.maxCostCny` / `maxCostUsd` are rejected (nothing enforces them) | Bound jobs with `maxTokens`, `maxSteps` or `maxWallClockMs`. |
| Export refuses reports evaluated with ad hoc gates or for another job | Evaluate with the project's `eval.gates` (`tmf evaluate` without `gates`). |
| hf-peft reports written before 0.5.0 have no weight-directory digest | Re-run `tmf evaluate` before exporting. |
| `--no-resume` on a job id that already has state exits 2 (`JOB_EXISTS`) | Use a new `--job` id to start over. |
| A second process on a running job id fails with `JOB_LOCKED` (exit 1) | Wait for the first run; a lease left by a crashed runner is released automatically (at once on the same host, within 30 seconds from another host). A runner that loses its lease stops without writing further state. |
| Agent mounts need an explicit workspace when run from `/` or the home directory | Set `baseDir` (OpenClaw config) or `TMF_WORKSPACE` (Hermes). |
| Hermes: unrecognised `TMF_ALLOW_COMPUTE` values mount read-only; keyword args are ignored when an args dict is passed | Use `1`/`0`; no change needed for standard dispatch. |
| `tmf export --out` refuses a non-empty directory that is not a previous bundle (`EXPORT_TARGET_NOT_EMPTY`, exit 2) | Choose an empty output directory. |
| hf-peft trains `hyper.steps` (default config: 120) instead of 20 | Set `trainBudget.maxSteps` to cap a run explicitly. |
| A campaign candidate needs a bounded step count; one that exceeds its own job budget is recorded as `trial_budget_exceeded` and the campaign continues | Declare `hyper.steps` (or `trainBudget.maxSteps`). |

The operation contract stays at version 1: the action set and the envelope
shape are unchanged. The `gates` parameter is now correctly declared as an
array, and `synthesize` honours `count` and validates `profile`.

### Verification

The full suite with the HF/PEFT Python stack installed passes on the release
commit (372 tests, none skipped). CUDA and reduced precision remain
unverified. Release verification and the registry receipt should be recorded
after publishing rather than inferred from this source commit.
