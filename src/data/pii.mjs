// Sensitive-information detection and redaction.
//
// The foundry is pointed at private enterprise data, so every record passes
// through here before it can reach a training set. Detection is conservative
// (prefer a false positive over leaking a secret) and redaction is in-place so
// a usable record survives when only part of it is sensitive.

const LUHN_CANDIDATE = /\b(?:\d[ -]?){12,18}\d\b/g;

function luhnValid(digits) {
  let sum = 0;
  let double = false;
  for (let i = digits.length - 1; i >= 0; i -= 1) {
    let d = digits.charCodeAt(i) - 48;
    if (double) {
      d *= 2;
      if (d > 9) d -= 9;
    }
    sum += d;
    double = !double;
  }
  return digits.length >= 13 && sum % 10 === 0;
}

function cnIdChecksum(id) {
  if (!/^\d{17}[\dXx]$/.test(id)) return false;
  const weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2];
  const checks = ['1', '0', 'X', '9', '8', '7', '6', '5', '4', '3', '2'];
  let sum = 0;
  for (let i = 0; i < 17; i += 1) sum += (id.charCodeAt(i) - 48) * weights[i];
  return checks[sum % 11] === id[17].toUpperCase();
}

export const PII_RULES = [
  {
    kind: 'credential',
    severity: 'critical',
    placeholder: '$1=[REDACTED:CREDENTIAL]',
    // Runs first, on raw text, so it consumes the whole value: run after the
    // email or provider-key rules it saw "[REDACTED:…]" at the start of a value
    // and left the rest (e.g. ":Hunter2Tail") in plain text. The lookahead only
    // keeps already-redacted input such as "password=[REDACTED:CREDENTIAL]"
    // from being counted again.
    pattern: /\b(password|passwd|secret|api[_-]?key|access[_-]?token|private[_-]?key)\s*[=:]\s*["']?(?!\[REDACTED:)[^\s"',;]{6,}["']?/gi,
    replace: (match, name) => `${name}=[REDACTED:CREDENTIAL]`,
  },
  {
    kind: 'email',
    severity: 'high',
    placeholder: '[REDACTED:EMAIL]',
    // A match may only start where a local-part run starts (lookbehind, not
    // \b), which keeps the scan linear on adversarial "a.a.a…" input without
    // capping the local part: long local parts are still matched in full.
    pattern: /(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b/g,
  },
  {
    kind: 'credential',
    severity: 'critical',
    placeholder: '[REDACTED:CREDENTIAL]',
    // Common secret shapes: provider keys (including hyphenated forms such as
    // sk-proj-…), GitHub/GitLab tokens and JWTs. A trailing lookahead instead
    // of \b so keys ending in "-" or "_" are matched in full.
    pattern: /\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,}|glpat-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{12,}|xox[baprs]-[A-Za-z0-9-]{10,}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})(?![A-Za-z0-9_-])/g,
  },
  {
    kind: 'credential',
    severity: 'critical',
    placeholder: 'Bearer [REDACTED:CREDENTIAL]',
    pattern: /\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*/g,
  },
  {
    kind: 'cn_id',
    severity: 'critical',
    placeholder: '[REDACTED:CN_ID]',
    pattern: /\b\d{17}[\dXx]\b/g,
    validate: (m) => cnIdChecksum(m),
  },
  {
    kind: 'bank_card',
    severity: 'critical',
    placeholder: '[REDACTED:CARD]',
    pattern: LUHN_CANDIDATE,
    validate: (m) => luhnValid(m.replace(/[^\d]/g, '')),
  },
  {
    kind: 'phone',
    severity: 'high',
    placeholder: '[REDACTED:PHONE]',
    pattern: /(?:\+\d{1,3}[\s-]?)?\b1[3-9]\d{9}\b|\+\d{1,3}[\s-]?\d{3}[\s-]?\d{3}[\s-]?\d{4}\b/g,
  },
  {
    kind: 'phone',
    severity: 'high',
    placeholder: '[REDACTED:PHONE]',
    // North American numbers without a country code: (415) 555-0123,
    // 415-555-0123, 415.555.0123. The same "-" or "." must separate the groups:
    // plain 10-digit ids and space-separated numbers ("256 512 1024") are not
    // phone numbers.
    pattern: /\([2-9]\d{2}\)\s?[2-9]\d{2}[-.]\d{4}\b|\b[2-9]\d{2}([-.])[2-9]\d{2}\1\d{4}\b/g,
  },
  {
    kind: 'ip',
    severity: 'medium',
    placeholder: '[REDACTED:IP]',
    pattern: /\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b/g,
  },
  {
    kind: 'private_key_block',
    severity: 'critical',
    placeholder: '[REDACTED:PRIVATE_KEY]',
    pattern: /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  },
];

export const SEVERITY_ORDER = { low: 0, medium: 1, high: 2, critical: 3 };

export function scanPii(text) {
  const findings = [];
  const value = String(text ?? '');
  for (const rule of PII_RULES) {
    rule.pattern.lastIndex = 0;
    let match;
    while ((match = rule.pattern.exec(value)) !== null) {
      if (match[0].length === 0) {
        rule.pattern.lastIndex += 1;
        continue;
      }
      if (rule.validate && !rule.validate(match[0])) continue;
      findings.push({ kind: rule.kind, severity: rule.severity, start: match.index, length: match[0].length });
    }
  }
  findings.sort((a, b) => a.start - b.start || b.length - a.length);
  return findings;
}

export function redactPii(text) {
  let value = String(text ?? '');
  const applied = [];
  for (const rule of PII_RULES) {
    rule.pattern.lastIndex = 0;
    value = value.replace(rule.pattern, (...args) => {
      const match = args[0];
      if (rule.validate && !rule.validate(match)) return match;
      applied.push({ kind: rule.kind, severity: rule.severity });
      return rule.replace ? rule.replace(...args) : rule.placeholder;
    });
  }
  return { text: value, applied };
}

export function highestSeverity(findings) {
  return findings.reduce((worst, f) => (SEVERITY_ORDER[f.severity] > SEVERITY_ORDER[worst ?? 'low'] ? f.severity : worst), null);
}

// Policy hook used by the pipeline: `redact` keeps the record with secrets
// removed, `drop` discards it, `fail` aborts the whole job.
export function applyPiiPolicy(text, { policy = 'redact', blockSeverity = 'critical' } = {}) {
  const findings = scanPii(text);
  if (findings.length === 0) return { action: 'keep', text: String(text ?? ''), findings };
  const worst = highestSeverity(findings);
  if (policy === 'fail' && SEVERITY_ORDER[worst] >= SEVERITY_ORDER[blockSeverity]) {
    const kinds = [...new Set(findings.map((f) => f.kind))].join(', ');
    throw new Error(`pii policy "fail": ${worst} sensitive data detected (${kinds})`);
  }
  if (policy === 'drop') return { action: 'drop', text: String(text ?? ''), findings, worst };
  const { text: redacted, applied } = redactPii(text);
  return { action: 'redact', text: redacted, findings, worst, applied };
}

/**
 * Record-level policy. Training reads `prompt` and `completion`, so each field
 * is scanned and redacted on its own; the joined text alone is not enough (a
 * phone number at the end of a prompt can lose its word boundary in the join).
 * A secret that only appears once prompt and completion are joined cannot be
 * redacted field by field, so such a record is dropped (or fails the job under
 * `policy: 'fail'`) instead of training on its two halves.
 */
export function applyRecordPiiPolicy({ prompt = null, completion = null, text = '' }, options = {}) {
  const { policy = 'redact', blockSeverity = 'critical' } = options;
  const paired = prompt !== null && completion !== null;
  const textIsJoin = paired && text === `${prompt}${completion}`;
  const parts = {};
  for (const [name, value] of [['prompt', prompt], ['completion', completion], ['text', textIsJoin ? null : text]]) {
    if (value !== null) parts[name] = applyPiiPolicy(value, options);
  }
  // A finding in the raw join that straddles the boundary is a secret split
  // across the two fields. Redacting each field on its own would leave part of
  // it behind (for example the tail of a key whose head already matched), so
  // such a record is dropped, or fails the job under policy "fail".
  const fieldFindings = paired
    ? [...(parts.prompt?.findings ?? []), ...(parts.completion?.findings ?? []).map((f) => ({ ...f, start: f.start + prompt.length }))]
    : (parts.text?.findings ?? parts.prompt?.findings ?? parts.completion?.findings ?? []);
  // A straddling match is only a leak when some of its characters are not
  // already redacted by a field's own findings: e.g. the key tail left in the
  // completion. Two separately redactable items glued together by the join
  // ("a@b.com" + "password: …") are not.
  // Field findings merged once into sorted, disjoint intervals; each check is
  // then a single sweep (the per-character scan was quadratic on huge records).
  const intervals = [];
  for (const f of [...fieldFindings].sort((a, b) => a.start - b.start)) {
    const last = intervals[intervals.length - 1];
    if (last && f.start <= last.end) last.end = Math.max(last.end, f.start + f.length);
    else intervals.push({ start: f.start, end: f.start + f.length });
  }
  const covered = (from, to) => {
    let reached = from;
    for (const span of intervals) {
      if (span.end <= reached) continue;
      if (span.start > reached) return false;
      reached = span.end;
      if (reached >= to) return true;
    }
    return reached >= to;
  };
  const boundary = paired
    ? scanPii(`${prompt}${completion}`)
      .filter((f) => f.start < prompt.length && f.start + f.length > prompt.length)
      .filter((f) => !covered(f.start, f.start + f.length))
      .map((f) => ({ ...f, boundary: true }))
    : [];
  // Each secret is counted once: field matches that are part of a
  // boundary-spanning secret are the same secret, and a separately supplied
  // `text` only duplicates the fields.
  const overlaps = (a, b) => a.start < b.start + b.length && b.start < a.start + a.length;
  const findings = [...fieldFindings.filter((f) => !boundary.some((b) => overlaps(f, b))), ...boundary];
  const all = [...findings, ...(paired ? (parts.text?.findings ?? []) : [])];
  if (all.length === 0) {
    return { action: 'keep', findings, prompt, completion, text: String(text ?? '') };
  }
  const worst = highestSeverity(all);
  if (boundary.length > 0) {
    if (policy === 'fail' && SEVERITY_ORDER[highestSeverity(boundary)] >= SEVERITY_ORDER[blockSeverity]) {
      throw new Error(`pii policy "fail": ${highestSeverity(boundary)} sensitive data spans the prompt/completion boundary`);
    }
    return { action: 'drop', reason: 'boundary', findings, worst, prompt, completion, text };
  }
  if (policy === 'drop') return { action: 'drop', findings, worst, prompt, completion, text };
  const redactedPrompt = parts.prompt?.text ?? prompt;
  const redactedCompletion = parts.completion?.text ?? completion;
  return {
    action: 'redact',
    findings,
    worst,
    prompt: redactedPrompt,
    completion: redactedCompletion,
    text: textIsJoin ? `${redactedPrompt}${redactedCompletion}` : (parts.text?.text ?? text),
  };
}
