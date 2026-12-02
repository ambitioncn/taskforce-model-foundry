// Sensitive-information detection and redaction.
//
// The foundry is pointed at private enterprise data, so every record passes
// through here before it can reach a training set. Detection is conservative
// (prefer a false positive over leaking a secret) and redaction is in-place so
// a usable record survives when only part of it is sensitive.

const LUHN_CANDIDATE = /\b(?:\d[ -]?){12,24}\d\b/g;

function cardLayout(groups) {
  if (groups.length === 1) return true; // one unbroken run
  const shape = groups.join('-');
  // Groups of four with a final group of 1-4 (4-4-4-2, 4-4-4-4, 4-4-4-4-3),
  // 4-6-4 / 4-6-5, or any other short grouping of at most four groups of
  // 3+ digits (8-8, 4-8-4, 5-5-6) as the original rule accepted; long lists
  // of small numbers (token ids) still do not qualify.
  return /^(?:4-)+[1-4]$/.test(shape) || shape === '4-6-5' || shape === '4-6-4';
}

// Other short groupings (8-8, 4-8-4, 5-5-6) count only as a whole, standalone
// digit run, as the original rule accepted them; they are never cut out of a
// longer run, which is what lists of numbers (token ids) look like.
function standaloneCardRun(groups) {
  return groups.length <= 4 && groups.every((size) => size >= 3);
}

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

// Key names are normalised to lower-case segments (camelCase and "-" split),
// so dbPassword, clientSecret, PGPASSWORD and aws_secret_access_key all count.
function keySegments(key) {
  return key.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase().split(/[_-]+/).filter(Boolean);
}

// Tokens are everywhere in ML text (pad_token=tokenizer.eos_token,
// cls_token: [CLS]); a token-like key only counts with a secret-like value:
// one opaque run with letters and digits.
function secretLikeValue(value) {
  return /^[A-Za-z0-9._~+/=%-]{12,}$/.test(value) && /[A-Za-z]/.test(value) && /\d/.test(value) && !/^[a-z_]+\.[a-z_.]+$/.test(value);
}

// Token names that always denote a credential, unlike tokenizer vocabulary
// (pad_token, cls_token, next_token, special_token, ...).
const CREDENTIAL_TOKEN_PREFIXES = new Set(['access', 'refresh', 'auth', 'id', 'api', 'session', 'bearer', 'oauth',
  'csrf', 'xsrf', 'bot', 'personal', 'client', 'secret', 'github', 'gitlab', 'slack', 'npm', 'pypi', 'hf', 'service']);
// Keys that name, locate or describe a secret rather than hold it.
const DESCRIPTOR_SUFFIXES = new Set(['name', 'names', 'id', 'ref', 'path', 'file', 'hint', 'length', 'type', 'url', 'arn']);

// Segments that may follow the credential word and still name its value
// (aws_secret_access_key, password_hash, secret_value).
const VALUE_SUFFIXES = new Set(['key', 'value', 'hash', 'plain', 'text', 'string', 'str', 'b64', 'base64', 'access', 'raw', 'data']);
// A plain configuration word ("strict", "enabled_by_default", "monthly") is a
// setting, not a secret.
const PLAIN_SETTING = /^[a-z]+(?:[_-][a-z]+)*$/;

function isCredentialKey(key = '', separator = '', value = '') {
  const parts = keySegments(key);
  if (parts.length === 0) return false;
  const last = parts[parts.length - 1];
  if (parts.length > 1 && DESCRIPTOR_SUFFIXES.has(last)) return false; // secretName, password_file
  const joined = parts.join('_');
  // Everything the original rule covered keeps its behaviour exactly: a
  // credential word at the start of the key or right after "-", in any case
  // (password, passWord, db-password, x-api-key, client-secret).
  if (/(?:^|-)(?:password|passwd|secret|api[_-]?key|access[_-]?token|private[_-]?key)$/i.test(key)) return true;
  const isWord = (p) => /password|passwd|passphrase/.test(p) || p === 'secret' || p === 'secrets' || p === 'apikey' || p === 'privatekey';
  let at = -1;
  parts.forEach((p, i) => { if (isWord(p)) at = i; });
  if (at < 0) {
    // api_key / private_key / secret_key: the credential ends at that "key"
    // segment, so api_key_env (the name of a variable) does not count.
    parts.forEach((p, i) => { if (p === 'key' && ['api', 'private', 'secret'].includes(parts[i - 1])) at = i; });
  }
  if (at >= 0) {
    // Newly covered forms (prefixed, suffixed, camelCase) must end in the
    // credential word or a value suffix, and hold more than a plain setting
    // word: password_policy: strict and secret_rotation: monthly are config.
    if (!parts.slice(at + 1).every((p) => VALUE_SUFFIXES.has(p))) return false;
    return !PLAIN_SETTING.test(value);
  }
  // "pwd" is also the working directory (PWD=/home/alice): only a non-path value.
  if (parts.includes('pwd')) return !/^[~./]/.test(value) && !value.includes('/');
  if (/token$/.test(last)) {
    const prefix = last === 'token' ? parts[parts.length - 2] : last.slice(0, -'token'.length);
    if (prefix && CREDENTIAL_TOKEN_PREFIXES.has(prefix)) return true; // access_token, refreshToken
    if (parts.length === 1 && last === 'token' && !/=/.test(separator)) return false; // "token: …" is prose
    return secretLikeValue(value);
  }
  return false;
}

const unquotedRunEnd = { text: null, from: 0, to: 0 };

export const PII_RULES = [
  {
    kind: 'credential',
    severity: 'critical',
    placeholder: '$1=[REDACTED:CREDENTIAL]',
    // Overlapping matches are merged into one span (see piiSpans), so the whole
    // value is redacted even when another rule matches part of it. The
    // lookahead keeps already-redacted input such as
    // "password=[REDACTED:CREDENTIAL]" from being counted again.
    // A quoted value may contain spaces (a passphrase); an unquoted one runs to
    // whitespace, a quote or ";" (commas included, so "ab,cdefgh" is caught).
    // One bounded key run (no nested quantifiers, so the scan stays linear),
    // optionally quoted as in JSON ("password": "…"); validate() decides
    // whether the key names a credential, prefixes and suffixes included
    // (DB_PASSWORD, client_secret, aws_secret_access_key, refresh_token). A
    // bare "token" only counts in assignment form (token=…), so prose such as
    // "token: generation" is left alone.
    // Values are bounded (<= 256 chars) so that retrying a rejected candidate
    // one character later stays linear.
    // A key may also start right after "-" (as \b allowed originally), so a
    // credential word at the end of a long hyphenated key is still found.
    pattern: /(?<![A-Za-z0-9_])([A-Za-z0-9_-]{1,128})(["']?\s*[=:])\s*("(?!\[REDACTED:)[^"\n]{6,256}"?|'(?!\[REDACTED:)[^'\n]{6,256}'?|(?!\[REDACTED:)[^\s"';]{6,256})/gi,
    validate: (_match, groups) => isCredentialKey(groups[1], groups[2], String(groups[3] ?? '').replace(/^["']|["']$/g, '')),
    // The pattern bounds the value for speed; an accepted match is extended to
    // the real end of the value (closing quote, or the end of an unquoted run)
    // so a long secret is never cut off.
    extend: (text, end, groups) => {
      const value = String(groups[3] ?? '');
      const quote = value[0] === '"' || value[0] === "'" ? value[0] : null;
      if (quote && value.length > 1 && value.endsWith(quote)) return end;
      let i = end;
      if (quote) {
        while (i < text.length && text[i] !== quote && text[i] !== '\n') i += 1;
        return text[i] === quote ? i + 1 : i;
      }
      // Nested matches inside one run share its end, so the walk is cached
      // to keep the scan linear when the search resumes inside a value.
      if (unquotedRunEnd.text === text && end >= unquotedRunEnd.from && end <= unquotedRunEnd.to) return unquotedRunEnd.to;
      while (i < text.length && !/[\s"';]/.test(text[i])) i += 1;
      Object.assign(unquotedRunEnd, { text, from: end, to: i });
      return i;
    },
    // An unquoted value can swallow the next "key:" ("db_password:abc,password:
    // hunter22"), so the search resumes at the value's start rather than its
    // end: a credential found inside it extends the merged span over the real
    // secret that follows.
    resume: (match) => {
      const value = String(match[3] ?? '');
      if (value[0] === '"' || value[0] === "'") return null;
      return match[0].indexOf(value, match[1].length + match[2].length);
    },
    replace: (match, key) => `${key}=[REDACTED:CREDENTIAL]`,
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
    kind: 'credential',
    severity: 'critical',
    placeholder: 'Authorization: Basic [REDACTED:CREDENTIAL]',
    // Only in an Authorization header: "Basic Authentication" is plain English.
    pattern: /\bAuthorization:\s*Basic\s+[A-Za-z0-9+/]{8,}={0,2}/gi,
  },
  {
    kind: 'credential',
    severity: 'critical',
    placeholder: '[REDACTED:CREDENTIAL]@',
    // Credentials in connection URLs: postgres://user:pass@host, redis://:pw@host.
    pattern: /\b([a-z][a-z0-9+.-]{1,20}:\/\/)(?!\[REDACTED:)[^\s/:@]{0,64}:[^\s/@]{1,128}@/gi,
    replace: (match, scheme) => `${scheme}[REDACTED:CREDENTIAL]@`,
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
    // The candidate may run into a neighbouring number (expiry, CVV): keep the
    // longest prefix of 13-19 digits that passes the Luhn check.
    // Only cut at a separator: a card in an unbroken digit run must be the
    // whole run (13-19 digits), as before, so long ids are not mined for cards.
    // A prefix also needs a real card layout: one unbroken 13-19-digit run, or
    // groups of 4 (4-4-4-4, 4-4-4-4-3) or 4-6-5 / 4-6-4. Lists of numbers
    // ("seq 3 5 7 9 ...", token ids, strides) are not cards.
    refine: (m, match) => {
      // Standalone: no other digit group right before the run (a list tail).
      const before = match ? match.input.slice(Math.max(0, match.index - 2), match.index) : '';
      const inList = /\d[ ,-]$/.test(before);
      let digits = '';
      let best = 0;
      const groups = [];
      let current = 0;
      for (let i = 0; i < m.length; i += 1) {
        const code = m.charCodeAt(i);
        if (code < 48 || code > 57) continue;
        digits += m[i];
        current += 1;
        const groupEnds = i + 1 === m.length || m[i + 1] === ' ' || m[i + 1] === '-';
        if (!groupEnds) continue;
        groups.push(current);
        current = 0;
        if (digits.length < 13) continue;
        if (digits.length > 19) break;
        const whole = i + 1 === m.length;
        let layoutOk;
        if (whole) {
          const after = match ? match.input.slice(match.index + m.length, match.index + m.length + 2) : '';
          const standalone = !inList && !/^[ ,-]\d/.test(after);
          layoutOk = cardLayout(groups) || (standalone && standaloneCardRun(groups));
        } else {
          // Cut a card out of a longer run only when it is one unbroken 13-19
          // digit run or the classic 4-4-4-4[-3] layout (a card followed by an
          // expiry or CVV); any other layout must be the whole, standalone run.
          layoutOk = groups.length === 1 || /^4-4-4-4(?:-3)?$/.test(groups.join('-'));
        }
        if (layoutOk && luhnValid(digits)) best = i + 1;
      }
      return best;
    },
  },
  {
    kind: 'phone',
    severity: 'high',
    placeholder: '[REDACTED:PHONE]',
    // Includes mainland mobiles written in groups with the country prefix
    // (+86 138 0013 8000); without it "160 1024 2048" is just numbers.
    pattern: /(?:\+\d{1,3}[\s-]?)?\b1[3-9]\d{9}\b|\+\d{1,3}[\s-]?\d{3}[\s-]?\d{3}[\s-]?\d{4}\b|(?<!\d)(?:\+86|0086)[\s-]?1[3-9]\d[\s-]\d{4}[\s-]\d{4}\b/g,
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
    // Covers PGP ("PRIVATE KEY BLOCK") too. A block without its END line is
    // redacted to the end of the text: a truncated key is still a key, and the
    // `|$` alternative keeps the scan linear (no rescan from every BEGIN).
    // Header labels are bounded ({0,40}): unbounded "[A-Z ]*" runs around
    // "PRIVATE KEY" made a crafted header quadratic.
    pattern: /-----BEGIN [A-Z ]{0,40}PRIVATE KEY[A-Z ]{0,40}-----[\s\S]*?(?:-----END [A-Z ]{0,40}PRIVATE KEY[A-Z ]{0,40}-----|$)/g,
  },
];

export const SEVERITY_ORDER = { low: 0, medium: 1, high: 2, critical: 3 };

// Detection and redaction share one computation: every rule is matched on the
// raw text, overlapping matches are merged into spans, and each span is
// replaced once. Rule-by-rule replacement let one rule consume part of another
// rule's match (e.g. "api_key: Bearer <token>" or a key=value prefix of a
// private-key block) and leave the rest in plain text while the scan, run on
// the raw text, reported it as found. With shared spans the two cannot differ.
function rawMatches(value) {
  // The run-end cache is per call: comparing a different string object with
  // the same content would otherwise cost a full comparison on every lookup.
  unquotedRunEnd.text = null;
  const matches = [];
  PII_RULES.forEach((rule, order) => {
    rule.pattern.lastIndex = 0;
    let outerEnd = -1;
    let match;
    while ((match = rule.pattern.exec(value)) !== null) {
      if (match[0].length === 0) {
        rule.pattern.lastIndex += 1;
        continue;
      }
      // A rule may shrink a candidate to its valid part (a card number
      // followed by an expiry date) or reject it. A rejected candidate is
      // retried one character later, so it never hides a real match inside it
      // ("user=admin,password=…", "?user=bob&password=…").
      let length = match[0].length;
      if (rule.refine) length = rule.refine(match[0], match);
      else if (rule.validate && !rule.validate(match[0], match)) length = 0;
      if (length <= 0) {
        rule.pattern.lastIndex = match.index + 1;
        continue;
      }
      const kept = [...match];
      kept[0] = match[0].slice(0, length);
      const end = rule.extend ? rule.extend(value, match.index + length, kept) : match.index + length;
      matches.push({ rule, order, start: match.index, end, match: kept });
      // Resuming inside an outer value must not skip past that value's end:
      // a nested match that ends beyond it is clamped back, so everything
      // the plain end-of-match scan would see is still scanned.
      const resume = rule.resume ? rule.resume(kept) : null;
      let next = resume > 0 ? match.index + resume : end;
      if (outerEnd > match.index && next > outerEnd) next = outerEnd;
      if (resume > 0) outerEnd = Math.max(outerEnd, end);
      rule.pattern.lastIndex = next;
    }
  });
  unquotedRunEnd.text = null;
  return matches;
}

export function piiSpans(text) {
  const value = String(text ?? '');
  const sorted = rawMatches(value).sort((a, b) => a.start - b.start || b.end - a.end || a.order - b.order);
  const spans = [];
  for (const m of sorted) {
    const last = spans[spans.length - 1];
    if (last && m.start < last.end) {
      last.end = Math.max(last.end, m.end);
      if (SEVERITY_ORDER[m.rule.severity] > SEVERITY_ORDER[last.severity]) last.severity = m.rule.severity;
    } else {
      // The earliest (then longest) match leads the span and names it.
      spans.push({ start: m.start, end: m.end, lead: m, kind: m.rule.kind, severity: m.rule.severity });
    }
  }
  return spans;
}

export function scanPii(text) {
  return piiSpans(text).map((span) => ({ kind: span.kind, severity: span.severity, start: span.start, length: span.end - span.start }));
}

export function redactPii(text) {
  const value = String(text ?? '');
  const spans = piiSpans(value);
  let out = '';
  let cursor = 0;
  for (const span of spans) {
    const { rule, match } = span.lead;
    out += value.slice(cursor, span.start) + (rule.replace ? rule.replace(...match) : rule.placeholder);
    cursor = span.end;
  }
  out += value.slice(cursor);
  return { text: out, applied: spans.map((span) => ({ kind: span.kind, severity: span.severity })) };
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
