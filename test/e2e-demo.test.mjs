// The demo script must work from a checkout whose path contains spaces.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const bash = spawnSync('bash', ['-c', 'true']).status === 0;

test('scripts/e2e-demo.sh runs from a repo path and workdir containing spaces', { skip: bash ? false : 'bash unavailable' }, async (t) => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tmf demo '));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  // The script resolves its repo with `pwd`, which keeps the symlinked path.
  const linked = path.join(dir, 'repo with spaces');
  try {
    await fs.symlink(repo, linked, 'dir');
  } catch (err) {
    t.skip(`cannot create a symlink: ${err.message}`);
    return;
  }
  const workdir = path.join(dir, 'work dir');
  const run = spawnSync('bash', [path.join(linked, 'scripts', 'e2e-demo.sh'), workdir], {
    encoding: 'utf8', timeout: 180000, env: { ...process.env, TMF_DEMO_KEEP: '0' },
  });
  assert.equal(run.status, 0, `${run.stdout.slice(-1500)}\n${run.stderr.slice(-1500)}`);
  assert.match(run.stdout, /=== demo complete ===/);
});
