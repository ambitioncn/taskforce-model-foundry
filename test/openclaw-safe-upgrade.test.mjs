import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawn, spawnSync } from 'node:child_process';

const script = resolve('scripts/openclaw-safe-upgrade.sh');
const linuxOnly = { skip: process.platform !== 'linux' && 'needs flock, GNU date and user systemd' };

async function fixture() {
  // The worker locks <result dir>/../upgrade.lock: keep it inside the fixture.
  const dir = join(await mkdtemp(join(tmpdir(), 'tmf-upgrade-test-')), 'run');
  await mkdir(dir);
  const bin = join(dir, 'bin');
  await mkdir(bin);
  await writeFile(join(dir, 'gateway'), 'active');
  await writeFile(join(dir, 'version'), '0.4.0');
  await writeFile(join(dir, 'actions'), '');
  await writeFile(join(bin, 'pgrep'), '#!/bin/sh\nexit 1\n', { mode: 0o755 });
  await writeFile(join(bin, 'systemd-run'), '#!/bin/sh\nprintf "%s\\n" "$@" > "$MOCK_DIR/systemd-run-args"\n', { mode: 0o755 });
  await writeFile(join(bin, 'systemctl'), `#!/bin/sh
case "$*" in
  *list-units*) [ -f "$MOCK_DIR/jobs" ] && grep '^tmf-' "$MOCK_DIR/jobs"; exit 0 ;;
  *is-active*) [ "$(cat "$MOCK_DIR/gateway")" = active ]; exit $? ;;
  *stop*) echo stop >> "$MOCK_DIR/actions"; echo inactive > "$MOCK_DIR/gateway"; exit 0 ;;
  *start*) [ -f "$MOCK_DIR/slowstart" ] && sleep 2; echo start >> "$MOCK_DIR/actions"; echo active > "$MOCK_DIR/gateway"; exit 0 ;;
esac
exit 2
`, { mode: 0o755 });
  await writeFile(join(bin, 'openclaw'), `#!/bin/sh
case "$*" in
  'plugins list --json') printf '{"plugins":[{"id":"taskforce-model-foundry","version":"%s","status":"loaded"}]}' "$(cat "$MOCK_DIR/version")" ;;
  'gateway status --json')
    if [ -f "$MOCK_DIR/unhealthy" ]; then printf '{"rpc":{"ok":false}}';
    else printf '{"rpc":{"ok":true}}'; fi ;;
  'plugins update taskforce-model-foundry@0.5.0')
    echo update >> "$MOCK_DIR/actions"
    [ -f "$MOCK_DIR/hang" ] && exec sleep 30
    [ -f "$MOCK_DIR/fail" ] && exit 9
    echo 0.5.0 > "$MOCK_DIR/version" ;;
  *) exit 2 ;;
esac
`, { mode: 0o755 });
  return { dir, bin };
}

function run(args, { dir, bin }) {
  return spawnSync('/bin/bash', [script, ...args], {
    env: { ...process.env, PATH: `${bin}:${process.env.PATH}`, MOCK_DIR: dir },
    encoding: 'utf8', timeout: 10_000,
  });
}

test('upgrade worker restores Gateway and records success', linuxOnly, async () => {
  const f = await fixture();
  const r = run(['--worker', '0.5.0', f.dir], f);
  assert.equal(r.status, 0);
  assert.match(await readFile(join(f.dir, 'result'), 'utf8'), /exit_code=0/);
  assert.equal((await readFile(join(f.dir, 'gateway'), 'utf8')).trim(), 'active');
  assert.equal((await readFile(join(f.dir, 'version'), 'utf8')).trim(), '0.5.0');
});

test('failed update restores Gateway and leaves failed receipt', linuxOnly, async () => {
  const f = await fixture();
  await writeFile(join(f.dir, 'fail'), '1');
  const r = run(['--worker', '0.5.0', f.dir], f);
  assert.equal(r.status, 9);
  assert.match(await readFile(join(f.dir, 'result'), 'utf8'), /exit_code=9/);
  assert.equal((await readFile(join(f.dir, 'gateway'), 'utf8')).trim(), 'active');
});

test('active Foundry service blocks the update before Gateway stop', linuxOnly, async () => {
  const f = await fixture();
  await writeFile(join(f.dir, 'jobs'), 'tmf-train.service loaded active running\n');
  const r = run(['--worker', '0.5.0', f.dir], f);
  assert.notEqual(r.status, 0);
  assert.equal((await readFile(join(f.dir, 'gateway'), 'utf8')).trim(), 'active');
  assert.equal((await readFile(join(f.dir, 'version'), 'utf8')).trim(), '0.4.0');
});

test('already loaded version causes no update or Gateway stop', linuxOnly, async () => {
  const f = await fixture();
  await writeFile(join(f.dir, 'version'), '0.5.0');
  const r = run(['--worker', '0.5.0', f.dir], f);
  assert.equal(r.status, 0);
  assert.doesNotMatch(await readFile(join(f.dir, 'actions'), 'utf8'), /stop|update/);
});

test('unhealthy Gateway blocks the update', linuxOnly, async () => {
  const f = await fixture();
  await writeFile(join(f.dir, 'unhealthy'), '1');
  const r = run(['--worker', '0.5.0', f.dir], f);
  assert.notEqual(r.status, 0);
  assert.doesNotMatch(await readFile(join(f.dir, 'actions'), 'utf8'), /stop|update/);
});

test('the worker does not block on its own upgrade unit', linuxOnly, async () => {
  // Inside the dispatched unit, systemd lists that unit as running.
  const f = await fixture();
  await writeFile(join(f.dir, 'jobs'),
    'openclaw-tmf-upgrade-1796600000-4242.service loaded active running\n' +
    'tmf-openclaw-upgrade-1796500000-4141.service loaded active running\n');
  const r = run(['--worker', '0.5.0', f.dir], f);
  assert.equal(r.status, 0, await readFile(join(f.dir, 'upgrade.log'), 'utf8'));
  assert.equal((await readFile(join(f.dir, 'version'), 'utf8')).trim(), '0.5.0');
});

test('dispatch names the unit outside the tmf-* job pattern', linuxOnly, async () => {
  const f = await fixture();
  const r = spawnSync('/bin/bash', [script, '0.5.0'], {
    env: { ...process.env, PATH: `${f.bin}:${process.env.PATH}`, MOCK_DIR: f.dir, XDG_STATE_HOME: join(f.dir, 'state') },
    encoding: 'utf8', timeout: 10_000,
  });
  assert.equal(r.status, 0, r.stderr);
  const args = (await readFile(join(f.dir, 'systemd-run-args'), 'utf8')).split('\n');
  const unit = args[args.indexOf('--unit') + 1];
  assert.match(unit, /^openclaw-tmf-upgrade-/);
  assert.doesNotMatch(unit, /^tmf-/);
});

test('a worker stopped mid-update records failure, not success', linuxOnly, async () => {
  const f = await fixture();
  await writeFile(join(f.dir, 'hang'), '1');
  // A unit stop sends SIGTERM to the whole cgroup: the script and its children.
  const child = spawn('/bin/bash', [script, '--worker', '0.5.0', f.dir], {
    env: { ...process.env, PATH: `${f.bin}:${process.env.PATH}`, MOCK_DIR: f.dir }, detached: true, stdio: 'ignore',
  });
  const exited = new Promise((done) => child.on('exit', (code, signal) => done({ code, signal })));
  const deadline = Date.now() + 10_000;
  while (!(await readFile(join(f.dir, 'actions'), 'utf8')).includes('update')) {
    assert.ok(Date.now() < deadline, 'update never started');
    await new Promise((r) => setTimeout(r, 50));
  }
  process.kill(-child.pid, 'SIGTERM');
  const { code } = await exited;
  assert.notEqual(code, 0);
  assert.doesNotMatch(await readFile(join(f.dir, 'result'), 'utf8'), /exit_code=0\b/);
  assert.equal((await readFile(join(f.dir, 'gateway'), 'utf8')).trim(), 'active');
});

test('a second signal during the restart still leaves a failed result', linuxOnly, async () => {
  const f = await fixture();
  await writeFile(join(f.dir, 'hang'), '1');
  await writeFile(join(f.dir, 'slowstart'), '1');
  const child = spawn('/bin/bash', [script, '--worker', '0.5.0', f.dir], {
    env: { ...process.env, PATH: `${f.bin}:${process.env.PATH}`, MOCK_DIR: f.dir }, detached: true, stdio: 'ignore',
  });
  const exited = new Promise((done) => child.on('exit', (code) => done(code)));
  const deadline = Date.now() + 10_000;
  while (!(await readFile(join(f.dir, 'actions'), 'utf8')).includes('update')) {
    assert.ok(Date.now() < deadline, 'update never started');
    await new Promise((r) => setTimeout(r, 50));
  }
  process.kill(-child.pid, 'SIGTERM');
  await new Promise((r) => setTimeout(r, 500)); // restore() is now restarting the Gateway (slow start)
  process.kill(child.pid, 'SIGTERM');
  assert.notEqual(await exited, 0);
  assert.match(await readFile(join(f.dir, 'result'), 'utf8'), /exit_code=[1-9]/);
  assert.equal((await readFile(join(f.dir, 'gateway'), 'utf8')).trim(), 'active');
});
