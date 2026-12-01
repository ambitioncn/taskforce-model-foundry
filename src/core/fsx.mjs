// Filesystem helpers. Writes go through a temp file + rename so a crashed or
// cancelled job never leaves a half-written checkpoint or report behind.

import { mkdir, rename, readFile, rm, access, open } from 'node:fs/promises';
import { constants } from 'node:fs';
import path from 'node:path';

export async function ensureDir(dir) {
  await mkdir(dir, { recursive: true });
  return dir;
}

// Durable across power loss, not just process crashes: the temp file is
// fsynced before the rename, and the directory after it, so the new name never
// points at unwritten data.
async function fsyncDir(dir) {
  let handle;
  try {
    handle = await open(dir, 'r');
    await handle.sync();
  } catch {
    // Some platforms (e.g. Windows) cannot fsync a directory; the file itself
    // was already synced, which is the best available guarantee there.
  } finally {
    await handle?.close().catch(() => {});
  }
}

export async function writeFileAtomic(file, content) {
  const dir = path.dirname(file);
  await ensureDir(dir);
  const tmp = `${file}.tmp-${process.pid}-${Date.now().toString(36)}`;
  const handle = await open(tmp, 'w');
  try {
    await handle.writeFile(content);
    await handle.sync();
  } finally {
    await handle.close();
  }
  await rename(tmp, file);
  await fsyncDir(dir);
  return file;
}

export async function writeJson(file, value, { pretty = true } = {}) {
  return writeFileAtomic(file, `${JSON.stringify(value, null, pretty ? 2 : 0)}\n`);
}

export async function readJson(file) {
  return JSON.parse(await readFile(file, 'utf8'));
}

export async function readJsonIfExists(file, fallback = null) {
  try {
    return await readJson(file);
  } catch (err) {
    if (err.code === 'ENOENT') return fallback;
    throw err;
  }
}

export async function writeJsonl(file, rows) {
  return writeFileAtomic(file, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
}

export async function appendJsonl(file, row) {
  await ensureDir(path.dirname(file));
  const handle = await open(file, 'a+');
  try {
    // A crash mid-append leaves a torn last line without its newline. Start
    // on a fresh line so the next record is never glued onto that fragment.
    const { size } = await handle.stat();
    let prefix = '';
    if (size > 0) {
      const last = Buffer.alloc(1);
      await handle.read(last, 0, 1, size - 1);
      if (last[0] !== 0x0a) prefix = '\n';
    }
    await handle.appendFile(`${prefix}${JSON.stringify(row)}\n`);
  } finally {
    await handle.close();
  }
  return file;
}

/**
 * Read a JSONL file. Data files are strict by default. With `tolerateTorn`, a
 * line that does not parse (a torn append) is skipped and reported through
 * `onTorn(lineNumber)` instead of discarding every other line.
 */
export async function readJsonl(file, { tolerateTorn = false, onTorn = null } = {}) {
  const content = await readFile(file, 'utf8');
  const rows = [];
  content.split('\n').forEach((line, index) => {
    if (!line.trim()) return;
    try {
      rows.push(JSON.parse(line));
    } catch (err) {
      if (!tolerateTorn) throw err;
      onTorn?.(index + 1);
    }
  });
  return rows;
}

export async function exists(target) {
  try {
    await access(target, constants.F_OK);
    return true;
  } catch {
    return false;
  }
}

export async function removeDir(dir) {
  await rm(dir, { recursive: true, force: true });
}
