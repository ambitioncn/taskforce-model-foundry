// Weight directories referenced by pointer checkpoints (`tmf-checkpoint-v1`,
// e.g. hf-peft adapters). Evaluation records a digest of exactly the files an
// export would embed, so export can prove it ships the evaluated weights.
import path from 'node:path';
import { statSync } from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import { sha256File, sha256Json } from './hash.mjs';

export const EMBED_EXTENSIONS = ['.safetensors', '.bin', '.pt', '.json', '.model', '.txt'];
export const EMBED_MAX_DEPTH = 3;

/** Sorted POSIX relative paths of the regular weight files under `dir` (symlinks skipped). */
export async function listWeightFiles(dir, depth = 0) {
  let entries;
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch {
    return [];
  }
  const files = [];
  for (const entry of entries.sort((a, b) => (a.name < b.name ? -1 : 1))) {
    if (entry.isDirectory()) {
      if (depth >= EMBED_MAX_DEPTH) continue;
      for (const rel of await listWeightFiles(path.join(dir, entry.name), depth + 1)) files.push(`${entry.name}/${rel}`);
    } else if (entry.isFile() && EMBED_EXTENSIONS.includes(path.extname(entry.name))) {
      files.push(entry.name);
    }
  }
  return files;
}

/** Digest of `[relativePath, sha256]` pairs; equal for equal embedded content. */
export function weightEntriesDigest(entries) {
  return sha256Json([...entries].sort((a, b) => (a[0] < b[0] ? -1 : 1)));
}

export async function weightTreeDigest(dir) {
  const entries = [];
  for (const rel of await listWeightFiles(dir)) entries.push([rel, await sha256File(path.join(dir, ...rel.split('/')))]);
  return weightEntriesDigest(entries);
}

/**
 * The weights an export bundle embeds for `weights/<role>.json`: the sibling
 * `weights/<role>-weights`, honoured only inside a bundle (its root has a
 * manifest.json). A pointer copied into a bundle still names the original
 * run's absolute directory, which the bundle's checksums do not cover. In a
 * run directory the pointer's own path is authoritative, so a stray sibling
 * can never be served in place of the weights evaluation digested.
 */
export function bundledWeightDir(pointerFile) {
  const dir = path.join(path.dirname(pointerFile), `${path.basename(pointerFile, '.json')}-weights`);
  const isDir = (p) => { try { return statSync(p).isDirectory(); } catch { return false; } };
  const isFile = (p) => { try { return statSync(p).isFile(); } catch { return false; } };
  return isDir(dir) && isFile(path.join(path.dirname(path.dirname(pointerFile)), 'manifest.json')) ? path.resolve(dir) : null;
}

/** The weight directory a pointer checkpoint references, or null for self-contained checkpoints. */
export async function pointerWeightDir(file) {
  let payload;
  try {
    payload = JSON.parse(await readFile(file, 'utf8'));
  } catch {
    return null;
  }
  if (payload?.format !== 'tmf-checkpoint-v1') return null;
  return bundledWeightDir(file) ?? payload.adapterDir ?? payload.dir ?? null;
}
