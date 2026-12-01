// Weight directories referenced by pointer checkpoints (`tmf-checkpoint-v1`,
// e.g. hf-peft adapters). Evaluation records a digest of exactly the files an
// export would embed, so export can prove it ships the evaluated weights.
import path from 'node:path';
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

/** The weight directory a pointer checkpoint references, or null for self-contained checkpoints. */
export async function pointerWeightDir(file) {
  let payload;
  try {
    payload = JSON.parse(await readFile(file, 'utf8'));
  } catch {
    return null;
  }
  if (payload?.format !== 'tmf-checkpoint-v1') return null;
  return payload.adapterDir ?? payload.dir ?? null;
}
