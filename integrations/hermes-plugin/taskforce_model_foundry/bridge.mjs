#!/usr/bin/env node
// Node side of the Hermes Python-plugin bridge.
//
// Hermes discovers directory plugins written in Python, but the Foundry
// adapter is the Node module src/integrations/hermes.mjs. Rather than
// restate the action table in Python, this bridge exposes exactly two
// line-oriented commands over the existing adapter, so adding an action in
// src/operations.mjs still surfaces it on Hermes:
//
//   specs            -> prints {"ok":true,"specs":[...openai function specs]}
//   call <tool> <json-args>  -> prints the adapter envelope as JSON
//
// Every outcome is JSON on stdout with a boolean `ok`; the process never
// exits non-zero for a tool-level failure, because the Python side has to
// hand the model readable text either way.

import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const FOUNDRY = process.env.TMF_FOUNDRY_ROOT || fileURLToPath(new URL('../../../', import.meta.url));

function out(obj) {
  process.stdout.write(`${JSON.stringify(obj)}\n`);
}

async function main() {
  const [cmd, ...rest] = process.argv.slice(2);
  let hermes;
  try {
    // pathToFileURL percent-encodes "#", "%" and spaces, which a hand-built
    // file:// string would misparse.
    hermes = await import(pathToFileURL(path.join(FOUNDRY, 'src', 'integrations', 'hermes.mjs')).href);
  } catch (err) {
    out({ ok: false, code: 'adapter-unavailable', error: String(err && err.message || err), foundryRoot: FOUNDRY });
    return;
  }
  if (cmd === 'specs') {
    out({ ok: true, host: hermes.HOST, contractVersion: hermes.CONTRACT_VERSION, specs: hermes.toolSpecs() });
    return;
  }
  if (cmd === 'call') {
    const [tool, argsJson] = rest;
    // TMF_ALLOW_COMPUTE=0 mounts the tools read-only (see docs/integration.md §4).
    // Unset keeps compute enabled; any value that is not clearly "on" is
    // treated as off, so a typo never widens what the model may run.
    const flag = String(process.env.TMF_ALLOW_COMPUTE ?? '').trim().toLowerCase();
    const allowCompute = flag === '' || ['1', 'true', 'yes', 'on'].includes(flag);
    const adapter = hermes.createHermesAdapter({
      baseDir: process.env.TMF_WORKSPACE || null, // unset: cwd fallback, guarded by the client
      configFile: process.env.TMF_CONFIG_FILE || null,
      allowCompute,
    });
    const envelope = await adapter.callTool(tool, argsJson === undefined ? '{}' : argsJson);
    out({ ok: envelope.ok !== false, envelope });
    return;
  }
  out({ ok: false, code: 'unknown-bridge-command', error: `unknown command: ${String(cmd)}` });
}

main().catch((err) => out({ ok: false, code: 'bridge-crash', error: String(err && err.message || err) }));
