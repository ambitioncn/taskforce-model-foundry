import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

// A fake interpreter: the probe (python -c) reports every package, and the
// runner answers after a delay with the model and prompts its spec names.
const FAKE_PYTHON = `#!/bin/sh
if [ "$1" = "-c" ]; then
  echo '{"torch":"x","transformers":"x","peft":"x","datasets":"x","accelerate":"x","_devices":["cpu"]}'
  exit 0
fi
sleep 1
exec node -e '
const fs = require("fs");
const spec = JSON.parse(fs.readFileSync(process.argv[1]));
const prompts = fs.readFileSync(spec.promptsFile, "utf8").trim().split("\\n").map((l) => JSON.parse(l).prompt);
const r = { loss: 1, perplexity: 2, tokens: 1, examples: 1 };
console.log("__TMF_RESULT__ " + JSON.stringify({ op: spec.op, holdout: r, validation: null,
  texts: prompts.map((p) => "model=" + spec.modelId + " prompt=" + p), adapterLoaded: false, device: "cpu" }));
' "$2"
`;

test('overlapping hf-peft evaluations do not read each other\'s inputs', { skip: process.platform === 'win32' }, async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'tmf-hf-isolation-'));
  const python = join(dir, 'python');
  await writeFile(python, FAKE_PYTHON, { mode: 0o755 });
  const saved = { python: process.env.TMF_PYTHON, cwd: process.cwd() };
  process.env.TMF_PYTHON = python;
  process.chdir(dir);
  t.after(() => {
    process.chdir(saved.cwd);
    if (saved.python === undefined) delete process.env.TMF_PYTHON; else process.env.TMF_PYTHON = saved.python;
  });
  const { default: backend } = await import('../src/train/backends/hf-peft.mjs');
  const call = (model, prompt) => backend.evaluateSplitSet({
    handle: { modelId: model, mode: 'lora' },
    holdoutExamples: [{ prompt, completion: 'x' }], prompts: [prompt],
  });
  const [a, b] = await Promise.all([
    call('modelA', 'job-A-prompt'),
    new Promise((resolve) => setTimeout(resolve, 200)).then(() => call('modelB', 'job-B-prompt')),
  ]);
  assert.deepEqual(a.texts, ['model=modelA prompt=job-A-prompt']);
  assert.deepEqual(b.texts, ['model=modelB prompt=job-B-prompt']);
  // Nothing is written into the working directory, and the scratch space is gone.
  assert.deepEqual((await readdir(dir)).sort(), ['python']);
});
