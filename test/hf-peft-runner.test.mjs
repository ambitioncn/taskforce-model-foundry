// Unit tests of the hf-peft Python runner's helpers, run in the configured
// interpreter (TMF_PYTHON). They need the hf-peft Python stack (a local
// byte-level BPE tokenizer is built in-process; no model is loaded) and skip
// with a concrete reason only when it is unavailable.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import backend, { parseResult } from '../src/train/backends/hf-peft.mjs';

const python = process.env.TMF_PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
const runnerDir = fileURLToPath(new URL('../src/train/backends/', import.meta.url));
const probe = await backend.probe();
const skip = probe.available ? false : `hf-peft unavailable: ${probe.reason}`;

function runPython(body) {
  const script = `import json, sys\nsys.path.insert(0, ${JSON.stringify(runnerDir)})\nimport hf_peft_runner as r\n${body}`;
  const result = spawnSync(python, ['-I', '-c', script], { encoding: 'utf8', timeout: 60_000 });
  assert.equal(result.status, 0, result.stderr);
  return result.stdout;
}

// A byte-level BPE trained on text where " eight" is one merged token, so a
// prompt that ends in a space tokenizes differently alone and joined.
const BPE = `
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast
t = Tokenizer(models.BPE())
t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
t.decoder = decoders.ByteLevel()
corpus = ["Answer: eight is the answer", "Question: what is eight? Answer: eight"] * 50
t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["</s>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="</s>")
def supervised(enc):
    return [i for i, label in zip(enc["input_ids"], enc["labels"]) if label != -100]
`;

test('hf-peft supervises every completion token when the prompt ends in a space', { skip }, () => {
  const out = JSON.parse(runPython(`${BPE}
cases = {}
for prompt, completion in [("Question: what is eight? Answer: ", "eight"), ("Question: what is eight? Answer:", " eight")]:
    enc = r.encode_row(tok, {"prompt": prompt, "completion": completion}, 64)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    cases[completion] = {
        "supervised": tok.decode(supervised(enc)),
        "eos": supervised(enc)[-1] == tok.eos_token_id,
        "promptIdsAsGenerated": enc["input_ids"][:len(prompt_ids)] == prompt_ids,
        "maskedIsPrompt": enc["labels"][:len(prompt_ids)] == [-100] * len(prompt_ids),
    }
print(json.dumps(cases))
`));
  // The joint encoding merged the space into "Ġeight": the old length-based
  // mask hid the whole answer and supervised only EOS.
  assert.deepEqual(out.eight, { supervised: 'eight</s>', eos: true, promptIdsAsGenerated: true, maskedIsPrompt: true });
  assert.deepEqual(out[' eight'], { supervised: ' eight</s>', eos: true, promptIdsAsGenerated: true, maskedIsPrompt: true });
});

test('a finished checkpoint is checked before replacing the published weights', (t) => {
  const out = runPython(`
import importlib.util, tempfile
from pathlib import Path
if not all(importlib.util.find_spec(m) for m in ("torch", "safetensors")):
    print("missing torch or safetensors")
    sys.exit(0)
import torch
from safetensors.torch import save_file
r.peak_rss_mb = lambda: 0  # no Unix resource module needed for this check
with tempfile.TemporaryDirectory() as d:
    checkpoint = Path(d) / "checkpoint-2"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text('{"global_step":2}')
    (checkpoint / "tmf_tokens.json").write_text('{"input":8,"supervised":4}')
    spec = {"outDir": d, "resumeFrom": str(checkpoint), "budget": {"maxSteps": 2}}
    published = Path(d) / "adapter"
    published.mkdir()
    marker = published / "previous"
    marker.write_text("keep")
    save_file({"a": torch.ones(2)}, checkpoint / "model-00001-of-00002.safetensors")
    last = checkpoint / "model-00002-of-00002.safetensors"
    for value in (float("nan"), float("inf")):
        save_file({"b": torch.tensor([value])}, last)
        r.op_train(spec)
        assert marker.exists()
    save_file({"b": torch.ones(1)}, last)
    torch.save({"lora": torch.tensor([float("-inf")])}, checkpoint / "adapter_model.bin")
    r.op_train(spec)
    assert marker.exists()
    (checkpoint / "adapter_model.bin").unlink()
    r.op_train(spec)
    assert (published / last.name).read_bytes() == last.read_bytes()
`);
  if (out.trim() === 'missing torch or safetensors') return t.skip(out.trim());
  const lines = out.split('\n').filter((line) => line.startsWith('__TMF_RESULT__'));
  assert.equal(lines.length, 4);
  for (const stdout of lines.slice(0, 3)) {
    assert.throws(() => parseResult({ stdout }, 'train'), { code: 'BACKEND_NONFINITE' });
  }
  assert.equal(parseResult({ stdout: lines[3] }, 'train').metrics.stopReason, 'already_complete');
});

test('the runner emits strict JSON: non-finite values become null and are listed', () => {
  // Pure json/math: runs in any Python 3.
  const out = runPython(`r.emit({"op": "train", "metrics": {"finalLoss": float("nan"), "parameterL2Delta": float("inf"), "steps": 2},
    "history": [{"step": 1, "loss": 1.5}, {"step": 2, "loss": float("-inf")}]})`);
  const line = out.split('\n').find((l) => l.startsWith('__TMF_RESULT__'));
  const payload = JSON.parse(line.slice('__TMF_RESULT__'.length));
  assert.equal(payload.metrics.finalLoss, null);
  assert.equal(payload.metrics.parameterL2Delta, null);
  assert.equal(payload.history[1].loss, null);
  assert.deepEqual(payload.nonFinite, ['metrics.finalLoss', 'metrics.parameterL2Delta', 'history[1].loss']);
  assert.throws(() => parseResult({ stdout: out, stderr: '' }, 'train'),
    (err) => err.code === 'BACKEND_NONFINITE' && /training diverged/.test(err.message));
});

test('an unparsable or missing hf-peft result line is a coded backend failure', () => {
  for (const stdout of ['__TMF_RESULT__ {"loss": NaN}\n', '__TMF_RESULT__ [1]\n', 'noise only\n']) {
    assert.throws(() => parseResult({ stdout, stderr: 'tail' }, 'evaluate'), (err) => err.code === 'BACKEND_BAD_RESULT', stdout);
  }
  assert.deepEqual(parseResult({ stdout: 'x\n__TMF_RESULT__ {"op": "evaluate", "loss": 1}\n' }, 'evaluate'), { op: 'evaluate', loss: 1 });
});
