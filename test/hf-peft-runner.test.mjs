// Unit tests of the hf-peft Python runner's helpers, run in the configured
// interpreter (TMF_PYTHON). Tests that need the training stack build local
// fixtures and skip with a concrete reason when it is unavailable.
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

test('extension rates use each new schedule at the restored step without advancing it', () => {
  runPython(`
from types import SimpleNamespace
groups = [{"lr": 0.0}, {"lr": 0.05}]
scheduler = SimpleNamespace(optimizer=SimpleNamespace(param_groups=groups),
    base_lrs=[0.9, 0.2], lr_lambdas=[lambda step: (3 - step) / 3, lambda step: step / 4],
    _last_lr=[0.0, 0.05], last_epoch=2, _step_count=3)
r.align_extension_lr(SimpleNamespace(scheduler=scheduler), 2)
assert [g["lr"] for g in groups] == scheduler._last_lr == [0.3, 0.1]
assert scheduler.last_epoch == 2 and scheduler._step_count == 3
for step in (1, 3):
    try:
        r.align_extension_lr(scheduler, step)
    except r.InvalidCheckpoint:
        pass
    else:
        raise AssertionError("accepted a misaligned scheduler")
assert [g["lr"] for g in groups] == [0.3, 0.1]
`);
});

test('one extra step updates LoRA and full weights and charges just that step', { skip }, () => {
  runPython(`
import os, runpy, tempfile
from pathlib import Path
from torch.optim.optimizer import register_optimizer_step_pre_hook
os.environ["TMF_DEVICE"] = "cpu"
fixture = runpy.run_path("scripts/make-tiny-hf-fixture.py")
r.peak_rss_mb = lambda: 0  # no Unix resource module needed for this check
results = []
r.emit = results.append
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    model = root / "tiny"
    model.mkdir()
    _, size = fixture["build_tokenizer"](str(model))
    fixture["build_model"](str(model), size)
    data = root / "data.jsonl"
    fixture["build_data"](str(data))
    for mode, weight in (("lora", "adapter_model.safetensors"), ("full-finetune", "model.safetensors")):
        run = root / mode
        spec = dict(modelId=str(model), examplesFile=str(data), mode=mode, batchSize=1, lr=0.001,
                    outDir=str(run), budget=dict(maxSteps=2, checkpointEvery=1))
        r.op_train(spec)
        first = results.pop()
        original = (Path(first["adapterDir"]) / weight).read_bytes()
        extended = run / "extended"
        # Measure the rate actually used. Some Trainer versions log the
        # following step's rate after advancing the scheduler.
        rates = []
        hook = register_optimizer_step_pre_hook(lambda opt, *_: rates.append(opt.param_groups[0]["lr"]))
        try:
            r.op_train(dict(spec, resumeFrom=str(run / "checkpoint-2"), outDir=str(extended),
                            budget=dict(maxSteps=3, checkpointEvery=1)))
        finally:
            hook.remove()
        result = results.pop()
        m = result["metrics"]
        assert (m["startStep"], m["steps"], m["totalSteps"]) == (2, 1, 3)
        assert m["tokensSeen"] == 5 and m["runTokensSeen"] == 15
        assert m["parameterL2Delta"] > 0 and (Path(result["adapterDir"]) / weight).read_bytes() != original
        assert (Path(first["adapterDir"]) / weight).read_bytes() == original
        assert len(rates) == 1 and abs(rates[0] - spec["lr"] / 3) < 1e-10, rates
`);
});

test('missing shards, invalid indexes and bad progress fail before loading the model', () => {
  // Structural checks also run in CI without torch.
  const out = runPython(`
import tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as d:
    checkpoint = Path(d) / "checkpoint-2"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "trainer_state.json").write_text('{"global_step":2}')
    tokens = checkpoint / "tmf_tokens.json"
    tokens.write_text('{"input":8,"supervised":4}')
    marker = Path(d) / "adapter" / "keep"
    marker.parent.mkdir()
    marker.write_text("original")
    first, last = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    (checkpoint / first).touch()
    index = checkpoint / "model.safetensors.index.json"
    for steps in (2, 4):
        spec = {"mode": "full-finetune", "outDir": d, "resumeFrom": str(checkpoint), "budget": {"maxSteps": steps}}
        index.unlink(missing_ok=True)
        r.op_train(spec)
        for mapping in ({}, {"a": first, "b": last}, {"a": "../outside.safetensors"}, {"a": first}):
            index.write_text(json.dumps({"weight_map": mapping}))
            r.op_train(spec)
        index.write_text("{")
        r.op_train(spec)
    tokens.write_text('{"input":8,"supervised":4,"globalStep":1}')
    r.op_train(spec)
    assert marker.read_text() == "original"
    assert not (Path(d) / "train-progress.json").exists()
`);
  const lines = out.trim().split('\n');
  assert.equal(lines.length, 13);
  for (const stdout of lines) assert.throws(() => parseResult({ stdout }, 'train'), { code: 'BACKEND_BAD_CHECKPOINT' });
  assert.match(lines[2], /missing shard/);
  assert.match(lines[4], /incomplete shard sequence/);
  assert.match(lines.at(-1), /checkpoint step/);
});

test('failed save, rename and non-finite metrics leave the previous generation intact', () => {
  const out = runPython(`
import tempfile
from unittest.mock import patch
from pathlib import Path
with tempfile.TemporaryDirectory() as d:
    original = Path(d) / "adapter"
    original.mkdir()
    (original / "keep").write_text("original")
    spec = {"outDir": d}
    def partial(stage):
        (stage / "partial").write_text("incomplete")
        raise OSError("disk full")
    def complete(stage):
        (stage / "weights").write_text("complete")
    for write in (partial, complete):
        with patch.object(r, "validate_weights"), patch.object(r.os, "rename", side_effect=OSError("rename failed")):
            try:
                r.publish_training_result(spec, {}, write)
            except OSError as exc:
                assert str(exc) == ("disk full" if write == partial else "rename failed")
            else:
                raise AssertionError("publication unexpectedly succeeded")
    r.publish_training_result(spec, {"metrics": {"finalLoss": float("nan")}}, partial)
    assert list(Path(d).iterdir()) == [original]
    assert (original / "keep").read_text() == "original"
`);
  assert.throws(() => parseResult({ stdout: out }, 'train'), { code: 'BACKEND_NONFINITE' });
});

test('finished and continuing checkpoints validate all tensors and preserve existing outputs', (t) => {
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
    spec = {"mode": "full-finetune", "outDir": d, "resumeFrom": str(checkpoint), "budget": {"maxSteps": 2}}
    (checkpoint / "config.json").write_text("{}")
    published = Path(d) / "adapter"
    published.mkdir()
    marker = published / "previous"
    marker.write_text("keep")
    save_file({"a": torch.ones(2)}, checkpoint / "model-00001-of-00002.safetensors")
    last = checkpoint / "model-00002-of-00002.safetensors"
    index = checkpoint / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": last.name}}))
    for value in (float("nan"), float("inf")):
        save_file({"b": torch.tensor([value])}, last)
        r.op_train(spec)
        r.op_train({**spec, "budget": {"maxSteps": 4}})
        assert marker.exists()
        assert not (Path(d) / "train-progress.json").exists()
    save_file({"wrong": torch.ones(1)}, last)
    r.op_train(spec)
    last.write_bytes(b"torn")
    r.op_train(spec)
    save_file({"b": torch.ones(1)}, last)
    r.op_train({**spec, "budget": {"maxSteps": 4}})  # no optimizer
    binary = Path(d) / "checkpoint-1"
    binary.mkdir()
    (binary / "adapter_config.json").write_text("{}")
    (binary / "trainer_state.json").write_text('{"global_step":1}')
    (binary / "tmf_tokens.json").write_text('{"input":4,"supervised":2}')
    (binary / "adapter_model.bin").write_bytes(b"")
    r.op_train({**spec, "mode": "lora", "resumeFrom": str(binary)})
    torch.save({"lora": torch.tensor([float("-inf")])}, binary / "adapter_model.bin")
    r.op_train({**spec, "mode": "lora", "resumeFrom": str(binary)})
    import contextlib, io
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        r.op_train(spec)
    print(output.getvalue().strip())
    saved = Path(json.loads(output.getvalue().split(" ", 1)[1])["adapterDir"])
    assert saved != published and marker.read_text() == "keep"
    assert (saved / last.name).read_bytes() == last.read_bytes()
`);
  if (out.trim() === 'missing torch or safetensors') return t.skip(out.trim());
  const lines = out.split('\n').filter((line) => line.startsWith('__TMF_RESULT__'));
  assert.equal(lines.length, 10);
  for (const stdout of [...lines.slice(0, 4), lines[8]]) {
    assert.throws(() => parseResult({ stdout }, 'train'), { code: 'BACKEND_NONFINITE' });
  }
  for (const stdout of lines.slice(4, 8)) {
    assert.throws(() => parseResult({ stdout }, 'train'), { code: 'BACKEND_BAD_CHECKPOINT' });
  }
  assert.equal(parseResult({ stdout: lines[9] }, 'train').metrics.stopReason, 'already_complete');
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
