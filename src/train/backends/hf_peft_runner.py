#!/usr/bin/env python3
"""Real local execution runner for the hf-peft backend.

This file is the backend's only execution path. It is a checked-in program
rather than a string rendered at call time so that what runs is what can be
reviewed. It is driven by a JSON spec file and prints exactly one result line
prefixed with ``__TMF_RESULT__``; everything else on stdout/stderr is framework
noise that the Node side keeps as a log artifact.

Operations: ``train``, ``evaluate``, ``generate``.

Resource bounds are applied in-process before any framework import does real
work: address-space (RLIMIT_AS) and CPU-seconds (RLIMIT_CPU) are hard kernel
limits, so exceeding them terminates this process rather than relying on the
caller noticing. Thread count is pinned so CPU use stays bounded. The step and
wall-clock budgets are enforced by a Trainer callback, which is cooperative by
construction and is reported as such.
"""

import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import sys
import tempfile
import time
import uuid

RESULT_PREFIX = "__TMF_RESULT__"


def finite_json(value, where, found):
    """Replace NaN/Infinity by None, recording where each one was."""
    if isinstance(value, float) and not math.isfinite(value):
        found.append(where or "$")
        return None
    if isinstance(value, dict):
        return {k: finite_json(v, f"{where}.{k}" if where else str(k), found) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v, f"{where}[{i}]", found) for i, v in enumerate(value)]
    return value


def emit(payload):
    # json.dumps writes NaN/Infinity by default, which is not JSON: Node's
    # JSON.parse rejected the whole result line. A diverged run is reported
    # in strict JSON instead, its non-finite values as null and their paths in
    # "nonFinite", which the Node side turns into BACKEND_NONFINITE.
    found = []
    clean = finite_json(payload, "", found)
    if found:
        clean["nonFinite"] = found
    sys.stdout.write(RESULT_PREFIX + " " + json.dumps(clean, allow_nan=False) + "\n")
    sys.stdout.flush()


def write_json_atomic(target, payload):
    temporary = f"{target}.tmp-{os.getpid()}-{time.time_ns()}"
    with open(temporary, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temporary, target)


def write_training_progress(out_dir, step, max_steps, checkpoint_step=0, attempt_id=None, tokens=None):
    """Publish small, atomic progress independent of buffered trainer stdout.

    `attemptTokensSeen` is the input-token count of optimizer steps this
    attempt has applied. The job charges it when the attempt does not finish
    (cancel, kill, budget stop), so cancel+resume cannot reset the budget.
    """
    payload = {
        "format": "tmf-train-progress-v1",
        "attemptId": attempt_id,
        "step": int(step),
        "maxSteps": int(max_steps),
        "checkpointStep": int(checkpoint_step),
        "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if tokens is not None:
        payload["attemptTokensSeen"] = int(tokens["input"])
        payload["attemptSupervisedTokensSeen"] = int(tokens["supervised"])
    write_json_atomic(os.path.join(out_dir, "train-progress.json"), payload)


# Cumulative committed tokens are stored next to each Trainer checkpoint, so a
# resumed run checks its per-run token cap against everything the weights in
# that checkpoint were trained on, not just this attempt.
CHECKPOINT_TOKENS_FILE = "tmf_tokens.json"


class InvalidCheckpoint(ValueError):
    """An incomplete or inconsistent on-disk checkpoint."""


class NonFiniteWeight(ValueError):
    """A diverged model, distinct from an incomplete checkpoint."""


def checkpoint_json(file):
    if file.is_symlink():
        raise InvalidCheckpoint(f"unexpected link for {file.name}")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidCheckpoint(f"cannot read {file.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidCheckpoint(f"expected a JSON object in {file.name}")
    return data


def checkpoint_progress(directory, max_steps):
    state = checkpoint_json(directory / "trainer_state.json")
    tokens = checkpoint_json(directory / CHECKPOINT_TOKENS_FILE)
    step = state.get("global_step")
    if (type(step) is not int or not 0 <= step <= max_steps or directory.name != f"checkpoint-{step}"
            or type(tokens.get("globalStep", step)) is not int or tokens.get("globalStep", step) != step):
        raise InvalidCheckpoint("checkpoint step does not match its directory, budget or token record")
    if (any(type(tokens.get(k)) is not int for k in ("input", "supervised"))
            or not 0 <= tokens["supervised"] <= tokens["input"]):
        raise InvalidCheckpoint("invalid cumulative checkpoint token counts")
    original_steps = state.get("max_steps", max_steps)
    if type(original_steps) is not int or (original_steps != max_steps and original_steps != step):
        raise InvalidCheckpoint("only a finished checkpoint can change its step budget")
    return step, tokens, original_steps < max_steps


def align_extension_lr(scheduler, step):
    """Use the new schedule at the next optimizer update without taking a step."""
    # Trainer constructs the new schedule, then restores the old optimizer's
    # terminal rates and scheduler cache. HF step schedules use LambdaLR.
    # Metric-driven schedulers have no step function and retain their state.
    scheduler = getattr(scheduler, "scheduler", scheduler)
    functions = getattr(scheduler, "lr_lambdas", None)
    if functions is None:
        return
    groups = scheduler.optimizer.param_groups
    if (scheduler.last_epoch != step or len(functions) != len(groups)
            or len(scheduler.base_lrs) != len(groups)):
        raise InvalidCheckpoint("scheduler does not match the completed optimizer steps")
    rates = [base * fn(step) for base, fn in zip(scheduler.base_lrs, functions)]
    if not all(math.isfinite(rate) and rate >= 0 for rate in rates):
        raise InvalidCheckpoint("invalid learning rate in extended schedule")
    for group, rate in zip(groups, rates):
        group["lr"] = rate
    scheduler._last_lr = rates


# Trainer bookkeeping inside a checkpoint, as opposed to the model/adapter
# save_pretrained output. Reusing a finished checkpoint copies everything else.
TRAINER_STATE_FILES = {
    "optimizer.pt", "scheduler.pt", "scaler.pt", "trainer_state.json", "training_args.bin", CHECKPOINT_TOKENS_FILE,
}


def validate_training_state(directory):
    for name in ("optimizer.pt", "scheduler.pt"):
        file = directory / name
        if file.is_symlink() or not file.is_file() or file.stat().st_size == 0:
            raise InvalidCheckpoint(f"missing or empty {name} for continued training")


def weight_files(directory, mode):
    """A single weight file or one index whose weight_map covers every shard."""
    adapter = mode == "lora"
    checkpoint_json(directory / ("adapter_config.json" if adapter else "config.json"))
    singles = ("adapter_model.safetensors", "adapter_model.bin") if adapter else ("model.safetensors", "pytorch_model.bin")
    files = {p.name for p in directory.iterdir() if p.name not in TRAINER_STATE_FILES}
    weights = {n for n in files if n.endswith((".safetensors", ".bin"))}
    indexes = {n for n in files if n.endswith((".safetensors.index.json", ".bin.index.json"))}
    if not indexes:
        if len(weights) != 1 or not weights.issubset(singles):
            raise InvalidCheckpoint("missing or ambiguous weights or missing shard index")
        return {next(iter(weights)): None}
    if len(indexes) != 1 or not indexes.issubset({n + ".index.json" for n in singles}):
        raise InvalidCheckpoint("unexpected weight index")
    index = indexes.pop()
    mapping = checkpoint_json(directory / index).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise InvalidCheckpoint(f"missing weight_map in {index}")
    expected = {}
    suffix = ".safetensors" if index.endswith(".safetensors.index.json") else ".bin"
    for key, name in mapping.items():
        # Only open actual directory entries, never paths supplied by the index.
        if not key or not isinstance(name, str) or name not in weights or not name.endswith(suffix):
            raise InvalidCheckpoint(f"invalid or missing shard {name!r} in {index}")
        expected.setdefault(name, set()).add(key)
    if weights != expected.keys():
        raise InvalidCheckpoint(f"unindexed weights alongside {index}")
    # A truncated map can omit both a shard and all its keys. Standard HF
    # filenames provide an independent count even in that case.
    numbers = [re.search(r"-(\d+)-of-(\d+)\.", name) for name in weights]
    if any(numbers) and ({(int(m[1]), int(m[2])) for m in numbers if m}
                         != {(i, len(weights)) for i in range(1, len(weights) + 1)}):
        raise InvalidCheckpoint(f"incomplete shard sequence in {index}")
    return expected


def validate_weights(directory, mode):
    """Validate structure and tensor contents before loading or publishing."""
    files = weight_files(directory, mode)
    import torch
    from safetensors import safe_open, SafetensorError

    def check(keys, get_tensor):
        if not keys or (expected is not None and set(keys) != expected):
            raise InvalidCheckpoint(f"unexpected or missing tensor keys in {name}")
        for key in keys:
            tensor = get_tensor(key)
            if not torch.is_tensor(tensor):
                raise InvalidCheckpoint(f"invalid tensor {name}:{key}")
            # Bound temporary masks even for large embedding matrices.
            for chunk in tensor.reshape(-1).split(1024 * 1024):
                if not torch.isfinite(chunk).all().item():
                    raise NonFiniteWeight(f"{name}:{key}")

    for name, expected in files.items():
        file = directory / name
        if not file.is_file() or file.is_symlink():
            raise InvalidCheckpoint(f"invalid weight file {name}")
        if name.endswith(".safetensors"):
            try:
                with safe_open(file, framework="pt", device="cpu") as tensors:
                    check(tensors.keys(), tensors.get_tensor)
            except SafetensorError as exc:
                raise InvalidCheckpoint(f"cannot read {name}: {exc}") from exc
        else:
            try:
                tensors = torch.load(file, map_location="cpu", weights_only=True)
            except (OSError, EOFError, ValueError, RuntimeError, IndexError, pickle.UnpicklingError) as exc:
                raise InvalidCheckpoint(f"cannot read {name}: {exc}") from exc
            if not isinstance(tensors, dict):
                raise InvalidCheckpoint(f"invalid weight dictionary in {name}")
            check(tensors.keys(), tensors.__getitem__)
            del tensors


def publish_training_result(spec, payload, write_weights):
    """Only expose complete generations. Older handles keep their own bytes."""
    found = []
    finite_json(payload, "", found)
    if found:
        emit(payload)
        return
    root = Path(spec["outDir"])
    with tempfile.TemporaryDirectory(dir=root, prefix=".tmf-save-") as scratch:
        stage = Path(scratch) / "weights"
        stage.mkdir()
        write_weights(stage)
        validate_weights(stage, spec.get("mode", "lora"))
        target = root / "adapter"
        if os.path.lexists(target):
            target = root / f"adapter-{uuid.uuid4().hex}"
        os.rename(stage, target)
    emit({**payload, "adapterDir": str(target)})


def reuse_finished_checkpoint(spec, checkpoint_dir, global_step, max_steps, tokens):
    """A run whose newest checkpoint already reached maxSteps is complete.

    Re-entering trainer.train() would run one more step past maxSteps (and
    charge its tokens), so the checkpoint's weights are published as the
    adapter directory instead, with no training in this attempt.
    """
    out_dir = spec["outDir"]
    def copy_weights(stage):
        for source in checkpoint_dir.iterdir():
            if (source.name in TRAINER_STATE_FILES or source.name.startswith("rng_state")
                    or source.is_symlink() or not source.is_file()):
                continue
            shutil.copy2(source, stage / source.name)

    write_training_progress(out_dir, global_step, max_steps, global_step, spec.get("attemptId"), {"input": 0, "supervised": 0})
    checkpoints = sorted(
        os.path.join(out_dir, d) for d in os.listdir(out_dir) if d.startswith("checkpoint-")
    )
    metrics = {
        "backend": "hf-peft",
        "device": None,
        "peakCudaAllocatedMb": None,
        "mode": spec.get("mode", "lora"),
        "resumedFrom": str(checkpoint_dir),
        "steps": 0,
        "startStep": global_step,
        "totalSteps": global_step,
        "firstLoss": None,
        "finalLoss": None,
        "bestLoss": None,
        "trainLossMean": None,
        "trainableParams": None,
        "parameterL2Delta": 0.0,
        "tokensSeen": 0,
        "supervisedTokensSeen": 0,
        "runTokensSeen": tokens["input"],
        "skippedNoSupervisedTokens": 0,
        "datasetTokens": None,
        "wallClockSeconds": 0.0,
        "peakRssMb": peak_rss_mb(),
        "stepBudget": int(max_steps),
        "stopReason": "already_complete",
        "unsupportedTrainerArgs": [],
    }
    publish_training_result(spec, {
        "op": "train",
        "metrics": metrics,
        "history": [],
        "checkpoints": checkpoints,
        "limits": spec.get("_appliedLimits"),
    }, copy_weights)


def apply_limits(spec):
    # Only worker execution needs Unix resource limits. Keep the JSON and
    # tokenization helpers importable on platforms without this module.
    import resource

    applied = {}
    mem_mb = spec.get("maxMemoryMb")
    if mem_mb:
        nbytes = int(mem_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (nbytes, nbytes))
        applied["maxMemoryMb"] = int(mem_mb)
    cpu_s = spec.get("maxCpuSeconds")
    if cpu_s:
        resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_s), int(cpu_s)))
        applied["maxCpuSeconds"] = int(cpu_s)
    threads = int(spec.get("threads", 1) or 1)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TOKENIZERS_PARALLELISM"):
        os.environ.setdefault(var, "1" if var == "TOKENIZERS_PARALLELISM" else str(threads))
    applied["threads"] = threads
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    applied["offline"] = True
    return applied


def peak_rss_mb():
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)


def selected_device(torch):
    requested = os.environ.get("TMF_DEVICE", "cpu")
    if requested not in ("cpu", "cuda"):
        raise ValueError(f"unsupported TMF_DEVICE={requested!r}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("TMF_DEVICE=cuda requested but CUDA is unavailable")
    fraction = os.environ.get("TMF_CUDA_MEMORY_FRACTION")
    if fraction is not None:
        if requested != "cuda" or not (0 < float(fraction) <= 1):
            raise ValueError("TMF_CUDA_MEMORY_FRACTION requires CUDA and a value in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    return torch.device(requested)


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def encode_row(tok, row, max_len):
    if row.get("prompt") is None:
        # A plain document trains on every position, as in the builtin backend.
        ids = tok(row.get("text") or "", add_special_tokens=False)["input_ids"]
        if tok.eos_token_id is not None and len(ids) < max_len:
            ids.append(tok.eos_token_id)
        ids = ids[:max_len]
        return {"input_ids": ids, "labels": list(ids), "attention_mask": [1] * len(ids)}
    prompt_ids, completion_ids = split_prompt_completion(tok, row["prompt"], row.get("completion") or "")
    full_ids = prompt_ids + completion_ids
    # A supervised completion needs an end target. Without EOS the model is
    # trained to emit the answer prefix but never to stop, while greedy exact
    # match expects the whole completion and marks every overlong answer wrong.
    if row.get("completion") and tok.eos_token_id is not None and len(full_ids) < max_len:
        full_ids.append(tok.eos_token_id)
    full_ids = full_ids[:max_len]
    masked = min(len(prompt_ids), len(full_ids))
    labels = [-100] * masked + full_ids[masked:]
    return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}


def split_prompt_completion(tok, prompt, completion):
    """Token ids of the prompt and of the completion, as trained and scored.

    The prompt is always encoded on its own, exactly as generation encodes it
    (tok(prompt) in op_generate, op_generate_batch and op_evaluate_bundle), so
    training, loss evaluation and generation condition on the same prompt ids.

    Masking len(tok(prompt)) positions of tok(prompt + completion) is wrong
    whenever the two encodings disagree at the boundary: with a byte-level BPE
    a prompt ending in a space ("Answer: " + "eight") encodes jointly as
    "Answer:" "Ġeight", so that mask swallowed the completion's first token and
    only EOS was supervised. Masking by character offsets instead would
    supervise "Ġeight" after "Answer:", a prefix generation never feeds (it
    feeds "Answer:" "Ġ"). So when the joint encoding does not start with the
    prompt's own ids, the completion is encoded separately and concatenated:
    every completion token is supervised, after exactly the prompt ids that
    generation uses. When the joint encoding does start with them (the common
    case, e.g. a completion with its own leading space) it is kept, so a
    tokenizer that adds a word-start marker to a lone string cannot change it.
    """
    prompt_ids = list(tok(prompt, add_special_tokens=False)["input_ids"])
    full_ids = list(tok(prompt + completion, add_special_tokens=False)["input_ids"])
    if full_ids[:len(prompt_ids)] == prompt_ids:
        return prompt_ids, full_ids[len(prompt_ids):]
    completion_ids = tok(completion, add_special_tokens=False)["input_ids"] if completion else []
    return prompt_ids, list(completion_ids)


def lora_alpha(value):
    value = float(value)
    return int(value) if value.is_integer() else value


def build_model(spec, torch, want_training):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = spec["modelId"]
    hf = spec.get("hf") or {}
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    load_kwargs = {"local_files_only": True}
    if hf.get("loadIn4Bit"):
        from transformers import BitsAndBytesConfig

        if os.environ.get("TMF_DEVICE", "cpu") != "cuda":
            raise ValueError("4-bit model execution requires TMF_DEVICE=cuda")
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=hf.get("quantType", "nf4"),
            bnb_4bit_use_double_quant=bool(hf.get("doubleQuant", True)),
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["device_map"] = {"": 0}
    if hf.get("dtype") == "bfloat16":
        load_kwargs["dtype"] = torch.bfloat16
    adapter = spec.get("adapterDir")
    # A full-finetune run saves a complete model (config.json, no
    # adapter_config.json) where a LoRA run saves an adapter. Load the tuned
    # weights directly instead of treating them as a PEFT adapter, which
    # failed every evaluation of a full-finetune job.
    full_model_dir = bool(
        adapter
        and os.path.isfile(os.path.join(adapter, "config.json"))
        and not os.path.isfile(os.path.join(adapter, "adapter_config.json"))
    )
    model = AutoModelForCausalLM.from_pretrained(adapter if full_model_dir else model_id, **load_kwargs)
    if want_training and hf.get("loadIn4Bit"):
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(hf.get("gradientCheckpointing", False))
        )
    mode = spec.get("mode", "lora")
    peft_info = {"mode": mode, "adapterLoaded": full_model_dir}
    if full_model_dir:
        if want_training and mode == "lora":
            # Training it as-is would silently become a full finetune while
            # the metrics say lora; start a LoRA run from the base instead.
            raise ValueError(
                f"{adapter} holds a full model, not a LoRA adapter; "
                "LoRA training starts from the base model (adapterDir null)"
            )
    elif adapter and os.path.isdir(adapter):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=want_training)
        peft_info["adapterLoaded"] = True
    elif want_training and mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora = spec.get("lora") or {}
        model = get_peft_model(
            model,
            LoraConfig(
                r=int(lora.get("rank", 8)),
                # Fractional alphas are allowed (campaigns may propose them);
                # int() truncated 0.5 to 0, i.e. a zero LoRA scaling.
                lora_alpha=lora_alpha(lora.get("alpha", 16)),
                lora_dropout=float(lora.get("dropout", 0.0)),
                target_modules=lora.get("targets") or ["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    model.config.use_cache = False if want_training else True
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = not want_training
    return tok, model, peft_info


def place_model(model, device, spec):
    # transformers/bitsandbytes dispatches 4-bit modules during loading and
    # deliberately rejects a later .to() on quantized modules.
    if not (spec.get("hf") or {}).get("loadIn4Bit"):
        model.to(device)


def model_inputs(model, ids):
    import torch

    inputs = {"input_ids": ids}
    if getattr(model.config, "model_type", None) == "gemma4":
        inputs["mm_token_type_ids"] = torch.zeros_like(ids)
    return inputs


def trainable_snapshot(model, torch):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def l2_delta(before, after, torch):
    total = 0.0
    for name, tensor in before.items():
        if name in after:
            total += float(torch.sum((after[name] - tensor) ** 2))
    return math.sqrt(total)


def op_train(spec):
    try:
        train_or_resume(spec)
    except NonFiniteWeight as exc:
        emit({"op": "train", "nonFinite": [f"checkpoint.{exc}"]})
    except InvalidCheckpoint as exc:
        emit({"op": "train", "checkpointError": str(exc)})


def train_or_resume(spec):
    budget = spec.get("budget") or {}
    max_steps = int(budget.get("maxSteps", 20))
    resume = spec.get("resumeFrom")
    checkpoint_step = 0
    extending = False
    prior_tokens = {"input": 0, "supervised": 0}
    if resume:
        directory = Path(resume)
        checkpoint_step, prior_tokens, extending = checkpoint_progress(directory, max_steps)
        # Validate before Trainer can load weights or consume the next batch.
        validate_weights(directory, spec.get("mode", "lora"))
        if checkpoint_step == max_steps:
            reuse_finished_checkpoint(spec, directory, checkpoint_step, max_steps, prior_tokens)
            return
        validate_training_state(directory)

    import torch
    from datasets import Dataset
    from transformers import (
        DataCollatorForSeq2Seq,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    device = selected_device(torch)
    hf = spec.get("hf") or {}
    torch.set_num_threads(int(spec.get("threads", 1) or 1))
    torch.manual_seed(int(spec.get("seed", 1)))
    started = time.time()
    tok, model, peft_info = build_model(spec, torch, want_training=True)
    rows = load_rows(spec["examplesFile"])
    if not rows:
        raise ValueError("training needs at least one example")
    max_len = int(spec.get("maxSeqLen", 128))
    encoded = [encode_row(tok, r, max_len) for r in rows]
    # A prompt that fills max_len leaves no supervised label. Such a row would
    # still spend tokens and move AdamW momentum while logging loss 0, so it is
    # skipped and counted, as dataset.mjs does for the builtin backend.
    supervised_rows = [e for e in encoded if any(label != -100 for label in e["labels"])]
    skipped_no_label = len(encoded) - len(supervised_rows)
    if not supervised_rows:
        raise ValueError("no training example has a supervised token after truncation (prompt fills maxSeqLen)")
    ds = Dataset.from_list(supervised_rows)

    max_seconds = budget.get("maxSeconds")
    stop_state = {"reason": None}

    out_dir = spec["outDir"]
    os.makedirs(out_dir, exist_ok=True)
    start_step = checkpoint_step
    attempt_id = spec.get("attemptId")
    hard_max_seconds = budget.get("hardMaxSeconds")
    # Absolute deadline set by Node before this process started, so the
    # interpreter start and imports count against the job's wall clock.
    hard_deadline = budget.get("hardDeadlineAt")

    class BudgetCallback(TrainerCallback):
        """Cooperative stop: checked between steps, never mid-kernel."""

        def on_train_begin(self, args, state, control, **kwargs):
            if extending:
                align_extension_lr(kwargs["lr_scheduler"], start_step)
            # Runs after a resumed checkpoint's weights are loaded, so the
            # displacement measures this attempt only.
            snapshots["before"] = trainable_snapshot(model, torch)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            # Micro-batches of a completed optimizer step are now in the weights.
            token_counts["input"] += token_counts["pendingInput"]
            token_counts["supervised"] += token_counts["pendingSupervised"]
            token_counts["pendingInput"] = token_counts["pendingSupervised"] = 0
            write_training_progress(out_dir, state.global_step, max_steps, checkpoint_step, attempt_id, token_counts)
            elapsed = time.time() - started
            past_deadline = (time.time() > float(hard_deadline)) if hard_deadline is not None else (
                hard_max_seconds is not None and elapsed > float(hard_max_seconds))
            if past_deadline:
                # The job's wall-clock budget is spent: stop at this step
                # boundary, keep the progress as a checkpoint, then fail.
                stop_state["reason"] = "hard_time_budget"
                control.should_training_stop = True
                if save_steps > 0:
                    control.should_save = True
            elif max_seconds and elapsed > float(max_seconds):
                stop_state["reason"] = "time_budget"
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kwargs):
            nonlocal checkpoint_step
            step = int(state.global_step)
            directory = Path(args.output_dir) / f"checkpoint-{step}"
            saved = checkpoint_json(directory / "trainer_state.json")
            if saved.get("global_step") != step or saved.get("max_steps") != max_steps:
                raise InvalidCheckpoint("saved trainer state does not match this step or schedule")
            validate_training_state(directory)
            validate_weights(directory, spec.get("mode", "lora"))
            # tmf_tokens.json is the commit marker, always written last.
            write_json_atomic(str(directory / CHECKPOINT_TOKENS_FILE), {
                "input": prior_tokens["input"] + token_counts["input"],
                "supervised": prior_tokens["supervised"] + token_counts["supervised"],
                "globalStep": step,
            })
            checkpoint_step = step
            write_training_progress(out_dir, state.global_step, max_steps, checkpoint_step, attempt_id, token_counts)
            return control

    save_steps = int(budget.get("checkpointEvery", 0) or 0)
    args_kwargs = dict(
        output_dir=out_dir,
        per_device_train_batch_size=int(spec.get("batchSize", 2)),
        learning_rate=float(spec.get("lr", 1e-3)),
        max_steps=int(budget.get("maxSteps", 20)),
        logging_steps=1,
        report_to=[],
        save_strategy="steps" if save_steps > 0 else "no",
        seed=int(spec.get("seed", 1)),
        use_cpu=device.type == "cpu",
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    if hf:
        args_kwargs.update(
            bf16=hf.get("dtype") == "bfloat16" and device.type == "cuda",
            gradient_checkpointing=bool(hf.get("gradientCheckpointing", False)),
            gradient_accumulation_steps=int(hf.get("gradientAccumulationSteps", 1)),
            lr_scheduler_type=hf.get("lrScheduler", "linear"),
            warmup_steps=int(hf.get("warmupSteps", 0)),
            optim=hf.get("optimizer", "adamw_torch"),
            max_grad_norm=float(hf.get("maxGradNorm", 1.0)),
        )
    # Generic hyper keys (the ones a campaign varies) map onto the trainer and,
    # when set, always take precedence over the backend-specific model.hf
    # options above: before this they were silently ignored, so "different"
    # candidates trained identically. Each override is reported.
    hyper_overrides = []
    if spec.get("weightDecay") is not None:
        args_kwargs["weight_decay"] = float(spec["weightDecay"])
    if spec.get("clipNorm") is not None:
        if "maxGradNorm" in hf:
            hyper_overrides.append("model.hf.maxGradNorm<-hyper.clipNorm")
        args_kwargs["max_grad_norm"] = float(spec["clipNorm"])
    if spec.get("warmupRatio") is not None:
        if "warmupSteps" in hf:
            hyper_overrides.append("model.hf.warmupSteps<-hyper.warmupRatio")
        # As whole steps: TrainingArguments dropped warmup_ratio in
        # transformers 5, and an integer warmup_steps works on every version.
        args_kwargs["warmup_steps"] = int(math.ceil(float(spec["warmupRatio"]) * int(budget.get("maxSteps", 20))))
    if spec.get("minLrRatio") is not None:
        if "lrScheduler" in hf:
            hyper_overrides.append("model.hf.lrScheduler<-hyper.minLrRatio")
        args_kwargs["lr_scheduler_type"] = "cosine_with_min_lr"
        args_kwargs["lr_scheduler_kwargs"] = {"min_lr_rate": float(spec["minLrRatio"])}
    if save_steps > 0:
        args_kwargs["save_steps"] = save_steps
    # TrainingArguments gains and drops keyword arguments between transformers
    # major versions. Filtering against the real signature keeps this runner
    # working on the installed version instead of pinning one, and the dropped
    # names are reported so a silently ignored budget is visible.
    import inspect

    supported = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = sorted(k for k in args_kwargs if k not in supported)
    args = TrainingArguments(**{k: v for k, v in args_kwargs.items() if k in supported})
    base_collator = DataCollatorForSeq2Seq(tok, model=model, padding=True, label_pad_token_id=-100)
    # Tokens are counted when a micro-batch is about to be trained, not when it
    # is collated: the data loader prefetches one batch ahead, so collation
    # counts would include a batch that never reaches the weights. "pending"
    # holds the micro-batches of the current optimizer step; they are committed
    # in on_step_end once that step has been applied.
    token_counts = {"input": 0, "supervised": 0, "pendingInput": 0, "pendingSupervised": 0}
    soft_cap = budget.get("maxTokens")
    hard_cap = budget.get("hardMaxTokens")

    def collator(features):
        batch = base_collator(features)
        if getattr(model.config, "model_type", None) == "gemma4":
            batch["mm_token_type_ids"] = torch.zeros_like(batch["input_ids"])
        return batch

    class TokenBudgetStop(Exception):
        """Raised before a micro-batch that would cross the soft token cap."""

    class BudgetedTrainer(Trainer):
        def _save_checkpoint(self, *args, **kwargs):
            # Replaying a step must never write into a torn checkpoint that
            # still has its old token marker or shards from a previous save.
            target = Path(out_dir) / f"checkpoint-{self.state.global_step}"
            if target.exists():
                target.rename(target.with_name(f"stale-{target.name}-{uuid.uuid4().hex}"))
            return super()._save_checkpoint(*args, **kwargs)

        def training_step(self, model, inputs, *args, **kwargs):
            batch_tokens = int(inputs["attention_mask"].sum())
            would_use = token_counts["input"] + token_counts["pendingInput"] + batch_tokens
            # The hard cap is the job's remaining budget, which already excludes
            # earlier attempts (the job charges them), so it bounds this attempt.
            if hard_cap is not None and would_use > int(hard_cap):
                raise RuntimeError("TMF_TRAIN_TOKEN_BUDGET_EXCEEDED: next batch would exceed the job token budget")
            # The soft cap bounds the run: tokens already in the resumed weights count.
            if soft_cap is not None and prior_tokens["input"] + would_use > int(soft_cap):
                raise TokenBudgetStop()
            token_counts["pendingInput"] += batch_tokens
            token_counts["pendingSupervised"] += int((inputs["labels"] != -100).sum())
            return super().training_step(model, inputs, *args, **kwargs)

    trainer = BudgetedTrainer(model=model, args=args, train_dataset=ds, data_collator=collator, callbacks=[BudgetCallback()])

    snapshots = {"before": None}
    result = None
    try:
        result = trainer.train(resume_from_checkpoint=resume if resume else None)
    except TokenBudgetStop:
        # The over-budget micro-batch was never forwarded and any partially
        # accumulated step was never applied, so the weights are exactly those
        # of the last completed step.
        stop_state["reason"] = "max_tokens"
    after = trainable_snapshot(model, torch)
    before = snapshots["before"] if snapshots["before"] is not None else after
    if stop_state["reason"] == "hard_time_budget":
        write_training_progress(out_dir, trainer.state.global_step, max_steps, checkpoint_step, attempt_id, token_counts)
        raise RuntimeError("TMF_TRAIN_TIME_BUDGET_EXCEEDED: the job wall-clock budget was spent during training")

    # log_history is restored from a resumed checkpoint; this attempt's work is
    # only what came after the step it resumed from.
    history = [
        {"step": int(e["step"]), "loss": float(e["loss"])}
        for e in trainer.state.log_history
        if "loss" in e and "step" in e and int(e["step"]) > start_step
    ]
    def save_weights(stage):
        model.save_pretrained(stage)
        tok.save_pretrained(stage)

    checkpoints = sorted(
        os.path.join(out_dir, d) for d in os.listdir(out_dir) if d.startswith("checkpoint-")
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    metrics = {
        "backend": "hf-peft",
        "device": device.type,
        "peakCudaAllocatedMb": round(torch.cuda.max_memory_allocated() / 1048576, 3) if device.type == "cuda" else None,
        "mode": peft_info["mode"],
        "resumedFrom": resume or None,
        "steps": int(trainer.state.global_step) - start_step,
        "startStep": start_step,
        "totalSteps": int(trainer.state.global_step),
        "firstLoss": history[0]["loss"] if history else None,
        "finalLoss": history[-1]["loss"] if history else None,
        "bestLoss": min((h["loss"] for h in history), default=None),
        "trainLossMean": float(result.training_loss) if result and result.training_loss is not None else None,
        "trainableParams": trainable,
        "parameterL2Delta": round(l2_delta(before, after, torch), 8),
        # Input tokens of micro-batches in optimizer steps applied during this
        # attempt (not whole-dataset size, not prefetched batches).
        "tokensSeen": token_counts["input"],
        "supervisedTokensSeen": token_counts["supervised"],
        # Tokens the returned weights were trained on across resumed attempts.
        "runTokensSeen": prior_tokens["input"] + token_counts["input"],
        "skippedNoSupervisedTokens": skipped_no_label,
        "datasetTokens": int(sum(len(r["input_ids"]) for r in ds)),
        "wallClockSeconds": round(time.time() - started, 3),
        "peakRssMb": peak_rss_mb(),
        "stepBudget": int(budget.get("maxSteps", 20)),
        "stopReason": stop_state["reason"] or "completed",
        "unsupportedTrainerArgs": dropped,
        "hyperOverrides": hyper_overrides,
    }
    publish_training_result(spec, {
        "op": "train",
        "metrics": metrics,
        "history": history,
        "checkpoints": checkpoints,
        "limits": spec.get("_appliedLimits"),
    }, save_weights)


def op_evaluate(spec):
    import torch

    device = selected_device(torch)
    torch.set_num_threads(int(spec.get("threads", 1) or 1))
    tok, model, peft_info = build_model(spec, torch, want_training=False)
    place_model(model, device, spec)
    model.eval()
    rows = load_rows(spec["examplesFile"])
    if not rows:
        raise ValueError("evaluation needs at least one example")
    max_len = int(spec.get("maxSeqLen", 128))
    total_loss = 0.0
    total_tokens = 0
    started = time.time()
    with torch.no_grad():
        for row in rows:
            enc = encode_row(tok, row, max_len)
            if len(enc["input_ids"]) < 2:
                continue
            ids = torch.tensor([enc["input_ids"]], device=device)
            labels = torch.tensor([enc["labels"]], device=device)
            out = model(**model_inputs(model, ids), labels=labels)
            # Count only supervised positions so the mean is token-weighted.
            counted = int((labels[:, 1:] != -100).sum())
            if counted == 0:
                continue
            total_loss += float(out.loss) * counted
            total_tokens += counted
    if total_tokens == 0:
        raise ValueError("no supervised tokens in evaluation set")
    loss = total_loss / total_tokens
    emit({
        "op": "evaluate",
        "loss": round(loss, 6),
        "perplexity": round(math.exp(min(loss, 50.0)), 6),
        "tokens": total_tokens,
        "examples": len(rows),
        "adapterLoaded": peft_info["adapterLoaded"],
        "device": device.type,
        "wallClockSeconds": round(time.time() - started, 3),
        "peakRssMb": peak_rss_mb(),
        "limits": spec.get("_appliedLimits"),
    })


def op_evaluate_bundle(spec):
    """Score holdout, generate, then score validation with one model load."""
    import torch

    started = time.time()
    device = selected_device(torch)
    torch.set_num_threads(int(spec.get("threads", 1) or 1))
    tok, model, peft_info = build_model(spec, torch, want_training=False)
    place_model(model, device, spec)
    model.eval()
    max_len = int(spec.get("maxSeqLen", 128))
    def score(path, required):
        rows = load_rows(path)
        if required and not rows:
            raise ValueError("evaluation needs at least one holdout example")
        if not rows:
            return None
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for row in rows:
                enc = encode_row(tok, row, max_len)
                if len(enc["input_ids"]) < 2:
                    continue
                ids = torch.tensor([enc["input_ids"]], device=device)
                labels = torch.tensor([enc["labels"]], device=device)
                out = model(**model_inputs(model, ids), labels=labels)
                counted = int((labels[:, 1:] != -100).sum())
                if counted == 0:
                    continue
                total_loss += float(out.loss) * counted
                total_tokens += counted
        if total_tokens == 0:
            raise ValueError("no supervised tokens in evaluation split")
        loss = total_loss / total_tokens
        return {"loss": round(loss, 6), "perplexity": round(math.exp(min(loss, 50.0)), 6),
                "tokens": total_tokens, "examples": len(rows)}

    holdout = score(spec["holdoutFile"], True)
    prompts = load_rows(spec["promptsFile"])
    if any(not isinstance(row.get("prompt"), str) for row in prompts):
        raise ValueError("evaluate_bundle prompts must be strings")
    texts = []
    with torch.no_grad():
        for row in prompts:
            torch.manual_seed(int(spec.get("seed", 1)))
            ids = tok(row["prompt"], return_tensors="pt", add_special_tokens=False).to(device)
            if getattr(model.config, "model_type", None) == "gemma4":
                ids["mm_token_type_ids"] = torch.zeros_like(ids["input_ids"])
            out = model.generate(
                **ids, max_new_tokens=int(spec.get("maxNewTokens", 16)),
                do_sample=False, temperature=None, pad_token_id=tok.pad_token_id,
            )
            new_ids = out[0][ids["input_ids"].shape[1]:]
            texts.append(tok.decode(new_ids, skip_special_tokens=True))
    validation = score(spec["validationFile"], False)
    emit({
        "op": "evaluate_bundle", "holdout": holdout, "validation": validation,
        "texts": texts, "adapterLoaded": peft_info["adapterLoaded"], "device": device.type,
        "wallClockSeconds": round(time.time() - started, 3), "peakRssMb": peak_rss_mb(),
        "peakCudaAllocatedMb": round(torch.cuda.max_memory_allocated() / 1048576, 3) if device.type == "cuda" else None,
        "limits": spec.get("_appliedLimits"),
    })


def op_generate(spec):
    import torch

    device = selected_device(torch)
    torch.set_num_threads(int(spec.get("threads", 1) or 1))
    torch.manual_seed(int(spec.get("seed", 1)))
    tok, model, peft_info = build_model(spec, torch, want_training=False)
    place_model(model, device, spec)
    model.eval()
    prompt = spec.get("prompt", "")
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    if getattr(model.config, "model_type", None) == "gemma4":
        ids["mm_token_type_ids"] = torch.zeros_like(ids["input_ids"])
    temperature = float(spec.get("temperature", 0.0))
    started = time.time()
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=int(spec.get("maxNewTokens", 16)),
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tok.pad_token_id,
        )
    new_ids = out[0][ids["input_ids"].shape[1]:]
    emit({
        "op": "generate",
        "text": tok.decode(new_ids, skip_special_tokens=True),
        "newTokens": int(new_ids.shape[0]),
        "adapterLoaded": peft_info["adapterLoaded"],
        "device": device.type,
        "wallClockSeconds": round(time.time() - started, 3),
        "peakRssMb": peak_rss_mb(),
        "limits": spec.get("_appliedLimits"),
    })


def op_generate_batch(spec):
    import torch

    device = selected_device(torch)
    torch.set_num_threads(int(spec.get("threads", 1) or 1))
    tok, model, peft_info = build_model(spec, torch, want_training=False)
    place_model(model, device, spec)
    model.eval()
    rows = load_rows(spec["promptsFile"])
    if not rows or any(not isinstance(row.get("prompt"), str) for row in rows):
        raise ValueError("generate_batch needs non-empty prompt records")
    temperature = float(spec.get("temperature", 0.0))
    max_new_tokens = int(spec.get("maxNewTokens", 16))
    texts = []
    started = time.time()
    with torch.no_grad():
        for row in rows:
            # A single-prompt subprocess reseeds on every call. Preserve that
            # behavior for sampled generation as well as greedy decoding.
            torch.manual_seed(int(spec.get("seed", 1)))
            ids = tok(row["prompt"], return_tensors="pt", add_special_tokens=False).to(device)
            if getattr(model.config, "model_type", None) == "gemma4":
                ids["mm_token_type_ids"] = torch.zeros_like(ids["input_ids"])
            out = model.generate(
                **ids,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                pad_token_id=tok.pad_token_id,
            )
            new_ids = out[0][ids["input_ids"].shape[1]:]
            texts.append(tok.decode(new_ids, skip_special_tokens=True))
    emit({
        "op": "generate_batch",
        "texts": texts,
        "count": len(texts),
        "adapterLoaded": peft_info["adapterLoaded"],
        "device": device.type,
        "wallClockSeconds": round(time.time() - started, 3),
        "peakRssMb": peak_rss_mb(),
        "peakCudaAllocatedMb": round(torch.cuda.max_memory_allocated() / 1048576, 3) if device.type == "cuda" else None,
        "limits": spec.get("_appliedLimits"),
    })


OPS = {"train": op_train, "evaluate": op_evaluate, "evaluate_bundle": op_evaluate_bundle,
       "generate": op_generate, "generate_batch": op_generate_batch}


def exit_with_parent():
    """Stop when the Node process that started this worker dies.

    Node can die without killing its child (SIGKILL, OOM, a wrapper's
    timeout). An orphaned worker would keep training and writing checkpoints
    while the lease is taken over and a resume starts a second worker in the
    same directory, and the tokens it spends would never be charged. Node
    passes its pid in TMF_PARENT_PID; a worker started by hand (the rendered
    hf-peft-train.sh, nohup) has none and is left alone. On Linux the kernel
    also kills the worker with its direct parent (PR_SET_PDEATHSIG); a
    watchdog thread checks the Node pid on every platform, which covers a
    parent that died before this call and wrapper interpreters that do not
    exec. Progress up to the last checkpoint is kept, as with a cancellation.
    """
    try:
        node_pid = int(os.environ.get("TMF_PARENT_PID", ""))
    except ValueError:
        return
    if node_pid <= 1:
        return

    def node_alive():
        try:
            os.kill(node_pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    # When Node is the direct parent, a change of parent also means it died:
    # this catches a killed Node that is still a zombie (os.kill(pid, 0)
    # succeeds on a zombie) where PR_SET_PDEATHSIG is unavailable.
    direct_parent = os.getppid() == node_pid
    if sys.platform.startswith("linux") and direct_parent:
        try:
            import ctypes
            import signal
            ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL))  # PR_SET_PDEATHSIG
        except Exception:  # noqa: BLE001 - the watchdog below still applies
            pass
    if not node_alive():
        os._exit(137)

    import threading

    def watch():
        while True:
            time.sleep(1)
            if not node_alive() or (direct_parent and os.getppid() != node_pid):
                os._exit(137)

    threading.Thread(target=watch, name="tmf-parent-watch", daemon=True).start()


def main():
    if len(sys.argv) < 2:
        print("usage: hf_peft_runner.py <spec.json>", file=sys.stderr)
        return 2
    exit_with_parent()
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    spec["_appliedLimits"] = apply_limits(spec)
    op = spec.get("op")
    if op not in OPS:
        print(f"unknown op: {op}", file=sys.stderr)
        return 2
    OPS[op](spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
