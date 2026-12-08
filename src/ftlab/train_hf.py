"""Train one spec with the Hugging Face Trainer and measure memory and speed.

The Trainer does the training: optimiser, bf16 mixed precision, gradient checkpointing,
gradient accumulation and clipping all come from TrainingArguments. This module only
adds measurement:

- `MeasureCallback` samples memory after backward (`on_pre_optimizer_step`) and after the
  optimiser step (`on_optimizer_step`), times each step, records the loss, checks the
  first gradients, and stops training when the machine starts to swap.
- a forward hook on the model samples memory after the forward pass.

Batch size 1. Examples are pre-padded to the spec's length (data.pad_to), so the stock
`default_data_collator` just stacks them, and no attention mask is passed.
`spec.save_adapter` (Phase 3 fine-tuning) writes the LoRA adapter after a complete run.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, default_data_collator

from ftlab import data as D
from ftlab.config import Spec
from ftlab.device import MemorySampler, empty_cache, swap_used_gb
from ftlab.model import count_params, load_model, precision

SWAP_LIMIT_GB = 1.0
SLOWDOWN_FACTOR = 5.0
# Swap growth is counted from the end of this step. The first time a process takes ~16 GB
# of GPU memory, macOS pages other apps' idle memory out once (measured: +2.3 GB of swap
# by step 1, then flat, at normal step times). That is not this run thrashing; a run that
# does thrash keeps growing swap after the first allocations, and slows down.
SWAP_BASELINE_STEP = 2
OPTIM = {"adamw": "adamw_torch_fused", "adafactor": "adafactor"}


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def is_oom(e: BaseException) -> bool:
    msg = str(e).lower()
    return "out of memory" in msg or "insufficient memory" in msg


def grad_check(model) -> dict:
    """After the first backward: which trainable tensors got a non-zero gradient.

    For LoRA only B is expected to: A's gradient is B^T @ (...) and B starts at zero.
    """
    nonzero = total = b_nonzero = b_total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        total += 1
        nz = p.grad is not None and bool(p.grad.detach().abs().sum() > 0)
        nonzero += nz
        if "lora_B" in name:
            b_total += 1
            b_nonzero += nz
    ok = (b_nonzero == b_total) if b_total else (nonzero > 0)
    return {"ok": ok, "nonzero": nonzero, "trainable_tensors": total, "lora_B_nonzero": b_nonzero, "lora_B": b_total}


def swap_guard(step_times: list[float], timed_swap: float) -> str | None:
    """macOS swaps instead of failing: flag swap growth > 1 GB after step 2, or a step > 5x the median."""
    if timed_swap > SWAP_LIMIT_GB:
        return f"swap grew {timed_swap:.1f} GB between step {SWAP_BASELINE_STEP} and step {len(step_times)}"
    if len(step_times) >= 5:
        ref = statistics.median(step_times[1:-1])
        if step_times[-1] > SLOWDOWN_FACTOR * ref:
            return f"step {len(step_times)} took {step_times[-1]:.1f}s, >{SLOWDOWN_FACTOR:.0f}x the median {ref:.1f}s"
    return None


class MeasureCallback(TrainerCallback):
    def __init__(self, spec: Spec, device: str, sampler: MemorySampler, rec: dict, swap_before: float,
                 progress_path: str | None):
        self.spec, self.device, self.sampler, self.rec = spec, device, sampler, rec
        self.swap_before = swap_before
        self.swap_baseline: float | None = None
        self.progress = Path(progress_path) if progress_path else None
        self.step_times: list[float] = []
        self.losses: list[float] = []
        self._t0 = 0.0

    def on_train_begin(self, args, state, control, **kw):
        self._train_begin = time.perf_counter()

    def on_step_begin(self, args, state, control, **kw):
        self._t0 = time.perf_counter()
        if self.rec.get("first_step_wait_s") is None and hasattr(self, "_train_begin"):
            self.rec["first_step_wait_s"] = self._t0 - self._train_begin

    def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
        self.sampler.sample("backward")
        if "grad_check" not in self.rec and model is not None:
            self.rec["grad_check"] = grad_check(model)

    def on_optimizer_step(self, args, state, control, **kw):
        _sync(self.device)
        self.sampler.sample("optimizer_step")

    def on_step_end(self, args, state, control, **kw):
        _sync(self.device)
        dt = time.perf_counter() - self._t0
        self.step_times.append(dt)
        swap_now = swap_used_gb()
        swap_delta = swap_now - self.swap_before
        if len(self.step_times) == SWAP_BASELINE_STEP:
            self.swap_baseline = swap_now
            self.rec["swap_warmup_gb"] = swap_delta
        timed_swap = (swap_now - self.swap_baseline) if self.swap_baseline is not None else 0.0
        line = {"step": state.global_step, "step_s": dt, "swap_delta_gb": swap_delta, "timed_swap_gb": timed_swap,
                "peak_driver_gb": self.sampler.peak_driver_gb, "peak_rss_gb": self.sampler.peak_rss_gb}
        print(f"[step {state.global_step}/{self.spec.max_steps}] {dt:.2f}s  swap {swap_delta:+.2f} GB "
              f"({timed_swap:+.2f} since step {SWAP_BASELINE_STEP})  "
              f"peak driver {self.sampler.peak_driver_gb:.2f} GB", flush=True)
        if self.progress:
            with self.progress.open("a") as f:
                f.write(json.dumps(line) + "\n")
        warning = swap_guard(self.step_times, timed_swap)
        if warning:
            if self.spec.smoke:  # smoke only exercises code paths: record, don't stop
                self.rec.setdefault("warning", warning)
            else:
                self.rec["status"], self.rec["reason"] = "swapped", warning
                control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            self.losses.append(float(logs["loss"]))


def training_args(spec: Spec, device: str, output_dir: str) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=spec.grad_accum,
        max_steps=spec.max_steps,
        learning_rate=spec.lr,
        lr_scheduler_type=spec.lr_scheduler,
        warmup_steps=spec.warmup_steps,
        weight_decay=0.0,
        optim=OPTIM[spec.optimizer],
        bf16=device == "mps",
        gradient_checkpointing=spec.grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        use_cpu=device == "cpu",
        seed=0,
        data_seed=0,
    )


def train(spec: Spec, data_path: str, device: str, output_dir: str, progress_path: str | None = None) -> dict:
    from datasets import Dataset
    from transformers import AutoTokenizer

    rec: dict = {"device": device, "precision": precision(spec, device), "status": "ok", "reason": "",
                 "optim": OPTIM[spec.optimizer]}
    empty_cache(device)
    sampler = MemorySampler(device)
    rec["swap_before_gb"] = swap_before = swap_used_gb()
    sampler.sample("before_load")

    tok = AutoTokenizer.from_pretrained(spec.tokenizer)
    padded = [D.pad_to(D.encode(tok, r["prompt"], r["completion"]), spec.seq_len, tok.pad_token_id)
              for r in D.read_jsonl(data_path)]
    rec["mean_real_tokens"] = sum(e["n_real"] for e in padded) / len(padded)
    dataset = Dataset.from_list([{"input_ids": e["input_ids"], "labels": e["labels"]} for e in padded])

    cb = None
    model = trainer = None
    try:
        t0 = time.perf_counter()
        model = load_model(spec, device)
        _sync(device)
        rec["load_s"] = time.perf_counter() - t0
        rec["mem_after_load"] = sampler.sample("after_load")
        rec["trainable_params"], rec["total_params"] = count_params(model)
        def after_forward(module, args, output):
            sampler.sample("forward")  # returns None: a hook that returns a value replaces the output

        model.register_forward_hook(after_forward)

        cb = MeasureCallback(spec, device, sampler, rec, swap_before, progress_path)
        rec["first_step_wait_s"] = None
        trainer = Trainer(
            model=model,
            args=training_args(spec, device, output_dir),
            train_dataset=dataset,
            data_collator=default_data_collator,
            callbacks=[cb],
        )
        t_train = time.perf_counter()
        out = trainer.train()
        rec["train_runtime_s"] = out.metrics.get("train_runtime")
        rec["train_wall_s"] = time.perf_counter() - t_train
        if spec.save_adapter and spec.method != "full" and rec["status"] == "ok" and trainer.state.global_step == spec.max_steps:
            adapter = Path(output_dir) / "adapter"
            model.save_pretrained(adapter)  # a PEFT model saves only its adapter weights and config
            rec["adapter"] = str(adapter)
    except (RuntimeError, MemoryError) as e:
        if not is_oom(e):
            raise
        rec["status"], rec["reason"] = "OOM", str(e).splitlines()[0][:300]
    finally:
        del model, trainer
        empty_cache(device)

    step_times = cb.step_times if cb else []
    losses = cb.losses if cb else []
    timed = step_times[2:] or step_times  # median over steps 3..N; the first steps include warm-up
    rec["steps_done"] = len(step_times)
    rec["step_times_s"] = step_times
    rec["median_step_s"] = statistics.median(timed) if timed else None
    rec["tokens_per_s"] = (spec.seq_len * spec.grad_accum / rec["median_step_s"]) if timed else None
    rec["first_loss"] = losses[0] if losses else None
    rec["final_loss"] = losses[-1] if losses else None
    rec["losses"] = losses
    rec["peak_alloc_gb"] = sampler.peak_alloc_gb or None
    rec["peak_driver_gb"] = sampler.peak_driver_gb or None
    rec["peak_rss_gb"] = sampler.peak_rss_gb
    rec["mem_by_phase"] = sampler.by_phase
    rec["swap_after_gb"] = swap_used_gb()
    rec["swap_delta_gb"] = rec["swap_after_gb"] - swap_before
    return rec
