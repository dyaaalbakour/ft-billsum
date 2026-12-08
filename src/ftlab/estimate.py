"""Back-of-the-envelope memory and time estimates per spec, to set against measurements.

Memory (bytes, batch size 1, sequence length s, N parameters, T trainable):

| part            | full fine-tuning           | LoRA                 | QLoRA                                  |
|-----------------|----------------------------|----------------------|----------------------------------------|
| weights         | 4N (fp32 master)           | 2N bf16 + 4T         | ~0.52 x linear (NF4) + 4 x rest + 4T   |
| gradients       | 4N                         | 4T                   | 4T                                     |
| AdamW state     | 8N                         | 8T                   | 8T                                     |
| autocast copies | 2 x (linear + lm_head)     | 2T                   | 2T                                     |
| activations     | see below                  | + LoRA dropout copies| as LoRA                                |
| logits          | s x V x 14                 | same                 | same                                   |

- QLoRA "rest" (embeddings, output layer, norms, biases) is fp32 because PEFT's
  prepare_model_for_kbit_training upcasts everything bitsandbytes did not quantise.
- Autocast keeps bf16 copies of fp32 weights from forward until backward has used them.
- Activations per layer: s x (2 x (8d + 2kv + 5ff) + 16d) bytes for the linear layers and
  norms, plus attention. On MPS (torch 2.15) scaled_dot_product_attention has no
  memory-efficient kernel: it saves about 4 x heads x s^2 bytes per layer for backward
  (measured: 246 MB per layer for 14 heads at s=2048, 938 MB at 4096). So attention
  memory is quadratic in s. LoRA adds a dropout copy of each adapter's input
  (~6 bytes per value with the mask: 6d + ff values for all 7 projections, 2d for q and v). With gradient checkpointing only each
  layer's input is kept, plus one layer's activations during recomputation.
- Logits: bf16 logits (2 bytes), the fp32 copy the loss makes (4), the saved
  log-softmax (4) and its gradient (4). PLAN.md's "logits" column is the fp32 part, s x V x 4.

Time: FLOPs per token = 2 x (linear + V x d) + 4 x L x s x d for attention (no causal
saving on MPS), times 3 for full fine-tuning (forward + backward) or 2 for LoRA (no
weight gradients for the frozen base), plus 1 with gradient checkpointing (recompute).
Divided by an effective throughput: a 3 TFLOPS guess, or measured by `make probe`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ftlab.config import LoraParams, Spec

GB = 2**30
REPO = Path(__file__).resolve().parents[2]
PROBE_RESULTS = REPO / "results" / "probe" / "results.jsonl"
DEFAULT_TFLOPS = 3.0
ATTN_BYTES_PER_HEAD_S2 = 4.0      # measured on MPS, torch 2.15 (see module docstring)
NF4_BYTES_PER_PARAM = 0.5 + 1 / 64 + 4 / (64 * 256)  # 4-bit values + 8-bit absmax per 64 + fp32 per 256 blocks
LOGIT_BYTES = 2 + 4 + 4 + 4
QLORA_SLOWDOWN = 1.06             # measured: NF4 matmul ~6% slower than bf16 on MPS
LOAD_GB_PER_S = 1.5               # reading safetensors from SSD, roughly
SPEC_OVERHEAD_S = 30.0            # process start, imports, first-step warm-up


@dataclass(frozen=True)
class Arch:
    vocab: int
    d: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    ff: int
    tied: bool

    @property
    def kv(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qd(self) -> int:
        return self.heads * self.head_dim


@lru_cache(maxsize=None)
def arch(model_id: str) -> Arch:
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(model_id)
    return Arch(
        vocab=c.vocab_size,
        d=c.hidden_size,
        layers=c.num_hidden_layers,
        heads=c.num_attention_heads,
        kv_heads=c.num_key_value_heads,
        head_dim=getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
        ff=c.intermediate_size,
        tied=bool(c.tie_word_embeddings),
    )


def param_counts(a: Arch) -> dict:
    """Parameter counts for a Qwen2-style decoder (q, k, v biases, RMSNorm, SwiGLU MLP)."""
    linear_layer = a.d * a.qd + 2 * a.d * a.kv + a.qd * a.d + 3 * a.d * a.ff
    linear = a.layers * linear_layer
    embed = a.vocab * a.d
    lm_head = 0 if a.tied else a.vocab * a.d
    other = a.layers * (a.qd + 2 * a.kv + 2 * a.d) + a.d
    return {"linear": linear, "embed": embed, "lm_head": lm_head, "other": other,
            "total": linear + embed + lm_head + other}


def proj_dims(a: Arch) -> dict[str, tuple[int, int]]:
    """(input width, output width) of each linear projection in a decoder layer."""
    return {"q_proj": (a.d, a.qd), "k_proj": (a.d, a.kv), "v_proj": (a.d, a.kv), "o_proj": (a.qd, a.d),
            "gate_proj": (a.d, a.ff), "up_proj": (a.d, a.ff), "down_proj": (a.ff, a.d)}


def lora_count(a: Arch, r: int, targets: tuple[str, ...]) -> int:
    dims = proj_dims(a)
    return a.layers * sum(r * (dims[t][0] + dims[t][1]) for t in targets)


def memory(method: str, grad_ckpt: bool, seq_len: int, a: Arch, r: int = LoraParams.r,
           targets: tuple[str, ...] = LoraParams.targets) -> dict:
    """Estimated GB per part and in total for one training step at peak."""
    pc = param_counts(a)
    n = pc["total"]
    t = n if method == "full" else lora_count(a, r, targets)
    s = seq_len
    if method == "full":
        weights, grads, optim = 4 * n, 4 * n, 8 * n
        autocast = 2 * (pc["linear"] + a.vocab * a.d)
        res_bytes = 4
    elif method == "lora":
        weights, grads, optim, autocast, res_bytes = 2 * n + 4 * t, 4 * t, 8 * t, 2 * t, 2
    elif method == "qlora":
        weights = NF4_BYTES_PER_PARAM * pc["linear"] + 4 * (n - pc["linear"]) + 4 * t
        grads, optim, autocast, res_bytes = 4 * t, 8 * t, 2 * t, 4
    else:
        raise ValueError(method)

    per_token = 2 * (8 * a.d + 2 * a.kv + 5 * a.ff) + 16 * a.d
    if method in ("lora", "qlora"):
        per_token += 6 * sum(proj_dims(a)[t][0] for t in targets)  # dropout copy of each adapter's input
    layer = s * per_token + ATTN_BYTES_PER_HEAD_S2 * a.heads * s * s
    activations = (a.layers * s * a.d * res_bytes + layer) if grad_ckpt else a.layers * layer
    logits = LOGIT_BYTES * s * a.vocab
    parts = {"weights": weights, "grads": grads, "optim": optim, "autocast": autocast,
             "activations": activations, "logits": logits}
    out = {k: v / GB for k, v in parts.items()}
    out["total"] = sum(parts.values()) / GB
    out["logits_fp32"] = 4 * s * a.vocab / GB
    out["trainable"] = t
    out["params"] = n
    return out


def step_flops(method: str, grad_ckpt: bool, seq_len: int, a: Arch, grad_accum: int = 1) -> float:
    pc = param_counts(a)
    fwd_per_token = 2 * (pc["linear"] + a.vocab * a.d) + 4 * a.layers * seq_len * a.qd
    mult = (3 if method == "full" else 2) + (1 if grad_ckpt else 0)
    slow = QLORA_SLOWDOWN if method == "qlora" else 1.0
    return mult * fwd_per_token * seq_len * grad_accum * slow


def spec_model(spec: Spec) -> str:
    return spec.model if spec.smoke else (spec.target_model or spec.model)


def for_spec(spec: Spec) -> dict:
    a = arch(spec_model(spec))
    return memory(spec.method, spec.grad_ckpt, spec.seq_len, a, spec.lora.r, spec.lora.targets)


def calibrated_tflops(path: Path = PROBE_RESULTS) -> float | None:
    """Effective throughput from the probe run's measured step time, if there is one."""
    if not path.exists():
        return None
    vals = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("median_step_s"):
            a = arch(r.get("target_model") or r["model"])
            vals.append(step_flops(r["method"], r["grad_ckpt"], r["seq_len"], a, r.get("grad_accum", 1)) / r["median_step_s"])
    return (sum(vals) / len(vals) / 1e12) if vals else None


def time_s(spec: Spec, est: dict, tflops: float, gpu_limit_gb: float | None) -> tuple[float, float, bool]:
    """(step seconds, spec seconds, over_limit) for one spec."""
    a = arch(spec_model(spec))
    step = step_flops(spec.method, spec.grad_ckpt, spec.seq_len, a, spec.grad_accum) / (tflops * 1e12)
    load = est["weights"] / LOAD_GB_PER_S
    over = gpu_limit_gb is not None and est["total"] > gpu_limit_gb
    steps = 2 if over else spec.max_steps  # an over-limit spec fails or is stopped early
    return step, SPEC_OVERHEAD_S + load + steps * step + (60 if over else 0), over


def plan_table(specs: list[Spec], gpu_limit_gb: float | None) -> str:
    measured = calibrated_tflops()
    tflops = measured or DEFAULT_TFLOPS
    src = f"measured by `make probe`: {tflops:.2f} TFLOPS" if measured else \
        f"{DEFAULT_TFLOPS:.1f} TFLOPS guess (run `make probe` to measure it)"
    lines = [f"{len(specs)} specs, {specs[0].max_steps if specs else 0} steps each; throughput {src}", "",
             f"  {'spec':22s} {'method':6s} {'est GB':>7s} {'logits':>7s} {'GPU fit':>8s} {'step s':>7s} {'time':>7s}"]
    total = 90.0  # data preparation
    for s in specs:
        est = for_spec(s)
        step, t, over = time_s(s, est, tflops, gpu_limit_gb)
        total += t
        fit = "OVER" if over else "ok"
        lines.append(f"  {s.name:22s} {s.method:6s} {est['total']:7.1f} {est['logits_fp32']:7.2f} {fit:>8s} "
                     f"{step:7.1f} {t / 60:6.1f}m")
    lines += ["", f"  Estimated total: {total / 60:.0f} min (OVER = estimate exceeds the "
              f"{gpu_limit_gb or 0:.1f} GB GPU limit, so expect OOM or swapping; timed as an early stop)"]
    return "\n".join(lines)
