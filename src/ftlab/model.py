"""Load a model for one spec with Hugging Face implementations: transformers, PEFT, bitsandbytes.

Precision (decided 2026-12-06):
- full fine-tuning: fp32 master weights, gradients and AdamW state; the Trainer's bf16
  mixed precision autocasts forward and backward. 16 bytes per parameter before activations.
- LoRA: frozen base in bf16, adapters in fp32 (PEFT's default when the base is bf16).
- QLoRA: base linear layers in 4-bit NF4 with double quantisation and bf16 compute;
  PEFT's prepare_model_for_kbit_training upcasts the remaining weights (embeddings,
  output layer, norms, biases) to fp32; adapters in fp32.
- Smoke runs on CPU stay in fp32 without autocast (QLoRA still loads in 4-bit).
No gradient scaler: bf16 has fp32's exponent range.

Gradient checkpointing itself is switched on by the Trainer (TrainingArguments); this
module only prepares the model so checkpointing works with frozen weights.
"""
from __future__ import annotations

import torch

from ftlab.config import Spec


def precision(spec: Spec, device: str) -> dict:
    mixed = device == "mps"
    compute = "bf16 autocast" if mixed else "fp32"
    if spec.method == "full":
        return {"weights": "fp32", "compute": compute, "adapters": None}
    if spec.method == "lora":
        return {"weights": "bf16" if mixed else "fp32", "compute": compute, "adapters": "fp32"}
    return {"weights": f"{spec.qlora.quant_type} + fp32 rest", "compute": compute, "adapters": "fp32"}


def _lora_config(spec: Spec):
    from peft import LoraConfig

    return LoraConfig(
        r=spec.lora.r,
        lora_alpha=spec.lora.alpha,
        lora_dropout=spec.lora.dropout,
        target_modules=list(spec.lora.targets),
        task_type="CAUSAL_LM",
    )


def load_model(spec: Spec, device: str):
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {"attn_implementation": "sdpa"}
    if spec.method == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=spec.qlora.quant_type,
            bnb_4bit_use_double_quant=spec.qlora.double_quant,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["dtype"] = torch.bfloat16
        kwargs["device_map"] = {"": device}  # a 4-bit model cannot be moved after loading
    else:
        kwargs["dtype"] = torch.bfloat16 if precision(spec, device)["weights"] == "bf16" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(spec.model, **kwargs)
    model.config.use_cache = False  # the KV cache is for generation, and costs memory in training

    if spec.method == "qlora":
        # Freezes the base, upcasts non-quantised weights to fp32 and, with checkpointing,
        # makes the embedding output require grad. The Trainer then enables checkpointing.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=spec.grad_ckpt)
    elif spec.method == "lora" and spec.grad_ckpt:
        # With frozen embeddings the checkpointed blocks would see inputs that need no
        # grad; this hook makes the embedding output require grad so backward reaches them.
        model.enable_input_require_grads()

    if spec.method in ("lora", "qlora"):
        model = get_peft_model(model, _lora_config(spec))  # autocast_adapter_dtype keeps adapters fp32

    if spec.method != "qlora":
        model = model.to(device)
    return model


def count_params(model) -> tuple[int, int]:
    """Trainable and total parameters. A 4-bit weight packs two values per stored
    element, so bitsandbytes' Params4bit are counted at their logical size."""
    trainable = total = 0
    for p in model.parameters():
        n = p.numel()
        if p.__class__.__name__ == "Params4bit":
            n *= 2
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total
