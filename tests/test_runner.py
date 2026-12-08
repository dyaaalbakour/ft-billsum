"""Status classification, the watchdog rules, and one real child-process run per method."""
import json
import signal
from pathlib import Path

import pytest

from ftlab import config as C
from ftlab import data as D
from ftlab import runner as R

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def test_classify_statuses():
    assert R.classify(-9, None, "swap grew 2.0 GB (killed by watchdog)", "") == ("swapped", "swap grew 2.0 GB (killed by watchdog)")
    assert R.classify(0, {"status": "ok", "reason": ""}, None, "") == ("ok", "")
    assert R.classify(0, {"status": "OOM", "reason": "MPS backend out of memory"}, None, "")[0] == "OOM"
    status, reason = R.classify(1, None, None, "loading\nRuntimeError: MPS backend out of memory (MPS allocated: 20 GB)\n")
    assert status == "OOM" and "MPS backend out of memory" in reason
    assert R.classify(-signal.SIGKILL, None, None, "step 3\n")[0] == "OOM"
    status, reason = R.classify(1, None, None, "Traceback...\nValueError: bad config\n")
    assert status == "error" and "bad config" in reason


def test_watchdog_rules():
    steps = [{"step_s": 1.0}] * 5
    assert R.watchdog_reason(steps, 0.1, None, last_step_at=100.0, now=150.0) is None
    assert "swap grew" in R.watchdog_reason(steps, 1.5, swap_over_since=100.0, last_step_at=100.0, now=100 + R.GRACE_S + 1)
    assert R.watchdog_reason(steps, 1.5, swap_over_since=100.0, last_step_at=100.0, now=110.0) is None
    stalled = R.watchdog_reason(steps, 0.0, None, last_step_at=0.0, now=R.MIN_STALL_S + 1)
    assert stalled and "no step finished" in stalled
    assert R.watchdog_reason([], 0.0, None, last_step_at=0.0, now=10_000.0) is None  # still loading


@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_child_process_trains_tiny_model(tmp_path, method):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    data = tmp_path / "train.jsonl"
    rows = [{"prompt": D.user_message(f"Bill {i}", "SECTION 1. This Act does things. " * 5),
             "completion": f"Things Act {i} - Does things."} for i in range(2)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert all(len(D.encode(tok, r["prompt"], r["completion"])["input_ids"]) <= 256 for r in rows)

    spec = C.Spec(name=f"t_{method}@256", row=f"t_{method}", model=TINY, method=method, grad_ckpt=True,
                  optimizer="adamw", seq_len=256, tier=8, family="qwen2.5", tokenizer=TINY, max_steps=2,
                  lr=2e-4, smoke=True, target_model="Qwen/Qwen2.5-0.5B-Instruct")
    rec = R.run_spec(spec, str(data), {"chip": "test"}, str(tmp_path / "run"))
    assert rec["status"] == "ok", rec["reason"]
    assert rec["steps_done"] == 2 and len(rec["losses"]) == 2
    assert rec["grad_check"]["ok"] and rec["grad_check"]["lora_B"] > 0
    assert 0 < rec["trainable_params"] < rec["total_params"]
    assert rec["peak_rss_child_gb"] > 0 and rec["mean_real_tokens"] < 256
    assert (tmp_path / "run" / "specs" / f"t_{method}_256" / "train.log").exists()
    assert "adapter" not in rec  # the memory matrix saves nothing


def test_finetune_spec_saves_the_adapter(tmp_path):
    from dataclasses import replace

    from peft import PeftConfig

    data = tmp_path / "train.jsonl"
    rows = [{"prompt": D.user_message(f"Bill {i}", "SECTION 1. This Act does things. " * 5),
             "completion": f"Things Act {i} - Does things."} for i in range(3)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    spec = C.Spec(name="t_ft@256", row="t_ft", model=TINY, method="lora", grad_ckpt=False, optimizer="adamw",
                  seq_len=256, tier=8, family="qwen2.5", tokenizer=TINY, max_steps=3, lr=2e-4, smoke=True)
    spec = replace(spec, lr_scheduler="cosine", warmup_steps=1, save_adapter=True)
    from ftlab.train_hf import training_args

    args = training_args(spec, "cpu", str(tmp_path / "args"))
    assert args.lr_scheduler_type == "cosine" and args.warmup_steps == 1
    rec = R.run_spec(spec, str(data), {"chip": "test"}, str(tmp_path / "run"))
    assert rec["status"] == "ok", rec["reason"]
    assert rec["steps_done"] == 3 and rec["lr_scheduler"] == "cosine" and rec["warmup_steps"] == 1
    adapter = Path(rec["adapter"])
    assert (adapter / "adapter_model.safetensors").exists()
    cfg = PeftConfig.from_pretrained(adapter)
    assert cfg.r == 8 and cfg.lora_alpha == 16 and set(cfg.target_modules) == {"q_proj", "v_proj"}


def test_swap_guard_counts_from_step_two_and_flags_slowdowns():
    from ftlab import train_hf as T

    assert T.swap_guard([3.0, 3.0], 0.0) is None
    assert "swap grew 1.5 GB" in T.swap_guard([3.0, 3.0, 3.0], 1.5)
    assert T.swap_guard([3.0, 3.0, 3.0, 3.0, 3.1], 0.2) is None
    assert "5x the median" in T.swap_guard([3.0, 3.0, 3.0, 3.0, 16.0], 0.0)
