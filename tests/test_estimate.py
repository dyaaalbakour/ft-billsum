import pytest

from ftlab import estimate as E

# Configs of the real models (from their config.json), so the tests need no network.
QWEN_05B = E.Arch(vocab=151936, d=896, layers=24, heads=14, kv_heads=2, head_dim=64, ff=4864, tied=True)
QWEN_7B = E.Arch(vocab=152064, d=3584, layers=28, heads=28, kv_heads=4, head_dim=128, ff=18944, tied=False)


def test_param_counts_match_published_models():
    assert E.param_counts(QWEN_05B)["total"] == 494_032_768
    assert E.param_counts(QWEN_7B)["total"] == 7_615_616_512


def test_lora_count_matches_peft():
    # PEFT reports 8,798,208 trainable params for r=16 on all 7 projections of Qwen2.5-0.5B
    assert E.lora_count(QWEN_05B, 16, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")) == 8_798_208
    # and 540,672 for r=8 on q_proj and v_proj (the matrix's setting since 2026-12-07)
    assert E.lora_count(QWEN_05B, 8, ("q_proj", "v_proj")) == 540_672


def test_lora_dropout_memory_follows_the_targets():
    all7 = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    a7 = E.memory("lora", False, 2048, QWEN_05B, 16, all7)["activations"]
    a2 = E.memory("lora", False, 2048, QWEN_05B, 8, ("q_proj", "v_proj"))["activations"]
    d = QWEN_05B
    saved = 6 * (4 * d.d + d.ff) * 2048 * d.layers / E.GB  # k, o, gate, up and down inputs no longer copied
    assert a7 - a2 == pytest.approx(saved)


def test_full_finetuning_is_16_bytes_per_param_before_activations():
    m = E.memory("full", False, 2048, QWEN_05B)
    n = E.param_counts(QWEN_05B)["total"]
    assert (m["weights"] + m["grads"] + m["optim"]) * E.GB == pytest.approx(16 * n)


def test_qlora_base_is_much_smaller_than_lora_base():
    lora, qlora = E.memory("lora", True, 2048, QWEN_7B), E.memory("qlora", True, 2048, QWEN_7B)
    # about half, not a quarter: the fp32 embeddings and output layer (prepare_model_for_kbit_training)
    # are more than half of the 4-bit 7B model's weight memory
    assert qlora["weights"] < 0.55 * lora["weights"]
    fp32_rest = 4 * (QWEN_7B.vocab * QWEN_7B.d * 2) / E.GB
    assert fp32_rest > 0.5 * qlora["weights"]


def test_logits_column_is_plan_figure():
    assert E.memory("lora", False, 2048, QWEN_05B)["logits_fp32"] == pytest.approx(1.16, abs=0.01)
    assert E.memory("lora", False, 4096, QWEN_05B)["logits_fp32"] == pytest.approx(2.32, abs=0.01)


def test_attention_makes_activations_superlinear_without_checkpointing():
    a2, a4 = (E.memory("lora", False, s, QWEN_05B)["activations"] for s in (2048, 4096))
    assert a4 > 2.5 * a2  # linear parts double, the attention part quadruples


def test_checkpointing_cuts_activations():
    assert E.memory("full", True, 2048, QWEN_05B)["activations"] < 0.2 * E.memory("full", False, 2048, QWEN_05B)["activations"]


def test_step_flops_ordering():
    f = lambda m, gc: E.step_flops(m, gc, 2048, QWEN_05B)
    assert f("lora", False) < f("lora", True) == f("full", False) < f("full", True)  # 2x, 3x, 3x, 4x forward
    assert f("full", False) / f("lora", False) == pytest.approx(1.5)
