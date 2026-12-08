import pytest

from ftlab import data as D
from ftlab import evaluate as EV

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TINY)


def _ds(n: int, long_every: int = 4):
    from datasets import Dataset

    return Dataset.from_list([{
        "title": f"A bill {i}",
        "text": ("SECTION 1. Words. " * (400 if i % long_every == 0 else 20)),
        "summary": f"Act {i} - Does a thing.",
    } for i in range(n)])


def test_prompts_config_is_consistent():
    p = D.load_prompts()
    assert p["instruction"] in p["candidates"]
    assert D.INSTRUCTION == p["candidates"][p["instruction"]]
    assert len(p["candidates"]) >= 2
    # ca_test holds California bills, so no candidate may call every bill a US Congressional bill
    assert not any("Congressional" in c for c in p["candidates"].values())
    # fixed by decision (2026-12-07): the style prompt with the length limit, no prompt check
    assert p["instruction"] == "style_length" and "under 200 words" in D.INSTRUCTION


def test_rouge_l_bounds():
    assert EV.rouge_l(["the bill amends the act"], ["the bill amends the act"]) == [pytest.approx(1.0)]
    assert EV.rouge_l(["completely different words"], ["the bill amends the act"]) == [0.0]


def test_build_eval_set_fits_and_is_deterministic(tok):
    datasets = {"test": _ds(40), "ca_test": _ds(40)}
    kw = dict(n_test=5, n_ca=3, max_len=1024, datasets=datasets)
    ev = EV.build_eval_set(tok, D.INSTRUCTION, **kw)
    assert [r["split"] for r in ev].count("test") == 5 and [r["split"] for r in ev].count("ca_test") == 3
    for r in ev:
        ex = D.encode(tok, D.user_message(r["title"], r["text"], D.INSTRUCTION), r["summary"])
        assert len(ex["input_ids"]) <= 1024
    assert EV.build_eval_set(tok, D.INSTRUCTION, **kw) == ev


def test_generate_score_and_render_on_tiny_model():
    examples = [{"split": s, "idx": i, "title": f"Bill {i}", "text": "SECTION 1. This Act does things.",
                 "summary": f"Things Act {i} - Does things."} for s, i in (("test", 1), ("ca_test", 2))]
    gen = EV.generate(TINY, examples, D.INSTRUCTION, "cpu", batch_size=2, max_new_tokens=4)
    assert len(gen["texts"]) == 2 and all(0 < n <= 4 for n in gen["new_tokens"])
    recs = EV.score(examples, gen, "cpu", EV.SMOKE_BERTSCORE_MODEL)
    assert {"bertscore_F1", "rougeL", "generation", "reference", "hit_max"} <= set(recs[0])
    assert all(r["max_new_tokens"] == 4 for r in recs)  # each record says which limit it was generated under
    agg = EV.aggregate(recs)
    assert agg["all"]["n"] == 2 and set(agg) == {"all", "test", "ca_test"}
    table = EV.render_baseline({TINY: agg})
    assert table.count("\n") == 1 + 3  # header, separator, test / ca_test / all
    assert "## test #1" in EV.render_samples({TINY: recs}, n=1)


class _FakeOpenRouter:
    """Stands in for the HTTP post: records each body, answers out of order, fails once with a 429."""

    def __init__(self):
        import time

        self.bodies, self.failed_once = [], False
        self.sleep = time.sleep  # the real one: the test patches time.sleep to skip back-off waits

    def __call__(self, body):
        from types import SimpleNamespace as NS

        self.bodies.append(body)
        k = int(body["messages"][0]["content"].split("Title: Bill ")[1].split("\n")[0])
        if k == 0 and not self.failed_once:  # rate-limited once: retried
            self.failed_once = True
            return NS(status_code=429, json=lambda: {"error": {"message": "rate limited"}})
        self.sleep(0.05 * (3 - k))  # later bills finish first
        finish = {1: ("length", "max_tokens"), 2: ("stop", "refusal")}.get(k, ("stop", "end_turn"))
        j = {"model": "anthropic/claude-sonnet-5.5", "provider": "Anthropic",
             "choices": [{"message": {"content": f" Summary {k} "}, "finish_reason": finish[0], "native_finish_reason": finish[1]}],
             "usage": {"completion_tokens": 10 * (k + 1), "completion_tokens_details": {"reasoning_tokens": k}, "cost": 0.01}}
        return NS(status_code=200, json=lambda: j)


def test_generate_api_sends_the_same_prompt_at_low_reasoning_and_keeps_order(monkeypatch):
    fake = _FakeOpenRouter()
    monkeypatch.setattr(EV.time, "sleep", lambda s: None)  # no back-off wait in tests
    examples = [{"title": f"Bill {k}", "text": "SECTION 1. Text.", "summary": "Ref."} for k in range(3)]
    gen = EV.generate_api("openrouter:anthropic/claude-sonnet-5.5", examples, D.INSTRUCTION, max_new_tokens=2048, post=fake)
    assert gen["texts"] == ["Summary 0", "Summary 1", "Summary 2"]  # examples' order, stripped
    assert gen["new_tokens"] == [10, 20, 30] and gen["hit_max"] == [False, True, False]
    assert gen["stop_reason"] == ["end_turn", "max_tokens", "refusal"] and gen["reasoning_tokens"] == [0, 1, 2]
    assert gen["served_by"] == ["anthropic/claude-sonnet-5.5 via Anthropic"] * 3 and sum(gen["cost"]) == pytest.approx(0.03)
    assert len(fake.bodies) == 4  # one retry after the 429
    for body in fake.bodies:
        assert body["model"] == "anthropic/claude-sonnet-5.5" and body["max_tokens"] == 2048
        assert body["reasoning"] == {"effort": "low"} and set(body) == {"model", "max_tokens", "reasoning", "messages"}
    prompts = sorted({b["messages"][0]["content"] for b in fake.bodies})
    assert prompts == sorted(D.user_message(e["title"], e["text"], D.INSTRUCTION) for e in examples)
    assert len(fake.bodies[0]["messages"]) == 1  # one user message, no system prompt


def test_keep_previous_keeps_only_comparable_results():
    eval_set = [{"split": "test", "idx": 1}, {"split": "ca_test", "idx": 2}]
    prev = [{"model": m, "split": s, "idx": i} for m in ("q05", "q15") for s, i in (("test", 1), ("ca_test", 2))]
    summary = "- **Instruction** (`style_length`, fixed in ...)"
    kept = EV.keep_previous(prev, summary, "style_length", eval_set, ["q15", "claude-sonnet-5-5"])
    assert list(kept) == ["q05"] and len(kept["q05"]) == 2  # q15 is re-run, so its old results go
    assert EV.keep_previous(prev, summary, "style_length", eval_set, ["q05", "q15"]) == {}
    with pytest.raises(ValueError, match="different eval set"):
        EV.keep_previous(prev, summary, "style_length", eval_set[:1], ["claude-sonnet-5-5"])
    with pytest.raises(ValueError, match="another instruction"):
        EV.keep_previous(prev, summary, "plain", eval_set, ["claude-sonnet-5-5"])


def test_finetuned_models_resolve_from_the_training_record_and_sort_after_base_models(tmp_path):
    import json

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (tmp_path / "train_record.json").write_text(json.dumps(
        {"status": "ok", "model": "Qwen/Qwen2.5-0.5B-Instruct", "steps_done": 300, "adapter": str(adapter)}))
    key, base, path = EV.resolve_finetuned(f"finetuned:{tmp_path}", tmp_path)
    assert key == "Qwen/Qwen2.5-0.5B-Instruct + LoRA 300" and base == "Qwen/Qwen2.5-0.5B-Instruct" and path == str(adapter)
    assert EV.model_kind(key) == "finetuned" and EV.model_kind(base) == "base"
    assert EV.model_kind("openrouter:anthropic/claude-sonnet-5.5") == "api"
    models = ["Qwen/Qwen2.5-0.5B-Instruct", "openrouter:anthropic/claude-sonnet-5.5", "Qwen/Qwen2.5-3B-Instruct", key]
    assert EV.model_order(models) == ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", key,
                                      "openrouter:anthropic/claude-sonnet-5.5"]
    (tmp_path / "train_record.json").write_text(json.dumps({"status": "swapped", "model": base, "steps_done": 40}))
    with pytest.raises(ValueError, match="no finished fine-tuning"):
        EV.resolve_finetuned(f"finetuned:{tmp_path}", tmp_path)
