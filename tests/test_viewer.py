import json
import re

import pytest

from ftlab import evaluate as EV
from ftlab import viewer as V

PAIRS = [  # (generation, reference)
    ("**Short Title** - Amends the Internal Revenue Code to allow a credit.",
     "Short Title Act - Amends the Internal Revenue Code to allow a tax credit for employers."),
    ("This bill requires the Secretary to report; it prohibits fees (1) and (2).",
     "Requires the Secretary of Labor to report annually. Prohibits certain fees."),
    ("Completely unrelated words here.", "The bill amends the act."),
]


def test_lcs_reproduces_rouge_score_and_spans_point_at_the_words():
    tok = V._rouge_tokenizer()
    stored = EV.rouge_l([g for g, _ in PAIRS], [r for _, r in PAIRS])
    for (gen, ref), f in zip(PAIRS, stored):
        (rt, rs), (gt, gs) = V.rouge_words(ref, tok), V.rouge_words(gen, tok)
        pairs = V.lcs_pairs(rt, gt)
        assert V.rouge_f(len(pairs), len(rt), len(gt)) == pytest.approx(f)
        assert all(rt[i] == gt[j] for i, j in pairs)
        assert [i for i, _ in pairs] == sorted({i for i, _ in pairs}) and [j for _, j in pairs] == sorted({j for _, j in pairs})
        for (s, e), t in zip(gs, gt):  # each span is the word the stemmed token came from
            assert re.fullmatch(r"[a-z0-9]+", gen[s:e].lower()) and tok.tokenize(gen[s:e]) == [t]


@pytest.fixture(scope="module")
def aligner():
    return V.BertAligner(EV.SMOKE_BERTSCORE_MODEL, "cpu")


def test_token_alignment_reproduces_bert_score(aligner):
    gens, refs = [g for g, _ in PAIRS], [r for _, r in PAIRS]
    stored = EV.bertscore(gens, refs, "cpu", EV.SMOKE_BERTSCORE_MODEL)
    for k, (gen, ref) in enumerate(PAIRS):
        a = aligner.align(aligner.encode(gen), aligner.encode(ref))
        for x in ("P", "R", "F1"):
            assert a[x] == pytest.approx(stored[x][k], abs=1e-4)
        assert len(a["cand_score"]) == len(a["cand_match"]) and len(a["ref_score"]) == len(a["ref_match"])


def test_payload_and_page(aligner):
    examples = [{"split": s, "idx": i, "title": f"Bill {i}", "text": "SECTION 1. Text.", "summary": r}
                for (s, i), (_, r) in zip((("test", 1), ("test", 2), ("ca_test", 3)), PAIRS)]
    gen = {"texts": [g for g, _ in PAIRS], "new_tokens": [12, 20, 5], "hit_max": [False] * 3, "max_new_tokens": 512}
    gen["texts"][2] += " </script><b>not markup</b>"  # model output must not be able to close the data block
    records = [{"model": "Qwen/Qwen2.5-0.5B-Instruct", **r} for r in EV.score(examples, gen, "cpu", EV.SMOKE_BERTSCORE_MODEL)]
    payload, diffs = V.build_payload(records, examples, aligner=aligner, instruction="Summarise.")
    assert diffs["bertscore"] < 1e-4 and diffs["rougeL"] < 1e-9 and diffs["unaligned_rouge"] == 0
    assert payload["models"][0]["name"] == "Qwen2.5 0.5B" and len(payload["bills"]) == 3

    html = V.render(payload)
    assert html.count("</script>") == 2  # the data block and the page script, nothing from the data
    block = html.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(block) == payload


def test_models_are_named_ordered_and_coloured_by_kind(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16, "target_modules": ["v_proj", "q_proj"]}))
    api, ft = "openrouter:anthropic/claude-sonnet-5.5", "Qwen/Qwen2.5-0.5B-Instruct + LoRA 300"
    by_model = {
        "Qwen/Qwen2.5-0.5B-Instruct": {"test#1": {}}, "Qwen/Qwen2.5-3B-Instruct": {"test#1": {}},
        ft: {"test#1": {"adapter": str(adapter)}},
        api: {"test#1": {"served_by": "anthropic/claude-sonnet-5.5 via Anthropic", "reasoning_tokens": 0, "cost": 0.01,
                         "max_new_tokens": 2048}},
    }
    entries = V.model_entries(EV.model_order([api, "Qwen/Qwen2.5-0.5B-Instruct", ft, "Qwen/Qwen2.5-3B-Instruct"]), by_model)
    assert [(e["name"], e["kind"], e["color"]) for e in entries] == [
        ("Qwen2.5 0.5B", "base", "m1"), ("Qwen2.5 3B", "base", "m2"),
        ("Qwen2.5 0.5B + LoRA 300", "finetuned", "ft"), ("Claude Sonnet 5.5", "api", "api")]
    assert "r=8, alpha 16, on q_proj, v_proj" in entries[2]["note"] and "300 steps" in entries[2]["note"]
    assert "via Anthropic" in entries[3]["note"] and "effort low" in entries[3]["note"] and "$0.01 for 1 bills" in entries[3]["note"]
    assert "at most 2048 output tokens" in entries[3]["note"] and entries[3]["max_tokens"] == "2048"
