"""Loss masking and padding on the real Qwen2.5 chat template (tokenizer of the tiny smoke model)."""
import pytest

from ftlab import data as D

TOKENIZER = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER)


def test_labels_mask_prompt_and_keep_summary(tok):
    prompt = D.user_message("A bill to do things.", "SECTION 1. Short title. This Act may be cited as...")
    summary = "Do Things Act - Requires the Secretary to do things."
    ex = D.encode(tok, prompt, summary)
    n_prompt = ex["prompt_len"]
    assert all(lab == D.IGNORE_INDEX for lab in ex["labels"][:n_prompt])
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    # the supervised tokens are the summary plus the template's end-of-turn tokens
    supervised = tok.decode(ex["input_ids"][n_prompt:])
    assert supervised.startswith(summary) and "<|im_end|>" in supervised
    assert "Short title" not in supervised
    # the prompt ends with the assistant header, so the model learns to start the summary there
    assert tok.decode(ex["input_ids"][:n_prompt]).endswith("<|im_start|>assistant\n")


def test_padding_is_masked_and_exact_length(tok):
    ex = D.encode(tok, D.user_message("T", "text"), "summary")
    padded = D.pad_to(ex, 256, tok.pad_token_id)  # room for the ~100-token instruction
    n = len(ex["input_ids"])
    assert n < 256
    assert len(padded["input_ids"]) == len(padded["labels"]) == 256
    assert padded["n_real"] == n
    assert padded["input_ids"][n:] == [tok.pad_token_id] * (256 - n)
    assert all(lab == D.IGNORE_INDEX for lab in padded["labels"][n:])


def test_too_long_examples_are_rejected_not_truncated(tok):
    ex = D.encode(tok, D.user_message("T", "word " * 200), "summary")
    with pytest.raises(ValueError, match="filtered out"):
        D.pad_to(ex, 32, tok.pad_token_id)


def test_templated_length_matches_encode(tok):
    rows = {"title": ["T1", "T2"], "text": ["short text", "a longer bill text " * 20], "summary": ["S1", "S2 longer"]}
    lengths = D.templated_lengths(tok, rows)
    for i in range(2):
        ex = D.encode(tok, D.user_message(rows["title"][i], rows["text"][i]), rows["summary"][i])
        assert lengths[i] == len(ex["input_ids"])


def test_dev_reserve_is_deterministic():
    reserved = [i for i in range(200) if D.is_dev_reserve(i)]
    assert reserved == [0, 50, 100, 150]
