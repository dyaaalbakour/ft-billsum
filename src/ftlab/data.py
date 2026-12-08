"""BillSum loading, length filtering, prompt format and loss masking.

Examples are *filtered* by their full templated length (prompt + summary), never
truncated: cutting the bill but keeping its full summary would teach the model to
write about text it never saw.

Training subsets are written as JSONL with `prompt` (the user turn, before the chat
template) and `completion` (the summary), the standard prompt-completion format of the
Hugging Face tooling. Training and evaluation apply the same chat template to it.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

DATASET = "FiscalNote/billsum"
IGNORE_INDEX = -100

PROMPTS = Path(__file__).resolve().parents[2] / "configs" / "prompts.yaml"


def load_prompts(path: Path = PROMPTS) -> dict:
    """{"instruction": <id>, "candidates": {<id>: <text>}} from configs/prompts.yaml."""
    import yaml

    raw = yaml.safe_load(path.read_text())
    if raw["instruction"] not in raw["candidates"]:
        raise ValueError(f"instruction {raw['instruction']!r} is not one of {sorted(raw['candidates'])}")
    return raw


# The instruction for training data and evaluation (`style_length`, fixed by decision).
# The memory measurements do not depend on it: every example is padded to the full length.
_PROMPTS = load_prompts()
INSTRUCTION = _PROMPTS["candidates"][_PROMPTS["instruction"]]


def user_message(title: str, text: str, instruction: str = INSTRUCTION) -> str:
    return f"{instruction}\n\nTitle: {title.strip()}\n\nBill text:\n{text.strip()}"


def is_dev_reserve(idx: int) -> bool:
    """Every 50th train row is held out and never trained on (a pool for validation)."""
    return idx % 50 == 0


def _chat(prompt: str, completion: str | None = None) -> list[dict]:
    msgs = [{"role": "user", "content": prompt}]
    if completion is not None:
        msgs.append({"role": "assistant", "content": completion})
    return msgs


def prompt_text(tok, prompt: str) -> str:
    return tok.apply_chat_template(_chat(prompt), tokenize=False, add_generation_prompt=True)


def full_text(tok, prompt: str, completion: str) -> str:
    return tok.apply_chat_template(_chat(prompt, completion), tokenize=False)


def encode(tok, prompt: str, completion: str) -> dict:
    """Token ids and labels for one example: labels are -100 on every prompt token.

    Prompt and full conversation are tokenised separately; the chat template's special
    tokens fix the boundary, and the assert guards against a template where they don't.
    """
    p_ids = tok(prompt_text(tok, prompt), add_special_tokens=False)["input_ids"]
    f_ids = tok(full_text(tok, prompt, completion), add_special_tokens=False)["input_ids"]
    if f_ids[: len(p_ids)] != p_ids:
        raise ValueError("chat template: the prompt is not a token prefix of the full conversation")
    labels = [IGNORE_INDEX] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels, "prompt_len": len(p_ids)}


def pad_to(example: dict, seq_len: int, pad_id: int) -> dict:
    """Right-pad to exactly `seq_len`; padding is masked out of the loss.

    Every step then processes `seq_len` tokens, so peak memory is the true worst case
    for that length and lines up with the estimate. With batch size 1, right padding and
    causal attention, real tokens never attend to the padding after them, so no
    attention mask is needed (which also keeps SDPA on its causal fast path).
    """
    n = len(example["input_ids"])
    if n > seq_len:
        raise ValueError(f"example has {n} tokens > seq_len {seq_len}; it should have been filtered out")
    pad = seq_len - n
    return {
        "input_ids": example["input_ids"] + [pad_id] * pad,
        "labels": example["labels"] + [IGNORE_INDEX] * pad,
        "n_real": n,
    }


def load_billsum(split: str = "train", rows: int | None = None):
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=split)
    if rows is not None:
        ds = ds.select(range(min(rows, len(ds))))
    return ds


def templated_lengths(tok, ds, instruction: str = INSTRUCTION, batch: int = 512) -> list[int]:
    """Full templated token length (prompt + summary + template tokens) per row."""
    titles, texts, summaries = list(ds["title"]), list(ds["text"]), list(ds["summary"])
    lengths: list[int] = []
    for i in range(0, len(texts), batch):
        convs = [
            full_text(tok, user_message(t, x, instruction), s)
            for t, x, s in zip(titles[i:i + batch], texts[i:i + batch], summaries[i:i + batch])
        ]
        ids = tok(convs, add_special_tokens=False)["input_ids"]
        lengths.extend(len(x) for x in ids)
    return lengths


def prepare(
    out_dir: str | Path,
    tokenizer_id: str,
    seq_lens: list[int],
    n_examples: int,
    *,
    train_rows: int | None = None,
    seed: int = 0,
) -> dict[int, dict]:
    """Write one training subset per sequence length; return paths and kept counts."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    ds = load_billsum("train", train_rows)
    lengths = templated_lengths(tok, ds)
    out: dict[int, dict] = {}
    for L in sorted(set(seq_lens)):
        pool = [i for i, n in enumerate(lengths) if n <= L and not is_dev_reserve(i)]
        if not pool:
            raise ValueError(f"no BillSum train examples fit in {L} tokens")
        chosen = sorted(random.Random(seed).sample(pool, min(n_examples, len(pool))))
        d = Path(out_dir) / f"len{L}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / "train.jsonl"
        with path.open("w") as f:
            for i in chosen:
                row = ds[i]
                f.write(json.dumps({
                    "prompt": user_message(row["title"], row["text"]),
                    "completion": row["summary"],
                    "idx": i,
                    "n_tokens": lengths[i],
                }) + "\n")
        out[L] = {
            "path": str(path),
            "kept": len(pool),
            "scanned": len(lengths),
            "kept_pct": 100 * len(pool) / len(lengths),
            "written": len(chosen),
            "mean_tokens": sum(lengths[i] for i in chosen) / len(chosen),
        }
    return out


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]
