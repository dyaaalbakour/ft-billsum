"""Summary quality: fixed eval sets, greedy generation, BERTScore and ROUGE-L.

Both metrics are sanity checks, not quality measures: they reward overlap with one
reference summary, and BERTScore's roberta-large reads at most 512 tokens, so long
summaries are scored on roughly their first 400 words.

Generation uses `model.generate()` with greedy decoding and Qwen's own repetition
penalty (1.1), identical for the base and any fine-tuned model.
"""
from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

from ftlab import data as D

GEN_KWARGS = {"do_sample": False, "num_beams": 1, "temperature": None, "top_p": None, "top_k": None,
              "repetition_penalty": 1.1}
BERTSCORE_MODEL = "roberta-large"           # bert-score's default for English (layer 17)
SMOKE_BERTSCORE_MODEL = "distilbert-base-uncased"


# ---------------------------------------------------------------- eval sets

def _fitting(ds, tok, max_len: int, instruction: str) -> list[int]:
    lengths = D.templated_lengths(tok, ds, instruction)
    return [i for i, n in enumerate(lengths) if n <= max_len]


def _rows(ds, split: str, idxs: list[int]) -> list[dict]:
    out = []
    for i in idxs:
        r = ds[i]
        out.append({"split": split, "idx": i, "title": r["title"], "text": r["text"], "summary": r["summary"]})
    return out


def build_eval_set(tok, instruction: str, *, n_test: int, n_ca: int, max_len: int = 2048, seed: int = 0,
                   rows: int | None = None, datasets: dict | None = None) -> list[dict]:
    """n_test bills from `test` plus n_ca from `ca_test` (California bills, out of domain),
    each fitting in `max_len` tokens (prompt with `instruction` + reference). Deterministic."""
    get = (lambda split: datasets[split]) if datasets else (lambda split: D.load_billsum(split, rows))
    rng = random.Random(seed)
    eval_set = []
    for split, n in (("test", n_test), ("ca_test", n_ca)):
        ds = get(split)
        pool = _fitting(ds, tok, max_len, instruction)
        eval_set += _rows(ds, split, sorted(rng.sample(pool, min(n, len(pool)))))
    return eval_set


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- generation

def generate(model_id: str, examples: list[dict], instruction: str, device: str, *, batch_size: int = 8,
             max_new_tokens: int = 512, adapter: str | None = None) -> dict:
    """Greedy summaries for `examples`, in their original order, plus timing."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).to(device).eval()

    prompts = [tok.apply_chat_template([{"role": "user", "content": D.user_message(e["title"], e["text"], instruction)}],
                                       tokenize=False, add_generation_prompt=True) for e in examples]
    # longest first, so each batch pads little and the first batch shows the worst memory
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    outputs: dict[int, tuple[str, int]] = {}
    t0 = time.perf_counter()
    for b in range(0, len(order), batch_size):
        ids = order[b:b + batch_size]
        enc = tok([prompts[i] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **GEN_KWARGS)
        new = out[:, enc["input_ids"].shape[1]:]
        for i, row in zip(ids, new):
            n_new = int((row != tok.pad_token_id).sum())
            outputs[i] = (tok.decode(row, skip_special_tokens=True).strip(), n_new)
        print(f"[generate] {model_id.split('/')[-1]}: {min(b + batch_size, len(order))}/{len(order)} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    seconds = time.perf_counter() - t0
    del model
    if device == "mps":
        torch.mps.empty_cache()
    texts = [outputs[i][0] for i in range(len(examples))]
    n_new = [outputs[i][1] for i in range(len(examples))]
    return {"texts": texts, "new_tokens": n_new, "hit_max": [n >= max_new_tokens for n in n_new],
            "seconds": seconds, "max_new_tokens": max_new_tokens, **({"adapter": [adapter] * len(texts)} if adapter else {})}


# A fine-tuned model is named "finetuned:<FinetuneFlow results dir>" in --models; its record key
# names the base model and the training, e.g. "Qwen/Qwen2.5-0.5B-Instruct + LoRA 300".
FINETUNED_PREFIX = "finetuned:"
FINETUNED_MARK = " + LoRA "


def resolve_finetuned(spec: str, repo: Path) -> tuple[str, str, str]:
    """'finetuned:<dir>' -> (model key, base model id, adapter dir), from <dir>/train_record.json."""
    d = Path(spec.removeprefix(FINETUNED_PREFIX))
    d = d if d.is_absolute() else repo / d
    rec = json.loads((d / "train_record.json").read_text())
    adapter = rec.get("adapter")
    if rec.get("status") != "ok" or not adapter or not (Path(adapter) / "adapter_config.json").exists():
        raise ValueError(f"{d}: no finished fine-tuning with a saved adapter (status {rec.get('status')}, adapter {adapter})")
    return f"{rec['model']}{FINETUNED_MARK}{rec['steps_done']}", rec["model"], adapter


def model_kind(model_id: str) -> str:
    """'api' (OpenRouter), 'finetuned' (base model + LoRA adapter) or 'base' (zero-shot local model)."""
    if is_api_model(model_id):
        return "api"
    return "finetuned" if FINETUNED_MARK in model_id else "base"


def model_order(models: list[str]) -> list[str]:
    """Base models first, then fine-tuned ones, then API models; otherwise in the given order."""
    rank = {"base": 0, "finetuned": 1, "api": 2}
    return sorted(models, key=lambda m: rank[model_kind(m)])


# API models run over OpenRouter (decided 2026-12-07: the one baseline that is not local), named
# "openrouter:<OpenRouter model id>" in --models. Sonnet 5.5's reasoning cannot be switched off
# there (effort "none" -> HTTP 400 "Reasoning is mandatory for this endpoint"), so it runs at the
# lowest effort; on a probe bill that used 0 reasoning tokens (2026-12-07). Reasoning tokens are
# recorded per bill, and max_tokens caps reasoning and text together.
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
API_PREFIX = "openrouter:"
API_REASONING = {"effort": "low"}
API_WORKERS = 8
API_ATTEMPTS = 5


def is_api_model(model_id: str) -> bool:
    return model_id.startswith(API_PREFIX)


def generate_api(model_id: str, examples: list[dict], instruction: str, *, max_new_tokens: int = 512,
                 workers: int = API_WORKERS, post=None) -> dict:
    """Zero-shot summaries from a model on OpenRouter, in the examples' order, plus timing.

    The same user message as the local models (instruction, title, bill text) and no system
    prompt; lowest reasoning effort; at most `max_new_tokens` output tokens. No temperature
    (Sonnet 5.5 takes none), so summaries differ from run to run. `post(body)` returns a
    response with `.status_code` and `.json()`; the default posts to OpenRouter with
    OPENROUTER_API_KEY, which is never printed.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import requests

    if post is None:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (put it in .env)")

        def post(body):
            return requests.post(OPENROUTER_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)

    slug = model_id.removeprefix(API_PREFIX)

    def one(e: dict):
        body = {"model": slug, "max_tokens": max_new_tokens, "reasoning": API_REASONING,
                "messages": [{"role": "user", "content": D.user_message(e["title"], e["text"], instruction)}]}
        for attempt in range(API_ATTEMPTS):
            last = attempt == API_ATTEMPTS - 1
            try:
                r = post(body)
            except requests.RequestException:  # connection error or timeout
                if last:
                    raise
                time.sleep(2 ** attempt)
                continue
            j = r.json() if r.status_code != 204 else {}
            choice = (j.get("choices") or [{}])[0]
            retry = r.status_code == 429 or r.status_code >= 500 or choice.get("finish_reason") == "error"
            if retry and not last:
                time.sleep(2 ** attempt)
                continue
            if r.status_code != 200 or "error" in j or not j.get("choices"):
                raise RuntimeError(f"OpenRouter HTTP {r.status_code} for {e.get('split')} #{e.get('idx')}: {j.get('error')}")
            usage = j.get("usage") or {}
            return ((choice["message"].get("content") or "").strip(), usage.get("completion_tokens") or 0,
                    choice.get("finish_reason"), choice.get("native_finish_reason") or choice.get("finish_reason"),
                    f"{j.get('model')} via {j.get('provider')}",
                    (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0, usage.get("cost") or 0.0)

    outputs: dict[int, tuple] = {}
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, e): i for i, e in enumerate(examples)}
        for done, f in enumerate(as_completed(futures), 1):
            outputs[futures[f]] = f.result()
            if done % 8 == 0 or done == len(examples):
                print(f"[generate] {slug}: {done}/{len(examples)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    rows = [outputs[i] for i in range(len(examples))]
    return {"texts": [r[0] for r in rows], "new_tokens": [r[1] for r in rows],
            "hit_max": [r[2] == "length" for r in rows], "stop_reason": [r[3] for r in rows],
            "served_by": [r[4] for r in rows], "reasoning_tokens": [r[5] for r in rows], "cost": [r[6] for r in rows],
            "seconds": time.perf_counter() - t0, "max_new_tokens": max_new_tokens}


# ---------------------------------------------------------------- scoring

def rouge_l(cands: list[str], refs: list[str]) -> list[float]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return [scorer.score(r, c)["rougeL"].fmeasure for c, r in zip(cands, refs)]


def bertscore(cands: list[str], refs: list[str], device: str, model_type: str = BERTSCORE_MODEL) -> dict:
    """Per-example BERTScore P, R, F1, rescaled with bert-score's baseline (0 = unrelated text)."""
    import bert_score

    # an empty candidate makes bert-score warn and score it 0; score a single space instead
    cands = [c if c.strip() else " " for c in cands]
    P, R, F = bert_score.score(cands, refs, model_type=model_type, lang="en", rescale_with_baseline=True,
                               device=device, verbose=False, batch_size=16)
    return {"P": P.tolist(), "R": R.tolist(), "F1": F.tolist()}


def score(examples: list[dict], gen: dict, device: str, bertscore_model: str = BERTSCORE_MODEL) -> list[dict]:
    refs = [e["summary"] for e in examples]
    bs = bertscore(gen["texts"], refs, device, bertscore_model)
    rl = rouge_l(gen["texts"], refs)
    return [{
        "split": e["split"], "idx": e["idx"], "title": e["title"], "generation": gen["texts"][i],
        "reference": e["summary"], "bertscore_P": bs["P"][i], "bertscore_R": bs["R"][i],
        "bertscore_F1": bs["F1"][i], "rougeL": rl[i], "new_tokens": gen["new_tokens"][i],
        "hit_max": gen["hit_max"][i], "gen_words": len(gen["texts"][i].split()),
        "ref_words": len(e["summary"].split()), "max_new_tokens": gen["max_new_tokens"],
        **{k: gen[k][i] for k in ("stop_reason", "served_by", "reasoning_tokens", "cost", "adapter") if k in gen},
    } for i, e in enumerate(examples)]


def keep_previous(prev_records: list[dict], prev_summary: str, instruction_id: str, eval_set: list[dict],
                  run_models: list[str]) -> dict[str, list[dict]]:
    """Earlier results to keep beside this run's: the models in them that this run did not evaluate.

    Kept only if they were scored on exactly this eval set with this instruction. Otherwise a
    ValueError, so a run never silently drops another run's models or mixes in incomparable ones.
    """
    others: dict[str, list[dict]] = {}
    for r in prev_records:
        if r["model"] not in run_models:
            others.setdefault(r["model"], []).append(r)
    keys = sorted((e["split"], e["idx"]) for e in eval_set)
    for m, rs in others.items():
        if sorted((r["split"], r["idx"]) for r in rs) != keys:
            raise ValueError(f"earlier results for {m} cover a different eval set; include it in --models or move them away")
        if f"(`{instruction_id}`" not in prev_summary:
            raise ValueError(f"earlier results for {m} used another instruction than `{instruction_id}`; "
                             "include it in --models or move them away")
    return others


def aggregate(records: list[dict]) -> dict:
    """Means per split and overall."""
    out = {}
    for split in ["all"] + sorted({r["split"] for r in records}):
        rs = [r for r in records if split == "all" or r["split"] == split]
        out[split] = {
            "n": len(rs),
            **{k: statistics.mean(r[k] for r in rs) for k in ("bertscore_P", "bertscore_R", "bertscore_F1", "rougeL")},
            "gen_words": statistics.median(r["gen_words"] for r in rs),
            "ref_words": statistics.median(r["ref_words"] for r in rs),
            "hit_max_pct": 100 * sum(r["hit_max"] for r in rs) / len(rs),
        }
    return out


# ---------------------------------------------------------------- report

def render_baseline(results: dict) -> str:
    """results: {model_id: aggregate}"""
    lines = ["| model | split | n | BERTScore F1 | BERTScore P | BERTScore R | ROUGE-L | median words (reference) | hit max tokens |",
             "|---|---|---|---|---|---|---|---|---|"]
    for model, agg in results.items():
        for split in ("test", "ca_test", "all"):
            if split not in agg:
                continue
            a = agg[split]
            lines.append(f"| {model.split('/')[-1]} | {split} | {a['n']} | {a['bertscore_F1']:.3f} | {a['bertscore_P']:.3f} | "
                         f"{a['bertscore_R']:.3f} | {a['rougeL']:.3f} | {a['gen_words']:.0f} ({a['ref_words']:.0f}) | "
                         f"{a['hit_max_pct']:.0f}% |")
    return "\n".join(lines)


def render_samples(records_by_model: dict, n: int = 5) -> str:
    """Side-by-side generations for the first n test bills (same bills for every model)."""
    models = list(records_by_model)
    first = [r for r in records_by_model[models[0]] if r["split"] == "test"][:n]
    parts = ["# Sample generations", "",
             "Greedy decoding, the configured instruction, the first test bills of the eval set. "
             "Scores are BERTScore F1 / ROUGE-L against the reference.", ""]
    for r in first:
        parts += [f"## test #{r['idx']}: {r['title'][:150]}", "", "**Reference**", "", r["reference"].strip(), ""]
        for m in models:
            g = next(x for x in records_by_model[m] if x["split"] == r["split"] and x["idx"] == r["idx"])
            parts += [f"**{m.split('/')[-1]}** ({g['bertscore_F1']:.3f} / {g['rougeL']:.3f})", "", g["generation"] or "_(empty)_", ""]
    return "\n".join(parts)


CAVEATS = """**Read these numbers as sanity checks, not quality measures.** ROUGE-L counts the
longest common word subsequence with one reference summary; BERTScore matches contextual
embeddings, rescaled so that 0 is roughly unrelated text. Both reward matching the reference's
wording and length, not being correct or useful. BERTScore's roberta-large reads at most 512
tokens, so summaries longer than about 400 words are scored on their beginning only.
`ca_test` holds California bills, unlike the US bills the instruction describes (and, in
Phase 3, trained on), and its references follow a different style ("Existing law ...
This bill would ...")."""
