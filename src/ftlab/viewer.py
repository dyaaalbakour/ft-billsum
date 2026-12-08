"""ftlab-viewer: one HTML page to explore the Phase 1b quality results.

Reads `scores.jsonl` and `eval_set.jsonl` from a QualityFlow results folder and writes
`viewer.html` next to them: one self-contained file (data inlined, no network) with the
model comparison and a bill browser that highlights, per token, what each metric matched.

- BERTScore: recomputed per token with the same tokenizer call, model, layer and greedy
  matching as bert-score (each token's best cosine match in the other text, rescaled with
  bert-score's baseline). The per-token means reproduce the stored P / R / F1; the script
  checks that and reports the largest difference.
- ROUGE-L: rouge-score's own tokenizer (lowercase, alphanumeric words, Porter stemming)
  and its longest-common-subsequence table and tie-breaking, so the highlighted words are
  exactly the subsequence the score counted.

Run:  make viewer   (or: uv run ftlab-viewer --dir results/quality)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from pathlib import Path

from ftlab import data as D
from ftlab import evaluate as EV

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("viewer_template.html")
WORD_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------- ROUGE-L

def _rouge_tokenizer():
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)._tokenizer


def rouge_words(text: str, tokenizer) -> tuple[list[str], list[tuple[int, int]]] | None:
    """rouge-score's tokens for `text` and the character span of each, or None if the two
    cannot be lined up (a lowercase character of a different length, which is rare)."""
    tokens = tokenizer.tokenize(text)
    lower = text.lower()
    if len(lower) != len(text):
        return None
    spans = [(m.start(), m.end()) for m in WORD_RE.finditer(lower)]
    return (tokens, spans) if len(spans) == len(tokens) else None


def lcs_pairs(ref: list[str], can: list[str]) -> list[tuple[int, int]]:
    """(reference index, candidate index) of each word of the longest common subsequence,
    with rouge-score's table and tie-breaking (rouge_scorer._lcs_table, _backtrack_norec)."""
    rows, cols = len(ref), len(can)
    t = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        ri, row, prev = ref[i - 1], t[i], t[i - 1]
        for j in range(1, cols + 1):
            row[j] = prev[j - 1] + 1 if ri == can[j - 1] else max(prev[j], row[j - 1])
    i, j, out = rows, cols, []
    while i > 0 and j > 0:
        if ref[i - 1] == can[j - 1]:
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif t[i][j - 1] > t[i - 1][j]:
            j -= 1
        else:
            i -= 1
    return out[::-1]


def rouge_f(n_lcs: int, n_ref: int, n_can: int) -> float:
    if not n_ref or not n_can or not n_lcs:
        return 0.0
    p, r = n_lcs / n_can, n_lcs / n_ref
    return 2 * p * r / (p + r)


# ---------------------------------------------------------------- BERTScore

class BertAligner:
    """bert-score's greedy matching, kept per token (bert_score.utils.greedy_cos_idf with idf off)."""

    def __init__(self, model_type: str = EV.BERTSCORE_MODEL, device: str = "cpu", lang: str = "en"):
        import bert_score
        import pandas as pd
        from bert_score.utils import get_model, get_tokenizer, model2layers

        self.layers = model2layers[model_type]
        self.tok = get_tokenizer(model_type, use_fast=False)  # the object bert_score.score uses
        self.model = get_model(model_type, self.layers).to(device).eval()
        self.device = device
        path = os.path.join(os.path.dirname(bert_score.__file__), f"rescale_baseline/{lang}/{model_type}.tsv")
        self.baseline = [float(x) for x in pd.read_csv(path).iloc[self.layers].to_numpy()[1:]]  # P, R, F
        self.model_type = model_type

    def encode(self, text: str) -> dict:
        """Token ids exactly as bert_score.utils.sent_encode gives them, their character
        spans in text.strip(), and the normalised layer embeddings."""
        import torch
        from bert_score.utils import bert_encode, sent_encode

        text = text.strip()
        ids = sent_encode(self.tok, text)
        kw = {"add_prefix_space": True} if "roberta" in self.model_type or "gpt2" in self.model_type else {}
        enc = self.tok(text, add_special_tokens=True, max_length=self.tok.model_max_length, truncation=True,
                       return_offsets_mapping=True, **kw) if text else {"input_ids": ids, "offset_mapping": [(0, 0)] * len(ids)}
        if list(enc["input_ids"]) != list(ids):
            raise RuntimeError("tokenizer offsets do not line up with bert-score's token ids")
        x = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            emb = bert_encode(self.model, x, attention_mask=torch.ones_like(x))[0]
        emb = emb / emb.norm(dim=-1, keepdim=True)
        special = {self.tok.cls_token_id, self.tok.sep_token_id}
        keep = [k for k, i in enumerate(ids) if i not in special]
        return {"emb": emb.float().cpu(), "keep": keep, "spans": [tuple(enc["offset_mapping"][k]) for k in keep],
                "truncated": len(ids) >= self.tok.model_max_length}

    def align(self, cand: dict, ref: dict) -> dict:
        """Per-token best matches both ways, rescaled with bert-score's baseline, plus P, R, F1."""
        sim = cand["emb"] @ ref["emb"].T  # all positions, special tokens included, as bert-score does
        best_c, arg_c = sim.max(dim=1)
        best_r, arg_r = sim.max(dim=0)
        bp, br, bf = self.baseline
        pos_r = {k: n for n, k in enumerate(ref["keep"])}
        pos_c = {k: n for n, k in enumerate(cand["keep"])}
        c_raw = [float(best_c[k]) for k in cand["keep"]]
        r_raw = [float(best_r[k]) for k in ref["keep"]]
        p = statistics.mean(c_raw) if c_raw else 0.0
        r = statistics.mean(r_raw) if r_raw else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {
            "P": (p - bp) / (1 - bp), "R": (r - br) / (1 - br), "F1": (f - bf) / (1 - bf),
            "cand_score": [(v - bp) / (1 - bp) for v in c_raw],
            "cand_match": [pos_r.get(int(arg_c[k]), -1) for k in cand["keep"]],  # -1: matched <s> or </s>
            "ref_score": [(v - br) / (1 - br) for v in r_raw],
            "ref_match": [pos_c.get(int(arg_r[k]), -1) for k in ref["keep"]],
        }


# ---------------------------------------------------------------- payload

def _flat(spans) -> list[int]:
    return [x for s in spans for x in s]


def _milli(xs) -> list[int]:
    return [round(1000 * x) for x in xs]


def _trunc_at(enc: dict) -> int | None:
    return enc["spans"][-1][1] if enc["truncated"] and enc["spans"] else None


def build_payload(records: list[dict], eval_set: list[dict], *, aligner: BertAligner, instruction: str = "",
                  title: str = "") -> tuple[dict, dict]:
    """(payload for the page, check: largest differences from the stored scores)."""
    models = EV.model_order(list(dict.fromkeys(r["model"] for r in records)))
    key = lambda split, idx: f"{split}#{idx}"  # noqa: E731
    by_model = {m: {key(r["split"], r["idx"]): r for r in records if r["model"] == m} for m in models}
    rtok = _rouge_tokenizer()

    bills, gens, diffs = [], {m: [] for m in models}, {"bertscore": 0.0, "rougeL": 0.0, "unaligned_rouge": 0}
    for e in eval_set:
        k = key(e["split"], e["idx"])
        ref_text = e["summary"].strip()
        ref_enc = aligner.encode(ref_text)
        ref_words = rouge_words(ref_text, rtok)
        bills.append({"key": k, "split": e["split"], "idx": e["idx"], "title": e["title"].strip(), "text": e["text"].strip(),
                      "ref": ref_text, "rt": _flat(ref_enc["spans"]), "rtrunc": _trunc_at(ref_enc),
                      "rw": _flat(ref_words[1]) if ref_words else None})
        for m in models:
            r = by_model[m][k]
            gen_text = r["generation"].strip()
            gen_enc = aligner.encode(gen_text)
            a = aligner.align(gen_enc, ref_enc)
            diffs["bertscore"] = max(diffs["bertscore"], *(abs(a[x] - r[f"bertscore_{x}"]) for x in ("P", "R", "F1")))
            gen_words = rouge_words(gen_text, rtok)
            if ref_words and gen_words:
                pairs = lcs_pairs(ref_words[0], gen_words[0])
                diffs["rougeL"] = max(diffs["rougeL"], abs(rouge_f(len(pairs), len(ref_words[0]), len(gen_words[0])) - r["rougeL"]))
            else:
                pairs = None
                diffs["unaligned_rouge"] += 1
            gens[m].append({
                "gen": gen_text, "gt": _flat(gen_enc["spans"]), "gtrunc": _trunc_at(gen_enc),
                "gs": _milli(a["cand_score"]), "gm": a["cand_match"], "rs": _milli(a["ref_score"]), "rm": a["ref_match"],
                "gw": _flat(gen_words[1]) if gen_words else None, "lcs": _flat(pairs) if pairs is not None else None,
                "F1": r["bertscore_F1"], "P": r["bertscore_P"], "R": r["bertscore_R"], "rougeL": r["rougeL"],
                "words": r["gen_words"], "ref_words": r["ref_words"], "hit_max": r["hit_max"], "new_tokens": r["new_tokens"],
                "max_tokens": r.get("max_new_tokens"),
            })

    agg = {m: EV.aggregate(list(by_model[m].values())) for m in models}
    payload = {
        "title": title, "instruction": instruction, "bertscore_model": aligner.model_type,
        "bertscore_layer": aligner.layers, "baseline": aligner.baseline,
        "gen_kwargs": {k: v for k, v in EV.GEN_KWARGS.items() if v is not None},
        "models": model_entries(models, by_model),
        "agg": agg, "bills": bills, "gens": gens,
    }
    return payload, diffs


def display_name(model_id: str) -> str:
    """Qwen/Qwen2.5-0.5B-Instruct -> Qwen2.5 0.5B; openrouter:anthropic/claude-sonnet-5.5 -> Claude Sonnet 5.5;
    a fine-tuned key keeps its ' + LoRA <steps>' suffix."""
    if EV.is_api_model(model_id):
        return " ".join(w.capitalize() if w.isalpha() else w for w in model_id.split("/")[-1].split("-"))
    base, mark, steps = model_id.partition(EV.FINETUNED_MARK)
    return base.split("/")[-1].replace("-Instruct", "").replace("Qwen2.5-", "Qwen2.5 ") + (mark + steps if mark else "")


def model_entries(models: list[str], by_model: dict[str, dict]) -> list[dict]:
    """Name, kind, colour and a one-line note per model. Base models take the blue ramp in
    size order; the fine-tuned and API models take their own categorical hues."""
    out, n_base = [], 0
    for m in models:
        kind, recs = EV.model_kind(m), list(by_model[m].values())
        limits = sorted({r.get("max_new_tokens") for r in recs} - {None})
        max_tokens = "/".join(map(str, limits)) or "?"
        note = ""
        if kind == "base":
            color, n_base = f"m{min(n_base, 2) + 1}", n_base + 1
        elif kind == "finetuned":
            color = "ft"
            base, _, steps = m.partition(EV.FINETUNED_MARK)
            cfg_path = Path(recs[0].get("adapter") or "") / "adapter_config.json"
            lora = ""
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text())
                lora = f" (r={cfg['r']}, alpha {cfg['lora_alpha']}, on {', '.join(sorted(cfg['target_modules']))})"
            note = (f"{base} with a LoRA adapter{lora} trained for {steps} steps, one BillSum train bill per step; "
                    "same prompt and decoding as the base models.")
        else:
            color = "api"
            served = sorted({r.get("served_by", "?") for r in recs})
            reasoning = sum(r.get("reasoning_tokens") or 0 for r in recs)
            cost = sum(r.get("cost") or 0 for r in recs)
            note = (f"{m.removeprefix(EV.API_PREFIX)} through OpenRouter ({', '.join(served)}), reasoning effort "
                    f"{EV.API_REASONING['effort']} ({reasoning:,} reasoning tokens in all), at most {max_tokens} output tokens (reasoning and text), "
                    f"the provider's default sampling (so a rerun gives different text); ${cost:.2f} for {len(recs)} bills.")
        out.append({"id": m, "name": display_name(m), "kind": kind, "color": color, "note": note,
                    "max_tokens": max_tokens})
    return out


def render(payload: dict) -> str:
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    data = data.replace("</", "<\\/")  # nothing in the data can close the <script> element
    return TEMPLATE.read_text().replace("/*__DATA__*/", data)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="results/quality", help="QualityFlow results folder")
    p.add_argument("--bertscore-model", default="", help="Default: roberta-large, or distilbert for a smoke folder")
    p.add_argument("--device", default="", help="Default: mps if available, else cpu")
    p.add_argument("--out", default="", help="Default: <dir>/viewer.html")
    args = p.parse_args(argv)

    import torch

    d = (REPO / args.dir) if not Path(args.dir).is_absolute() else Path(args.dir)
    smoke = "smoke" in d.parts
    model_type = args.bertscore_model or (EV.SMOKE_BERTSCORE_MODEL if smoke else EV.BERTSCORE_MODEL)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    records, eval_set = read_jsonl(d / "scores.jsonl"), read_jsonl(d / "eval_set.jsonl")
    print(f"[viewer] {len(records)} scored summaries, {len(eval_set)} bills; BERTScore {model_type} on {device}", flush=True)

    aligner = BertAligner(model_type, device)
    finetuned = any(EV.model_kind(r["model"]) == "finetuned" for r in records)
    title = "Summary quality: " + ("zero-shot and fine-tuned" if finetuned else "zero-shot baseline")
    payload, diffs = build_payload(records, eval_set, aligner=aligner, instruction=D.INSTRUCTION,
                                   title=title + (" (smoke)" if smoke else ""))
    out = Path(args.out) if args.out else d / "viewer.html"
    out.write_text(render(payload))
    print(f"[viewer] largest difference from the stored scores: BERTScore {diffs['bertscore']:.4f}, "
          f"ROUGE-L {diffs['rougeL']:.6f}; summaries without word highlighting: {diffs['unaligned_rouge']}")
    if diffs["bertscore"] > 0.01 or diffs["rougeL"] > 1e-6:
        print("[viewer] WARNING: the token alignment does not reproduce the stored scores; highlights may be off")
    print(f"[viewer] wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
