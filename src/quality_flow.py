"""QualityFlow: zero-shot summary quality of the base models, with one fixed instruction.

Steps:
  1. start         - stamp the run folder, read the instruction, print the plan
  2. prepare_eval  - fixed eval set: test + ca_test bills that fit in 2048 tokens
  3. baseline      - foreach model: zero-shot greedy summaries of the eval set, scored
  4. join_baseline - write results/quality/: summary.md, scores.jsonl, samples.md, eval_set.jsonl
  5. end

The instruction is `instruction:` in configs/prompts.yaml: `style_length` ("... Keep it
under 200 words."), fixed by decision on 2026-12-07, which also dropped the prompt check.
An `openrouter:<model id>` in --models runs over the OpenRouter API instead (lowest reasoning
effort, at most api_max_tokens output tokens; OPENROUTER_API_KEY from .env). A
`finetuned:<FinetuneFlow results dir>` runs that run's base model with its LoRA adapter, with the
same decoding as the base models (Phase 3). A run keeps the earlier results of models it does not evaluate,
if they were scored on the same eval set with the same instruction, so one model can be added
without re-running the others.
Kept apart from MemoryLabFlow so a quality run never triggers the memory sweep. Phase 3
adds fine-tuning and the fine-tuned model's evaluation here, on the same eval set.

Run:
    make smoke-quality   # tiny model on CPU, 3 bills, results in results/smoke/quality/
    make baseline        # the real run on MPS (~20 min), results in results/quality/
    make baseline-sonnet # add Claude Sonnet 5.5 to results/quality/ (~2 min, OpenRouter)
    make eval-finetuned  # add the fine-tuned model from results/finetune/ to results/quality/ (~4 min)
"""
import os

# Same as memlab_flow.py: keep Metaflow local even when run by hand.
os.environ.setdefault("METAFLOW_DEFAULT_DATASTORE", "local")
os.environ.setdefault("METAFLOW_DEFAULT_METADATA", "local")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datetime as dt  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from dotenv import load_dotenv  # noqa: E402
from metaflow import FlowSpec, Parameter, step  # noqa: E402

from ftlab import data as D  # noqa: E402
from ftlab import estimate  # noqa: E402
from ftlab import evaluate as EV  # noqa: E402
from ftlab.device import machine_info  # noqa: E402

load_dotenv()  # HF_TOKEN, if present, is read from the environment. Never printed.

REPO = Path(__file__).resolve().parent.parent
SMOKE_MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
# Seconds per bill ~ 3.2 x (billions of parameters)^0.8, batches of 8 on MPS, at most 512 new
# tokens. Measured 2026-12-07 (plain prompt): 1.5B 4.3 s, 3B 7.7 s, 7B 17.6 s (the formula
# gives 4.5, 7.9, 16.2); 0.5B 1.0-1.6 s. A batch runs until its longest summary ends.
SECONDS_PER_EXAMPLE_PER_B = 3.2
API_SECONDS_PER_BILL = 8.0  # a guess for one OpenRouter request, not measured; API_WORKERS run at once
QWEN_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"  # the eval set is filtered by Qwen2.5 token counts


class QualityFlow(FlowSpec):
    """Score zero-shot base models on a fixed eval set with the configured instruction."""

    smoke = Parameter("smoke", default=False, type=bool, help="Tiny model on CPU, 3 bills, 16 new tokens")
    models = Parameter("models", default="Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-3B-Instruct",
                       help="Comma-separated: Hugging Face base models, openrouter:<model id>, finetuned:<FinetuneFlow results dir>")
    n_test = Parameter("n_test", default=50, type=int, help="Bills from the test split")
    n_ca = Parameter("n_ca", default=25, type=int, help="Bills from the ca_test split (California)")
    max_new_tokens = Parameter("max_new_tokens", default=512, type=int, help="Generation limit (local models)")
    # Claude's tokenizer uses more tokens per word than Qwen's: at 512, 53 of 75 Sonnet summaries stopped
    # mid-sentence at about 240 words, where 512 Qwen tokens hold about 380 (raised to 2048 on 2026-12-07).
    api_max_tokens = Parameter("api_max_tokens", default=2048, type=int,
                               help="Output-token limit for openrouter: models (reasoning and text together)")
    batch_size = Parameter("batch_size", default=8, type=int, help="Bills generated together")
    out = Parameter("out", default="", help="Results folder (default results/quality/, or results/smoke/quality/)")

    @step
    def start(self):
        """Stamp the run folder, read the instruction and print the plan."""
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = str(REPO / "runs" / f"quality_{timestamp}{'_smoke' if self.smoke else ''}")
        Path(self.run_dir).mkdir(parents=True, exist_ok=True)
        default_out = REPO / "results" / ("smoke/quality" if self.smoke else "quality")
        self.results_dir = str((REPO / self.out) if self.out else default_out)
        self.machine = machine_info()
        self.device = "cpu" if self.smoke else "mps"
        self.instruction_id = D.load_prompts()["instruction"]
        self.instruction = D.INSTRUCTION
        wanted = [m.strip() for m in self.models.split(",") if m.strip()]
        if self.smoke:  # the tiny model, plus any fine-tuned (smoke) adapter asked for
            wanted = [SMOKE_MODEL] + [m for m in wanted if m.startswith(EV.FINETUNED_PREFIX)]
        self.adapters, self.model_list = {}, []  # adapters: model key -> (base model, adapter dir)
        for m in wanted:
            if m.startswith(EV.FINETUNED_PREFIX):
                key, base, adapter = EV.resolve_finetuned(m, REPO)
                self.adapters[key] = (base, adapter)
                m = key
            self.model_list.append(m)
        self.sizes = dict(test=2, ca=1) if self.smoke else dict(test=self.n_test, ca=self.n_ca)
        self.gen_tokens = 16 if self.smoke else self.max_new_tokens
        self.api_tokens = self.api_max_tokens
        self.bertscore_model = EV.SMOKE_BERTSCORE_MODEL if self.smoke else EV.BERTSCORE_MODEL

        n_eval = self.sizes["test"] + self.sizes["ca"]
        print(f"[start] Run folder: {self.run_dir}")
        print(f"  Instruction ({self.instruction_id}): {self.instruction}")
        print(f"  Baseline: {', '.join(self.model_list)} on {n_eval} bills "
              f"({self.sizes['test']} test + {self.sizes['ca']} ca_test), greedy, max {self.gen_tokens} new tokens")
        for key, (base, adapter) in self.adapters.items():
            print(f"  Fine-tuned: {key} = {base} with the LoRA adapter {adapter}")
        if not self.smoke:
            def billions(m):
                return estimate.param_counts(estimate.arch(self.adapters.get(m, (m,))[0]))["total"] / 1e9
            api = [m for m in self.model_list if EV.is_api_model(m)]
            secs = sum(n_eval * SECONDS_PER_EXAMPLE_PER_B * billions(m) ** 0.8 for m in self.model_list if m not in api)
            secs += len(api) * n_eval * API_SECONDS_PER_BILL / EV.API_WORKERS
            secs += 60 * (1 + len(self.model_list))  # model loads, tokenising the splits, BERTScore
            if api:
                print(f"  Over OpenRouter: {', '.join(api)} (reasoning {EV.API_REASONING}, at most {self.api_tokens} output tokens, "
                      f"{EV.API_WORKERS} requests at a time)")
            print(f"  Estimated time: about {secs / 60:.0f} min (less if the models keep to 200 words)")
        self.next(self.prepare_eval)

    @step
    def prepare_eval(self):
        """Fixed eval set: every bill fits in 2048 tokens with the instruction."""
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(SMOKE_MODEL if self.smoke else QWEN_TOKENIZER)  # all Qwen2.5 sizes share it
        rows = 600 if self.smoke else None
        self.eval_set = EV.build_eval_set(tok, self.instruction, n_test=self.sizes["test"], n_ca=self.sizes["ca"],
                                          rows=rows)
        for d in (Path(self.results_dir), Path(self.run_dir)):
            EV.write_jsonl(self.eval_set, d / "eval_set.jsonl")
        print(f"[prepare_eval] eval {len(self.eval_set)} bills "
              f"({sum(e['split'] == 'test' for e in self.eval_set)} test, "
              f"{sum(e['split'] == 'ca_test' for e in self.eval_set)} ca_test)")
        self.next(self.baseline, foreach="model_list")

    @step
    def baseline(self):
        """Zero-shot greedy summaries of the eval set with the configured instruction, scored."""
        self.model_id = self.input
        if EV.is_api_model(self.model_id):
            gen = EV.generate_api(self.model_id, self.eval_set, self.instruction, max_new_tokens=self.api_tokens)
        elif self.model_id in self.adapters:  # same decoding as the base models, with the adapter on top
            base, adapter = self.adapters[self.model_id]
            gen = EV.generate(base, self.eval_set, self.instruction, self.device, batch_size=self.batch_size,
                              max_new_tokens=self.gen_tokens, adapter=adapter)
        else:
            gen = EV.generate(self.model_id, self.eval_set, self.instruction, self.device,
                              batch_size=self.batch_size, max_new_tokens=self.gen_tokens)
        self.records = EV.score(self.eval_set, gen, self.device, self.bertscore_model)
        self.agg = EV.aggregate(self.records)
        self.gen_seconds = gen["seconds"]
        a = self.agg["all"]
        print(f"[baseline] {self.model_id}: BERTScore F1 {a['bertscore_F1']:.3f}, ROUGE-L {a['rougeL']:.3f}, "
              f"generation {gen['seconds']:.0f}s")
        self.next(self.join_baseline)

    @step
    def join_baseline(self, inputs):
        """Write the baseline table, per-bill scores and sample generations."""
        self.merge_artifacts(inputs, include=["run_dir", "results_dir", "machine", "instruction_id", "instruction",
                                              "eval_set", "gen_tokens", "bertscore_model", "smoke"])
        order = {m: i for i, m in enumerate(inputs[0].model_list)}
        ins = sorted(inputs, key=lambda i: order[i.model_id])
        out = Path(self.results_dir)
        prev = D.read_jsonl(out / "scores.jsonl") if (out / "scores.jsonl").exists() else []
        prev_summary = (out / "summary.md").read_text() if (out / "summary.md").exists() else ""
        kept = EV.keep_previous(prev, prev_summary, self.instruction_id, self.eval_set, [i.model_id for i in ins])
        prev_seconds = json.loads((out / "generation.json").read_text()) if (out / "generation.json").exists() else {}
        records = {**kept, **{i.model_id: i.records for i in ins}}
        records = {m: records[m] for m in EV.model_order(list(records))}
        seconds = {**{m: prev_seconds.get(m) for m in kept}, **{i.model_id: i.gen_seconds for i in ins}}
        seconds = {m: seconds[m] for m in records}
        self.baseline_agg = {m: EV.aggregate(rs) for m, rs in records.items()}
        if kept:
            print(f"[join_baseline] kept earlier results (same eval set and instruction): {', '.join(kept)}")

        n_test = sum(e["split"] == "test" for e in self.eval_set)
        finetuned = any(EV.model_kind(m) == "finetuned" for m in records)
        heading = "Zero-shot and fine-tuned" if finetuned else "Zero-shot baseline"
        summary = "\n".join([
            f"# Summary quality: {heading.lower()}{' (smoke)' if self.smoke else ''}", "",
            f"- **Instruction** (`{self.instruction_id}`, fixed in `configs/prompts.yaml`): \"{self.instruction}\"",
            f"- **Generation (Qwen):** greedy, repetition penalty {EV.GEN_KWARGS['repetition_penalty']}, at most "
            f"{self.gen_tokens} new tokens, bf16 on MPS, the model's chat template.",
            *[f"- **Fine-tuned:** {m.split('/')[-1]}, the LoRA adapter in `{rs[0].get('adapter')}`; the same "
              "greedy decoding and instruction as the base models." for m, rs in records.items()
              if EV.model_kind(m) == "finetuned"],
            *([api_line(records)] if any(EV.is_api_model(m) for m in records) else []),
            f"- **BERTScore:** {self.bertscore_model}, rescaled with bert-score's baseline. **ROUGE-L:** F-measure, stemmed.",
            f"- **Eval set:** {len(self.eval_set)} bills ({n_test} `test`, {len(self.eval_set) - n_test} `ca_test`), "
            f"each fitting in 2048 tokens (prompt + reference), fixed in `eval_set.jsonl`.",
            "", f"## {heading}", "",
            EV.render_baseline(self.baseline_agg), "",
            "Generation time: " + ", ".join(f"{m.split('/')[-1]} " + ("(earlier run)" if s is None else f"{s / 60:.1f} min")
                                            for m, s in seconds.items()) + ".",
            "", "## Caveats", "", EV.CAVEATS, "",
        ])
        for d in (out, Path(self.run_dir)):
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.md").write_text(summary)
            (d / "generation.json").write_text(json.dumps(seconds, indent=1))
            (d / "samples.md").write_text(EV.render_samples(records))
            EV.write_jsonl([{"model": m, **r} for m, rs in records.items() for r in rs], d / "scores.jsonl")
        print(summary)
        self.next(self.end)

    @step
    def end(self):
        """Say where the results are."""
        print(f"\n[end] Instruction: {self.instruction_id}")
        print(f"  Summary: {self.results_dir}/summary.md")
        print(f"  Samples: {self.results_dir}/samples.md")
        print(f"  Run folder: {self.run_dir}")


def api_line(records: dict) -> str:
    """What the OpenRouter models did: reasoning used, refusals, who served them, cost."""
    from collections import Counter

    api = [m for m in records if EV.is_api_model(m)]
    rs = [r for m in api for r in records[m]]
    reasoning = sum(r.get("reasoning_tokens") or 0 for r in rs)
    refused = sum(r.get("stop_reason") == "refusal" for r in rs)
    served = ", ".join(f"{k} ({v})" for k, v in Counter(r.get("served_by") for r in rs).most_common())
    cost = sum(r.get("cost") or 0.0 for r in rs)
    max_tokens = "/".join(str(t) for t in sorted({r.get("max_new_tokens") for r in rs}, key=str))
    return (f"- **Generation (OpenRouter):** {', '.join(m.removeprefix(EV.API_PREFIX) for m in api)}; the same user "
            f"message with no system prompt, at most {max_tokens} output tokens (reasoning and text together). "
            f"Reasoning cannot be switched off on OpenRouter (`effort: none` is refused), so it runs at "
            f"`reasoning: {EV.API_REASONING}`: {reasoning} reasoning tokens over {len(rs)} summaries. No temperature "
            f"(Sonnet 5.5 takes none), so a re-run gives different summaries. Refused: {refused}. "
            f"Served by: {served}. Cost: ${cost:.2f}.")

if __name__ == "__main__":
    QualityFlow()
