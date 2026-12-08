# ft-billsum: Claude context

## What this is

A Metaflow flow that fine-tunes small Qwen2.5 models on BillSum (legal summarisation) under
several memory-saving setups, one experiment at a time, on an Apple Silicon laptop, and
records peak memory, step time and trainable parameters for each. It is a set of experiments
on fine-tuning LLMs with the BillSum dataset: the point is first-hand numbers, not model
quality. PLAN.md is the full plan; its "Decisions" section overrides the matrix and phases
above it.

## Hard rules

- Everything runs locally: no Kubernetes, AWS or S3. The global Metaflow config points
  at S3 and a metadata service, so every command must have
  `METAFLOW_DEFAULT_DATASTORE=local METAFLOW_DEFAULT_METADATA=local` (the Makefile exports
  both; `src/memlab_flow.py` sets them as defaults before importing Metaflow). The one
  exception, decided 2026-12-07: the Claude Sonnet baseline (`make baseline-sonnet`) calls the
  OpenRouter API with OPENROUTER_API_KEY from `.env` (never print it).
- One experiment at a time: always `--max-workers 1`. Parallel branches share unified memory.
- Never set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` or `PYTORCH_ENABLE_MPS_FALLBACK=1`:
  the first hides real OOMs, the second silently moves ops to CPU and spoils the numbers.
- Training uses Hugging Face implementations only: transformers `Trainer`, PEFT,
  bitsandbytes (decided 2026-12-06; no MLX, no hand-written torch loop). torch is only the
  backend; the only torch calls we write are the MPS memory counters. Plain `Trainer`, not
  TRL's `SFTTrainer` (it computes entropy over the 152k-vocab logits every step).
- bitsandbytes 0.50.2 runs 4-bit NF4 on MPS (forward and backward); its 8-bit optimisers do not.
- No LangChain.
- Never commit `.env`, tokens or model weights. The user starts full `make run` themselves.
- One commit per phase; `make test` before every commit.

## Layout

```
configs/experiments.yaml   # the matrix: rows x seq_lens -> specs, with memory tiers
configs/prompts.yaml       # candidate instructions; `instruction:` is the one training and eval use
src/memlab_flow.py         # MemoryLabFlow: start -> prepare_data -> run_experiment (foreach) -> join_results -> end
src/quality_flow.py        # QualityFlow: start -> prepare_eval -> baseline (foreach model) -> join_baseline -> end
src/finetune_flow.py       # FinetuneFlow (Phase 3): start -> prepare_data -> finetune -> end; LoRA adapter in runs/
src/ftlab/
  config.py      # Experiment (row) and Spec (row @ seq_len), YAML loading, tier selection; ftlab-specs
  device.py      # machine info, Metal GPU limit, MemorySampler (MPS has no peak counter)
  data.py        # BillSum, chat-template prompt, length filtering (no truncation), loss masking, padding
  model.py       # load model per spec (full / PEFT LoRA / bitsandbytes QLoRA); precision policy
  train_hf.py    # HF Trainer + MeasureCallback (memory after forward / backward / step, swap guard)
  worker.py      # child-process entry point: one spec -> record.json
  runner.py      # run a spec in a watched child process; classify ok / OOM / swapped / error
  estimate.py    # memory and time estimates per spec; ftlab-specs prints them
  evaluate.py    # eval sets, greedy generation, BERTScore (roberta-large) and ROUGE-L, quality report
  download.py    # ftlab-download: prefetch models, BERTScore models and BillSum
  report.py      # results.jsonl -> summary.md and the README table; ftlab-report
  viewer.py      # ftlab-viewer: results/quality/ -> viewer.html (page: viewer_template.html); token
                 # alignments recomputed with bert-score's and rouge-score's own code, checked against the scores
tests/
results/         # committed: results.jsonl, summary.md, probe/, quality/ (results/smoke/ is not committed)
runs/<ts>/       # per-run folder: data subsets, specs/<spec>/{spec.json,record.json,progress.jsonl,train.log}
```

## Commands

```
make install   # uv sync
make test      # pytest
make smoke     # tiny Qwen2 on CPU, 3 steps per spec -> results/smoke/
make download  # prefetch every model (~25 GB) and BillSum
make probe     # lora_05b@2048, 8 steps on MPS -> results/probe/ (calibrates the time estimate)
make specs     # print the specs with estimated memory and time
make run       # the real matrix on MPS -> results/   (the user starts this)
make report    # re-render results/summary.md from results.jsonl
make smoke-quality  # QualityFlow on CPU with the tiny model, 3 bills per set -> results/smoke/quality/
make baseline  # zero-shot BERTScore/ROUGE-L of 0.5B, 1.5B and 3B on MPS (~20 min) -> results/quality/
make baseline-sonnet  # add Claude Sonnet 5.5 (OpenRouter, lowest reasoning effort, max 2048 output tokens) to results/quality/, keeping the rest
make viewer    # results/quality/viewer.html, one offline file (~25 s, roberta-large on MPS)
make smoke-finetune # FinetuneFlow on CPU with the tiny model, 3 bills -> results/smoke/finetune/
make finetune  # Phase 3: lora_05b on 300 train bills on MPS (~15 min) -> results/finetune/, adapter in runs/
make eval-finetuned # score the results/finetune/ adapter on the eval set (~4 min) and add it to results/quality/
```

## Measurement choices (agreed 2026-12-06)

- Full fine-tuning: fp32 master weights, gradients and AdamW state; bf16 autocast on MPS
  (`TrainingArguments(bf16=True)`). Optimiser: fused AdamW (the Trainer default).
- LoRA: frozen bf16 base, fp32 adapters; r=8, alpha=16, dropout 0.05, q_proj and v_proj only
  (changed 2026-12-07 from r=16, alpha=32 on all 7 projections; first run's numbers in runs/20261207_004314/).
- QLoRA: bitsandbytes NF4 + double quantisation, bf16 compute, PEFT's
  prepare_model_for_kbit_training (it upcasts embeddings / output layer / norms to fp32).
- Every example is right-padded to the spec's full length (2048 or 4096), no attention
  mask (batch 1 + causal attention makes it unnecessary), padding masked out of the loss.
- Swap guard: swap growth > 1 GB counted from the end of step 2, or a step > 5x the
  median -> `swapped`, stopped. The parent kills a child that ignores it (30 s grace) or
  finishes no step for max(10x median, 180 s). Smoke runs record a warning and carry on.
  Why step 2: the first ~16 GB GPU allocation makes macOS page other apps out once.
- This laptop: Apple M1 Max, 32 GB, Metal GPU limit 24.96 GB -> tier 32.
- Quality (Phase 1b): eval set = 50 `test` + 25 `ca_test` bills fitting 2048 tokens, fixed in
  results/quality/eval_set.jsonl. Instruction fixed to `style_length` ("... Keep it under 200
  words."); no prompt check (both decided 2026-12-07). Held-out train bills
  (`data.is_dev_reserve`) are still never trained on. Greedy decoding with Qwen's repetition
  penalty 1.1, at most 512 new tokens; identical for base and fine-tuned models.

## Gotchas

- PyTorch's SDPA on MPS has no memory-efficient kernel: it saves ~4 x heads x s^2 bytes
  per layer for backward, so attention memory is quadratic in sequence length.
- A forward hook that returns a value replaces the module's output.
- bert-score passes `add_prefix_space=True` to `tokenizer.encode`, which transformers 5 ignores; the
  viewer calls bert-score's own tokenizer object with the same arguments to get matching offsets.
- datasets 5 returns `Column` objects for `ds["col"]`; wrap in `list()` before tokenising.
- pyenv shadows `python3` here (`.python-version` says 3.13): use `uv run python`.
- macOS keeps a lot of memory in the compressor and swap when many apps are open; a run
  then swaps at sizes that would otherwise fit. Quit heavy apps (or reboot) before `make run`.
