# Fine-tuning Billsum lab (Metaflow, local on an M1 MacBook)

## How to use this file

1. Create a private repo (for example `ft-billsum`), clone it to `~/workspace/ft-billsum`, and put this file in it as `PLAN.md`.
2. Start Claude Code in the repo and paste:

   > Read PLAN.md. This project runs entirely on my laptop: no Kubernetes, no AWS, no S3. Before writing code, show me a short plan for Phases 0 and 1 and wait for my OK. After each phase, run its acceptance checks, commit, and stop so I can review. Do not start Phase 3 unless I ask.

3. Everything runs on the laptop. `make run` launches the flow, which runs one experiment at a time and writes the results table to `results/`.

## Context

This project is a set of experiments on fine-tuning LLMs with the BillSum dataset, about how to fine-tune LLMs when memory is short. I want first-hand numbers: what each technique saves in memory, what it costs in speed, how input length drives activation memory, and what the largest model is that I can fine-tune on a laptop.

Prefer simple, readable code over frameworks.

## Goal

A small, reproducible repo with a Metaflow flow that:

1. Fine-tunes small open models on legal summarisation (BillSum) under several memory-saving setups, one experiment at a time, and records peak memory, step time and trainable parameters for each.
2. Shows the limit of this laptop: which setups fail, and the largest model each technique can train.
3. Compares measured memory with a back-of-the-envelope estimate.
4. Includes a LoRA layer written from scratch, tested against the PEFT library, and used in one experiment row.
5. Produces a results table and a short list of key findings.

## The machine: Apple Silicon facts that shape the design

- **Unified memory.** The GPU shares system RAM. Metal only lets the GPU use part of it (roughly two thirds to three quarters, depending on the machine). Detect total RAM with `sysctl hw.memsize` and, where available, the GPU limit with `torch.mps.recommended_max_memory()`. Record both with every result.
- **PyTorch MPS backend** works for full fine-tuning, LoRA, gradient checkpointing and my own LoRA layer.
- **bitsandbytes does not support MPS**, so PyTorch QLoRA and 8-bit or paged Adam are not available. Two substitutes:
  - **QLoRA rows run in MLX** (`mlx-lm`), which supports LoRA on 4-bit quantised models with gradient checkpointing and prompt masking. Label these rows clearly as a different framework.
  - **Optimiser-state savings use Adafactor** (factored second moment, no first moment) instead of 8-bit Adam.
- **Precision.** Try bf16 weights on MPS (supported on recent macOS and PyTorch); fall back to fp32 if an op fails. Keep LoRA parameters in fp32. Do not use a gradient scaler on MPS. Check what autocast supports in the installed PyTorch rather than assuming.
- **No peak-memory counter on MPS.** There is no `max_memory_allocated`. Sample `torch.mps.current_allocated_memory()` and `torch.mps.driver_allocated_memory()` after the forward pass, after backward and after the optimiser step on every step, and keep the maximum. Also record process RSS and system swap (via `psutil`) before and after.
- **macOS swaps instead of failing.** A run that exceeds memory may not raise an error; it slows to a crawl. Mark a run `swapped` if swap use grows by more than 1 GB or step time jumps by more than 5 times, and stop it. Keep PyTorch's default MPS memory limit so true out-of-memory raises "MPS backend out of memory", and record that as `OOM`. Never set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`.
- **One experiment at a time.** Run the flow with `--max-workers 1`. Parallel branches would share unified memory and spoil the measurements. Each `foreach` task is still its own process, so every experiment starts with clean memory. Close other heavy apps before a run.

## Conventions to follow (from my sentiment-data repo)

- **uv** for environments; `pyproject.toml` with `package-dir = {"" = "src"}`; console scripts for CLIs; a short `Makefile`.
- The flow file lives under `src/` next to the package.
- Metaflow parameter names use underscores.
- Stamp the run folder once in `start` and carry it as an artifact.
- **Local datastore:** my global Metaflow config uses S3, so the `Makefile` must set `METAFLOW_DEFAULT_DATASTORE=local` and `METAFLOW_DEFAULT_METADATA=local` for every command. No AWS credentials should be needed anywhere.
- `HF_TOKEN` from `.env` if needed (Qwen and SmolLM models are public). Never log it.

## Models

| Role | Model | Why |
|---|---|---|
| Main | `Qwen/Qwen2.5-0.5B-Instruct` | Full fine-tuning is near the laptop's limit, so it shows what fails and what fixes it |
| Scale-up | `Qwen/Qwen2.5-1.5B-Instruct` | LoRA comfortably; full fine-tuning should fail |
| Stretch | `Qwen/Qwen2.5-3B-Instruct` | LoRA with checkpointing, if memory allows |
| MLX 4-bit | `mlx-community/Qwen2.5-{0.5B,1.5B,3B,7B}-Instruct-4bit` | QLoRA rows; 7B is the "largest model on a laptop" row. Check the exact repo names on the Hub before use |
| Smoke tests | `hf-internal-testing/tiny-random-LlamaForCausalLM` (or similar) | Fast CPU tests |

Data: `FiscalNote/billsum` (`text`, `summary`, `title`; splits `train`, `test`, `ca_test`). Bills are mostly 1,200 to 5,000 tokens, so use **2048 and 4096-token** limits (1024 would keep almost nothing).

## Repo layout

```
PLAN.md
CLAUDE.md                  # short project context for future sessions
README.md                  # what, how to run, results table (auto-filled)
pyproject.toml
Makefile                   # install, test, smoke, run, report
.env.example
configs/experiments.yaml   # the experiment matrix, with memory tiers
src/
  memlab_flow.py           # Metaflow flow
  ftlab/
    config.py              # experiment dataclass + YAML loading + tier selection
    device.py              # device and dtype detection, RAM and GPU limit, memory sampling
    data.py                # BillSum loading, length filtering, prompt format, loss masking
    model.py               # load model per config (full / PEFT LoRA / scratch LoRA)
    lora_scratch.py        # LoRALinear from scratch + inject/merge helpers
    train_torch.py         # PyTorch training loop with memory and speed measurement
    train_mlx.py           # MLX LoRA on 4-bit models, same metrics where possible
    estimate.py            # theoretical memory estimate per config
    evaluate.py            # ROUGE-L and sample generations (Phase 3)
    report.py              # results -> results/summary.md + README table
tests/
results/                   # results.jsonl, summary.md, samples.md (committed)
```

## The flow (`src/memlab_flow.py`)

`MemoryLabFlow`:

1. **start:** stamp the run folder; detect the machine (chip, total RAM, GPU limit, macOS, PyTorch and MLX versions); load `configs/experiments.yaml` and select the rows for this machine's memory tier (below); expand into specs (one per row and sequence length). Parameter `only` filters by name; parameter `smoke` switches to the tiny model, 3 steps, CPU.
2. **prepare_data:** load BillSum and, for each model family and sequence length, keep only examples whose full prompt plus summary fits. Save a small training subset (for example 200 examples) per length as JSONL in the run folder, in a format both PyTorch and MLX can read (`prompt` and `completion` fields). Record how many examples each length keeps.
3. **run_experiment** (`foreach` over specs, with `@catch(var="failure")`): dispatch to `train_torch` or `train_mlx`, train for `max_steps` (default 30), and return a metrics dict. OOM and swapping are caught inside the step and recorded, so the step still succeeds.
4. **join_results:** gather metrics from all branches (including failures), add memory estimates, and write `results/results.jsonl` and `results/summary.md` (plus artifacts).
5. **quality** (only if `run_quality` is set): Phase 3.
6. **end:** print where results are and how to view them.

`make run` runs: `uv run python src/memlab_flow.py run --max-workers 1`.

## Phase 0: scaffold

- Layout, `pyproject.toml` (add `mlx-lm`, `psutil`, `evaluate`, `rouge_score`, `pandas`, `pyyaml`, `pytest` to `torch`, `transformers`, `peft`, `datasets`, `metaflow`), `.env.example`, `Makefile`, `CLAUDE.md`, config schema.
- `make smoke` runs the whole flow on CPU with the tiny model, 3 steps per experiment (MLX rows skipped or run with the smallest 4-bit model).

**Acceptance:** `pytest` passes; `make smoke` completes and `join_results` produces a table.

## Phase 1: data, training loops and experiment matrix

### Data (`data.py`)

- Prompt: a short instruction, the title, then the bill text, using the model's chat template. Target: the summary.
- **Loss masking:** labels are `-100` for prompt tokens and padding, so loss is only on summary tokens. In MLX, use the prompt-masking option. Add a test for the PyTorch side.
- **Length filtering, not truncation:** truncating the bill but keeping the full summary would train the model to write about text it never saw.
- Batch size 1; gradient accumulation configurable.

### PyTorch loop (`train_torch.py`)

- Plain loop: forward, loss, backward, optimiser step. No TRL or Trainer, so memory measurement is clean.
- Before training: `gc.collect()` and `torch.mps.empty_cache()`.
- Record: spec, framework, model, method, sequence length, dtype, gradient checkpointing, optimiser, trainable and total parameters, memory after model load, peak sampled MPS memory (allocated and driver), peak RSS, swap change, median step time over steps 3 to N, tokens per second, final loss, status (`ok`, `OOM`, `swapped` or `skipped` with the reason), machine details, library versions.
- Check adapter gradients are non-zero after the first backward pass.
- Gradient checkpointing with PEFT: `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` and make sure input embeddings require gradients.
- LoRA: r=16, alpha 32, dropout 0.05, targets `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.

### MLX loop (`train_mlx.py`)

- Use `mlx-lm`'s LoRA training through its Python API if practical, otherwise its command-line tool in a subprocess. Check the installed version's options rather than guessing: 4-bit model, LoRA rank, gradient checkpointing, prompt masking, max sequence length, batch size 1, number of iterations.
- Record peak memory from MLX (`mlx.core.get_peak_memory()` or the equivalent in the installed version, or the peak memory in the training log), plus RSS, swap and step time, in the same fields as the PyTorch rows.

### Memory estimate (`estimate.py`)

Estimate weights, gradients, optimiser state and activations per spec, and show the total next to the measured peak:

- Full fine-tuning with AdamW, fp32: 16 bytes per parameter (weights 4, gradients 4, Adam moments 8). With bf16 weights and gradients and fp32 Adam state: about 12 bytes. Use whatever the loop actually does.
- Adafactor: optimiser state is a small fraction of parameters (factored row and column statistics), not 8 bytes per parameter.
- LoRA: frozen base at 2 bytes per parameter (bf16), plus about 16 bytes per trainable adapter parameter.
- MLX 4-bit: base at about 0.5 bytes per parameter plus scales, plus adapters.
- Logits: batch x sequence x vocabulary x 4 bytes. Qwen2.5's vocabulary is about 152k, so about 1.2 GB at 2048 tokens and 2.5 GB at 4096, before gradients. Show as its own column.

### Experiment matrix (`configs/experiments.yaml`)

Each row has a minimum memory tier: `8` (8 GB Macs), `16` or `32`. `start` keeps rows at or below this machine's tier. Expected outcomes assume a 16 GB M1.

| Name | Framework | Model | Method | Grad. ckpt | Optimiser | Seq. lengths | Tier | Expectation (16 GB) |
|---|---|---|---|---|---|---|---|---|
| full_ft_05b | PyTorch | 0.5B | full fine-tuning | off | AdamW | 2048 | 8 | near the limit; may OOM or swap |
| full_ft_05b_gc | PyTorch | 0.5B | full fine-tuning | on | AdamW | 2048 | 8 | fits; shows activation savings |
| full_ft_05b_gc_adafactor | PyTorch | 0.5B | full fine-tuning | on | Adafactor | 2048, 4096 | 8 | fits; shows optimiser savings |
| lora_05b | PyTorch | 0.5B | LoRA | off | AdamW | 2048, 4096 | 8 | baseline |
| lora_scratch_05b | PyTorch | 0.5B | my LoRALinear | off | AdamW | 2048 | 8 | should match lora_05b |
| full_ft_15b | PyTorch | 1.5B | full fine-tuning | on | AdamW | 2048 | 16 | expected to fail (about 18 to 24 GB of weights, gradients and Adam state) |
| lora_15b | PyTorch | 1.5B | LoRA | off | AdamW | 2048 | 16 | fits |
| lora_15b_gc | PyTorch | 1.5B | LoRA | on | AdamW | 2048, 4096 | 16 | fits, slower |
| lora_3b_gc | PyTorch | 3B | LoRA | on | AdamW | 2048 | 16 | borderline |
| qlora_mlx_15b | MLX | 1.5B 4-bit | LoRA on 4-bit | on | Adam | 2048, 4096 | 8 | small footprint |
| qlora_mlx_3b | MLX | 3B 4-bit | LoRA on 4-bit | on | Adam | 2048 | 8 | fits |
| qlora_mlx_7b | MLX | 7B 4-bit | LoRA on 4-bit | on | Adam | 2048 | 16 | the "7B on a laptop" row |
| lora_mlx_15b | MLX | 1.5B bf16 | LoRA | on | Adam | 2048 | 16 | compares MLX LoRA with MLX 4-bit LoRA on the same model |

The last row lets the report compare full-precision and 4-bit LoRA within one framework, so the QLoRA saving is not mixed up with PyTorch-versus-MLX differences.

**Acceptance:** `make smoke` runs every spec for 3 steps or skips it with a reason. `make run` on the laptop finishes with one row per spec in `results/results.jsonl`, including OOM, swapped and skipped rows. Print an estimate of total run time before starting (for example from the first run's step time).

## Phase 2: LoRA from scratch

`lora_scratch.py`:

- `LoRALinear(nn.Module)` wrapping a frozen `nn.Linear`: `A` with shape (r, in_features), Kaiming-uniform initialisation; `B` with shape (out_features, r), zeros; `scaling = alpha / r`; dropout on the input of the low-rank path. Forward: `base(x) + dropout(x) @ A.T @ B.T * scaling`.
- `merge()` adds `B @ A * scaling` to the base weight and disables the low-rank path; `unmerge()` reverses it.
- `inject_lora(model, target_names, r, alpha, dropout)` replaces matching linear layers. Used by `lora_scratch_05b`.

Tests (`tests/test_lora_scratch.py`), on CPU:

1. At initialisation the output equals the base layer's output (because `B` is zero).
2. With the same `A` and `B` copied into a PEFT LoRA layer, outputs match within 1e-5 (dropout off).
3. Merged forward equals unmerged forward within 1e-5.
4. Trainable parameters equal `r * (in_features + out_features)` per layer.
5. Only `A` and `B` receive gradients.

Plus a 20-step run on the tiny model using `inject_lora` showing loss going down.

**Acceptance:** all tests pass.

## Phase 3 (only if I ask): quality check

Triggered with `--run_quality 1`:

- Train the best 0.5B or 1.5B LoRA setup at 2048 tokens for about 300 steps (estimate run time first and tell me).
- Evaluate on 50 filtered examples from `test` and 25 from `ca_test`: ROUGE-L for the base model (zero-shot, same prompt) against the fine-tuned model. Save 5 side-by-side generations to `results/samples.md`.
- Save the LoRA adapter only, under the run folder.
- State in the summary that ROUGE is only a sanity check, not a quality measure.

## Report (`report.py` -> `results/summary.md` and the README table)

- Machine header: chip, RAM, GPU memory limit, macOS, library versions.
- Table: spec, framework, model, sequence length, status, trainable parameters, estimated GB (logits separate), measured peak GB, peak RSS, step time, tokens per second, speed relative to the matching LoRA baseline.
- One short paragraph per finding, generated from the numbers: what gradient checkpointing saved and cost; what Adafactor saved; full fine-tuning against LoRA; 4-bit against full-precision LoRA in MLX; how much memory doubling the sequence length adds; whether `lora_scratch` matches PEFT; where estimates and measurements differ and why.
- **"Largest trainable model on this laptop"**: for each method, the largest model that finished with status `ok`.
- **"How this scales to a GPU server"**: a short paragraph that uses the same estimates for an A10G (24 GB) and an A100 (80 GB), and names FSDP and DeepSpeed ZeRO as the next step for multiple GPUs.
- A "key findings" section with 5 bullets, each with a number from the table.

## Out of scope

- Cloud runs, Kubernetes, S3.
- Multi-GPU sharding (mention only in the report).
- Hyperparameter tuning or chasing quality.

## Working rules for Claude Code

- Small commits, one per phase, with clear messages. Run `pytest` before every commit.
- Never commit `.env`, tokens or model weights.
- If a library API has changed (especially `mlx-lm` and the `torch.mps` memory functions), check the installed version's source or help output rather than guessing, and pin versions.
- Before a full `make run`, print the specs, the estimated total time, and remind me to close other heavy apps. Let me start the full run myself.
- When unsure about a design choice that affects the measurements, ask me before proceeding.

## Decisions (2026-12-06, agreed in the first session)

These override the sections above where they differ.

- **Machine:** Apple M1 Max, 32 GB RAM, Metal GPU limit 24.96 GB, so `start` selects tier 32.
- **Matrix:** rows 1, 2, 4, 6, 7, 8, 9, 11 and 12 of the table above (11 specs). Left out:
  `full_ft_05b_gc_adafactor`, `lora_scratch_05b`, `qlora_mlx_15b` and `lora_mlx_15b`.
  No extra tier-32 rows. The Expectation column is still written for 16 GB.
- **Precision:** full fine-tuning keeps fp32 master weights, gradients and AdamW state
  (16 bytes per parameter) with bf16 autocast on MPS. LoRA rows: frozen bf16 base, fp32 adapters.
- **Padding:** every training example is right-padded to the spec's full length, so peak
  memory is the true worst case at that length.
- **Isolation (Phase 1):** each spec trains in a child process with the parent as a
  watchdog (kill on swap growth > 1 GB or a step > 5x the median; survive Metal aborts).
- **`make download`** pre-fetches every model before the timed run.
- **Hugging Face only (no MLX, no hand-written torch loop):** training uses transformers'
  `Trainer`, PEFT and bitsandbytes. bitsandbytes 0.50.2 runs 4-bit NF4 forward and backward
  on MPS (checked; 8-bit optimisers still do not), so the MLX 4-bit rows became
  bitsandbytes QLoRA rows: `qlora_3b_gc` and `qlora_7b_gc` (full bf16 weights downloaded,
  quantised at load). Plain `Trainer` rather than TRL's `SFTTrainer`, which computes entropy
  over the logits every step. Memory is sampled from a `TrainerCallback` and a forward hook.
- **Swap rule (pending the user's OK):** swap growth is counted from the end of step 2, not
  from the start. The first ~16 GB GPU allocation made macOS page other apps out once
  (+2.3 GB of swap by step 1, then flat at normal step times), which the original rule
  flagged as `swapped`. The 5x-slowdown rule and a 3-minute stall watchdog are unchanged.
- **Found on MPS:** scaled_dot_product_attention saves ~4 x heads x s^2 bytes per layer for
  backward (no memory-efficient kernel), so attention memory is quadratic in sequence length.
- **LoRA settings (changed 2026-12-07, after the first full run):** r=8, alpha 16, dropout
  0.05, targets `q_proj` and `v_proj` only. This replaces r=16, alpha 32 on all 7
  projections. It applies to the LoRA and QLoRA rows and to Phase 3. The first run's numbers
  with the old setting are in `runs/20261207_004314/`.

## Phase 1b: prompt check and baseline quality (added 2026-12-06)

Its own commit, after Phase 1 and before Phase 2. Runs in its own small flow,
`src/quality_flow.py` (instead of a `quality` step in MemoryLabFlow), so a quality run
never triggers the memory sweep.

- **Eval set, fixed once:** 50 examples from `test` and 25 from `ca_test` that fit in 2048
  tokens, saved as JSONL so the baseline and the fine-tuned model see the same inputs.
- **Prompt check:** three single-instruction candidates (plain "summarise this bill"; one
  describing the reference style, i.e. Congressional Research Service summaries; that style
  plus a length hint), each on 20 held-out `train` examples (`data.is_dev_reserve`, never
  trained on, not test). Qwen2.5-0.5B-Instruct, greedy decoding. The best BERTScore F1 wins
  and becomes `data.INSTRUCTION` for training and every eval.
- **Baseline:** Qwen2.5-0.5B-Instruct and 1.5B-Instruct, zero-shot, on the eval set.
  BERTScore (P, R, F1; roberta-large, baseline-rescaled) and ROUGE-L, to
  `results/quality.jsonl` and `results/quality.md`, plus 5 sample generations.
- **Caveats in the report:** BERTScore's roberta-large reads at most 512 tokens, so long
  summaries are scored on their first ~400 words; ROUGE and BERTScore are sanity checks,
  not quality measures.
- **Acceptance:** `pytest` passes; a smoke run of the quality flow (tiny model, 3 examples)
  completes. The user starts `make baseline` (about 30 minutes).

As built: candidates live in `configs/prompts.yaml` (`plain`, `style`, `style_length`; none
says "US Congressional", since ca_test is Californian). Generation is batched (8 bills),
greedy with Qwen's own repetition penalty 1.1, at most 512 new tokens. Results go to
`results/quality/` (summary.md, samples.md, scores.jsonl, prompt_check.json and the two
sets). After the run, set `instruction:` in `configs/prompts.yaml` to the winner. Measured
speed (0.5B, MPS): ~1.6 s per bill, so `make baseline` takes about 13 minutes.

**Phase 3 change:** after fine-tuning, generate on the same eval set with the same prompt
and decoding, and report BERTScore and ROUGE-L next to the baseline.

**Changed 2026-12-07 (user's decision):** no prompt check. The instruction is fixed to
`style_length` (the style description plus "Keep it under 200 words."), for training data
and every evaluation. The baseline models are 0.5B, 1.5B and 3B. Measured generation speed
(batches of 8, plain prompt): 1.5B 4.3 s, 3B 7.7 s, 7B 17.6 s per bill; a batch runs until
its longest summary ends, so with the larger models nearly every batch costs the same. 7B was
left out: about 23 min on its own (peak 18.6 GB in bf16, so it would fit).

**Claude Sonnet baseline (decided 2026-12-07):** Claude Sonnet 5.5 on the same 75 bills with the
same user message (no system prompt), over the OpenRouter API (`openrouter:anthropic/claude-sonnet-5.5`,
OPENROUTER_API_KEY in `.env`), at most 2048 output tokens (`--api_max_tokens`; the Qwen models keep
512). The first run used 512: 53 of 75 summaries stopped mid-sentence at about 240 words, because
Claude's tokenizer uses more tokens per word than Qwen's (512 Qwen tokens hold about 380 words),
so the limit was raised for Sonnet alone (2026-12-07). Asked for thinking off, but OpenRouter
refuses `reasoning: {effort: none}` for this model ("Reasoning is mandatory"), so it runs at the
lowest effort, `low`, which used 0 reasoning tokens on a probe bill; reasoning tokens, provider,
stop reason and cost are recorded per bill. No temperature (Sonnet 5.5 takes none), so its
summaries are not reproducible. Run on its own (`make baseline-sonnet`); QualityFlow keeps earlier
results of models a run does not evaluate when the eval set and instruction match.

**Phase 3 fine-tuning (decided 2026-12-07):** `src/finetune_flow.py`, `make finetune`. The
`lora_05b@2048` row exactly as the memory matrix runs it (every bill right-padded to 2048, batch
1, no gradient checkpointing, r=8 / alpha 16 on q and v, fused AdamW at 2e-4), on 300 random
train bills that fit in 2048 tokens with the `style_length` instruction (of 7,455; held-out
bills excluded): one pass, 300 steps, cosine schedule with 10 warm-up steps, no validation set.
The adapter is saved under `runs/finetune_*/` (never committed). Estimated 15 min. Unpadded and
batched training were timed first and rejected: on MPS, varying lengths grew memory until
swap or OOM, and batches gave no more tokens per second (2026-12-07). Evaluation:
`make eval-finetuned` runs QualityFlow with `--models finetuned:results/finetune`. The base model
is loaded with the adapter on top, gets the same prompt and greedy decoding as the base models,
and is scored on the same 75 bills. The result is added to `results/quality/` as
"Qwen/Qwen2.5-0.5B-Instruct + LoRA 300", and the other models' results are kept.

**Viewer (added 2026-12-07):** `make viewer` writes `results/quality/viewer.html`: the model
comparison (means per split, per-bill F1) and a bill browser with the reference and each
model's summary side by side, highlighting BERTScore's per-token best matches or ROUGE-L's
longest common subsequence. The base Qwen sizes use one blue ramp, the fine-tuned model is
orange and Claude Sonnet is aqua. All the colour pairs were checked with the dataviz validator
in light and dark mode.
