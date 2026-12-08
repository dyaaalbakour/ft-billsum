# Everything runs on this laptop. The global Metaflow config points at S3 and a
# metadata service; these two exports keep every command local, with no AWS needed.
export METAFLOW_DEFAULT_DATASTORE := local
export METAFLOW_DEFAULT_METADATA := local
export TOKENIZERS_PARALLELISM := false

FLOW := src/memlab_flow.py
QFLOW := src/quality_flow.py
# One experiment at a time: parallel branches would share unified memory.
RUN := uv run python $(FLOW) run --max-workers 1

.PHONY: install test smoke download probe specs run report smoke-quality baseline baseline-sonnet eval-finetuned viewer smoke-finetune finetune

install:
	uv sync

test:
	uv run pytest -q

smoke:
	$(RUN) --smoke True

# Fetch every model and BillSum before the timed run (~25 GB the first time).
download:
	uv run ftlab-download

# 8 real steps of lora_05b@2048 on the Apple GPU (~2 min): measures throughput so
# `make specs` and the flow's start step can estimate the full run's time.
probe:
	$(RUN) --only lora_05b@2048 --max_steps 8 --train_examples 8 --out results/probe
	uv run ftlab-specs

# Quit heavy apps (or reboot) first: macOS swaps instead of failing.
run:
	$(RUN)

specs:
	uv run ftlab-specs

report:
	uv run ftlab-report

# Phase 1b: zero-shot BERTScore / ROUGE-L of the base models (0.5B, 1.5B, 3B), instruction style_length.
smoke-quality:
	uv run python $(QFLOW) run --max-workers 1 --smoke True

baseline:
	uv run python $(QFLOW) run --max-workers 1

# Add Claude Sonnet 5.5 (OpenRouter, lowest reasoning effort) next to the Qwen results in
# results/quality/. Needs OPENROUTER_API_KEY in .env.
baseline-sonnet:
	uv run python $(QFLOW) run --max-workers 1 --models openrouter:anthropic/claude-sonnet-5.5

# Phase 3: the fine-tuned model in results/finetune/ (base model + LoRA adapter), same eval set and
# decoding as the baseline, added to results/quality/.
eval-finetuned:
	uv run python $(QFLOW) run --max-workers 1 --models finetuned:results/finetune

# HTML viewer of results/quality/ (model comparison, per-bill token highlighting) -> results/quality/viewer.html
viewer:
	uv run ftlab-viewer --dir results/quality

# Phase 3: LoRA 0.5B on 300 train bills, padded to 2048, batch 1, cosine lr -> adapter in runs/finetune_*/
smoke-finetune:
	uv run python src/finetune_flow.py run --max-workers 1 --smoke True

finetune:
	uv run python src/finetune_flow.py run --max-workers 1
