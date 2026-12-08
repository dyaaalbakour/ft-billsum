# ft-billsum
Experiments of fine-tuning Qwen to produce summaries of Bills using the BillSum Dataset. 



## Run

```
make install   # uv sync (Python 3.13)
make test
make smoke     # whole flow on CPU with a tiny model, 3 steps per spec (~2 min)
make download  # fetch every model (~25 GB) and BillSum before the timed run
make probe     # 8 real steps on the Apple GPU (~1 min) to calibrate the time estimate
make specs     # what `make run` will run, with estimated memory and time
make run       # the real matrix on the Apple GPU (~1.5 h); quit heavy apps first
make baseline  # zero-shot BERTScore / ROUGE-L of the base models, instruction style_length (~20 min)
make viewer    # results/quality/viewer.html: model comparison and per-bill token highlighting
```

Everything is local: the Makefile sets a local Metaflow datastore and metadata, so no AWS
credentials are needed. 

## Baselines and finetuning Results 

Detailed report here: [results/quality/summary.md](results/quality/summary.md)

An intereactive HTML demo is available here: [results/quality/viewer.html](results/quality/viewer.html)


## Memory Lab Results

How much memory does each LLM fine-tuning technique save, what does it cost in speed, and
what is the largest model a laptop can fine-tune? A small Metaflow flow measures it on an
Apple Silicon MacBook: Qwen2.5 models (0.5B to 7B) fine-tuned on BillSum legal
summarisation with full fine-tuning, LoRA, gradient checkpointing and 4-bit QLoRA, using
Hugging Face's Trainer, PEFT and bitsandbytes, one experiment at a time.

<!-- results:start -->
| Setup | Model | Tokens | Status | Trainable | Peak GB (estimate) | tok/s |
|---|---|---|---|---|---|---|
| Full FT | 0.5B | 2048 | swapped | 494.0M | 23.2 (21.2) | – |
| Full FT + GC | 0.5B | 2048 | ok | 494.0M | 15.4 (12.9) | 497 |
| LoRA | 0.5B | 2048 | ok | 540.7K | 14.3 (14.3) | 765 |
| LoRA | 0.5B | 4096 | swapped | 540.7K | 39.5 (38.2) | – |
| Full FT + GC | 1.5B | 2048 | OOM | 1.54B | 30.5 (30.7) | – |
| LoRA | 1.5B | 2048 | ok | 1.1M | 20.4 (20.7) | 310 |
| LoRA + GC | 1.5B | 2048 | ok | 1.1M | 9.3 (7.6) | 277 |
| LoRA + GC | 1.5B | 4096 | ok | 1.1M | 16.0 (12.7) | 246 |
| LoRA + GC | 3B | 2048 | ok | 1.8M | 12.4 (10.8) | 151 |
| QLoRA + GC | 3B | 2048 | ok | 1.8M | 10.5 (7.8) | 145 |
| QLoRA + GC | 7B | 2048 | ok | 2.5M | 17.0 (13.2) | 70 |

GC = gradient checkpointing. Peak GB is the most GPU memory the Metal driver held (GiB), with the back-of-the-envelope estimate in brackets; for swapped and OOM runs it is the peak when the run stopped, and no speed is given. Every measured column, the machine and the notes: [results/summary.md](results/summary.md).
<!-- results:end -->
