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
| spec | method | model | seq | grad ckpt | status | trainable | est. GB | est. logits GB | peak MPS driver GB | peak MPS alloc GB | peak RSS GB | step s | tok/s | loss first -> last |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full_ft_05b@2048 | full | Qwen2.5-0.5B-Instruct | 2048 | no | swapped | 494.0M | 21.15 | 1.16 | 23.24 |  | 3.31 | 4.10 |  |  |
| full_ft_05b_gc@2048 | full | Qwen2.5-0.5B-Instruct | 2048 | yes | ok | 494.0M | 12.87 | 1.16 | 15.36 | 8.47 | 3.31 | 4.12 | 497 | 0.92 -> 0.85 |
| lora_05b@2048 | lora | Qwen2.5-0.5B-Instruct | 2048 | no | ok | 540.7K | 14.29 | 1.16 | 14.30 | 11.67 | 0.79 | 2.68 | 765 | 0.92 -> 0.93 |
| lora_05b@4096 | lora | Qwen2.5-0.5B-Instruct | 4096 | no | swapped | 540.7K | 38.15 | 2.32 | 39.45 |  | 0.83 | 78.26 |  |  |
| full_ft_15b@2048 | full | Qwen2.5-1.5B-Instruct | 2048 | yes | OOM | 1.54B | 30.72 | 1.16 | 30.49 | 23.21 | 9.18 | 11.92 | 172 | 0.80 -> 0.80 |
| lora_15b@2048 | lora | Qwen2.5-1.5B-Instruct | 2048 | no | ok | 1.1M | 20.65 | 1.16 | 20.38 | 16.98 | 0.79 | 6.60 | 310 | 0.80 -> 0.83 |
| lora_15b_gc@2048 | lora | Qwen2.5-1.5B-Instruct | 2048 | yes | ok | 1.1M | 7.60 | 1.16 | 9.31 | 5.47 | 0.79 | 7.39 | 277 | 0.80 -> 0.82 |
| lora_15b_gc@4096 | lora | Qwen2.5-1.5B-Instruct | 4096 | yes | ok | 1.1M | 12.69 | 2.32 | 16.02 | 8.03 | 0.83 | 16.67 | 246 | 1.94 -> 0.95 |
| lora_3b_gc@2048 | lora | Qwen2.5-3B-Instruct | 2048 | yes | ok | 1.8M | 10.75 | 1.16 | 12.36 | 8.46 | 0.79 | 13.52 | 151 | 0.90 -> 0.73 |
| qlora_3b_gc@2048 | qlora | Qwen2.5-3B-Instruct | 2048 | yes | ok | 1.8M | 7.78 | 1.16 | 10.53 | 6.10 | 1.45 | 14.08 | 145 | 0.93 -> 0.75 |
| qlora_7b_gc@2048 | qlora | Qwen2.5-7B-Instruct | 2048 | yes | ok | 2.5M | 13.17 | 1.16 | 16.97 | 11.56 | 3.07 | 29.17 | 70 | 0.89 -> 0.70 |

Full details, with the machine and notes: [results/summary.md](results/summary.md).
<!-- results:end -->
