# Results

- **Machine:** Apple M1 Max (MacBookPro18,4), 32 GB RAM, Metal GPU limit 25.0 GB, macOS 27.2
- **Libraries:** torch 2.15.0, transformers 5.26.0, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.50.2, datasets 5.2.0, metaflow 2.19.41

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

GC = gradient checkpointing. Peak GB is the most GPU memory the Metal driver held (GiB), with the back-of-the-envelope estimate in brackets; for swapped and OOM runs it is the peak when the run stopped, and no speed is given.

## All measurements

**Training data kept after length filtering:** 2048 tokens: 8162 of 18949 (43%), 4096 tokens: 17656 of 18949 (93%)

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

**Notes**

- **full_ft_05b@2048** (swapped): swap grew 0.8 GB after step 2 and the run did not stop within 30s (killed by watchdog)
- **lora_05b@4096** (swapped): swap grew 0.4 GB after step 2 and the run did not stop within 30s (killed by watchdog)
- **full_ft_15b@2048** (OOM): MPS command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory). This error may have been asynchronously reported, so the stack trace below might be incorrect.
