# Fine-tuning: lora_05b@2048

- **Model:** Qwen/Qwen2.5-0.5B-Instruct, lora, r=8, alpha 16, dropout 0.05, on q_proj, v_proj (540,672 trainable of 494,573,440).
- **Data:** 300 random BillSum `train` bills of the 7,455 that fit in 2048 tokens with the instruction (held-out bills excluded); mean 1678 real tokens, each right-padded to 2048; loss on the summary tokens only.
- **Training:** one pass, batch 1, 300 steps; adamw_torch_fused at lr 0.0002, cosine schedule with 10 warm-up steps; gradient checkpointing off; bf16 base, fp32 adapters, bf16 autocast.
- **Machine:** Apple M1 Max, 32 GB, on mps.

| | |
|---|---|
| training time | 14.6 min (2.81 s per step, median) |
| peak GPU memory (driver) | 14.30 GB |
| swap growth | +0.66 GB |
| training loss, first 30 steps (mean) | 1.174 |
| training loss, last 30 steps (mean) | 1.245 |

Training loss is per bill and noisy: each step is one bill. The adapter is in `/Users/dyaa.albakour/workspace/ft-billsum/runs/finetune_20261207_162719/specs/lora_05b_2048/trainer/adapter` (git-ignored, like all weights). Evaluation on the fixed eval set is the next step.
