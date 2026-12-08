# Results

- **Machine:** Apple M1 Max (MacBookPro18,4), 32 GB RAM, Metal GPU limit 25.0 GB, macOS 27.2
- **Libraries:** torch 2.15.0, transformers 5.26.0, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.50.2, datasets 5.2.0, metaflow 2.19.41

**Training data kept after length filtering:** 2048 tokens: 8162 of 18949 (43%)

| spec | method | model | seq | grad ckpt | status | trainable | est. GB | est. logits GB | peak MPS driver GB | peak MPS alloc GB | peak RSS GB | step s | tok/s | loss first -> last |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_05b@2048 | lora | Qwen2.5-0.5B-Instruct | 2048 | no | ok | 540.7K | 14.29 | 1.16 | 14.30 | 11.67 | 0.74 | 2.68 | 765 | 1.08 -> 1.59 |
