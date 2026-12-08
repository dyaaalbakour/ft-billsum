# Summary quality: zero-shot and fine-tuned

- **Instruction** (`style_length`, fixed in `configs/prompts.yaml`): "Summarise the following bill in the style of an official legislative summary. If the bill has a short title, start with it, followed by " - ". Then say what the bill does, starting with verbs such as "Amends", "Requires", "Directs", "Authorizes" or "Prohibits", and list its main provisions as (1), (2), (3). Be factual and neutral. Keep it under 200 words."
- **Generation (Qwen):** greedy, repetition penalty 1.1, at most 512 new tokens, bf16 on MPS, the model's chat template.
- **Fine-tuned:** Qwen2.5-0.5B-Instruct + LoRA 300, the LoRA adapter in `/Users/dyaa.albakour/workspace/ft-billsum/runs/finetune_20261207_162719/specs/lora_05b_2048/trainer/adapter`; the same greedy decoding and instruction as the base models.
- **Generation (OpenRouter):** anthropic/claude-sonnet-5.5; the same user message with no system prompt, at most 2048 output tokens (reasoning and text together). Reasoning cannot be switched off on OpenRouter (`effort: none` is refused), so it runs at `reasoning: {'effort': 'low'}`: 0 reasoning tokens over 75 summaries. No temperature (Sonnet 5.5 takes none), so a re-run gives different summaries. Refused: 0. Served by: anthropic/claude-sonnet-5.5 via Claude Platform on AWS (75). Cost: $0.74.
- **BERTScore:** roberta-large, rescaled with bert-score's baseline. **ROUGE-L:** F-measure, stemmed.
- **Eval set:** 75 bills (50 `test`, 25 `ca_test`), each fitting in 2048 tokens (prompt + reference), fixed in `eval_set.jsonl`.

## Zero-shot and fine-tuned

| model | split | n | BERTScore F1 | BERTScore P | BERTScore R | ROUGE-L | median words (reference) | hit max tokens |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | test | 50 | 0.013 | -0.129 | 0.167 | 0.240 | 353 (121) | 78% |
| Qwen2.5-0.5B-Instruct | ca_test | 25 | -0.042 | -0.165 | 0.087 | 0.218 | 355 (248) | 80% |
| Qwen2.5-0.5B-Instruct | all | 75 | -0.005 | -0.141 | 0.140 | 0.233 | 354 (150) | 79% |
| Qwen2.5-1.5B-Instruct | test | 50 | 0.110 | 0.034 | 0.190 | 0.264 | 196 (121) | 0% |
| Qwen2.5-1.5B-Instruct | ca_test | 25 | 0.014 | -0.063 | 0.093 | 0.213 | 183 (248) | 0% |
| Qwen2.5-1.5B-Instruct | all | 75 | 0.078 | 0.002 | 0.157 | 0.247 | 196 (150) | 0% |
| Qwen2.5-3B-Instruct | test | 50 | 0.225 | 0.200 | 0.253 | 0.311 | 148 (121) | 0% |
| Qwen2.5-3B-Instruct | ca_test | 25 | 0.092 | 0.071 | 0.111 | 0.215 | 161 (248) | 0% |
| Qwen2.5-3B-Instruct | all | 75 | 0.180 | 0.157 | 0.206 | 0.279 | 154 (150) | 0% |
| Qwen2.5-0.5B-Instruct + LoRA 300 | test | 50 | 0.262 | 0.377 | 0.159 | 0.343 | 66 (121) | 6% |
| Qwen2.5-0.5B-Instruct + LoRA 300 | ca_test | 25 | 0.074 | 0.209 | -0.055 | 0.150 | 36 (248) | 4% |
| Qwen2.5-0.5B-Instruct + LoRA 300 | all | 75 | 0.199 | 0.321 | 0.088 | 0.279 | 49 (150) | 5% |
| claude-sonnet-5.5 | test | 50 | 0.255 | 0.109 | 0.413 | 0.342 | 250 (121) | 0% |
| claude-sonnet-5.5 | ca_test | 25 | 0.141 | 0.062 | 0.222 | 0.250 | 253 (248) | 0% |
| claude-sonnet-5.5 | all | 75 | 0.217 | 0.094 | 0.349 | 0.311 | 252 (150) | 0% |

Generation time: Qwen2.5-0.5B-Instruct (earlier run), Qwen2.5-1.5B-Instruct (earlier run), Qwen2.5-3B-Instruct (earlier run), Qwen2.5-0.5B-Instruct + LoRA 300 2.3 min, claude-sonnet-5.5 0.7 min.

## Caveats

**Read these numbers as sanity checks, not quality measures.** ROUGE-L counts the
longest common word subsequence with one reference summary; BERTScore matches contextual
embeddings, rescaled so that 0 is roughly unrelated text. Both reward matching the reference's
wording and length, not being correct or useful. BERTScore's roberta-large reads at most 512
tokens, so summaries longer than about 400 words are scored on their beginning only.
`ca_test` holds California bills, unlike the US bills the instruction describes (and, in
Phase 3, trained on), and its references follow a different style ("Existing law ...
This bill would ...").
