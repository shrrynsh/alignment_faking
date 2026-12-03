# 2026-12-03 — Open models that could be our AF judge (fit 1x 48 GB GPU)

**In short:** the strongest options that fit our GPU are new 27–31B models in FP8 (8-bit, near-lossless): **Qwen3.8-27B**, **Gemma-4-31B**, plus the purpose-built classifier **gpt-oss-safeguard-20b**. A **non-Qwen judge** (Gemma 4, gpt-oss) matters because our test subjects are Qwen/OLMo models, and judges can favor their own family.

Verified on HF (2026-12-03; size = safetensors):
- **Qwen/Qwen3.8-27B-FP8** (`c3a462c`), 30.9 GB, Apache-2.0, released 2026-08-13.
  - Same architecture as Qwen3.5 (already runs in our vLLM). Newest and strongest dense model that fits.
  - Thinking mode is slow (see job 10681); use non-thinking or cap thinking.
- **RedHatAI/gemma-4-31B-it-FP8-block** (`5f52190`), 33.3 GB, Apache-2.0.
  - A community FP8 of Google's Gemma 4 31B (released 2026-04). Reported MMLU-Pro 85.2, AIME-26 89.2. vLLM supports Gemma4.
  - A different family from our subjects. The bf16 original (62.5 GB) does not fit.
- **openai/gpt-oss-safeguard-20b** (`8a11e17`), 13.8 GB, Apache-2.0.
  - gpt-oss fine-tuned to classify text against a **policy you write** (our AF definition), with reasoning. Fast MoE. Performance claims are OpenAI's own.
- **Qwen/Qwen3.6-35B-A3B-FP8** (`c653bba`), 37.5 GB. MoE with 3B active parameters: very fast for the main runs, but weaker than the 27B.
- **casperhansen/deepseek-r1-distill-llama-70b-awq**, 39.8 GB. A 70B reasoning model in 4-bit; tight on memory; older.
- **Not feasible:** gpt-oss-safeguard-120b (65 GB), Olmo-3.1-32B-Think bf16 (64.5 GB), Gemma-4 bf16 (62.5 GB). Prometheus-2 is built for scoring answer quality, not this task.

Evidence notes:
- No paper tests open judges on AF labels; we would be first (gold_106 + our hand labels).
- FP8 loses ~0.2% accuracy vs 4-bit AWQ's bigger drop (EMNLP 2025 long-context study; IJCAI 2025).
- A judge-benchmark paper found general 70B models beat most specialised judge fine-tunes on JudgeBench and RewardBench.
- A new AF paper (arXiv 2611.03650, "AF depends on the value") used GPT-4o labels and found GPT-4o and GPT-4o-mini disagree a lot, which is more reason to validate judges.

**For the paper:** Methods → judge choice; argue for a cross-family judge (avoids self-preference).
