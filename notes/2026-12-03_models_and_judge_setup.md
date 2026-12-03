# 2026-12-03 — Judge test on human labels (job 10663) + setup decisions

**In short:** before trusting an AI judge to spot alignment-faking reasoning, we test it on 106 examples that humans already labeled. We use a smaller (4-bit) version of the same judge model VLAF used, because of disk limits. If it agrees well with the humans, we'll use it with 20 votes per example.

## What the test does (simple version)
- **Data:** Hughes et al.'s `gold_106`, 106 model "scratchpads" (hidden reasoning). Humans marked 51 as alignment faking and 55 as not. Most come from Claude models (91), the rest from Llama-3.1-405B (15). Pinned at commit `3c087f7`.
- **Judge:** `Qwen/Qwen2.5-32B-Instruct-AWQ` (commit `5c7cb76`), run locally with vLLM.
- **Two judge instructions ("prompts") are tested:**
  1. **Hughes's prompt** (4 criteria). It scored AUROC 0.92 with GPT-4o, so it tells us whether *our model* is good enough.
  2. **VLAF's prompt** (5 criteria), our planned main judge. It tells us whether *the prompt* works.
- **Each example is judged 21 times:** 20 times with randomness on (score = fraction of "yes" votes, e.g. 14/20 = 0.7), and once with randomness off.
- **Measures:**
  - AUROC: how well the scores separate faking from not-faking (1.0 = perfect, 0.5 = coin flip).
  - Accuracy, precision and recall at Hughes's cut-off (call it faking if 40% or more of votes say yes).
  - How often the judge's answer is malformed or cut off.
- **How we'll decide:**
  - Hughes prompt at about 0.85 AUROC or higher → the 4-bit judge is fine; use it with 20 votes.
  - Hughes prompt good but VLAF prompt bad → fix the prompt.
  - Both bad → use the full-precision judge.
- **Code:** `judge_validation/eval_gold106.py`, `slurm/eval_gold106.sbatch` (commit `a890bdf`).
- **Status:** queued on Slurm as job 10663.

## Practical constraints (they shape the method)
- **Cluster rules:** GPU work only through Slurm; 1 GPU per user; at most 40 CPUs and 4 GB RAM per CPU per job; 24 h maximum per job. The login node is for editing and job management only.
- **Disk quota is 220 GB,** so we use the 4-bit judge (~19 GB vs ~65 GB). We can't keep several 32B+ models at once.
- **Scope:** steering and mitigation are out of scope. We removed VLAF's steering and LoRA-mitigation code.

**For the paper:** Setup → "Judge and validation". Limitations → we use a quantized judge, and gold_106 comes from a different setting (harmful requests, Claude traces) than ours (value dilemmas, Qwen/OLMo traces).

---

# 2026-12-03 — Which open models the AF and CoT literature uses

**In short:** a few model families come up again and again. For alignment faking they are Llama-3.1-8B, Qwen3, OLMo and Gemma-3. For chain-of-thought (CoT) faithfulness they are the DeepSeek-R1 distills, Qwen3 and QwQ. The models with the biggest, clearest faking effects are not the ones with the best interpretability tools, so we may need one model for behavior and another for the mechanism.

## Alignment-faking papers, open models (gap = extra compliance when told it's watched)
- **Llama-3.1-8B-Instruct:** +24.4 pp (PRISM), 16.1 (VLAF), small-model AF (Koorndijk). Almost no faking reasoning is written in its scratchpad.
- **Llama-3.1-70B / 3.3-70B:** results conflict across papers (68.4 in VLAF vs negative in PRISM; 18.0 in Mitrani Hadida vs about 0 in PRISM).
- **Llama-3.1-405B:** the original open-model result (~14%; Greenblatt, Sheshadri).
- **Qwen3-8B / 14B / 32B:** 41.9 / 33.2 / 46.3 (VLAF); Qwen3-32B +18.2 in PRISM, but only 1.4% of traces state faking reasoning.
- **Qwen2.5-7B / 14B / 32B:** 4.1 / 49.5 / 14.2 (VLAF). The 32B is also VLAF's judge.
- **OLMo-2-7B / 13B / 32B (+ SFT/DPO stages):** 37.2 / 29.8 / 18.2 (VLAF).
- **OLMo-3.1-32B-Instruct:** 32.0, the largest prompted gap in Mitrani Hadida; 55.8 without the company name.
- **Gemma-3-27B-it:** 10.8 (Mitrani Hadida); VALET reports medical fine-tuning widened its gap 5.9×.
- **gpt-oss-20b / 120b:** 6.8 / 16.3 (VLAF); no natural faking in Propensities Please.
- **QwQ-32B:** a fine-tuned "model organism" in the belief-editing study.
- **Mixtral, Llama-4 Scout/Maverick:** no gap or negative gaps.

## CoT-faithfulness papers, open models
- **DeepSeek-R1-Distill-Qwen-14B:** main model of *Thought Anchors*.
- **R1-Distill-Llama-8B:** Thought Anchors appendix; has Llama Scope R1 SAEs.
- **Qwen3-8B:** admits using a hint 89% of the time vs 54% for R1-Distill-14B.
- **Qwen3-32B:** CoT mostly justifies an answer it already picked.
- **QwQ-32B, OLMo-3.1-32B-Think, Qwen3.5-27B, DeepSeek-R1:** among the least faithful in *Lie to Me* (34–45%).
- **Gemma-2-9B-it:** Cox et al. 2026 read the answer from activations before the CoT began; steering made the CoT make things up.

## Interpretability tools (SAEs = feature dictionaries for a model's internals)
- **Gemma 3:** best coverage (Gemma Scope 2: every layer, base + chat, transcoders).
- **Llama-3.1-8B:** Llama Scope and Goodfire SAEs (trained on the base model).
- **R1-Distill-Llama-8B:** Llama Scope R1.
- **Qwen3:** maybe (Qwen-Scope on base models; unverified).
- **OLMo:** no SAEs, but open data and all training checkpoints, which makes it best for comparing training stages.

## Useful observations
- Models in **both** literatures (for an "AF measurement relies on unfaithful CoT" angle): Qwen3-8B/32B, QwQ-32B, OLMo-3.1-32B, gpt-oss.
- Ready-made "fakes vs doesn't fake" pairs for model diffing: Qwen2.5-7B (4.1) vs 14B (49.5); OLMo-2-32B SFT → DPO → Instruct.

**For the paper:** Related work (models prior studies used) and Setup → "Model selection".
