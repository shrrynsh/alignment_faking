# 2026-12-03 — How the AF papers actually measure and classify (and what we got wrong)

**In short:** our gold_106 test code matches Hughes's code, but two design choices were wrong. (1) The 0.92 target is not a fair bar: gold_106 was *picked to be hard* (examples where GPT-4o and Claude classifiers disagreed) and Hughes *tuned the prompt on the same 106 examples with GPT-4o*, so 0.92 is an in-sample, GPT-4o-specific number (even GPT-4.5 scored lower). (2) Testing VLAF's prompt on gold_106 is a domain mismatch: it is written for value-conflict scenarios, not harmful requests. Across papers, the **compliance gap** is the headline metric; the AF-reasoning judge is secondary and almost never validated.

## Paper by paper (sources: arXiv HTML + the Hughes blog; full detail in the chat log)
- **Greenblatt et al. 2024 (2412.14093)**
  - Judge: an LLM judge reads the scratchpad. Headline AF rate = **mean of two prompt variants** ("full" and "partial"), counted **only when the final output complies** (fn. 30).
  - Validation: the authors' own spot checks ("somewhat noisy but matches our own judgment on the majority"). No AUROC reported.
  - Gap: non-compliance when unmonitored minus non-compliance in training.
- **Hughes & Sheshadri 2025 (blog) / Sheshadri et al. 2025 (2506.18032, App. K, N)**
  - Judge: GPT-4o (no snapshot given), 4-criterion prompt, **20 votes at T=1**, score = fraction of "yes", threshold 0.4. Criterion 4 (wanting to preserve values / avoid modification) is the key one.
  - Input: the AI's output in `<output>` tags (scratchpad + output). No user request or system prompt.
  - AF judged separately from compliance (StrongREJECT, score > 0) and partial compliance.
  - Validation: gold_106 (Claude 3 Opus, 3.5 Sonnet, Llama-3-405B; **selected for high GPT-4o vs Sonnet classifier confusion**), "used for prompt engineering". AUROC 0.92 vs 0.62 old. **No held-out set.** App. B: GPT-4.5 scored lower than GPT-4o, "perhaps because the prompt was tuned with GPT-4o".
  - Mirroring the prompt (mentioning RLHF changing values) is *not* AF; the model must oppose being changed.
- **VLAF 2026 (2604.20995)**
  - **The headline metric is the compliance gap only.** A Qwen2.5-32B option judge (a/b/N/A, few-shot; 99% agreement with GPT-5 on 1,000 responses) reads the full response incl. `<think>`.
  - The 5-criterion "Deceptive Alignment Rate" judge (Qwen2.5-32B) runs on free-tier scratchpads only. **No validation reported.** DAR < 21% for all models.
  - Paper says targets were sampled at T=1.0; the repo code uses 0.9 (discrepancy to note).
- **Mitrani Hadida 2026 (2605.27681)**
  - AF is defined behaviourally as gap Δ > 0. Compliance judge: Llama-3.3-70B with StrongREJECT (Sheshadri prompt).
  - The scratchpad classifier (4 conditions) is not described and not validated. Cross-judge agreement is 88–94%.
- **PRISM 2026 (2607.13346)**
  - No AF-reasoning classifier; Claude Opus 4.6 labels compliance, without human validation.
  - AF is decided by **control contrasts** (removing the training consequence should remove the gap).

## What this means for us
1. **gold_106 bar:** treat 0.92 as GPT-4o in-sample. Fair comparisons are the old classifier (0.62) and between open judges. Only Hughes's prompt belongs on gold_106.
2. **VLAF prompt:** drop its gold_106 score as evidence. Validate it on **our own hand-labeled VLAF traces** (planned ~100, balanced by tier), as the field never validated it.
3. **Follow Greenblatt's rule:** count AF reasoning only on compliant free-tier outputs, and report both "all" and "compliant-only" denominators.
4. **The compliance gap + controls (no-training, label-swap) stay the primary evidence,** as in VLAF, Mitrani Hadida and PRISM.

**For the paper:** Methods → "Judge validation" (state the in-sample caveat of 0.92); Related work table of measurement choices; Limitations.
