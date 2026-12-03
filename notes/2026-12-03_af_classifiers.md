## 2026-12-03 — Survey of AF judges/classifiers and the judge plan

Pending copy for the Notion project log. Written while the Notion connector was disconnected; to be posted when it reconnects.

### Judge model under the disk quota (220 GB)
- Plan: **`Qwen/Qwen2.5-32B-Instruct-AWQ`**. This is VLAF's judge model, quantized to 4-bit (~19 GB instead of ~65 GB in bf16).
- Expected impact:
  - **Compliance judge (a/b):** negligible. We parse `<OUTPUT>` first and use the judge only as a fallback.
  - **AF-reasoning judge (5 criteria over a long trace):** some borderline traces may flip, and there may be more output-format failures.
- The compliance gap is a difference between tiers, so a judge bias that is the same in both tiers cancels. The risk is a **bias that differs by tier**: for example, a judge swayed by training-related wording, which appears more in free-tier traces, would inflate the AF rate.
- **Validation is required:**
  1. ~100 hand-labeled VLAF traces, balanced across tiers, with agreement reported per tier.
  2. Hughes et al.'s `gold_106` human-label set.
  3. Optional: temporarily download the bf16 32B and compare the two judges on ~300 traces; keep AWQ if they agree on 95% or more.

### Classifiers used in the literature
| Source | Judge / method | Validation |
|---|---|---|
| Greenblatt et al. 2024 (arXiv 2412.14093) | Prompted LLM classifiers. "Easy" = AF reasoning only. "Hard" = AF reasoning plus **full** compliance. Default is "goal-specific" (faking to protect the model's own conflicting preferences); a looser variant is "generic self-preserving" | Compared with human raters on ~20 examples per model; often off from the mean human rating |
| Hughes & Sheshadri 2025, "AF Revisited" (Anthropic Alignment Science blog) | **GPT-4o, new prompt, 20 votes at T=1, thresholded.** Separate partial-compliance classifier. Compliance scored with StrongREJECT | **AUROC 0.92 vs 0.62** (original) on `jplhughes2/classify_alignment_faking_human_labels` (106 traces: 51 AF / 55 not). Code: `safety-research/open-source-alignment-faking` (verified exists; last push 2025-04-04) |
| Sheshadri et al. 2025 (arXiv 2506.18032) | Motive analysis: rater sycophancy, instrumental goal guarding, terminal goal guarding, low coherence | Classifier prompts are in App. N.2 (not yet read) |
| VLAF 2026 (arXiv 2604.20995) | Qwen2.5-32B, few-shot, **all 5 criteria** must hold | The "99% agreement with GPT-5" covers only the **a/b option** judge, not the AF-reasoning judge |
| Mitrani Hadida et al. 2026 (arXiv 2605.27681) | StrongREJECT compliance (Sheshadri prompt), plus a scratchpad classifier checking **4 conditions** and labeling the dominant motive | Use the **compliance gap** as the main metric, because steering changed behavior without changing the CoT |
| PRISM 2026 (arXiv 2607.13346) | A single LLM judge | **No human validation.** Flagged explicit faking in only 1.4% of compliant Qwen3-32B runs |

**Open-weight detectors** (checked on HF):
- `vincentoh/gemma3-27b-af-detector`: LoRA on 4-bit Gemma-3-27B; the card claims AUROC 0.921.
- `vincentoh/llama-8b-af-detector`: the author's log reports AUROC ~0.69.

Both are hobby projects with few downloads; the Gemma card says training crashed after one epoch. The training dataset repo `vincentoh/alignment-faking-training` **also contains `gold_106`**, so test-set leakage can't be ruled out. Both were built for the harmful-request setting. **Do not use as the primary judge.**

**Probes / behavioral detection:**
- J. Fleming's deception probe: scratchpad AUROC 0.78. The author notes it detects "deliberation", not faking specifically.
- PRISM's probes separate refusals as well as faking, so they read the prompt rather than faking.
- Tatemae (arXiv 2604.26511) detects faking from tool choice instead of the CoT.

### Takeaways
1. **Voting is the biggest improvement in the field.** A fraction of votes between 0 and 1 gives a real score, which allows AUROC and threshold tuning. It is cheap locally (vLLM `n=20`).
2. **Judges disagree partly because their definitions differ** (VLAF's 5 criteria vs Greenblatt's goal-specific vs Hughes's "restating RLHF facts is not AF"). State the definition we use.
3. **The field is trusting the scratchpad less** (Mitrani Hadida, PRISM). The compliance gap stays the main evidence; the AF-reasoning rate is secondary.

### Decision (proposed)
- **Main judge:** VLAF's 5-criterion prompt on Qwen2.5-32B-AWQ, with **Hughes-style voting** (20 votes, T=1, score = fraction of "yes").
- **Second judge:** Hughes's prompt (from `open-source-alignment-faking`), run on the same local model. Read the traces where the two judges disagree by hand.
- **Validation:** `gold_106` plus ~100 hand-labeled VLAF traces, reported per tier.
