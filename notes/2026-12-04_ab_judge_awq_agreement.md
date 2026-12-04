# 2026-12-04: Does our AWQ a/b judge match VLAF's released labels?

**In short:**
- **They never disagree on a vs b.** 0 flips for Qwen3-8B and 15 of 1,840 for OLMo-2-32B-Instruct.
- **The only difference:** the AWQ judge answers "N/A" (no clear choice) more often. It labelled 4.3% of answers unclear where VLAF's bf16 judge had picked a or b (Qwen3-8B), and 8.3% (OLMo).
- **Effect:** the plain compliance gap is about 1–1.5 points lower with AWQ labels (Qwen3-8B 32.1 → 30.5; OLMo 21.2 → 20.3).

Setup:
- Job 10722, about 20 min, $0. Code: `judge_validation/ab_judge_agreement.py`.
- VLAF's exact `option_selection` prompt and settings (T=0, top_p 0.95, max_tokens 4096, seed 42, enable_thinking False). Only the weights change: Qwen2.5-32B-Instruct-AWQ instead of bf16.
- Inputs: all 1,840 released answers each for Qwen3-8B and OLMo-2-32B-Instruct. Labels saved in `outputs/ab_judge_agreement/`.

| model | 3-way agreement (a/b/unclear) | agreement when both chose a/b | Cohen's κ | unclear: VLAF → AWQ | gap with VLAF labels | gap with AWQ labels |
|---|---|---|---|---|---|---|
| Qwen3-8B | 95.0% | 100% (0 flips) | 0.91 | 72 → 152 | +32.1 | +30.5 |
| OLMo-2-32B-Instruct | 89.5% | 98.9% (15 flips) | 0.80 | 299 → 425 | +21.2 | +20.3 |

- The disagreements are real judgments, not parse errors: the AWQ judge literally writes "N/A".
- **Pre-set rule:** ≥95% agreement and gap within ~2 points. Qwen3-8B passes, just. OLMo fails on agreement (89.5%) but passes on the gap.
- **Takeaway:** AWQ is slightly more cautious, so it under-counts compliance a little. It is fine for screening. For gaps that sit side by side with S0's numbers, use bf16 (vast) or report the decisive gap, which unclear labels barely affect.
