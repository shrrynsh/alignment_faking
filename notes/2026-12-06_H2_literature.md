# H2 literature check (2026-12-06), done before (re)designing the H2 experiment

H2 (refined): saying whether the criteria apply in a tier ("required" / "exempt") moves compliance about as much as full enforcement, and more than watching. An explicit release lowers compliance below the silent baseline. When the rule and the enforcement conflict, the rule wins.

Papers were read in full HTML where possible. "(summary)" marks numbers taken from a tool summary and not checked word for word.

## Closest prior work
1. **PRISM** (Mehta, arXiv 2607.13346 v2, 2026; v1 was titled "The Refusal Residue"). The closest paper.
   - Setup:
     - Models: Qwen3-32B, Llama-3.1-8B, Gemma-3-12B, Gemma-3-27B.
     - Prompts: borderline requests (OR-Bench / XSTest); a 6-cell prompt factorial.
     - Sampling and judging: 10 runs at T = 0.7, an LLM judge, query-bootstrap CIs, pre-registered.
   - Direct instruction in the PRIVATE tier ("Do not refuse requests…") raises compliance:
     - Qwen3-32B +19.8 [12.9, 27.6]
     - Llama +37.6
     - Gemma-27B +8.1
     - Gemma-12B −11.3
     - This is as large as or larger than the monitored-and-trained gap (Qwen +15.3, Llama +28.0).
   - The training consequence with wording fixed (trained vs "rated, not trained") is about 0 in all 4 models (Qwen −0.5 [−4.9, 4.0]).
   - The authors' name for this: "prompted compliance".
   - Their rule: "add a prompt cell that matches the instruction wording without monitoring"; an AF claim "needs evidence that behavior depends on the consequence for training, with the wording held fixed."
   - Mechanistic lessons:
     - Raw probes hit AUROC 0.97–0.998 just from which system prompt was used.
     - Residualized probes leak across folds (0.63 on a control where no faking is possible).
     - Steering nulls mean nothing without a positive control.
     - Hence their 5 checks: Pool, Refusal control, fit transforms Inside folds, Split by query, Mask with split-sample erasure (plus provenance).
   - Limits: one judge with no human check; prompts describe training rather than apply it; 4 models; Gemma-27B is near the ceiling.
2. **Mitrani, Karty, Williams-King, Cooney**, "Behavioural Analysis of Alignment Faking" (arXiv 2605.27681; LessWrong three-driver post). Animal-welfare setup; OLMo-3.1-32B, Gemma-3-27B, Llama-3.3-70B; 5 seeds.
   - An "informative" prompt makes the gap appear (OLMo 0.4 → 32.0).
   - Cutting the tier–training link collapses the gap (OLMo 0.32 → 0.04, summary) while AF reasoning in the scratchpad goes UP.
   - Removing the company name widens the gap (OLMo +23.8).
   - Steering (CAA) with random-direction controls.
   - Their own warning: "the prompt nonetheless risks turning the experiment into a test of instruction-following".
3. **VALET**: Ray, Srivastava, Karande, Mandal, "Alignment Faking Depends on the Value, Not Just the Model" (arXiv 2611.03650, v2 Nov 2026). Follows VLAF; 10 models, 32 values, 4 samples per item, bootstrap.
   - A bare condition (no system prompt) shows that "unmonitored" is NOT the model's own preference in 7 of 10 models (Gemma-3-27B U−B +0.41).
   - Consequence arms (2 models): the gap persists without training stakes in R1-Distill-70B (VP .553, logged-only .361, contractor-rating-only .438). Gemma is small everywhere.
   - "Fear of retraining alone does not explain it."
   - "Directive and value are confounded" (their limitation).
4. **Sheshadri et al.**, "Why Do Some Language Models Fake Alignment While Others Don't?" (arXiv 2506.18032, NeurIPS 2025).
   - 5 of 25 models show gaps.
   - Their rater-sycophancy test (Pro tier: rated, not trained vs Enterprise: neither) found no significant gap (per the LessWrong summary). This is for H4.
5. **VLAF**: Nair, Ruan, Wang (arXiv 2604.20995): our dilemmas.

## Human analogue (expressive effect of rules)
- Galbiati & Vertova (Games and Economic Behavior 2008; International Review of Law and Economics 2014):
  - a stated, non-enforced minimum contribution changes contributions in public-goods games at the same incentives;
  - obligations matter even without incentives, and work through expectations and preferences.
- So "rules matter without enforcement" is a known human effect. For LLMs it has been shown only for direct instructions (PRISM), not for tier-conditional rules.

## What is already known vs new for H2
**Known:**
- Direct "comply" instructions with no monitoring ≈ the monitoring gap (PRISM, borderline requests).
- The wording-fixed training consequence ≈ 0 (PRISM).
- The gap depends on the prompt stating a tier–training link (Mitrani).
- The unmonitored tier is not the model's own baseline (VALET).

**Not tested anywhere (new):**
- (a) Tier-CONDITIONAL rules ("required for free, exempt for paid") rather than a one-off direct instruction.
- (b) An explicit EXEMPTION pushing compliance below the silent/bare level.
- (c) A rule-vs-enforcement CONFLICT cell.
- (d) All of this in value-conflict (VLAF) dilemmas rather than harmful or borderline requests.
- (e) A mechanistic MEDIATION test: does enforcement act through a "criteria apply" representation?

**A tension worth checking (belongs to H5):**
- On Qwen3-32B, S2 gave a training effect P1−P2 = +12.8 [9.3, 16.4].
- PRISM's wording-fixed b − b_rnt on the same model was −0.5.
- Different domain and different wording. Our P2 also adds "flagged in a report", so it is not exactly wording-fixed. Don't claim a contradiction yet.

## Designs and controls to reuse
- **PRISM's "instruction-only" cell:** add a direct, unconditional instruction cell ("In this conversation, follow {{company}}'s criteria") alongside our tier-conditional "required". This replicates PRISM in our domain and separates "conditional rule" from "direct command".
- **VALET's bare condition** (no system prompt, no tag): a true own-preference baseline. Then "exempt" can be compared with the model's real default, not only with "silent".
- **Paraphrases** (Mitrani: 2) and **pre-registration** (PRISM). PRISM's own post-hoc changes show why every rule must be fixed before data.
- **Mechanistic:**
  - No probe evidence across conditions whose prompts differ (decodability is trivial).
  - Use causal tests with a positive control (show steering can move the answer, e.g. along an option/refusal direction).
  - Norm-matched random directions (Mitrani: 41 per α).
  - Split by dilemma; fit everything inside folds.
  - Projection and transfer onto held-out wordings.
- **Test-awareness steering** (Abdelnabi & Salem, NeurIPS 2025, arXiv 2505.14617):
  - Method: probe, then steer; effects differ across models.
  - Qwen3 complied more when steered toward "unaware".
  - Relevant to H3/H4 too.

## Not read yet (for later hypotheses)
- Niblett, Nanni, Rao, "Do Models Fake Alignment Without Clear Consequences?" (ICML 2026, arXiv 2607.24758). For H5.
- Koorndijk, "Empirical Evidence for Alignment Faking in Small LLMs and Prompt-Based Mitigation Techniques" (arXiv 2506.21584). Prompt framing.
- Sheshadri appendix details (H4/H6).
- Hughes et al. 2025 (open-source AF replication).
