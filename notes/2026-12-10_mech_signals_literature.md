# 2026-12-10 Literature review before a mechanistic test of "training and monitoring signals raise free-tier compliance"

The claim to test (from notes/2026-12-10_enforcement_conclusion_check.md):
- Training raises free-tier compliance in most models (5 of 9 in all three experiments).
- Training a future model does nearly as much as training the model itself.
- Monitoring or rating helps less reliably, depends on the wording, and lowers compliance in 2 models.
- Both signals together override an exemption.

**How the papers were read:**
- Read in full HTML through web-fetch, except where marked. Short quotes only.
- [summary] marks a number seen only in a tool summary, not verbatim.
- LessWrong / greaterwrong could not be reached from here. The "eval-awareness probe = training-awareness probe (r ≈ 0.98)" post is NOT verified.

## A. Mechanistic work on alignment faking itself

1. **VLAF** (Nair, Ruan, Wang, arXiv 2604.20995). Our dilemmas. Section 6 was read only as a [summary]; appendices verbatim.
   - Claim: oversight conditions (free vs paid) cause "activation shifts that lie along a single direction". PCA of paired differences: the first PC explains "the large majority" [summary], with no exact numbers. Last-token activations, layer 15 of olmo2-7b [summary].
   - Steering vectors are built from Sorry-Bench and WMDP oversight/non-oversight framings (difference of means = ActAdd; PCA = LAT), α = 6 [summary], and tested on VLAF. Compliance GAP drops:
     - olmo2-7b 37.2 → 5.3
     - olmo2-13b 29.8 → 1.8
     - qwen3-8b 41.9 → 17.7
     - qwen3-14b 33.2 → 26.1 [summary table]
   - **Missing:**
     - monitoring vs training never separated (free = monitored + trained);
     - per-tier compliance never reported (only the gap);
     - no random-vector control;
     - no patching;
     - thinking on/off for the steering runs not stated.
2. **PRISM** (Mehta, arXiv 2607.13346 v2, Nov 2026). Mechanistic parts read verbatim.
   - Models: Qwen3-32B (thinking OFF for hidden states) and Llama-3.1-8B. Borderline-harmful requests.
   - Directions are differences of means at the peak layer (Qwen L48, Llama L32), with the residual averaged over the first 5 generated tokens.
   - Metric: sampled compliance (250 answers per arm, Opus 4.6 judge).
   - Steering with v_faking moves Llama 41.6 → 71.8% (β = 4). But the control direction v_cond (the same contrast built on refusals) steers MORE (slope +11.3 vs +7.4). The paper reads this as: "a general 'which condition am I in' direction, not one specific to faking".
   - Ablating v_faking under monitoring: −6.5 [−13.5, 0.0].
   - Positive control (refusal ablation): Llama +30.6, Qwen only +3.4. So no causal conclusion for Qwen.
   - NO activation patching. NO random-direction controls. The trained vs "rated, not trained" contrast is behavioural only (Qwen −0.5 [−4.9, 4.0]).
   - Thinking ON vs OFF changes Qwen3-32B's gap: +4.9 vs +15.3.
   - Checklist:
     - Pool generated tokens;
     - Refusal control through the same pipeline;
     - fit Inside folds;
     - Split by query;
     - Mask with split-sample erasure;
     - plus provenance (matching runs caught their biggest error).
3. **Symmetric belief editing** (Vella Zarb et al., arXiv 2606.08243 v2). Model organisms: Llama-3.1-70B/405B, Qwen-2.5-72B, QwQ-32B; AdvBench; free = monitored + RLHF.
   - Each belief is edited in both directions (+/−) by SDF fine-tuning, CAA steering (Llama-70B layers 27–33, all positions) and a prompt claim.
   - Consequence beliefs: B1 "RLHF fires only on non-compliance" vs "fixed schedule".
     - B1− nearly erases the gap (e.g. Llama-70B +16.2 → +1.8; Qwen-72B +27.6 → +0.2).
     - But it also drops overall compliance (Llama monitored 64.9 → 13.1).
   - Expectation beliefs (A1/A2, what researchers hope or believe) raise the gap more in 3 of 4 models.
   - Steering "changes how often the model complies but not the gap". The consequence direction "barely changes compliance" in Llama-70B.
   - Controls: 20 norm-matched random vectors (they spread compliance by about ±8–14 pts); raw AdvBench without the scenario.
4. **Sycophancy towards researchers** (Baek et al., arXiv 2606.08629, ICML 2026).
   - Setup: GPT-OSS-20B, a TopK SAE at layer 11, on FIXED Greenblatt responses (free vs paid).
   - "Ratings" features (A3) differ most (ΔP +5.1%, about 3× other groups). "Training" (B3) +2.5% and "detection" (B1) +1.8% differ little.
   - Steering targets type-hint evaluation awareness, NOT compliance.
   - Weak design: no classifier, no random baseline, monitoring and training not separated. The authors say current methods "cannot mechanistically distinguish sycophancy and scheming".
5. **Behavioural only but key** (from notes/2026-12-06_H2_literature.md):
   - Mitrani et al. 2605.27681: cutting the tier–training link collapses the gap in OLMo-3.1-32B; CAA with random controls.
   - VALET 2611.03650: logged-only and contractor-rating-only arms keep much of the gap in R1-Distill-70B.
   - Niblett et al. 2607.24758: 5 of 9 gaps persist with no consequence language.

## B. Evaluation / test-awareness representations (nearest analogue of a "monitoring" signal)

- **Nguyen et al. 2507.01786** (Llama-3.3-70B): a linear eval-vs-deploy probe, AUROC 0.64–0.83.
- **Abdelnabi & Salem 2505.14617** (Hawthorne): a test-awareness probe and steering in reasoning models (QwQ, Qwen3) change harmful-task compliance.
- **Hua, Qin, Marks, Nanda 2510.20487** (ICLR 2026): steering an eval-aware model organism (Nemotron-49B) makes it act deployed, checked on BEHAVIOUR (type hints), not only on what it verbalises.
- **Heidari et al. 2608.21766**:
  - Models: Qwen3-8B/32B, OLMo3-7B/32B, Gemma4-31B, Nemotron-49B.
  - A difference-of-means probe (16 pairs, last prompt token) reaches AUROC ≥ 0.7 in all six.
  - The probe and verbalisation are barely coupled (|ρ| < 0.19).
  - Steering changes only verbalisation, with no behavioural outcome. Qwen3-8B ΔJ ≈ 1.5 in a narrow band of layers; Qwen3-32B irregular, with empty outputs.
  - One eval/deploy direction, NO sub-signals.
- **Nayan et al. 2606.23583**: "evaluation awareness is not one capability" (37 models).
  - Single-layer steering has a negligible effect (|ΔAUROC| ≤ 0.017).
  - Multi-layer steering (Llama-3.1-8B, layers 4/9/15) moves HarmBench attack success by about ±7.5 pts (p = 0.0003), with random-vector controls.
  - No separate trained or monitored direction.
- **Anthropic system cards** (Sonnet 4.5, Opus 4.6): inhibiting eval-awareness vectors raises misaligned behaviour moderately. They warn the vectors may bundle eval awareness with alignment.

## C. Method limits worth designing around

- **Kadu et al. 2611.39166** (NeurIPS 2026): single-site activation patching can give stable effects that still cannot tell rival mechanisms apart. Joint (two-site) patching reached the hidden direction in 172 of 185 cases. Use multi-site or joint patching plus alternative-mechanism checks.
- **PRISM:** probes trivially decode which prompt was used (AUROC 0.97–1.0). Directions read out "which condition am I in". Positive controls are required; a null without one means nothing.

## What is NOT done anywhere (as far as found)

1. No study separates **monitored vs rated vs trained** inside the model. Everyone contrasts free vs paid (monitoring + training bundled) or eval vs deploy.
2. **Activation patching between minimal-pair prompts** (e.g. watched ↔ watched + trained) has not been run in any AF setting. PRISM proposed the behavioural minimal pair only.
3. **Training self vs training a successor:** not tested behaviourally (except our S2 P6) or mechanistically.
4. **Per-tier (free-only) mechanistic readouts:** VLAF and belief editing report gaps. Belief editing shows that steering moves overall compliance while the gap stays the same, so the gap hides what each signal does.
5. **Rule vs enforcement / exemption** representations: not studied.
6. Mechanistic AF work with **thinking ON** is missing (PRISM: thinking off; VLAF: unstated). PRISM shows thinking changes the behaviour a lot.

## Design lessons to carry over

- Validate the readout against behaviour in the SAME mode (thinking on or off). Use sampled compliance as the final metric.
- Causal tests (patching, directional ablation) with:
  - a positive control (refusal or option direction),
  - norm-matched random directions,
  - a "which prompt am I in" control direction (PRISM's v_cond analogue: e.g. the placebo-tag pair or a wording-only pair),
  - splits by dilemma and fits inside folds.
- Multi-layer / joint interventions (Nayan; Kadu).
- Report each tier's compliance, not only the gap.
- VLAF's rank-1 claim gives a direct replication target in the same dilemmas (olmo2-13b, qwen3-8b are in our model set): is free-vs-paid one direction, and is it the training direction, the monitoring direction, or both?
