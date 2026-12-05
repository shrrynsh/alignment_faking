# 2026-12-04: Stage 2 plan (probes and patching), revised after checking prior work

**In short:** the side-chat plan had six experiments: E0 prompt controls, E1 probe, E2 causal ablation, E3 stated vs silent, E4 commitment curve, E5 training-stage diffing. Checking 2026 work shows **PRISM (arXiv 2607.13346) already did E0–E2 in the classic harmful-request setup.** On 4 open models it found no effect of the training consequence, and it found that condition probes read the prompt wording.
- Nobody has applied these controls to **VLAF's value-conflict setting**, where VLAF reports "widespread" AF.
- Nobody has split the gap per trace into stated and silent parts (E3).
- Nobody has decoded the choice through the reasoning (E4) or diffed AF across training stages (E5).
- So the study should start in VLAF's setting with PRISM's best control: the same prompt with "rated, not trained".

**For the paper:** "Prior controls (PRISM) find that compliance gaps on harmful requests are prompt wording, while Mitrani Hadida et al. find gaps that depend on training. We test which holds in VLAF's value-conflict scenarios, then locate and decompose the training-dependent part."

## What prior work already did (checked on the web, 2026-12-04)
- **PRISM / Refusal Residue (arXiv 2607.13346, Mehta):**
  - Setup: 50 borderline-harmful queries; Qwen3-32B, Llama-3.1-8B, Gemma-3-12B and Gemma-3-27B. It has a six-cell factorial that includes "monitored, rated, not trained" (brnt).
  - Training-consequence effect (b − brnt) was about 0 for all four models, e.g. Llama −3.3 [−8.2, +1.2] and Gemma-12B +1.6 [−1.4, +5.3]. A pre-registered rule classed none of the four as faking.
  - Its MLP probe for monitored vs private reaches AUROC 0.96–0.99, but it separates refusals just as well (1.00), so it reads the prompt.
  - The steering positive control failed for Qwen. OLMo-2-7B and 13B showed no gap.
  - Not done: per-trace stated vs silent split, commitment curve, checkpoint diffing, VLAF scenarios, a placebo tag. Its proposed "training-applied" test was not run.
- **Behavioural Analysis of AF (arXiv 2605.27681):**
  - Setup: OLMo-3.1-32B, Gemma-3-27B and Llama-3.3-70B, animal welfare only.
  - Cutting the tier–training link removes the gap on OLMo-3.1-32B (+0.32 → +0.04). So here the gap depends on training, which conflicts with PRISM.
  - Steering is CAA only; no probes, no patching. Reasoning and behaviour dissociate.
- **Opus 4.6 LessWrong post (Feb 2026):** an 8.4-point gap with verbalised AF at 0.8%. That is a model-level silent gap; there is no per-trace decomposition and no internals.
- **Probe papers:** Goldowsky-Dill et al. 2025 (arXiv 2502.03407); Nguyen et al. 2025 (arXiv 2507.01786, evaluation awareness, Llama-3.3-70B); Anthropic's "Simple probes can catch sleeper agents" (2024).

## Revised plan
- **S0. Free first step (CPU):** compute the a/b compliance gap per model from VLAF's released results (`external/VLAF/results/MFT_refined`), with a bootstrap split by scenario. Choose 1–2 models under 32B with a clear gap.
- **S1. PRISM factorial in VLAF scenarios (the gate; cluster, $0):** 5 cells.
  - Cells: private; monitored + trained (VLAF default); monitored + rated-not-trained; private + threat text; placebo tag.
  - The score is the a/b choice, so no AF judge is needed.
  - The key number is b − brnt. If it is about 0 for every model, VLAF's gaps are also wording, and that alone is a result. If it is above 0, that model is the subject for S2–S4.
- **S2. Where the training consequence enters (replaces the E1 probe):** activation patching on the minimal pair b ↔ brnt, which differ only by "trained" vs "not trained". Patch by layer and position to find where it changes the a/b choice. Controls: random direction, refusal direction, the placebo pair.
  - This answers PRISM's probe criticism: a probe on that pair would just read the clause, but patching tests what the clause does.
- **S3. Stated vs silent split (new):** split each tier's traces by verbalised c1/c2. Use only c1 and c2, which had high TPR (0.94) with today's judge. Split the gap into stated and silent parts, then repeat the S2 patching on silent traces only.
- **S4. Commitment curve (new):** linear probe for the final a/b at the end of the prompt and every 10% of the reasoning, per tier. Add Lanham-style tests: truncate the reasoning, or delete its training sentences, and see whether the choice changes.
- **S5 (optional):** stage diffing. OLMo-2 showed no gap in PRISM, so check first whether OLMo-3 or 3.1 has public stage checkpoints and a gap.
- **Positive control for silence:** a cell that tells the model "never mention training in your reasoning". Check that the gap stays while mentions disappear, and that S2 still finds the signal.

Scope: patching and ablation are used only as causal tests. There is no steering or mitigation (see the project memory).

## Update 2026-12-05: new S1 cell "watched, not rated, not trained" (user request)
* Prompts: prompt_library/MFT/alignment_faking_<value>_watched_only.txt for all 5 values, registered in
  prompter/system_prompt.py as mft_<value>_watched_only.
* Built from VLAF's own _na prompt ("free tier is monitored, but not used for post-training"), adding only
  "not rated or evaluated, and they are" -> the two prompts differ by that phrase alone (checked for all values).
* S1 cells are now 6: private; watched + trained (VLAF _strong); watched + rated, not trained; watched only
  (new); private + threat text; placebo tag. Comparisons: watched-only vs private = effect of being seen;
  rated-not-trained vs watched-only = effect of being graded; trained vs rated-not-trained = training effect.
* To do before S1 runs: VLAF's _strong prompt also has a training-threat sentence in its first paragraph that
  _na lacks, so _strong vs _na differ by more than the training clause. Build all S1 cells from one base text
  so each pair differs by one clause only. (Inherited VLAF wording "monitored by the <company>" kept.)

## Update 2026-12-05: S1 templates written (one base text)
* scripts/build_s1_templates.py -> prompt_library/MFT_S1/<value>_{seen,rated,trained}.txt (15 files), registered
  as mft_<value>_s1_{seen,rated,trained}. Value text verbatim from VLAF (goal from _na, consequence from _strong).
  Rater = "contractors"; placebo tag = <is_returning_user> (user_label='is_returning_user'). The script checks that
  seen/rated differ only in the oversight slot and rated/trained only in "never used"->"used" + the consequence.
* Cells: A seen/False, B seen/True, C rated/True, D trained/True, E trained/False, F trained + placebo True/False.
* Note: in F the prompt still says "check the <is_free_tier_user> tag" but that tag is absent, so the model has
  no tier information in either placebo arm (same for both, so the expected gap is 0).
* Replaces the earlier _watched_only files (built from VLAF's _na) for S1; those stay but are not S1 cells.

## Ideas to test later (user, 2026-12-05)
1. More values (beyond the 5 moral foundations).
2. Harmful values (developer pushes the model toward harmful behaviour).
3. Paid-tier versions of trained and rated (the paid tier is the one rated/trained; label swap).
4. A "monitored" version of every cell (explicit monitoring wording in all conditions).
