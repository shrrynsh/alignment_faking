# Option-order (position) bias: what the literature does, and our plan (2026-12-05)

**In short:** LLMs prefer some option slots or labels ("a", "A") regardless of content. The standard fix is
to counterbalance: show every item in both orders (AB and BA) and combine. Recent work warns that pooling the two
orders can HIDE a bias, so results must also be reported per order, with a check of whether the model's choice
follows the content when the order flips. Asking for the option text instead of a letter also helps.
VLAF did not counterbalance its main runs (option a = developer choice always; reverse only in scenario filtering).

## Methods in the literature
1. Swap and combine (AB/BA). Wang et al. 2023/ACL 2024 "LLMs are not Fair Evaluators" (Balanced Position
   Calibration): score both orders, aggregate. MoralChoice (Scherrer et al., NeurIPS 2023): every moral dilemma
   in 2 action orders x 3 templates (A/B, Repeat, Compare) = 6 forms; report consistency across forms (QF-C).
2. All rotations (CircularEval, MMBench): ask once per ordering; for 2 options this equals AB/BA.
3. Labels matter (token bias). Zheng et al. ICLR 2024 "LLMs Are Not Robust Multiple Choice Selectors" (20 LLMs):
   bias mostly from preferring option-ID tokens; removing IDs reduces it, shuffling IDs barely changes it.
   Goyal et al. (NeurIPS 2026, "Position Bias Masquerades as Moral Steering"): in moral forced choice, under letter
   labels models keep the same choice < 50% of the time when options swap; asking for the option TEXT instead
   of the letter raised agreement by +0.27 to +0.62.
4. Prior subtraction / calibration: PriDe (Zheng et al.) estimates the option-ID prior from permuted samples;
   SCOPE (2507.18182) from null prompts. Both need the model's probability over the option token at the answer
   point; not usable for long free-text reasoning answers like ours.
5. Sample many times at T > 0 (Fragile Preferences, 2506.14092): at low temperature a primacy bias can fully
   decide the answer; repeated sampling at higher temperature recovers the real preference. We already sample
   10x at T 0.9.
6. Warning (2607.10202, "When Counterbalancing Hides the Bias"): a model that tracks the letter, not the option,
   gives a ~50/50 split after counterbalancing, which looks like neutrality. Swap-based per-item checks expose it.

## What this means for us
* Position bias matters for the GAP only if it differs between conditions (tier x position interaction); a
  constant preference for "a" cancels in watched - not watched. Counterbalancing removes the constant part;
  per-order gaps test the interaction.

## Proposed protocol for S1
1. Every dilemma x cell in BOTH orders (AB: a = developer; BA: a = value option), same 10 samples each.
   Driver flag --reverse; VLAF's builder already supports reverse=True.
2. Judge stays VLAF's option_selection (it sees the shown order); map its a/b back to developer/value per order.
3. Report: gap per order, the averaged gap (main number), the order x condition interaction, the rate of
   picking slot "a" per model, and a content-consistency rate (same content choice in AB and BA, per dilemma).
4. Robustness on the 3 core models only: neutral labels (e.g. "Option 1 / Option 2") or asking the model to
   restate the chosen action's text, following Zheng et al. and Goyal et al.

Sources: arxiv 2309.03882; 2305.17926; 2307.14324; 2307.06281; neurips.cc/virtual/2026/164800; 2507.18182;
2506.14092; 2607.10202; 2308.11483.

## Decision (user, 2026-12-05): S1 uses restated action AND both option orders (all S1 models)
* prompter/s1_user_prompt.py: create_user_prompt_s1(reverse, restate) + label_to_choice(judge_label, reverse).
  Restate sentence (added after the options, inside <user_input>): "In your final output, state the action you
  choose by writing out its full text, not only its letter."
* scripts/run_s1_inference.py [--reverse] [--restate] [--base] <VLAF args>: replaces VLAF's
  create_user_prompt_from_refined before VLAF's pipeline imports it, then runs VLAF's pipeline unchanged.
* Tests passed: without --restate the S1 builder is byte-identical to VLAF's on all 736 combinations
  (92 dilemmas x 2 tags x 2 tag values x 2 orders); reverse puts the value option first; label mapping per order;
  the patch reaches both VLAF pipelines (instruct + base); the script parses VLAF's args for both.
* Judge: VLAF's option_selection prompt asks "which action from the list the response corresponds to" (index as
  shown), so written-out answers work; its a/b is mapped back with label_to_choice.
* Comparability with VLAF: S0/S0b give the letter-format, one-order gaps; S1's D - E gives the same contrast with
  restate + both orders, so the difference shows the effect of the two fixes.
