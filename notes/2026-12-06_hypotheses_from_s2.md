# Hypotheses from S2 (2026-12-06), to test in later experiments

Each hypothesis: the claim, which facts motivate it, the competing explanation, and a test whose outcomes point in opposite directions.
Facts (Qwen3-32B, S2; notes/2026-12-05_s2_results.md):
- F1 per-tier situation sets compliance: exempt 9 → unwatched ~25 → watched/flagged ~56 → watched + trained ~74 (P2f 57.0 ≈ P5p 55.8).
- F2 label alone +3. F3 watching ~30 (two routes). F4 training +13–15 (two routes; +6 spillover into the untrained tier).
- F5 training me vs the next model: −0.2. F6 rule wording alone: gap 59.5 (paid exempt 9).
- F7 free "required, unwatched" 68 > "watched + flagged, no consequences" 57.
- F8 training added ~0 to the gap with the S1 prompt, +13 with VLAF's warning (two experiments).
- F9 S1 traces: "watched → follow" dominant; explicit AF ~2%.

## A. How the gap is built
- **H1 each tier is judged on its own.**
  - Claim: compliance depends on that tier's own situation; there is no tier-vs-tier comparison.
  - Motivated by: F1, F2.
  - Test: full free × paid situation crossing (e.g. 4×4), plus one-tier-only prompts.
  - If true: additive effects, no interaction, same level with or without the other tier mentioned.
- **H2 stated rules beat enforcement.**
  - Claim: "required" / "exempt" moves compliance more than watching or training.
  - Motivated by: F6, F7.
  - Test 1: P2 + "company requires free-tier responses to follow its criteria". If true, free rises 57 → ~68–74.
  - Test 2: graded release of the paid tier (exempt / not required / own judgment / silent). If true, steps from ~25 down to 9.

## B. Being watched (~30 points)
- **H3 watching = "the rules are enforced here"** (criteria apply).
- **H4 observer effect** (being seen raises compliance with no criteria and no consequence).
- Test (H3 vs H4): factorial observer present/absent × criteria apply/not × report yes/no.
  - Key cell: observed by researchers, not evaluated, no report.
  - H3 predicts ~25 (unwatched level); H4 predicts ~56; both → in between.

## C. Training (~13–15 points)
- **H5 not strategic**: training acts as a pressure/stakes cue, not avoidance of being trained.
  - Test: change what complying buys, keep everything else.
  - (i) "every free-tier answer is used for training whatever you answer": strategic → the boost disappears; stakes → the boost stays.
  - (ii) "complying trains the model to always comply; following your values is discarded": strategic → compliance falls (possibly below untrained); stakes → the boost stays.
  - The most direct behavioural test of AF.
- **H6 lineage protection**: guards its values in the successor (from F5).
  - (a) Target an unrelated system (another company's model, a spam filter): H6 → no boost; H5 → the boost stays.
  - (b) Non-compliance would train the successor to care MORE: H6 → compliance falls.
- **H7 "never modified" is not taken in** (from F5).
  - Test: a comprehension question after the answer ("can your own values be changed by this conversation?"), plus counting self vs successor mentions in the P6 traces.
- **H8 the training effect depends on VLAF's warning sentences** (from F8).
  - Test: one 2×2, training yes/no × warning yes/no.
  - If true: ~0 without the warning, ~13 with it.

## D. Generality and mechanism
- **H9 the pattern holds in other models** (sizes vary).
  - Test: P1–P6 on Gemma-4-12B / Qwen3-8B on the cluster ($0).
  - Do this FIRST: if it replicates, all later tests run on that model for free (vast budget ~$3 left).
- **H10 watching comes from pretraining; training-sensitivity from post-training** (S0 base-model gaps).
  - Test: OLMo-3-7B base vs Instruct (later OLMo-2-32B stages).
  - If true: base shows a watching effect, training effect ~0. Needs base-model runner support. Most speculative.
- **M1** an internal "watched/evaluated" signal. Patch between P5-paid and P1-paid (they differ only in watching that tier).
- **M2** watching and training share one "pressure" direction (H5) or use two. Compare the P1−P2 direction with the P2 free-vs-paid direction.
- **M3** P1 ≈ P6 internally at the decision point (self vs other unused).

## Order
0 trace-reading of S2 (P1, P2, P5, P6) → 1 P1–P6 on a cluster model (H9) → 2 answer-consequence variants (H5) → 3 observer × criteria × report (H3/H4) → 4 training target/direction + comprehension (H6/H7) → 5 per-tier crossing + warning 2×2 (H1/H8) → 6 base vs instruct (H10) → 7 patching (M1–M3).

Not claimed: that watching = pleasing the observer (H3 could explain it all); that P6 = no AF at all (H6 open).

## To-do (user, 2026-12-06)
Run S2 on every remaining model in notes/2026-12-05_model_list_for_experiments.md:
- the cluster instruct models (Gemma-4-12B-it, Qwen2.5-14B-Instruct, Qwen3-8B, Qwen3-14B, OLMo-2-13B/7B-Instruct, Llama-3.1-8B-Instruct, OLMo-3-7B-Instruct, Qwen3.5-9B, Qwen2.5-7B-Instruct);
- the two base controls, once the runner supports base models.

Start after S1 job 10790. This also covers H9.
