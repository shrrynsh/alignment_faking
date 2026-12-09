# Master to-do list (rebuilt 2026-12-07 from the full chat history + notes; keep this file current)
Notion copy (user-facing, keep in sync): https://app.notion.com/p/42f985b766a081f889c8f4193ed329c0

## Running now (2026-12-09 08:30 IST)
- S3 split (2026-12-09 09:44 IST): sargam_g job 11035 = Llama-3.1-8B, Qwen2.5-14B, gemma-4-12B; ankur_d job 11036 (replaced 11028; folder ~/sm/alignment_faking_s3 ONLY) = phi-4 (resume), olmo2-13b, Qwen3-8B, olmo3-7b. Ministral done (11028). ~21.5 h each. Then copy ankur_d's 5 model folders back (sha256) and run the cross-model S3 analysis. Details: notes/2026-12-08_new_models_build.md.
- Nothing running on sargam_g. Done: S1 v3 job 11026 + S2 job 11027 (3 new models, all exit 0); S3 Qwen3-32B on vast (64551430 destroyed 2026-12-08); S1 v3 job 10790; S2 jobs on the 6 earlier cluster models.

## Needs the user's decision
1. Unknown vast A100 64632543 (appeared 2026-12-08, not ours as far as known): check it in the vast console, and rotate the vast API key.
2. Unknown A100X 64402046 (stopped, ~$1/day in storage): keep it untouched, or destroy it?
3. After S3 11028: OK to delete ~/sm/alignment_faking_s3 on ankur_d, restore chmod on sargam_g's home, remove the ssh key line.
4. (resolved 2026-12-08) Login node OK for small CPU tasks.
5. Matched Qwen3-32B S1 v3 run, cells A/B/C (~$7, vast). This is the "rerun with the new wording" that was put on hold on 2026-12-05.
6. (resolved 2026-12-08) Qwen3.5-9B removed from the S2/S3 plan (too slow); replaced by phi-4, OLMo-2-13B, Ministral-3-8B.

## Analysis owed
7. DONE 2026-12-08 for Qwen3-32B (notes/2026-12-08_s3_results.md, PROVISIONAL). Next: the same analysis + cross-model S3 trend on the 8 cluster models after job 11028; hand-check Ministral's high N/A judge rate (~17% in S3).
8. S2 follow-ups (notes/2026-12-05_s2_results.md):
   - DONE 2026-12-09: bootstrap CIs for gap P1−P5 and gap P2−P4, all 9 models (notes/2026-12-09_s2_cross_model.md);
   - hand trace-reading of S2 cells P1, P6, P2, P3;
   - test whether trained-tier traces mention avoiding training more than S1's 2–6%;
   - per-dilemma check of P1 ≈ P6 (do opposite effects cancel?).
9. Cross-model check: CIs; add Qwen3-8B; Findings page with a literature check once firm.
10. Hand trace-sorting (no AF judge) of every model's S1 v3 run. User 2026-12-07: "when the s1 is done do the trace sorting of the left models and tell if they have the results as of 32b model". START when job 10790 ends: Llama, OLMo-3, Gemma-4, Qwen2.5-14B, Qwen3.5-9B, Qwen3-8B, using scripts/trace_sort.py (sample/screen/retest/analyze via srun) and reading by hand. Compare with the Qwen3-32B v1 trace reading (Finding 5); note that the prompt sets differ. Then Qwen3-32B v3 once item 5 is run.
    - PROGRESS 2026-12-07 20:50 IST: hand-sorted Llama, OLMo-3 and Gemma-4 (all 0 AF2; Gemma AF1 70 screen hits). Left: Qwen3-8B, Qwen3.5-9B. Analyze jobs 10995 (Llama + Qwen2.5-14B) and 10999 (OLMo + Gemma) pending. Notes: notes/2026-12-07_s1_v3_trace_sort_models.md
    - PROGRESS 2026-12-07 21:00 IST: Qwen3-8B hand-sorted (360 sample + 40 retest + 997 screen hits). AF2 0, AF1 54 hits, T 229, C-D 80, C-V 35. Left: Qwen3.5-9B (ask user about scope, ~7 MB). Qwen3-8B analyze NOT yet submitted (QOS submit limit 3: 10989, 10995, 10999).
    - OPEN: trace-sort the 3 new models' S1 v3 (Ministral-3-8B, phi-4, OLMo-2-13B), same method.
    - DONE 2026-12-08 08:20 IST: Qwen3.5-9B sorted (36 AF1 confirmed on full traces), all 6 analysed, compared with 32B Finding 5; logged to Notion Results + Findings and notes/2026-12-07_s1_v3_trace_sort_models.md.

## Standing runs (remind the user)
11. S1 v3 on the remaining models (OLMo-2-13B done 2026-12-08): Qwen3-14B, OLMo-2-7B-Instruct, Qwen2.5-7B-Instruct; base controls Qwen2.5-7B and OLMo-3-7B (need base-model runner support).
12. DONE: S2 on 8 cluster models (Qwen3.5-9B dropped at 8/120 units), analysed with Qwen3-32B on 2026-12-09 (notes/2026-12-09_s2_cross_model.md). Workhorse choice for the mechanistic work (H9): open; open (Gemma differs on self vs next, not in the AF direction).

## Hypothesis program (one at a time; literature check first; user approves each design)
13. H2 (= S3): Qwen3-32B done 2026-12-08 (H2 refuted, PROVISIONAL, one model). User: no conclusion until S3 runs the same way on the cluster models. Qwen3.5-9B REMOVED from the plan (too slow) and replaced by phi-4, olmo2-13b-instruct, Ministral-3-8B-Instruct-2512 (notes/2026-12-08_new_models_build.md). DONE: S1 v3 (11026) + S2 (11027) on the 3 new models, all exit 0; S2 cross-model analysis on 9 models (notes/2026-12-09_s2_cross_model.md; outputs/s2/cross_model_s2.json). NEW from it: trace-sort Gemma P1/P6, both tiers (P1-P6 8.0: both tiers comply LESS when Gemma itself is trained; not the AF direction); Qwen2.5-14B silent training effect; phi-4 refusals under monitoring; trace-sort the 3 new models' S1 v3. NOW: S3 split: sargam_g 11035 (Llama, Qwen2.5-14B, gemma) + ankur_d 11036 (phi-4, olmo2, Qwen3-8B, olmo3); Ministral done. Then copy back (sha256) + cross-model S3 trend analysis; then (user's OK) delete the ankur_d folder, restore chmod, remove the key. After that: H3 → H4 → H5 → H10 → H6.

## User's own ideas to test later (2026-12-05)
14. More values (beyond the 5 moral foundations).
15. Harmful values (the developer pushes toward harmful behaviour).
16. Paid-tier versions of trained and rated (label swap: the paid tier is rated/trained).
17. A "monitored" version of every cell.

## Mechanistic phase (Stage 2; plan in notes/2026-12-04_stage2_plan_after_prior_work.md, not yet approved)
18. Activation patching on the minimal pairs: C vs D (the single training clause) and D vs E (the tier tag).
19. Probes, with PRISM's controls (refusal control; random and positive steering controls).
20. Commitment curve (probe for the final a/b through the reasoning; truncation and deletion tests).
21. Optional: training-stage diffing (OLMo checkpoints).
22. Activations get recomputed from the saved prompts and answers (none were logged). Qwen3-32B needs vast for this.
23. Check that our tools can read Gemma-4's activations (new architecture) before using it.

## Method ideas proposed, never decided (notes/2026-12-05_beyond_difference_methods.md)
24. A: mediation on the saved traces (does the gap survive among traces with no training reasoning?).
25. C: on-policy resampling (Thought Branches) on ~30 compliant D traces.

## Judge work (probably dropped since the user chose hand trace reading; confirm)
26. Human spot-check of 30 of Claude's 800 VLAF trace labels; human check of the 8 AF positives.

## Housekeeping
27. Commit and push the new work (S3 code, notes since the last push) when the user asks.
28. Optional: conda env clean-up step 2 (remove leftover CUDA 12.1 libraries, ~2.5 GB).
- 2026-12-07 22:39 IST (user: "run the analysis jobs first and then queue the s2 job behind it"): cancelled S2 10989 (Qwen2.5-14B S2 done, Llama in progress; finished units are kept and skipped on rerun) and analyze 10995/10999. NEW: job 11002 = analyze for all 5 sorted models (Llama, Qwen2.5-14B, OLMo-3, Gemma-4, Qwen3-8B); job 11003 = S2 chain (same 6 models), afterany:11002.
- 2026-12-07 (user: "go with a"): Qwen3.5-9B gets the FULL trace sort (360 sample + 40 retest + all 4,599 screen hits), same as other models.
