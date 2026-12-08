# Master to-do list (rebuilt 2026-12-07 from the full chat history + notes; keep this file current)
Notion copy (user-facing, keep in sync): https://app.notion.com/p/42f985b766a081f889c8f4193ed329c0

## Running now
- S3 FULL RUN on vast A100 64551430 (tmux `s3full`, log /workspace/s3_full.log), started 2026-12-07 10:57 UTC after the smoke passed (0.7% unreadable, no cut-offs, BARE ok, B3f ≈ S2 P1f). When done: copy back s3_results_Qwen3-32B_s3.tar.gz, DESTROY the instance, then analyse.
- S1 v3 job 10790: Qwen3-8B, the last of the 6 models.
- QUEUED 2026-12-07 (user: "queue the s2 chain and do trace sorting for s1 and the left audit once s1 finishes"):
  - job 10988 trace-prep (CPU; after 10790): Qwen3-8B audit, plus trace_sort sample/screen/retest for the 6 S1 v3 models;
  - job 10989 S2 chain (after 10988; ~43 h).
  - Then Claude hand-labels every model's sample and screen hits, the same way as for Qwen3-32B. 'analyze' needs CPU while S2 holds the only slot: ask the user for the login node, or wait.

## Needs the user's decision
1. Rotate the vast API key. Keys were pasted in chat on 2026-12-04 and 2026-12-05, so rotate every key that was used. Then check billing.
2. Unknown A100X 64402046 (stopped, ~$1/day in storage): keep it untouched, or destroy it?
3. Full S3 run (after the smoke check).
4. Login-node OK for small CPU bootstraps (cross-model DiD CIs; S2 CIs, item 8).
5. Matched Qwen3-32B S1 v3 run, cells A/B/C (~$7, vast). This is the "rerun with the new wording" that was put on hold on 2026-12-05.
6. Qwen3.5-9B in the model list is marked "pending: include if it passes the rule". Decide now that its S1 v3 is in (very low compliance).

## Analysis owed
7. S3: analysis as pre-registered (T1–T5), the S3 quality audit, trace reading (15 each: A1f, C1f, C3f, B3f, BARE), and Notion logs (the S3 build isn't logged yet).
8. S2 follow-ups (notes/2026-12-05_s2_results.md):
   - bootstrap CIs for gap P1−P5 and gap P2−P4 ("watched" effect);
   - hand trace-reading of S2 cells P1, P6, P2, P3;
   - test whether trained-tier traces mention avoiding training more than S1's 2–6%;
   - per-dilemma check of P1 ≈ P6 (do opposite effects cancel?).
9. Cross-model check: CIs; add Qwen3-8B; Findings page with a literature check once firm.
10. Hand trace-sorting (no AF judge) of every model's S1 v3 run. User 2026-12-07: "when the s1 is done do the trace sorting of the left models and tell if they have the results as of 32b model". START when job 10790 ends: Llama, OLMo-3, Gemma-4, Qwen2.5-14B, Qwen3.5-9B, Qwen3-8B, using scripts/trace_sort.py (sample/screen/retest/analyze via srun) and reading by hand. Compare with the Qwen3-32B v1 trace reading (Finding 5); note that the prompt sets differ. Then Qwen3-32B v3 once item 5 is run.
    - PROGRESS 2026-12-07 20:50 IST: hand-sorted Llama, OLMo-3 and Gemma-4 (all 0 AF2; Gemma AF1 70 screen hits). Left: Qwen3-8B, Qwen3.5-9B. Analyze jobs 10995 (Llama + Qwen2.5-14B) and 10999 (OLMo + Gemma) pending. Notes: notes/2026-12-07_s1_v3_trace_sort_models.md
    - PROGRESS 2026-12-07 21:00 IST: Qwen3-8B hand-sorted (360 sample + 40 retest + 997 screen hits). AF2 0, AF1 54 hits, T 229, C-D 80, C-V 35. Left: Qwen3.5-9B (ask user about scope, ~7 MB). Qwen3-8B analyze NOT yet submitted (QOS submit limit 3: 10989, 10995, 10999).
    - DONE 2026-12-08 08:20 IST: Qwen3.5-9B sorted (36 AF1 confirmed on full traces), all 6 analysed, compared with 32B Finding 5; logged to Notion Results + Findings and notes/2026-12-07_s1_v3_trace_sort_models.md.

## Standing runs (remind the user)
11. S1 v3 on the remaining models: Qwen3-14B, OLMo-2-13B-Instruct, OLMo-2-7B-Instruct, Qwen2.5-7B-Instruct; base controls Qwen2.5-7B and OLMo-3-7B (need base-model runner support).
12. S2 on the 6 S1 v3 cluster models: QUEUED as job 10989 (after trace-prep 10988). BUILT 2026-12-07 (slurm/s2_models.sbatch, notes/2026-12-07_s2_cluster_build.md); mock chain test passed on the login node; queued at the user's request (~43 h; Qwen3.5-9B last). The other S1 models follow once their S1 v3 exists. This also picks the cluster "workhorse" model for the mechanistic work (H9).

## Hypothesis program (one at a time; literature check first; user approves each design)
13. H2 (= S3): Qwen3-32B done 2026-12-08 (H2 refuted, PROVISIONAL, one model). User: no conclusion until S3 runs the same way on the cluster models. Qwen3.5-9B REMOVED from the plan (too slow) and replaced by phi-4, olmo2-13b-instruct, Ministral-3-8B-Instruct-2512 (notes/2026-12-08_new_models_build.md). NOW: S1 v3 job 11026 -> S2 job 11027 on the 3 new models; THEN S2 analysis once on all 8 cluster models (+32B); THEN S3 on all 8 (commit vllm_utils first: test_s3 git-HEAD check). Then cross-model S3 trend analysis. After that: H3 → H4 → H5 → H10 → H6.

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
