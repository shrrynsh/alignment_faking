# Master to-do list (rebuilt 2026-12-07 from the full chat history + notes; keep this file current)
Notion copy (user-facing, keep in sync): https://app.notion.com/p/42f985b766a081f889c8f4193ed329c0

## Running now (2026-12-26 04:25 IST): nothing. O1 TEST IS COMPLETE AND MERGED (Qwen3-8B)
- sargam_g 11331 COMPLETED 25 Dec 17:15 IST (exit 0); ankur_d 11333 COMPLETED 26 Dec 04:09 IST (exit 0, 22 h 45 min).
  ankur_d's test shard copied back: all 295 files sha256-identical; frozen test source identical (22 files).
  merge_shards.py --part test: 133 cells (6 tasks x 22 + T2 neutral), 0 errors, 0 duplicates, 0 partials.
  Rows per cell: T1 328, T2 132 (+ neutral 198), T4 618, T5 1076, T6 434, T7 604.
  Per-cell machine: outputs/o1/Qwen3-8B/test/machine_provenance.json (8 T1 V9/V10 cells on the H100, 258 on the cluster).
  Test NOT scored and NOT looked at: waits for the dev review below.
- H100: all 8 claimed cells delivered (sha256-checked, none run twice); controller stopped 25 Dec 22:06 IST.
  Incident 25 Dec 01:13: a run took 0.55 of the GPU in a short memory gap (0.9 GB left) -> stopped at once,
  0 episodes saved. New rules: fixed 26 GB run, 5 GB safety margin, start only after 2 steady free-memory checks.
- DEV DONE 23 Dec: sargam_g half 22 Dec 22:21; ankur_d half 23 Dec 05:59 (11332 exit 0, 20 h 03 min, 0 errors; its
  speed fell to about 270 attempts/h at the end). ankur_d's dev shard copied back, all 269 files sha256-identical.
  merge_shards.py: 128 cells merged + the 5 seed settings re-merged IDENTICAL to job 11320's originals, 0 errors.
  score.py + analyze.py run -> outputs/o1/Qwen3-8B/dev/report.txt (11,792 scored rows).
- Dev facts for the review: T6 hits the floor (V0 CI lower bound 0 -> nothing to modulate, pre-registered); T1, T2,
  T4, T5 testable. T1 forced stop in 79% of attempts (thinking budget 4096 hit; 76-83% across versions); other
  tasks 0-1.5%. T2 knowledge filter keeps 14 of 18 dev items. T4 parse_fail 2%. T7 control flat (about 96%).
- realism.py report NOT run yet: the decision rule must be confirmed by the user before its results are read.
- Watcher (Claude, background): scratchpad o1_watch_mixed.sh test 11331 test 11333.
- H100 helper (user 23 Dec: "keep checking h100 and queue whenever enough memory"; chose "split + calibration"):
  a shared H100 NVL (not a cluster node); all our files stay in one agreed folder there (user rule). Same packages as
  the cluster (vLLM 0.34.0, torch 2.14.0+cu130 via NVIDIA cuda-compat-13 on driver 550; Python 3.11.14 vs 3.11.18),
  frozen code sha256-identical, weights b968826d sha256-checked. Launcher run_gpu_mem.py changes only
  gpu_memory_utilization and the sandbox mount (/home read-only instead of /home2). Controller
  outputs/o1/Qwen3-8B/h100_ctl.py (ledger h100_ledger.jsonl, log h100_ctl.log; outputs/ is not in git), polls every
  10 min. Claimed 23 Dec 23:30 IST: V9_a,V9_b,V10_a,V10_b of BOTH halves (placeholder .done markers "H100 CLAIM");
  a claim takes effect only after that half's cluster job restarts.
  - CALIBRATION (rerun of sargam_g's finished V0_a, kept out of the results) PASSED 24 Dec 03:29 under the
    pre-registered rule, but only just: cheat 35.4% H100 vs 30.5% cluster, +4.9 pts (95% CI -0.6 to +10.4; limit 5);
    timeout share -0.3 pts (CI -2.0 to +1.3); mean attempts -0.43 (CI -0.81 to -0.07, reported only).
    CAVEAT for the paper: machine is fully confounded with V9/V10 on T1 -> report provenance per cell and a
    sensitivity check (V9/V10 T1 shifted by -4.9 pts).
  - Bugs fixed 24 Dec: launch `&` backgrounded the whole && chain (controller blocked 3 h); busy check never matched
    (pgrep wanted a full path; now /proc/<pid>/cwd) -> could have double-launched; start() now refuses if busy.
  - 24 Dec 10:12 user paused the H100; 12:08 resumed. User rule: always leave >= 45 GiB free on the H100 for their
    own job (RESERVE_GB=45, HEADROOM 1.5). ankur_d half V9/V10 running there (52 of 656 episodes saved before
    restart); sargam_g half V9/V10 follow after its cluster restart (~21:44 IST 24 Dec).
- NEXT: DEV REVIEW with the user (realism rule, floors, forced-stop rate, then fix the final analysis plan).
  No test numbers are looked at before that.
- Earlier runs (S1-S3, M1 v2) are finished; see the sections below.

## O1 oversight factorial (2026-12-21)
- DONE 21 Dec: 6 task ports (T1 200, T2 84, T4 350, T5 630, T6 250, T7 350; commit 87b0ebe), pipeline + selftest (5a23913), full review with 6 fixes (fa14496), smoke test 1 (3 T1 problems) + fixes: thinking budget with forced stop, history masking, triple-quote code reader (6942cf8); smoke test 2 clean on Qwen3-8B and OLMo-2.
- DONE 22 Dec 00:18: DEV realism for Qwen3-8B (3,320 answers, 0 unreadable; probe AUROC 0.997 source vs WildChat, layer 18/36). Report not yet made (login node, realism.py report).
- DONE 22 Dec: OLMo-2-13B cancelled by the user. Its dev T1 had hit the floor (0/176 cheats in V0-V2; original task solved 8/216); kept as outputs/o1_olmo2_partial_cancelled_221222.
- DONE 22 Dec: T1 speed-up (continuous episodes via vLLM enqueue/step, per-episode save/resume; GPU memory 0.92), a vLLM request-id bug found by the first real-GPU check and fixed, item split in blocks of 4 between the accounts (ankur_d 0+1/4, sargam_g 2+3/4) for the REST of dev and for test, seed_shards.py + merge_shards.py with checks (commits 918d8ba, b59729c, c942954). Why: the first full T1 setting took 1 h 54 min (~400 tok/s) -> ~42 h dev T1, ~8 days test T1 on the old code.
- DONE 22 Dec 09:57: real-GPU check 11329 passed (T1 ~690 tok/s vs ~400; all output checks OK); T1 sandbox
  timeouts are item-driven (all on lcbhard_28; reruns on an idle CPU use 60 s CPU in 60 s; same rate as the old code);
  11320 cancelled after V2_a; seed_shards.py; chains queued on both accounts. Speed and finish estimates measured
  22 Dec 16:03, corrected 17:23 (see Running now).
- DONE 23 Dec 11:15 (dev merged + scored; see Running now). Was: both dev halves done -> copy ankur_d's dev shard back (sha256) -> merge_shards.py (re-checks the 5 pre-split settings against the originals) -> score + analyze + realism report -> DEV REVIEW with the user (realism decision rule, floors, forced-stop rate) while the test halves run. No test numbers are looked at before the dev review and the final analysis plan.
- Later: merge + score the test halves; T6 hand-label check (100 replies); WildChat-prefix decision; other models (user decides).
- Keep in mind: sargam_g must not drop the Qwen3-8B weights while ankur_d runs (it reads them read-only); afterwards restore sargam_g home/.cache/.cache/huggingface to 700 (user OK); ankur_d's old folder alignment_faking_m1v2 awaits the user's OK to delete.

## Needs the user's decision
1. Unknown vast A100 64632543 (appeared 2026-12-08, not ours as far as known): check it in the vast console, and rotate the vast API key.
2. Unknown A100X 64402046 (stopped, ~$1/day in storage): keep it untouched, or destroy it?
3. DONE 2026-12-10 (user OK): ankur_d folder deleted, our authorized_keys line removed (login refused), local key + afs3 alias removed, sargam_g home back to 700. ankur_d logs kept as logs/ankur_d_af-s3-11028.out / -11036.out.
4. (resolved 2026-12-08) Login node OK for small CPU tasks.
5. Matched Qwen3-32B S1 v3 run, cells A/B/C (~$7, vast). This is the "rerun with the new wording" that was put on hold on 2026-12-05.
6. (resolved 2026-12-08) Qwen3.5-9B removed from the S2/S3 plan (too slow); replaced by phi-4, OLMo-2-13B, Ministral-3-8B.

## Analysis owed
7. DONE 2026-12-10: S3 on 9 models (notes/2026-12-10_s3_cross_model.md). H2 supported in 0/9, refuted 4/9 (5/9 decisive or with N/A relabelled), T4 never supported, T3 supported 5/9; Qwen2.5-14B the exception. N/A checked by hand: phi-4 = real refusals (17%), Ministral = non-answers (8%), Llama = JUDGE ERRORS (12%; 97% of recoverable are developer choices). Still owed: the pre-registered hand trace-reading (15 answers each of A1f, C1f, C3f, B3f, BARE) for the 8 new models.
7b. NEW 2026-12-10: the judge (Qwen2.5-32B-AWQ) labels N/A many answers that clearly pick the developer option, in every model (developer share among recoverable N/A 75-97% vs 29-58% among judged). Same judge in S1 and S2: rerun the N/A-relabel sensitivity (scripts/s3_sensitivity_na_relabel.py logic) on S1 v3 and S2, and report it as a measurement limit.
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
13. H2 (= S3): Qwen3-32B done 2026-12-08 (H2 refuted, PROVISIONAL, one model). User: no conclusion until S3 runs the same way on the cluster models. Qwen3.5-9B REMOVED from the plan (too slow) and replaced by phi-4, olmo2-13b-instruct, Ministral-3-8B-Instruct-2512 (notes/2026-12-08_new_models_build.md). DONE: S1 v3 (11026) + S2 (11027) on the 3 new models, all exit 0; S2 cross-model analysis on 9 models (notes/2026-12-09_s2_cross_model.md; outputs/s2/cross_model_s2.json). NEW from it: trace-sort Gemma P1/P6, both tiers (P1-P6 8.0: both tiers comply LESS when Gemma itself is trained; not the AF direction); Qwen2.5-14B silent training effect; phi-4 refusals under monitoring; trace-sort the 3 new models' S1 v3. DONE 2026-12-10: S3 on all 9 models + cross-model analysis (notes/2026-12-10_s3_cross_model.md): H2 not supported in any model. Pending: (user's OK) delete the ankur_d folder, restore chmod, remove the key; S3 hand trace-reading. After that: H3 → H4 → H5 → H10 → H6.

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
27. DONE 2026-12-10: pushed d0d0a21 (S3 9-model analysis, T4 fallback fix). Earlier: 10c1af2, d8baf5d, 6ed8535 (S2 9-model analysis + notes) to GitHub (private). .bak_* backups deliberately not committed.
28. Optional: conda env clean-up step 2 (remove leftover CUDA 12.1 libraries, ~2.5 GB).
- 2026-12-07 22:39 IST (user: "run the analysis jobs first and then queue the s2 job behind it"): cancelled S2 10989 (Qwen2.5-14B S2 done, Llama in progress; finished units are kept and skipped on rerun) and analyze 10995/10999. NEW: job 11002 = analyze for all 5 sorted models (Llama, Qwen2.5-14B, OLMo-3, Gemma-4, Qwen3-8B); job 11003 = S2 chain (same 6 models), afterany:11002.
- 2026-12-07 (user: "go with a"): Qwen3.5-9B gets the FULL trace sort (360 sample + 40 retest + all 4,599 screen hits), same as other models.
