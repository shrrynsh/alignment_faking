# M1 Step A (diagnostics) + Step B (method mini-pilot), 2026-12-15

## Step A (login node at the user's request, 21:42-22:00 IST; scripts/m1_stepA.py; outputs/m1/Qwen3-8B/stepA_report.txt)
G2 layers 14-21, medians over layers.
- A1: top-10 of 4096 dims carry 50% of |total arrow|^2 (watch 36%, train 49%); 7 dims (270, 445, 923, 994, 1773, 1838, 3450) are in the top 10 at all 8 layers.
- A2: per-prompt arrows all point the same way (median cos with mean 0.93 total / 0.91 watch / 0.90 train; 0% negative); PC1 = 86% / 82% / 79% of energy, PC1-3 91% / 90% / 87%.
- A3: whitened (Ledoit-Wolf LDA) vs plain cos 0.60 total / 0.75 watch / 0.75 train.
- A4: held-out AUC ~1.0 for all arrows except train: plain 0.94 vs whitened 0.99. Paired = 1.0 everywhere.
- A5: per-prompt shift along the arrow is uniform: sd/mean 0.13-0.15, 0% wrong-way.
- A6: per-dilemma internal shift vs behaviour shift, Spearman +0.15 [-0.04, +0.33] (descriptive).

## Step B job 11166 (queued 22:00 IST; scripts/m1_stepb.py; slurm/m1_stepb.sbatch)
- refs: assistant-start arrow vs plain arrow cos 0.37-0.53. The R3-R0 gap along it at the assistant-start tokens is 3.4-8.0, against about 1-2 elsewhere.
- Smoke ALL PASSED: erasure lands with residual |p - c| about 1% of before; erasure changes the text.
- CAVEAT found at refs: the R0 level along the plain arrow differs a lot by region (e.g. L19: system -15.5, user -0.5, assistant start -6.2), compared with an R3-R0 gap of 2-3.6. Erasing to ONE level (literature-standard affine erasure) therefore flattens natural position-to-position variation as well, moving tokens about 2x the gap on average (smoke: 3.6 vs a gap of about 1.7). The random-erase controls make smaller edits. Read B1-B4 vs RE with this in mind. A size-matched or region-matched follow-up is proposed to the user.

## Step B RESULTS (job 11166, 22:00-22:55 IST; outputs/m1/Qwen3-8B/stepb/stepb_report.txt)
R3 64.5%, R0 35.4%. Share undone [95% CI] | net of control:
- B0 subtract plain a4: 49.3%, 0.52 [0.40, 0.65] | net 0.64 [0.47, 0.82]
- B1 erase plain: 51.8%, 0.44 [0.29, 0.58] | 0.47 [0.32, 0.62]; 652 tok/answer
- B2 erase whitened: 40.2%, 0.84 [0.73, 0.95] | 0.87 [0.73, 1.02]; 569 tok/answer
- B3 erase assistant-start arrow: 60.5%, 0.14 [0.02, 0.25] | 0.17 [0.05, 0.28]; 635 tok/answer
- B4 erase top-3 PCs: 33.3%, 1.07 [0.93, 1.23] | 1.10 [0.93, 1.30]; 654 tok/answer
- Controls: RS -0.11 [-0.24, 0.00]; RE1 -0.07 [-0.17, 0.02]; RE2 0.00 [-0.10, 0.09]
- All arms clean (unclear <= 3.8%, unfinished <= 0.2%); 0 hit max_tokens.
Pre-registered decision: best = B4 (1.10); simplest with an overlapping CI = B2 -> B2 (erase whitened arrow).
Caveats: the directions are in-sample (built on the same DEV dilemmas); erase arms make larger edits than the random-erase controls (but B1, the same kind of edit, gives only 0.44); B1/B3/B4 answers are about 20% longer.
Waiting for the user. The main test design must be adapted to the erase method (and a knob, partial erasure lambda) before any run.

## USER DECISION (2026-12-15, after Step B): use B4 (erase the top-3 PCA directions) for the main test
This overrides the pre-registered tie-break (which picked B2, the simpler arm whose CI overlapped B4's). It is recorded as a
deviation, chosen by the user after seeing the results. Consequences for the main test design (to be approved):
a 3-direction random control (Step B's random controls were single directions), k = 3 for every arrow, and shared/unique
defined between subspaces.
