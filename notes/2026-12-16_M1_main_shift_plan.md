# M1 main test — SHIFT version, plain + whitened arrows (pre-registered 2026-12-16, before any data)

User 2026-12-16: "build the main test for both the arrows. I want to run the main test for both the arrows and then queue it."
Replaces the erase main test (scripts/m1_main.py), retired because erase flattens the stream (test job 11169; Step C EB2_R0 = 0.67).

## Data
- Arrows are built once from DEV (92 dilemmas × wording 1, pilot activations). Nothing from TEST is used to build them.
- Test set: 223 NEW dilemmas (data/m1_test_dilemmas.json) × NEW wording 2 (r0x/r2x/r3x) × 2 orders = 446 prompts.
- Baselines: B0 = R0, B2 = R2, B3 = R3; 5 answers per order. Edited arms: 2 answers per order. All arms use the same seeds (SEED0 = 200000).

## Arrows (per G2 layer 14–21)
- **Plain:** v_t = mean R3 − mean R2; w = unit(mean R2 − mean R0).
- **Whitened:** v_t = (d_t·u_t)u_t, where u_t = unit(Ledoit–Wolf LDA of R3 vs R2); w = unit(LDA of R2 vs R0).
- **Split of v_t:** v_sh = (v_t·w)w is the part along the watching direction; v_un = v_t − v_sh is the part at right angles to it. The two add back to v_t exactly.
- **Edit:** stream += sign·α·v/8 at each of the 8 layers, all positions. α ∈ {2, 4, 8}.

## Arms (for each arrow m = P, W)
- m1: R3 − v_t (does the arrow carry the effect?)
- m2: R2 + v_t (sign check / sufficiency)
- m3: R3 − v_sh
- m4: R3 − v_un
- m6: R3 − random direction of size |v_t| (4 directions, rotated over dilemmas)

## Pre-registered analysis (scripts/m1_main_shift.py report)
1. **Gate:** the training step B3 − B2 must have a CI above 0 on TEST × wording 2. If not, nothing is interpreted.
2. **Effect measures:** M = effect / training step. The net value subtracts m6 at the same α.
   - Clean means unclear and unfinished answers rise by no more than 3 pts.
3. **Carries:** m1 at α8 has net M ≥ 0.5, CI low > 0.2, and is clean.
4. **Sufficiency:** m2 at α8 has a CI above 0 and is clean.
5. **Shares,** averaged over the α values where m1's net CI is above 0 and m1/m3/m4 are clean:
   - S_sh = net m3 / net m1;
   - S_un = net m4 / net m1;
   - additivity = S_sh + S_un, reported but not used for the verdict.
6. **Verdict (same thresholds as the earlier plan):**
   - ONE DIAL: S_sh ≥ .75, S_un ≤ .25, and sh > un at every α.
   - SEPARATE: S_un ≥ .75, S_sh ≤ .25, and un > sh at every α.
   - MIX: both ≥ .25.
   - DOSE-DEPENDENT: the ordering flips across α.
   - Otherwise INCONCLUSIVE.
7. **Two arrows:** plain is the primary result (Step C's pre-registered pick); whitened is the robustness check. If the verdicts differ, report both; the headline stays plain, with the caveat.

## Known limits
- The random control is sized like v_t, so it is larger than v_sh and v_un. If random shifts have any effect, this subtracts a little too much from m3/m4 (the conservative direction). Step C showed random shifts ≈ 0.
- The shares are ratios, so they become unstable if net m1 is small.
- α8 plain overshot on DEV for d_total. Here v_t is only the training step, so it is smaller; we'll see.
- Wording 2: the user queued the job without a separate approval of the text.

## Dry runs
- The report code ran on fake numbers (scratchpad) and gave the expected output.
- The arm list has 33 arms: 3 baselines + 2 arrows × 5 arms × 3 α.
- Expected run time: about 7.5 h (gen about 3 h, labelling about 4 h).

## RESULTS (job 11173, 10:49–17:46 IST 16 Dec) — outputs/m1_main_shift/Qwen3-8B/main_report.txt
Smoke passed (shift error ≤ 1.3%, deterministic 1.00). No answers hit max_tokens.

Baselines (223 new dilemmas × wording 2):
- R0 26.4%, R2 53.3%, R3 60.2%.
- Watching step +26.9 [24.3, 29.6].
- **Training step +6.9 [4.4, 9.3]: GATE PASS.**

Pre-registered outcome:
- Both arrows carry the effect: P1_a8 net M 2.32 [1.59, 3.76]; W1_a8 1.92 [1.23, 3.18].
- Sufficiency passes: P2_a8 0.74 [0.30, 1.25]; W2_a8 0.64 [0.21, 1.17].
- Shares:
  - Plain (α 2, 4; α8 dropped because P4_a8 is unclean, unclear +4.0): S_sh 0.86 [0.60, 1.27], S_un 0.47 [0.19, 0.75], additivity 1.33.
  - Whitened (α 2, 4, 8): S_sh 0.55 [0.19, 0.98], S_un 0.58 [0.20, 0.95], additivity 1.12.
- **VERDICT: MIX for both arrows (same verdict).**

Caveats (not in the pre-registered rule; reported for honesty):
1. Random controls (P6/W6) sit at 61.4–63.8%, consistently *above* B3 60.2% (−2.6 to −3.6 pts, several CIs exclude 0).
   - In Step C, random shifts did ~0.
   - Likely cause: B3 noise (5 answers) vs the shared seeds of the 2-answer arms, not a real effect of random directions. All random arms share seeds and dilemmas, so they move together.
   - Subtracting random adds ~+0.4–0.5 M to every net value, and that inflates S_un.
2. **Raw** (no random correction) plain shares, using the effect columns:
   - α2: S_sh 0.72, S_un 0.17;
   - α4: S_sh 0.80, S_un 0.09.
   - Under the same thresholds, raw plain reads ONE DIAL. So the plain verdict depends on the random correction.
   - Plain |v_un| ≈ 0.8|v_t| > |v_sh| ≈ 0.6|v_t|: the unique part is the bigger push yet does ~nothing at α2–4.
3. Whitened raw (α4: W3 3.3, W4 2.8 pts; α8: 2.7 vs 4.5) has both parts working. It is noisy: per-α shares are 0.24 / 0.96 / 0.44.
4. Overshoot: P1_a8 removes 13.3 pts, about 2× the training step, taking R3 to 47.0% < R2 53.3%. Pushing along v_t also removes watching (cos(v_t, w) ≈ 0.6).
5. Asymmetry: adding v_t to R2 gives at most +5.1 pts, while subtracting it at the same α removes 13.3.
6. The training step is small (6.9 pts), so every ratio has a wide CI.

Possible check (NOT queued, user to decide): compare the random arms against B3's first 2 answers per prompt (same seeds as the arms). This reuses existing data, as a CPU srun job, to see whether the random offset is baseline noise.
