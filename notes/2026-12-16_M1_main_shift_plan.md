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
