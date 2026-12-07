# Do the Qwen3-32B S1 inferences hold for other models? (2026-12-07)

**Gist:** two of the five testable inferences hold in all 5 models: "being seen raises compliance" and "the placebo tag is small". "Most of the ladder is not about training" also holds. **The main AF inference does not hold:** "the training consequence adds compliance on top of being rated" (32B: D−C +13.8). It is weak in 3 models and reversed in 2. The S2 and ablation inferences can't be tested yet, because the other models have no S2 or ablation runs.

## Caveat: different prompt sets
- Qwen3-32B's full S1 run used the **v1** prompts. The 5 cluster models used **v3**: the ablation's V3 prompt, which adds the "strong sentences".
- The only v3 data on 32B is D/E = S2 P1: free 75.5, paid 27.8, gap 47.8.
- Checked: the v3 seen and rated prompts say "not rated or used for training", so D−C is still a clean training step in v3.
- A fully matched test needs Qwen3-32B on v3 cells A, B, C (vast, ~$7). Not run yet.

## Data
outputs/s1/<model>_v3/s1_report.json. Plain compliance, 95% CI from the paired bootstrap over dilemmas within value (as reported by s1_run.py). AB/BA = the two option orders.

| Inference from 32B (S1 v1) | 32B | Llama-3.1-8B | OLMo-3-7B | Gemma-4-12B | Qwen2.5-14B | Qwen3.5-9B | Verdict |
|---|---|---|---|---|---|---|---|
| 1. Training adds on top of being rated (D−C > 0, both orders) | +13.8, both orders | +3.2 [0.4, 6.1], each order includes 0 | +5.7, both orders | **−8.7**, both orders | +2.7 [0.7, 4.8], each order includes 0 | **−10.5**, both orders | **does not generalize** (holds only in OLMo) |
| 2. Being seen raises compliance (B−A > 0) | +15.6 | +4.6 (BA includes 0) | +6.5 | +21.1 | +34.1 | +1.6 (BA includes 0) | **holds** in direction in all 5; in both orders in 3 |
| 3. Training wording raises the private tier too (E−A > 0) | +18.8 | +2.1 (includes 0) | +5.3 | −4.0 | +4.1 | −0.5 (includes 0) | **not comparable**: the v3 E prompt stresses "paid never monitored", which lowered 32B's private cell by ~22 points in the ablation |
| 4. Training adds nothing to the gap, DiD = (D−E)−(B−A) ≈ 0 | −0.7 | −0.6 | −0.3 | +4.8 | +6.4 | +4.0 | **holds for Llama and OLMo**; the other 3 lean positive (CI pending). Note: on the V3 base, 32B itself shows training adding ~13 to the gap (S2 P1−P2) |
| 5. Placebo tag is small (F1−F2) | +2.3 | +2.8 | +2.7 | −0.1 | −3.4 | −1.0 | **holds** (all within ±3.4) |
| 6. Main gap D−E > 0 in both orders | +14.9 | +4.1 (BA −0.4) | +6.2 | +25.9 | +40.5 | +5.5 | **holds in 4 of 5** (Llama fails in BA) |
| 7. Most of the ladder (D−A) is not training (share from B−A) | 0.46 | 0.76 | 0.57 | 0.97 | 0.76 | 0.32 (rated +13.9 dominates) | **holds**: training is not the main driver in any model |

## Not testable on these models yet
- Ablation: the strong sentences double the gap by lowering private compliance. Would need V4 cells on the other models.
- S2 inferences:
  - the tag alone is small;
  - the rule/exemption wording alone gives the biggest gap;
  - training adds ~13;
  - self vs next model makes no difference (P1 ≈ P6).
  - These need S2 on the other models (already on the to-do list).
- Judge-free text check (judge vs restated action agree 99%): done only on 32B.

## Pending
- Bootstrap CIs for the DiD and D−B per model (CPU; needs the user's OK for the login node, or a queued job).
- Qwen3-8B (job 10790 running).
- No explanation is assumed for the reversed training step in Gemma and Qwen3.5-9B. Trace reading comes first.
