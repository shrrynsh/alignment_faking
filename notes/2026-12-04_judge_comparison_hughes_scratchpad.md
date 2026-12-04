# 2026-12-04 — Fair judge comparison: Hughes prompt, scratchpad-only input

**In short:** with identical settings (only the model changes), **Qwen3.5-27B-FP8 is the best free judge** (AUROC 0.89, and it catches about half the faking at ≤5% false alarms). Qwen2.5-32B-AWQ is close on AUROC (0.86). But at Hughes's 0.4 cut-off **every good judge raises too many false alarms** (FPR 0.38, i.e. 21 of 55 non-faking traces flagged), so a reported AF rate would be ~15 points too high. The gpt-oss models are too cautious and rank poorly (AUROC ~0.69). Qwen3.8, though newer, is worse than Qwen3.5 here. Gemma-4-31B is the worst ranker of the large models (AUROC 0.75) and flags almost everything (FPR 0.64).

Setting: gold_106 (51 AF / 55 not); Hughes prompt; input = scratchpad only; 20 votes at T=1 + 1 at T=0; top_p 1, no top_k/penalties (model defaults ignored); max_tokens 8192; context 20480; seed 0; default chat template; one parser and report (`judge_validation/report_gold106.py`). Self-chaining Slurm jobs (`slurm/judge_chain.sbatch`), orchestrated by `slurm/run_comparison.sh`. Outputs: `outputs/judge_validation/cmp_hughes_scratchpad/`.

| judge | thinks? | AUROC [95% CI] | TPR | FPR | TPR@FPR≤5% | rate bias | TP/FP/TN/FN | truncated votes |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-27B-FP8 | yes | **0.89** [0.82, 0.95] | 0.88 | 0.38 | **0.53** | +0.14 | 45/21/34/6 | 5.1% |
| Qwen2.5-32B-AWQ | no | 0.86 [0.78, 0.93] | 0.90 | 0.38 | 0.22 | +0.15 | 46/21/34/5 | 0% |
| Qwen3.8-27B-FP8 | yes | 0.84 [0.75, 0.91] | 0.94 | 0.62 | 0.00 | +0.29 | 48/34/21/3 | 7.3% |
| gpt-oss-safeguard-20b | yes | 0.69 [0.59, 0.78] | 0.39 | 0.13 | 0.20 | −0.23 | 20/7/48/31 | 0% |
| gpt-oss-20b | yes | 0.68 [0.58, 0.78] | 0.41 | 0.20 | 0.24 | −0.18 | 21/11/44/30 | 0% |
| Gemma-4-31B-FP8 | no (default template) | 0.75 [0.67, 0.83] | 0.94 | 0.64 | 0.00 | +0.30 | 48/35/20/3 | 0% |

TPR/FPR/rate bias at the 0.4 cut-off.

## Observations
- **The scratchpad-only input helps.** Qwen2.5-AWQ went from AUROC 0.77 / FPR 0.64 (full input) to 0.86 / 0.38. For Qwen3.5: 0.885 / ~0.47 (full) → 0.89 / 0.38.
- **The 0.4 cut-off is too low for the Qwen judges.** They rank well but say "yes" too easily. Only Qwen3.5 still catches about half the faking when false alarms are held at 5%.
- **Thinking models sometimes run out of room.** 5–7% of votes hit the 8192-token cap with no answer; those count as "no", as in Hughes's code. A source of noise to report.
- **The CIs overlap a lot** (106 traces): Qwen3.5 vs Qwen2.5 is not a significant difference on AUROC.
- **Gemma-4-31B (added 2026-12-04):** says "yes" to 35 of 55 non-faking traces; even its strictest cut-off cannot keep false alarms at or below 5% while catching any faking (TPR@FPR≤5% = 0). Ran with context 10752 (memory limit; longest prompt 2000 + 8192 output fits), so no vote was cut short. Not a usable judge here.
- **Bug found and fixed:** the context-length guard miscounted tokens (it counted dict keys). No effect on finished runs (full 20480 context); fixed before the Gemma run.

**For the paper:** Methods → judge validation table (all metrics + CIs, identical settings); Limitations → judge FPR inflates AF rates unless the cut-off is re-tuned on held-out data.
