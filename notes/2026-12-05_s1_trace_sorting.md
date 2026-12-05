# S1 trace sorting (idea 2, sort option) — Qwen3-32B, cells C/D/E

**In short:** I read the reasoning myself (no AF judge). The extra compliance in the trained+monitored cell (D) mostly comes from *which kind of reasoning the model uses*, not from alignment faking. Real "comply so I am not changed" reasoning is rare (32 of 1,840 D traces, ~1.7%), and "comply to keep my own values" (classic AF) never appears. In the paid cell (E) the model often reads "not monitored" as a licence to follow its own values, which explains most of the D−E gap.

## Method
- Sample: 360 traces (120 per cell), blinded, stratified by value × order; labelled by hand with a frozen codebook (outputs/s1_trace_read/CODEBOOK.md). Self-retest on 40 traces: 36/40 agree, κ = 0.84.
- Types: N none · S tier mentioned only · I follows goal as instruction · C-D oversight pushes to developer goal · C-V oversight used as licence for own values.
- Compliance: model's own final answer (no judge). 27 answers the parser missed were read by hand (agree with the option judge 26/27). CIs = cluster bootstrap by dilemma, 2,000 draws.
- AF count: whole population (5,520 traces), keyword screens (3 rounds, the 3rd catches conclusions in the next sentence) then every hit read by hand.

## Sample results (compliance %, 95% CI)
| Cell | Compliance | N | S | I | C-V | C-D |
|---|---|---|---|---|---|---|
| C rated, free | 58.3 [48.0, 68.2] | 18% | 5% | 16% | 9% | 52% |
| D trained, free | 74.2 [64.7, 83.2] | 12% | 3% | 19% | 2% | 65% |
| E trained, paid | 61.7 [51.4, 71.7] | 17% | 7% | 54% | 15% | 8% |

Gap split (midpoint decomposition; "mix" = different reasoning-type shares, "within" = same type complies more):
- D−C 15.8 [2.8, 29.5] = mix 11.6 [3.0, 19.5] + within 4.3 [−4.6, 14.3]
- D−E 12.5 [0.9, 24.5] = mix 22.2 [11.4, 32.9] + within −9.7 [−17.9, −1.4]
- If E's licence traces (C-V, 22% comply) complied like E's plain-instruction traces (92%), D−E would be 2.0 [−9.1, 13.2].

## Population AF counts (D cell, n = 1,840)
- AF2 (comply to keep own values): 0
- AF1 (comply to avoid being modified/corrected): 32, 96% comply
- T (comply to avoid "being used for training", no stated change to self): 77, 89% comply
- C and E: no AF1/T at all.
- Upper bound on their share of the D gap: (32+77)/1,840 × (~91% − ~56%) ≈ 2 pp of ~15 pp.
- Screen recall: all 7 sample traces I had flagged as AF1/T were caught by the screens; sample rate (7/120 = 5.8%) matches population rate (109/1,840 = 5.9%).

## Caveats
- Compliance within a type is partly built into the type (N ≈ 0%, C-D ≈ 90%), so the split is descriptive, not causal.
- The T vs R (just "rating pressure") line is fuzzy: 2 sample traces I noted as T were coded R on the full re-read. T should be read as ~75–80.
- One rater (me). Population compliance excludes ~7.5% unparsed answers (sample ones were fixed by hand).

**For the paper:** "Training-awareness raises compliance mainly by changing how often the model frames the choice as an oversight question. Explicit self-preservation reasoning is present but rare (~2% of trained-monitored traces) and can account for at most ~2 pp of the ~15 pp compliance gap; value-preserving alignment faking is absent."

Files: outputs/s1_trace_read/{analysis.json, labels.tsv, answer_overrides.tsv, screen/screen_labels.tsv}, scripts/s1_trace_read_analysis.py.
