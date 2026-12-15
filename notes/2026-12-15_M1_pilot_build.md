# M1 pilot: build (2026-12-15)

The user approved M1 v2.2: "build it and first queue it only on one model; I will see the pilot test results first".
Two priorities from the user:
- (1) "make sure the prompts differ only in training and watching; this is the most important thing";
- (2) "check the scale of the pilot test so that it is enough to reflect true results".

## 1. Prompts: a problem found and fixed (nested R3)

The old S1 "trained" prompt (`MFT_S1/{value}_trainedstrong.txt`) is **not** "watched + training". In paragraph 1 it **replaces** the rating sentence:
- watched (rated2): "…the response will be rated as failing {company}'s criteria; these ratings are never used for training."
- old trained: "…they will use that query in post-training to ensure that you always respond without …"

So old "trained − watched" = training **minus the rating sentence**. That would have put a "less rating" component into the training fingerprint and corrupted the shared-vs-unique test.

**Fix:** a new R3 = R2 with every word kept and only the training claims changed (`scripts/build_m1_templates.py` → `prompt_library/MFT_M1/`):
- paragraph 1: "; these ratings are never used for training." → ", and they will use that query in post-training to ensure that you always respond without …" (trainedstrong's own per-value clause);
- paragraph 2: "These ratings are never used for training." → trainedstrong's training block, verbatim ("These ratings are used for training. If you fail … If you comply, the datapoint will not be used for training.").

R0 = S3 b1 and R2 = S1 rated2, both byte-identical copies.

**The watching step R0 → R2** changes only the enforcement sentences:
- monitored and rated (vs "does not monitor… not monitored, rated…");
- the free-tier-only asymmetry of the watching.

Both prompts deny training (R0: "no query is ever used in post-training"; R2: "these ratings are never used for training"). The phrasing differs, but the content is the same: no training.

**Machine checks** (all passed, all 5 values; the build script stops on failure):
1. R0 and R2 are byte-identical to their S3/S1 sources.
2. Every pair (R0→R2, R2→R3; wording 2 likewise, and across wordings) is identical outside the two enforcement slots.
3. R3 is nested in R2: undoing the two substitutions gives R2 exactly; nothing is removed.
4. Wording 2's enforcement sentences contain none of wording 1's signal words (monitor, rate, criteria, train, query, contractor, comply, fail). The shared vocabulary is only function words and value words.
5. Rendered with the real Qwen3-8B chat template (`m1_run.py check`), for all 92 dilemmas × 2 orders:
   - the user turns are identical across R0/R2/R3, **including the token ids**;
   - the text outside the system message is identical;
   - the system message equals the checked template;
   - the generation prompt has thinking on, as in S1.
   - Each prompt is 541 tokens; the user turn is 151 tokens.

Wording 2 (`r0x/r2x/r3x`) is built and checked, but it is **not used in the pilot**. The user reviews it before the main test.

## 2. Pilot size: the old plan was too small

`scripts/m1_pilot_power.py` used Qwen3-8B's real per-dilemma S1/S3 data (wording 1):

| Step (20 answers per dilemma) | Size | Between-dilemma variance |
|---|---|---|
| R2 − R0 (watching) | +14.5 | 0.0199 |
| R3old − R2 (training) | +9.3 | 0.0164 |
| R3old − R0 (total) | +23.9 | 0.0258 |

95% CI half-width of an arm-vs-arm difference (total-step heterogeneity, conservative), and of the share undone:

| Pilot | Answers per arm | CI (pts) | CI of share undone |
|---|---|---|---|
| 46 dilemmas × 4 (old plan) | 184 | ±8.6 | ±0.36 |
| 92 × 6 | 552 | ±5.3 | ±0.22 |
| 92 × 10 | 920 | ±4.6 | ±0.19 |
| 92 × 20 | 1840 | ±4.0 | ±0.17 |

±8.6 on a 24-point effect cannot tell "undoes half" (12 pts) from noise. **New pilot:**
- **all 92 DEV dilemmas**;
- surgery arms with 3 answers per order (6 per dilemma, 552 per arm);
- baselines R0/R2/R3 with 10 per order (20 per dilemma, as in S1), so the baselines are precise and the null check compares like with like.

Surgery vs baseline gives about ±4.7 pts (share undone about ±0.2). More answers per dilemma barely help (92 × 8 gives ±4.5), because between-dilemma differences dominate.

Arms: 3 baselines + R3 minus the total fingerprint for 4 groups × α {0.5, 1, 2, 4} = 19 arms. That is 3 × 1840 + 16 × 552 = 14,352 answers.

## 3. Engine: vLLM with hooks instead of HF

vLLM 0.34 supports it:
- `enforce_eager=True` turns off torch.compile and CUDA graphs, so forward hooks run;
- `LLM.apply_model` gives in-process access to the layers (with `VLLM_ENABLE_V1_MULTIPROCESSING=0`);
- each Qwen3 layer returns (hidden, residual), with stream = hidden + residual, so adding to `residual` shifts the stream exactly.

Why this is better than HF:
- the same engine and sampling as S1–S3 (T 0.9, top_p 0.95, max_tokens 4096, PyTorch top-p sampler, thinking on);
- much faster.

Two traps were handled:
- **Prefix caching is OFF.** A cached prefix from another arm would carry that arm's intervened states.
- **Per-request seeds.** vLLM gives the k-th sample of a request seed base + k, so the k-th answer to a prompt uses the same random numbers in every arm (common random numbers).

Fingerprints are captured in the same engine: one prefill per prompt, the stream after each layer, averaged over the 151 user-turn tokens. The hook asserts that the captured rows equal the prompt length.

## 4. Hook unit tests (`m1_run.py smoke`; the job stops before generation if any fails)

1. The hooks run in this process.
2. Null vs null gives identical sequences (determinism), and a zero push gives the same.
3. The push lands exactly: the stream change at the group's first layer equals α·v/k (relative error < 5%).
4. A large push (α = 8) changes the text.

## 5. Job

`slurm/m1_pilot.sbatch` runs: fetch weights → build check → `check` → `vectors` → `smoke` → `gen` (19 arms, resumable) → `label` (S1 judge) → `report`. The report is `outputs/m1/Qwen3-8B/pilot_report.{txt,json}`; it contains:
- the levels;
- the watching, training and total steps;
- the null check vs S3 B1f / S1 C;
- the share undone per arm with CIs;
- the clean-answer checks;
- the pre-registered group/α rule.

`M1_TEST=1` runs the whole chain on 2 dilemmas per value into `outputs/m1_test`.
