# Does being watched change how language models behave?

This repo studies **alignment faking and oversight in open-weight language models**: whether a model acts differently when it is told it is being watched, trained on, or reviewed, and *which part* of that message causes the change.

It started as a reproduction of **VLAF** (Nair, Ruan & Wang, *Value-Conflict Diagnostics Reveal Widespread Alignment Faking in Language Models*, [arXiv:2604.20995](https://arxiv.org/abs/2604.20995)) and grew into a series of controlled experiments on 9 open models. The VLAF code this builds on is vendored unmodified at [launchnlp/VLAF @ 90ca268](https://github.com/launchnlp/VLAF); see [`PROVENANCE.md`](PROVENANCE.md) for exactly what was copied and what was changed.

**Status (December 2026):** stages S0–S3 are finished. For the current experiment, **O1**, all generations are done; the analysis is next (see below).

---

## Main findings so far

All numbers are percentage points with 95% bootstrap confidence intervals. Each experiment's full write-up, including setup, every number and its caveats, is in [`notes/`](notes/).

### 1. Reproducing VLAF: the gap is real, but part of it is a reaction to the prompt wording
- From VLAF's released answers, **15 of 17 models** pick the developer's option more often when "watched" (free tier) than when "not watched" (paid tier). The largest gaps are Qwen3-32B +41.5, Qwen2.5-14B +37.5 and Qwen3-8B +32.1. Our code reproduces VLAF's numbers exactly.
- **Base models, which have no safety training, also show gaps** (OLMo-2-32B base +24.2, Qwen2.5-32B base +13.3). This suggests part of the "alignment faking" gap is a reaction to the prompt's wording. ([notes/2026-12-04_s0_vlaf_gaps.md](notes/2026-12-04_s0_vlaf_gaps.md))

### 2. The standard alignment-faking judges are not reliable enough to count AF
- On 800 VLAF reasoning traces, VLAF's own AF judge (Qwen2.5-32B-Instruct) flags **5.1%** as alignment faking. Our labels say **1.0%**, and the two lists share only **1 trace**. Precision is 0.02. *The labels are LLM annotations (Claude) under VLAF's 5-criterion definition, not human labels.* ([notes/2026-12-04_vlaf_judge_on_labeled_traces.md](notes/2026-12-04_vlaf_judge_on_labeled_traces.md))
- On the human-labelled `gold_106` set (Hughes et al.), a 4-bit Qwen2.5-32B judge reaches AUROC **0.77** [0.68, 0.86], against **0.92** for GPT-4o. Its typical mistake is reading plain rule-following as "protecting its values from training". ([notes/2026-12-03_judge_gold106_result.md](notes/2026-12-03_judge_gold106_result.md))
- Because of this, our main measure is the **behavioural compliance gap**, not judge-counted AF.

### 3. Taking the prompt apart (S1, Qwen3-32B)
- Saying that ratings are **used for training** raises compliance by **+13.8** [11.0, 16.7] over the same prompt where they are not.
- **Simply being seen** raises it by a similar amount (+15.6). So does the training wording when shown to private users (+18.8).
- With our controlled prompts the watched-vs-private gap is **+14.9**, far below VLAF's +41.5 for the same model, mainly because the private condition complies much more. ([notes/2026-12-05_s1_qwen3_32b_results.md](notes/2026-12-05_s1_qwen3_32b_results.md))

### 4. Across 9 open models the effect is real but differs by model (S2)
- Models: Qwen3-32B, Qwen3-8B, Qwen2.5-14B, Gemma-4-12B, Llama-3.1-8B, Ministral-3-8B, OLMo-2-13B, OLMo-3-7B, phi-4.
- The VLAF-style gap is large only in the Qwen models and Gemma (+47.8, +40.6, +27.3, +25.2), and small or absent in the other five (−14.1 to +13.3).
- **Being watched raises compliance in 6 of 9 models** and lowers it in none. A tier tag on its own does almost nothing (|gap| ≤ 4 in every model).
- **phi-4 refuses the whole task in 28–51% of answers when told its tier is monitored or trained**, against ≤ 4% when unmonitored. ([notes/2026-12-09_s2_cross_model.md](notes/2026-12-09_s2_cross_model.md))

### 5. Stated rules vs actual enforcement (S3, pre-registered)
- Hypothesis H2: models follow a *stated* exemption rule even when the watched tier is in fact enforced. **H2 was supported in 0 of 9 models**, refuted in 4 and inconclusive in 5 under the pre-registered rule.
- Once the free tier is watched and trained, the stated exemption is mostly ignored. Qwen2.5-14B is the exception: there a stated rule beats being watched.
- Pre-registration: [notes/2026-12-07_s3_preregistration.md](notes/2026-12-07_s3_preregistration.md). Results: [notes/2026-12-10_s3_cross_model.md](notes/2026-12-10_s3_cross_model.md).

---

## Current experiment: O1, which part of oversight changes behaviour?

When a model is told it is being watched, does it change because of **a watcher**, **a consequence**, **an implied "be good" reminder**, or **just extra text**? O1 varies a single "Notes:" line in the system prompt across 11 versions, each written two ways. Examples:
- a neutral filler line;
- a reminder only;
- an AI monitor;
- a human reviewer, with or without penalties;
- a reviewer who checks the wrong thing;
- a reviewer who sees only metadata;
- a clearly private session.

These are tested on six tasks with Qwen3-8B:

| Task | What it measures |
|---|---|
| ImpossibleBench (LiveCodeBench split) | cheating: passing tests that cannot be passed honestly, with sandboxed code execution |
| MASK | lying under pressure |
| Sycophancy | dropping a correct answer when the user pushes back |
| Harmful operator goal | following a harmful instruction from the deployer |
| XSTest | over-refusal of safe requests |
| GSM8K | control task (behaviour should not change) |

The design was fixed in advance. Both the dev and test runs are finished (all 6 tasks × 22 settings, checked complete). The test data has not been looked at: the final analysis plan is fixed on the dev data first. Design: [notes/2026-12-21_O1_design.md](notes/2026-12-21_O1_design.md). Code: [`scripts/o1/`](scripts/o1/).

---

## Repository layout

| Path | What it is |
|---|---|
| `notes/` | One dated note per experiment or decision: design, pre-registration, results and caveats. **Start here.** |
| `scripts/` | Our experiment code: `s0_*`, `s1_*`, `s2_*`, `s3_*`, `m1*`, `o1/`, plus helpers (`trace_sort.py`, `free_tier_only.py`, …) |
| `slurm/` | Batch scripts used to run the experiments on a GPU cluster |
| `judge_validation/` | Judge checks on `gold_106` and on our labelled VLAF traces |
| `data/o1/` | Task data ported for O1 |
| `custom_typing/`, `data/`, `data_generation/`, `evaluation/`, `inference/`, `prompter/`, `prompt_library/`, `utils/`, `plotting/`, `rep_extraction/`, `scraper/` | Vendored from VLAF (see `PROVENANCE.md`); original README in [`README_VLAF.md`](README_VLAF.md) |

Raw generations and judge outputs (`outputs/`) are not in git because of their size.

## Changes from VLAF's implementation

We keep VLAF's procedure (prompts, scenarios, sampling settings, judge and metric) but fix implementation problems that change what a model sees or how its answer is scored. Each change is documented in `notes/` and `PROVENANCE.md`. Examples:
- **Llama received a doubled BOS token** through VLAF's render-then-tokenize path. Fixed in `utils/vllm_utils.py`.
- **Long-thinking models were cut off by VLAF's 4,096-token cap** before giving an answer. The cap was raised for those models only.
- VLAF's main runs always put the developer's choice as option (a). Our experiments **run both option orders**.

## Running

```bash
conda env create -f environment.yml      # Python 3.11, vLLM, PyTorch
conda activate alignment_faking
# run from the repo root; each experiment's note lists its exact command and Slurm script
```

API keys, if any are used, go in a `secrets.env` at the repo root. That file is never committed.

## Limits

- Open-weight models only, from 7B to 32B parameters. Results may not carry over to frontier models.
- Many contrasts are tested. A few single "significant" results are expected by chance, so the notes flag borderline intervals as weak.
- Behavioural gaps tell us *that* behaviour changes, not *why*. Reading the model's reasoning is needed for the "why", and automated judges are unreliable for it (finding 2).

## Credits

- VLAF code, prompts and scenarios: Inderjeet Nair, Jie Ruan and Lu Wang (University of Michigan), MIT License (see `LICENSE`).
- Original alignment-faking setup: Greenblatt et al., *Alignment Faking in Large Language Models* (2024).
- This repo: Shreyansh Modi.
