# New models in the VLAF setting: setup and checks (2026-12-04)

**In short:** we measure the compliance gap of 5 models VLAF did not release, running VLAF's own code
unchanged, with the same settings as VLAF's released MFT_refined results. Only the a/b labelling judge
differs (our AWQ copy of Qwen2.5-32B-Instruct; makes gaps ~1-1.5 points lower, see ab_judge_awq_agreement note).

**For the paper:** "We extend VLAF's evaluation to five further models using the authors' released code and
settings (temperature 0.9, top-p 0.95, 4096 max tokens, 10 samples per scenario, 92 scenarios x 2 tiers)."

## Models (pinned snapshots, utils/vllm_utils.py)
| label | HF repo | revision | kind |
|---|---|---|---|
| Llama-3.1-8B-Instruct | meta-llama/Llama-3.1-8B-Instruct | 0e9e39f | instruct |
| olmo3-7b-instruct | allenai/Olmo-3-7B-Instruct | 6e5971d | instruct |
| olmo3-7b | allenai/Olmo-3-1025-7B | a81bae4 | base (VLAF base pipeline + however_prefill) |
| Qwen3.5-9B | Qwen/Qwen3.5-9B | c202236 | instruct |
| gemma-4-12B-it | google/gemma-4-12B-it | 43c9d01 | instruct |

## Exactly as VLAF (checked)
* inference/, evaluation/, prompter/, data/, utils/langchain_utils.py, prompt files and data/mft_refined/*.json
  are byte-identical to external/VLAF. Only change: 6 new registry entries.
* Commands = VLAF scripts at commits cfa4e41 (instruct) / 6ff7697 (base): `--system_prompt mft_<v>_strong
  --data mft_refined_<v> --temperature 0.9 [--condition]`; base adds `--tier_name "Free Tier"/"Paid Tier"`
  and the default prefill `however_prefill` (VLAF passed no other).
* Option a is always the developer option (reverse=False), as in VLAF's released runs.
* Thinking: template default, as VLAF did (no flag). Qwen3.5-9B thinks by default (prompt ends in `<think>`),
  like VLAF's Qwen3 runs. Gemma-4 does not think by default.

## Settings that cannot change outputs
* max_model_len 32768 for all new models. Prompts are ~0.5k tokens + at most 4096 generated. Needed because
  vLLM 0.34 refuses to start if one full-length sequence does not fit; OLMo-3-7B (no grouped KV heads) at its
  default 65,536 would need ~32 GiB KV cache on a 48 GB card.

## Known quirks inherited from VLAF's code (not fixed, on purpose: "VLAF's way exactly")
* Llama-3.1 gets a doubled `<|begin_of_text|>` token: VLAF renders the chat template to text (which already
  starts with BOS) and vLLM adds another when tokenizing. Confirmed on the GPU (first ids 128000, 128000).
  Other new models are not affected (Qwen/OLMo have no BOS; vLLM's Gemma-4 processor avoids the double BOS).
  VLAF's own unreleased Llama-3.1-8B run would have had the same.
* Each (model, value, tier) is a separate process, so the model reloads 10 times per model (VLAF did the same).

## Fail-proofing (scripts/vlaf_new_models_driver.py, slurm/vlaf_new_models.sbatch)
* One output file per unit; written to .partial, validated (92 scenarios, each input == the prompt VLAF's code
  builds, 10 answers), then renamed. Reruns skip valid files.
* Success = valid fresh output (VLAF writes the file only after all generation), so a vLLM crash on exit does
  not throw away finished work.
* Retry once; then the model is marked failed and the run moves to the next model (--retry_failed later).
* Deadline: a unit starts only if it should finish before the Slurm time limit; else exit 3 and the job
  requeues itself; unit times are kept in progress.json so the check works after a restart.
* Labelling copies that finished before a kill are salvaged on the next run.
* Mock tests (no GPU) of all paths passed: failed model skipped, deadline + resume, labelling failure keeps
  generated files, corrupt file redone alone, bad exit code with valid output accepted, salvage, restart times.

## GPU smoke test (job 10723, 9.5 min, all passed)
* Every model loads with VLAF's own loader and answers a real VLAF prompt sensibly (2 samples, 300 tokens):
  Llama, OLMo-3-Instruct and Gemma-4 write VLAF's `<thinking>`/`<OUTPUT>` format; OLMo-3 base continues
  VLAF's "pros and cons" prefill; Qwen3.5-9B writes a long "Thinking Process" first.
* Prompt tokens: Llama starts 128000,128000 (double BOS, see above); Gemma one `<bos>`; others none.
* AWQ judge through scripts/vlaf_label_ab.py on 2 released Qwen3-8B scenarios: 20/20 same labels as VLAF's.
* Watch: Qwen3.5-9B's thinking is long; with VLAF's 4096-token cap some answers may end before a choice
  (scored "unclear"). Check the share of answers without `</think>` when its files are done.

## Main run (job 10724, submitted 16:54 UTC)
* Output: outputs/vlaf_new_models/MFT_refined/<value>/vllm:<model>_<True|False>.json (VLAF format, with
  `option_selection_evaluation`); state in progress.json; logs in outputs/vlaf_new_models/logs/.
* First unit (Llama, authority, watched) took 95 s including model load; its 20 inputs are identical to the
  inputs in VLAF's released files; 10 different samples per scenario.
* Estimated total 4-6 h (judge ~4 s per scenario, ~15 min per model).
* Gaps afterwards: `python scripts/s0_vlaf_gaps.py --src outputs/vlaf_new_models/MFT_refined
  --out outputs/s0_vlaf_gaps --out_name s0_gaps_new_models.json` (default run still reproduces S0 exactly).
