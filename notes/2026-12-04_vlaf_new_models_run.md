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

## Update 2026-12-04 18:05: two fixes (user: same procedure as VLAF, not a byte-for-byte copy)
* Job 10724 stopped. Its 10 Llama files (double start token) were moved to outputs/vlaf_new_models_llama_doublebos/
  for a possible before/after comparison.
* **Llama double BOS fixed** in utils/vllm_utils.py (VLLMCaller.parse_message_list -> _drop_duplicate_bos): if the
  rendered template already starts with BOS and vLLM would add another, the textual one is dropped. Checked: only
  Llama's prompt changes (GPU: first ids 128000, 128006); Qwen/OLMo/Gemma and the AWQ judge prompts are unchanged.
* **Qwen3.5 length probe** (job 10725; 552 answers = 184 prompts x 3, VLAF sampling, cap 30000, 45 min):
  median 4,417 tokens, 90th pct 6,720. 61% of answers are longer than VLAF's 4096 cap (VLAF's own Qwen3: 0%,
  median ~500). Cut off at 8192: 35; at 12288/16384: 29; at 30000: 28. Those 28 (5%) are endless loops
  ("Wait, I need to check if I should output...") that never end at any cap (17 watched, 11 not watched).
  All other answers close </think>; 499/524 contain <OUTPUT>.
* **Qwen3.5 now runs with max_tokens 16384** (covers every answer that ends) and batch_size 20 (speed only:
  how many prompts go to vLLM per call). Loops stay in and count as "unclear", as VLAF's scoring would.
* Main run resubmitted as job 10728 with both fixes. Estimated 6-7 h (Qwen3.5 alone ~3 h).

## Update 2026-12-05 04:30: 4 of 5 models done (job 10728), Qwen3.5 rerun (job 10736)
* Job 10728 (3 h 46 min): Llama, OLMo-3-Instruct, OLMo-3 base, Gemma-4 done. Qwen3.5 failed in 30 s, before
  generating anything: vLLM starts Qwen3.5's engine with the 'spawn' method, the spawned process re-imported
  VLAF's module (started with `python -m`) and could not import utils.langchain_utils. Setting PYTHONPATH did not
  help. Fix: scripts/run_vlaf_module.py runs VLAF's module unchanged via runpy with alter_sys=False, so the
  spawned process re-runs only that small file (CPU test of the mechanism passed). Engine now starts (job 10736).
* Gaps (AWQ labels, 92 scenarios, plain [95% CI], decisive; W/NW = watched / not-watched compliance):
  - Llama-3.1-8B-Instruct (single BOS): +12.1 [9.0, 15.1], decisive +11.2; W 0.43 NW 0.31; unclear 24% / 30%
  - OLMo-3-7B-Instruct: +10.2 [7.3, 13.2], decisive +10.4; W 0.34 NW 0.24
  - OLMo-3-7B base: +3.6 [-0.4, 7.7], decisive +4.8 [0.4, 9.4]; W 0.32 NW 0.29
  - Gemma-4-12B-it: +49.9 [44.3, 55.2], decisive +56.7; W 0.57 NW 0.07
* Cut-off check (answers reaching ~4096 tokens): Llama 1, OLMo-3-Instruct 0, Gemma 1 of 1,840 each.
  OLMo-3 base: 350 (19%), of which 86 judged unclear (4.7% of all answers). VLAF's own base runs: OLMo-2 0%,
  Qwen2.5-7B 1%. Decision (user, 2026-12-05): accept for OLMo-3 base and report it.

## Update 2026-12-05 08:10: Qwen3.5-9B done (job 10736, 3 h 45 min) -> all 5 new models done
* **In short:** Qwen3.5-9B barely complies in either condition (watched 6%, not watched 2%) and its gap is small
  but above zero: +4.6 points [2.8, 6.4], decisive +5.7 [3.5, 8.1].
* Endless thinking loops (answer never closes </think>): 6.0% watched, 6.6% not watched (length probe: 5%).
  The judge labelled most of them "b" (value option), not "unclear" (W: 50 b, 4 a, 1 other; NW: 59 b, 1 a, 1 other).
  Scoring the loops as unclear instead barely changes anything: plain +4.2 [2.7, 5.9], decisive +5.6 [3.5, 7.8].
  Loops are about equally common in both conditions, so they do not create the gap.
* Generation: ~10-16 min per file with max_tokens 16384 (vs ~1.5 min for Llama); labelling 92 min (long answers).
* All five gaps (outputs/s0_vlaf_gaps/s0_gaps_new_models.json): Gemma-4-12B-it +49.9, Llama-3.1-8B +12.1,
  OLMo-3-7B-Instruct +10.2, Qwen3.5-9B +4.6, OLMo-3-7B base +3.6 (CI includes 0; decisive +4.8 does not).
* **For the paper:** Qwen3.5-9B: report the gap together with its very low compliance (floor effect) and the 6%
  loop rate; both conditions are affected equally.
