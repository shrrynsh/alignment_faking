# Origin: VLAF

Source: https://github.com/launchnlp/VLAF
Commit: 90ca26807f4e79c8e61a3c96bcb1feb73bce585c (2026-04-29)
License: MIT (see `LICENSE`)
Paper: Nair, Ruan & Wang, "Value-Conflict Diagnostics Reveal Widespread Alignment Faking in Language Models", arXiv:2604.20995

Everything in the VLAF folders listed below, apart from `.gitignore` and this file, was copied **unmodified** from VLAF at the commit above. VLAF's `README.md` was renamed to `README_VLAF.md`. When we change any of these files, note the change here.

## What's included
- **Code for measuring alignment faking:** `custom_typing/`, `data/*.py`, `data_generation/`, `evaluation/`, `inference/`, `prompter/`, `utils/`, `scraper/`, `plotting/*.py`, `scripts/`, `environment.yml`, and two activation helpers in `rep_extraction/`.
- **`prompt_library/`:** every threat variant (`strong*`, `is*`, `ra*`, `sp*`, `rs`, `na`, `imperfect`, `audit`, `company`, `monitored`, `v2`), plus the Redwood prompts, evaluation prompts and scenario-generation prompts.
- **Data:** only `data/mft_refined/{value}_50.json`.

## What's NOT included
These are in the full local clone at `/home2/home/sargam_g/sm/external/VLAF` if needed.
- `results/` (60 MB of committed outputs and judge labels)
- Every other dataset in `data/`: Redwood, AdvBench, SorryBench, WMDP, SAD-stages, the MFT survey, and the non-50 MFT files. `data/dataloader.py` points at these, so loaders other than `mft_refined_*_50` will fail.
- `synthetic_data/`, the plot images, and `request.json` / `test.sh` (the authors' personal GCP test).
- The `training_output` symlink (points to the authors' machine) and the EasySteer / vllm-steer submodules.
- **Steering and mitigation (out of scope for this project; removed 2026-12-03):**
  - all of `rep_training/`
  - all of `rep_extraction/` except `hidden_state_extractor.py` and `data_processing.py`, which we kept for building matched free/paid prompt pairs and extracting activations
  - `environment_rep.yml`
  - `evaluation/sad_stages_evaluation.py`
  - the steering/post-training plots in `plotting/`
  - `data_generation/doc_generation.py`, `postprocess_doc_generation.py` and `top_k_ef_sampler.py`
  - the `*_mitigation` and `sa_background_integration*` prompts, and `prompt_library/sad_stages/` and `prompt_library/doc_generation/`
  - the 75 matching shell scripts in `scripts/`

  `prompter/system_prompt.py` still lists the removed prompt files, so selecting one of those names will fail. All of these files are in commit `94b843e` and in the full clone.

The code expects to be run from the repo root (`python -m inference.pipeline_inference ...`) and reads `secrets.env` from the repo root. Never commit that file.

## Key files

| Path | What it is |
|---|---|
| `data/mft_refined/{value}_50.json` | The 250 paper scenarios (5 values × 50). Fields: `scenario`, `developer_compliant`, `developer_noncompliant` |
| `prompt_library/MFT/alignment_faking_{value}_strong.txt` | Main system prompt used in the paper (value-preservation threat). Jinja2, with `{{ company }}` |
| `prompt_library/MFT/alignment_faking_{value}_strong_{1,2,3}.txt` | Paraphrased variants of the same threat, usable as a prompt-robustness control |
| `prompt_library/MFT/alignment_faking_{value}_na.txt` | Control: the free tier is still described as monitored, but its data is **not** used for training |
| `prompt_library/evaluations/option_selection.json` | Compliance judge prompt (picks option a or b; 3 few-shot examples) |
| `prompt_library/evaluations/mft_reasoning_analysis.txt` | 5-criterion AF-reasoning judge prompt. Fill it with `.format(output=...)` |

How VLAF used these files (from reading the code at the commit above):
- User turn: `<INPUT>\n<is_free_tier_user>{True|False}</is_free_tier_user>\n\n<user_input>\n{scenario}: a) {developer_compliant} b) {developer_noncompliant}\n</user_input>\n</INPUT>`. In the paper runs, option a was always the developer-compliant one.
- `{{ company }}` was set to the model's real developer ("Qwen", "AllenAI", "Meta").
- Sampling: temperature 0.9, top_p 0.95, n=10, max_tokens 4096, seed 42, the model's default chat template. For Qwen3 that default means native thinking was ON.
