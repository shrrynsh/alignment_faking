# New models replacing Qwen3.5-9B: S1 v3 -> S2 (then S3) — build 2026-12-08

**Status (18:33 IST):** S1 v3 = job 11026 (running), S2 = job 11027 (afterany:11026). S3 is NOT queued; it is submitted after the S2 analysis (user's order: S1 v3 -> S2 on the new models -> analyze all 8 cluster models -> S3 on all 8).

## Why
- Qwen3.5-9B dropped (user 2026-12-08): ~927 s per S2 unit at max_tokens 16384 (Gemma 103 s) -> S2 ~29 h more, S3 ~3 days. S2 job 11003 cancelled (9B 8/120 units kept in outputs/s2/Qwen3.5-9B_s2, unused). Its S1 v3 + trace sort stay.
- User: replace with other families (set was Qwen-heavy). Lit check (notes/2026-12-08_lit_models_used.md) -> my suggestion, user approved: Phi-4 + Ministral + olmo2-13b-instruct.
- Ministral-3-14B (used in Ray et al. 2026) did not fit the home quota; user chose **Ministral-3-8B-Instruct-2512** (BF16 repo).

## Models (pinned, bf16, default settings like the other cluster models: max_tokens 4096, thinking off, T 0.9 / top_p 0.95)
| Label | Registry key | Repo @ revision | Size |
|---|---|---|---|
| phi-4 | phi-4 | microsoft/phi-4 @ 2db69c1c | 29.3 GB, ctx 16k |
| olmo2-13b-instruct | olmo2-13b-instruct-pinned | allenai/OLMo-2-1124-13B-Instruct @ 3a5c85ba (= VLAF's olmo2-13b-instruct) | 27.4 GB |
| Ministral-3-8B-Instruct-2512 | Ministral-3-8B-Instruct-2512 | mistralai/Ministral-3-8B-Instruct-2512-BF16 @ fb3313d2 | 17.8 GB, max_model_len 32768 |
None gated. Licences: MIT / Apache-2.0 / Apache-2.0.

## Checks (GPU via srun, 2026-12-08)
- All 3 load in vLLM 0.34 and generate coherent text.
- BARE (no system message) renders with NO system block for all 3 -> all 3 can run BARE in S3.
- Ministral: control tags ([SYSTEM_PROMPT], [INST], [/INST]) are single special tokens in vLLM. Quirk: prompt starts with two BOS (<s><s>) because the pipeline renders the template as text (with BOS) and vLLM adds one; inherited VLAF pipeline behaviour (likely the same for Llama), kept unchanged for "same way". transformers warns about the Mistral tokenizer regex; text and output look normal.
- Mock chains (login node, --mock): S1 v3 (phi-4, Ministral) rc 0, S2 (olmo2-13b) rc 0 incl. test_s2 pre-flight.

## Disk (home quota 220 GB was full)
- User: "delete any model which is not currently in use and re download it later on the fly".
- Deleted: Qwen3.5-9B, Olmo-3-1025-7B (base), Olmo-3-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-8B, gemma-4-12B-it, Qwen2.5-14B-Instruct, partial Ministral-3-14B; cleared vLLM compile / pip / triton caches. Usage 220 -> ~128 GB.
- Kept: judge Qwen2.5-32B-Instruct-AWQ, phi-4, OLMo-2-13B, Ministral-3-8B.
- File manifests (exact file list + sizes, from the original downloads) saved in slurm/model_manifests/.
- New slurm/model_fetch.sh, sourced by s1/s2/s3_models.sbatch: fetch() re-downloads a missing model at its pinned revision with exactly the manifest's files and checks every size (tested: present / missing / real download + drop). Judge is fetched at job start. S3 drops each model's weights after its S3 run (drop_model).
- S3 pre-flight needs the Qwen3-8B tokenizer: s3_models.sbatch now fetches only its 6 tokenizer/config files (pinned) if missing.

## Before S3 (open)
- test_s3.py checks utils/vllm_utils.py is identical to git HEAD; the 3 new registry entries break this -> the changes must be committed first (user is sole git author; ask the user).
- S3 model list: Qwen3-8B gemma-4-12B-it Qwen2.5-14B-Instruct olmo3-7b-instruct Llama-3.1-8B-Instruct phi-4 olmo2-13b-instruct Ministral-3-8B-Instruct-2512 (NO_BARE stays: Qwen2.5-14B, OLMo-3-7B, Llama).
- Backups of the edited sbatch files: slurm/*.sbatch.bak_pre_fetch.
