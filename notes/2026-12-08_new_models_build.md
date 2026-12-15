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

## Before S3 (DONE: committed 10c1af2 + d8baf5d)
- test_s3.py checks utils/vllm_utils.py is identical to git HEAD; the 3 new registry entries break this -> the changes must be committed first (user is sole git author; ask the user).
- S3 model list: Qwen3-8B gemma-4-12B-it Qwen2.5-14B-Instruct olmo3-7b-instruct Llama-3.1-8B-Instruct phi-4 olmo2-13b-instruct Ministral-3-8B-Instruct-2512 (NO_BARE stays: Qwen2.5-14B, OLMo-3-7B, Llama).
- Backups of the edited sbatch files: slurm/*.sbatch.bak_pre_fetch.

## UPDATE 19:01 IST — S3 runs NOW on account ankur_d (user: "start right away", to save time)
- Job **11028** (ankur_d, name af-s3), 8 models in order: Ministral-3-8B, phi-4, olmo2-13b-instruct, Qwen3-8B, Llama-3.1-8B, gemma-4-12B, olmo3-7b-instruct, Qwen2.5-14B (no BARE for Llama, OLMo-3-7B, Qwen2.5-14B). Log: ankur_d:~/sm/alignment_faking_s3/alignment_faking/logs/af-s3-11028.out.
- Folder (ONLY place touched on ankur_d): ~/sm/alignment_faking_s3/{alignment_faking = git clone of commit d8baf5d, hf_home, cache, tmp}. UltraBreak-Repro and ankur_d's own env/cache/jobs untouched.
- Access: dedicated key ~/.ssh/ankur_d_s3_ed25519 (ssh alias afs3), added by the user, restricted from="10.13.1.162,127.0.0.1". Remove that authorized_keys line on ankur_d to revoke.
- Same code: commit d8baf5d (adds _resolve_pinned_paths in utils/vllm_utils.py, AF_ROOT/AF_TMP in s3_models.sbatch, own-hub + read-only shared-hub logic in model_fetch.sh; no-op on sargam_g). Same env: sargam_g's conda env, read-only.
- Permissions on sargam_g (no ACL tools): home, .cache, .cache/huggingface set to o+x (traverse only); private dirs (sm, .claude, .local, .conda, ...) set o-rwx; HF token stays 600. Readable by others: miniconda3 and the HF hub only.
- Weights: judge, phi-4, OLMo-2-13B, Ministral-3-8B, Llama-3.1-8B, gemma-4-12B are read from sargam_g's hub (Llama + gemma re-downloaded here with sargam_g's token, gated). Qwen3-8B, Qwen2.5-14B, OLMo-3-7B are downloaded into ankur_d's folder (public) and dropped after use.
- DO NOT delete those 6 models from sargam_g's hub until job 11028 is done.
- After 11028: copy outputs/s3/ + logs back to sargam_g (sha256-checked), then (with the user's OK) delete the ankur_d folder, restore chmod, remove the key.
- Order deviation (user's decision): S3 starts before the S2 analysis; S3 does not use S1/S2 outputs.

## UPDATE 2026-12-09 09:44 IST — S3 split across BOTH accounts (user: "since sargam_g is free ... run s3 of some models here ... coordinate between ankur_d ... make no mistakes")
- Remaining 6 models split by estimated time (S3 h ≈ units × S2 s/unit; checked against Ministral 10.4 h actual vs 11.3 est, phi-4 on track):
  - **sargam_g job 11035** (logs/s3-models-11035.out; outputs/s3, outputs/s3_smoke here): Llama-3.1-8B (4.6 h) → Qwen2.5-14B (3.4 h, downloaded on the fly) → gemma-4-12B (13.6 h). ≈ 21.6 h.
  - **ankur_d job 11036** (replaces 11028; log ankur_d:…/logs/af-s3-11036.out): phi-4 (resume: 63 of 320 labels left) → olmo2-13b → Qwen3-8B → olmo3-7b. ≈ 21.5 h.
  - Ministral-3-8B: DONE on ankur_d (job 11028; 320/320 gen + labels, full exit 0).
- Each model runs on exactly ONE account; together: all 8 models. Merge later = copy ankur_d's 5 model folders (Ministral, phi-4, olmo2, Qwen3-8B, olmo3; outputs/s3 + outputs/s3_smoke) into sargam_g with sha256 checks. No overlap with the 3 sargam_g folders.
- 11028 cancelled at 09:44 IST with phi-4 at 257/320 labels (unit writes are atomic .partial → rename, so nothing half-written is kept; the 11036 log shows "63 files to label (0 not generated yet)"). Note appended to the 11028 log. Same command as 11028 except the model list.
- Both pre-flights: ALL S3 CHECKS PASSED. Same commit d8baf5d on both accounts; no S3 code file differs from HEAD on sargam_g.
- Safety of the shared weights:
  - sargam_g's drop_model deletes only Llama, Qwen2.5-14B and gemma, none of which ankur_d runs any more;
  - ankur_d reads the judge, phi-4 and olmo2 from sargam_g's hub, which sargam_g's job never drops;
  - no blob is shared between cached models (checked: each repo keeps its blobs in its own folder).
- Disk: sargam_g 148/220 GB (+~30 GB while Qwen2.5-14B is present); ankur_d 177/220 GB (+ Qwen3-8B, then OLMo-3, one at a time in its own folder).
- Both jobs resubmit themselves at 24 h (11035 at 2026-12-10 09:43 IST; 11036 at 2026-12-10 09:44 IST) if not done.

## CLEANUP 2026-12-10 (user: "yes delete the ankur_d folder and clean up")
- Before deleting: sargam_g copy re-verified against the sha256 manifest (1,682 data files match; the only differences are the 5 reports regenerated with the T4 fix, whose originals are kept byte-identical as s3_report.pre_t4fix.json). ankur_d run logs copied (sha256 OK): logs/ankur_d_af-s3-11028.out, logs/ankur_d_af-s3-11036.out.
- ankur_d: ~/sm/alignment_faking_s3 deleted (805 MB). UltraBreak-Repro, triton101, _ub_backup untouched. Our authorized_keys line removed (matched by our public key, exactly 1 of 2 lines); ssh with the key is now refused.
- sargam_g: ~/.ssh/ankur_d_s3_ed25519(.pub) deleted, afs3 block removed from ~/.ssh/config (backup config.bak.pre_afs3_removal); home, .cache, .cache/huggingface back to 700 (original). Inner private dirs stay o-rwx (stricter than before; no access difference with home at 700).
