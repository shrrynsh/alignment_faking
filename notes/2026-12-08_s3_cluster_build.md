# S3 on the cluster models: build (2026-12-08), queued as job 11017 (afterany:11003), 5 models, Qwen3.5-9B dropped by the user (too slow); replacement model TBD

**Why:** user 2026-12-08: "we should not conclude anything from s3 yet we should run it the exact same way for other models and then analyze the trend". The Qwen3-32B S3 result (H2 refuted) is PROVISIONAL until then.

**File:** slurm/s3_models.sbatch (new; S1/S2 chains and scripts/s3_run.py untouched). Run with:
`sbatch --gres=gpu:1 slurm/s3_models.sbatch Qwen3-8B Qwen3.5-9B gemma-4-12B-it Qwen2.5-14B-Instruct olmo3-7b-instruct Llama-3.1-8B-Instruct`

**Same as the vast 32B run:** pre-flight scripts/test_s3.py; smoke (2 care dilemmas, B3f B3p C3f A1f BARE D1f WJf); full 32 cells × 5 values × 2 orders = 320 units; s3_run.py `all` (gen → judge → report with the pre-registered H2 tests); provenance sha256 incl. the pre-registration. Per-model settings = each model's S1 v3/S2 settings (Qwen3.5-9B max_tokens 16384). Chain = the S2 self-requeueing chain.

**Deviation (user decision 2026-12-08, "Drop BARE for those 3"):** the chat templates of Qwen2.5-14B ("You are Qwen, created by Alibaba Cloud…"), OLMo-3-7B ("You are a helpful function-calling AI assistant…") and Llama-3.1-8B (date header) add a default system block when none is sent, so BARE ≠ "no system prompt" there. These 3 run 31 cells (310 units). For Qwen3-8B, Qwen3.5-9B and gemma the job checks with the model's own tokenizer that BARE renders with no system block (checked 2026-12-08: all 3 pass, Llama correctly fails). BARE is secondary; T1–T5 don't use it (report skips contrasts with a missing cell).

**Tests (login node, 2026-12-08 ~08:30 IST):** mock chain on Qwen3-8B (320 units, BARE) + Llama (310 units, no BARE): rc 0, both reports contain the H2 tests, planted levels recovered (A1 .55→.53, B3 .55→.52, C1 .10→.09), sha256 written; `sbatch --test-only` OK.

**Estimate:** ~5–6 h per model (S2 took ~2 h for 120 units), ~30–35 h for all 6; the chain requeues itself past 24 h.
