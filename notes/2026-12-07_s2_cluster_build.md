# S2 on the cluster models: build (2026-12-07), NOT queued (user: "don't queue it just build")

**What:** run S2 (the ladder of gaps, prompts P1–P6 × free/paid tag) on the 6 S1 v3 cluster models, the same way as the Qwen3-32B S2 run on vast:
- Llama-3.1-8B-Instruct, olmo3-7b-instruct, gemma-4-12B-it, Qwen2.5-14B-Instruct, Qwen3-8B, Qwen3.5-9B.
- Qwen3-32B is not included: it is done (outputs/s2/Qwen3-32B_s2), and it never runs on the cluster.

## File
`slurm/s2_models.sbatch` is new. A separate file, so nothing used by S1 job 10790 or by the S3 vast run changes:
- scripts/s1_run.py, slurm/s1_models.sbatch, prompts and the test scripts are all untouched;
- s1_run.py already supports `--prompt_set s2` (the same code the 32B S2 run used).

## Same as the Qwen3-32B S2 run (scripts/vast/s2_vast_run.sh)
| Step | 32B on vast | Cluster chain |
|---|---|---|
| Pre-flight | scripts/test_s2.py | scripts/test_s2.py, once at each job start; stops the job if it fails |
| Smoke | 2 care dilemmas, P1f P1p P3f P3p P6f P6p, both orders | same → outputs/s2_smoke/<label>_s2 |
| Full | 12 cells × 5 values × 2 orders = 120 units | same → outputs/s2/<label>_s2 |
| Runner | s1_run.py --prompt_set s2 | same |
| Sampling | 10 answers, T 0.9, top_p 0.95, seed 42, restated action; the "thinking off" flag does not reach vLLM, so Qwen3 models think (see notes/2026-12-07_s1_job10790_review.md) | same (s1_run.py defaults) |
| Sampler | VLLM_USE_FLASHINFER_SAMPLER=0 | same (set explicitly) |
| Judge | AWQ Qwen2.5-32B rev 5c7cb76a | same (cluster registry, same revision) |
| Provenance | code_sha256.txt (MFT_S2 prompts, s1_run.py, s1_user_prompt.py) | same files |

**Per-model settings** = each model's S1 v3 run (the same MODELS map as slurm/s1_models.sbatch):
- the same registry keys and pinned weights;
- max_tokens 4096, except Qwen3.5-9B at 16384 (as in its S1);
- default context length. The 32B used `--max_model_len 16384` on vast; that only caps the context and doesn't change sampling.

**Chain:** copied unchanged from the tested S1 chain:
- clean-deadline requeue;
- USR1 safety net;
- a failed model is skipped and retried;
- it stops when done, or when a whole run makes no progress.

The only chain changes: the paths (s2, s2_smoke), the up-front label check, and provenance written only after a successful full run.

## Checks done (static only; nothing run, nothing queued)
- `bash -n`: syntax OK.
- Diff against slurm/s1_models.sbatch: only the intended S2 changes.
- s1_run.py CLI: with `--prompt_set s2` and no `--cells`, the defaults are the 12 S2 cells and both orders. It refuses S1 cells mixed with s2.
- test_s2.py writes only into its scratch folder and deletes it; it never touches outputs/.

## Before the real run (needs the user's go-ahead; QOS allows 1 running job)
1. **Mock chain test** (CPU, ~10 min; no GPU, no model):
   `sbatch --export=ALL,OUT_ROOT=$HOME/s2chain_test,EXTRA_TEST=--mock,SKIP_GPU_CHECK=1 --time=01:00:00 slurm/s2_models.sbatch Llama-3.1-8B-Instruct Qwen3.5-9B`
   Expect: pre-flight passes; the smoke and full mock runs; s2_report.json and code_sha256.txt per label; "ALL S2 MODELS DONE".
2. **Real run:**
   `sbatch --gres=gpu:1 slurm/s2_models.sbatch Qwen2.5-14B-Instruct Llama-3.1-8B-Instruct olmo3-7b-instruct Qwen3-8B gemma-4-12B-it Qwen3.5-9B`
   (fast models first, Qwen3.5-9B last).

## Time estimate (S1 v3 per-model time × 120/70 units)
| Model | Estimate |
|---|---|
| Qwen2.5-14B | ~1.7 h |
| Llama-3.1-8B | ~1.7 h |
| OLMo-3-7B | ~2.4 h |
| Qwen3-8B | ~2.5 h |
| Gemma-4-12B | ~5.8 h |
| Qwen3.5-9B | ~29 h |
| **Total** | **~43 h** (about 2 days with requeues) |

The first 5 models are done in ~14 h.

## Mock chain test: PASSED (2026-12-07 16:38–16:43 IST, login node, user's permission)
Run with `squeue`/`scontrol` stand-ins (scratch), `--mock` model and judge, models Llama-3.1-8B-Instruct + Qwen3.5-9B. Logs: logs/s2_chain_mock/.
1. **Full chain:** pre-flight passed (ALL S2 CHECKS PASSED); per model the smoke (12 units, cells P1f P1p P3f P3p P6f P6p) and full (120 units, 12 cells) ran with s2_report.json, prompt_set s2, code_sha256.txt (32 lines), no .partial files; "ALL S2 MODELS DONE" in 60 s.
2. **Rerun after done:** 0 new files, no requeue, done.
3. **Deadline:** clean stop ("deadline near"), requeue requested, no partial files. The requeued run (restart 1) skipped the finished model and completed the other; exactly 120 units each.
4. **Unknown label (Qwen3-32B):** refused, exit 1.
The no-progress guard is the unchanged S1 code (tested in the S1 chain).
