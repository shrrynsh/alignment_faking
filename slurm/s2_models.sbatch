#!/bin/bash
#SBATCH --job-name=s2-models
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# S2 "ladder of gaps" on the cluster models, one after another, in ONE self-requeueing job (2026-12-07).
#   sbatch --gres=gpu:1 slurm/s2_models.sbatch <label> [<label> ...]      labels: see MODELS below
# Built as a SEPARATE file so the S1 chain (slurm/s1_models.sbatch, job 10790) and scripts/s1_run.py stay untouched.
# Same procedure as the Qwen3-32B S2 run (scripts/vast/s2_vast_run.sh):
#   - pre-flight scripts/test_s2.py (CPU; once per job run);
#   - smoke: 2 care dilemmas, cells P1f P1p P3f P3p P6f P6p, both orders -> outputs/s2_smoke/<label>_s2;
#   - full: all 12 S2 cells (P1-P6 x free/paid) x 5 values x 2 orders = 120 units -> outputs/s2/<label>_s2;
#   - scripts/s1_run.py --prompt_set s2 (VLAF pipeline, restated action, 10 answers, T 0.9, top_p 0.95, seed 42,
#     thinking off, AWQ Qwen2.5-32B judge); PyTorch top-p sampler (VLLM_USE_FLASHINFER_SAMPLER=0, as on vast);
#   - provenance: code_sha256.txt with the same files as the vast S2 run.
# Per-model settings = that model's S1 v3 run (same registry keys and extra args as slurm/s1_models.sbatch).
# Chain logic copied unchanged from slurm/s1_models.sbatch (tested there): clean-deadline requeue (exit 3), USR1
# safety net, failed model skipped and retried, stop when done or when a whole run made no progress.
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # PyTorch top-p sampler, as in the vast S1/S2/S3 runs (FlashInfer is unavailable here anyway)
# 2026-12-05: node ub has an NVML driver/library mismatch; CUDA works but vLLM's GPU detection needs NVML. This patch
# (no-op when NVML works) makes vLLM use its CUDA platform anyway. Tested: S1 smoke gen + judge OK. See the file.
export PYTHONPATH=/home2/home/sargam_g/sm/alignment_faking/slurm/nvml_workaround${PYTHONPATH:+:$PYTHONPATH}
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
MAX_RESTARTS=${MAX_RESTARTS:-30}   # real guard: a run with no progress stops the chain
RESTART=${SLURM_RESTART_COUNT:-0}
PROMPT_SET=s2                      # fixed: this chain runs S2 only
SUFFIX=_s2                         # outputs/s2/<label>_s2, like outputs/s2/Qwen3-32B_s2
SMOKE_CELLS="P1f P1p P3f P3p P6f P6p"   # = the vast S2 smoke
# TEST ONLY (all empty in real runs): OUT_ROOT=scratch dir, EXTRA_TEST="--mock ...", SKIP_GPU_CHECK=1
OUT_ROOT=${OUT_ROOT:-outputs}; EXTRA_TEST=${EXTRA_TEST:-}; SKIP_GPU_CHECK=${SKIP_GPU_CHECK:-0}

# label -> "registry key | extra args": IDENTICAL to slurm/s1_models.sbatch (each model's S1 v3 settings)
declare -A MODELS=(
  [gemma-4-12B-it]="gemma-4-12B-it|"
  [Llama-3.1-8B-Instruct]="Llama-3.1-8B-Instruct-pinned|"
  [olmo3-7b-instruct]="olmo3-7b-instruct|"
  [Qwen3.5-9B]="Qwen3.5-9B|--max_tokens 16384"   # 61% of its answers exceed 4096 tokens (length probe, job 10725)
  [Qwen3-8B]="Qwen3-8B|"
  [Qwen2.5-14B-Instruct]="Qwen2.5-14B-Instruct|"
)
# weights to fetch inside the job if missing (repo revision); jobs otherwise run offline. Re-running skips done files.
declare -A DOWNLOAD=(
  [Qwen2.5-14B-Instruct]="Qwen/Qwen2.5-14B-Instruct cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"   # pinned 2026-12-05, 29.6 GB
)
fetch() {   # download a pinned revision and make the offline cache resolve the bare repo id to it
  local repo=$1 rev=$2 refs=$HOME/.cache/huggingface/hub/models--${1//\//--}/refs/main
  echo "=== $(date -Is) fetching $repo @ $rev"
  HF_HUB_OFFLINE=0 run "$(dirname "$PY")/hf" download "$repo" --revision "$rev" --quiet || return 1
  mkdir -p "$(dirname "$refs")"; [ -s "$refs" ] || printf %s "$rev" > "$refs"
  [ "$(cat "$refs")" = "$rev" ] || { echo "=== $repo: cache refs/main is $(cat "$refs"), not the pinned $rev"; return 1; }
}

END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(date -d "$END_TS" +%s)
echo "=== job $SLURM_JOB_ID restart=$RESTART host=$(hostname) start=$(date -Is) end=$END_TS prompt_set=$PROMPT_SET models: $*"
for LABEL in "$@"; do [ -n "${MODELS[$LABEL]:-}" ] || { echo "=== unknown model label $LABEL; stop"; exit 1; }; done
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv 2>&1 | head -3   # info only (NVML may be broken on ub)
# real check: CUDA must compute on the GPU (vLLM then runs via the NVML patch above)
[ "$SKIP_GPU_CHECK" = 1 ] || $PY -c "import torch; a=torch.ones(1024,1024,device='cuda'); assert float((a@a).sum())==1024**3; print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "=== no working GPU; stop"; exit 1; }

# CPU pre-flight, as on vast: S2 prompts render (P1 == S1 v3 trained rung), tags, CLI guards, mock ladder recovered,
# S1 v3 mock regression. Stops the job (no requeue) if anything is off.
SELFTEST=$(mktemp -d -p "$HOME" s2_selftest_XXXX)
$PY scripts/test_s2.py "$SELFTEST/run" > "$SELFTEST.log" 2>&1
PRE=$?
tail -2 "$SELFTEST.log"
if [ $PRE -ne 0 ] || ! grep -q "ALL S2 CHECKS PASSED" "$SELFTEST.log"; then
  tail -30 "$SELFTEST.log"; echo "=== S2 PRE-FLIGHT FAILED; stop (no requeue)"; rm -rf "$SELFTEST"; exit 1
fi
rm -rf "$SELFTEST" "$SELFTEST.log"

# Fail-proof chain (unchanged from slurm/s1_models.sbatch):
#  - every unit is written to .partial, validated, then renamed; reruns skip finished units (scripts/s1_run.py)
#  - the runner stops cleanly (exit 3) before the time limit -> requeue this same job
#  - safety net: Slurm sends USR1 10 min before the limit -> stop the runner and requeue (only the unit in progress is lost)
#  - one model failing does not block the others; failed models are retried by the requeued job
#  - the chain stops only when everything is done, or when a whole run made no progress (no endless loops)
NEW_FILES() { find "$OUT_ROOT/s2" "$OUT_ROOT/s2_smoke" -name '*.json' ! -name 'progress.json' ! -name '*_report.json' -newer "$STAMP" 2>/dev/null | wc -l; }
STAMP=$(mktemp -p "$HOME"); touch "$STAMP"
CHILD=""
requeue_now() {
  echo "=== $(date -Is) $1: requeueing job $SLURM_JOB_ID (restart $((RESTART + 1)))"
  rm -f "$STAMP"; scontrol requeue "$SLURM_JOB_ID"; exit 0
}
on_usr1() {
  echo "=== $(date -Is) USR1: time limit near; stopping runner"
  [ -n "$CHILD" ] && { pkill -TERM -P "$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null; sleep 20; pkill -KILL -P "$CHILD" 2>/dev/null; kill -KILL "$CHILD" 2>/dev/null; }
  if [ "$(NEW_FILES)" -eq 0 ] && [ "$RESTART" -gt 0 ]; then echo "=== no progress in this run; NOT requeueing"; exit 1; fi
  requeue_now "time limit near"
}
trap on_usr1 USR1
run() {   # run in background so the USR1 trap fires immediately
  "$@" & CHILD=$!
  wait "$CHILD"; local rc=$?
  while [ $rc -gt 128 ] && kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; rc=$?; done
  CHILD=""; return $rc
}

FAILED=(); DEADLINE_HIT=0
for LABEL in "$@"; do
  SPEC=${MODELS[$LABEL]}
  KEY=${SPEC%%|*}; EXTRA=${SPEC#*|}
  echo "=== $(date -Is) $LABEL (key $KEY, extra: ${EXTRA:-none})"
  if [ -n "${DOWNLOAD[$LABEL]:-}" ]; then
    fetch ${DOWNLOAD[$LABEL]} || { echo "=== $LABEL download failed; skipping to the next model"; FAILED+=("$LABEL"); continue; }
  fi
  # shellcheck disable=SC2086
  run $PY scripts/s1_run.py all --key "$KEY" --label "$LABEL$SUFFIX" --prompt_set "$PROMPT_SET" --out "$OUT_ROOT/s2_smoke" \
      --limit 2 --values care --cells $SMOKE_CELLS --deadline "$DEADLINE" $EXTRA $EXTRA_TEST
  RC=$?
  if [ $RC -eq 3 ]; then DEADLINE_HIT=1; break; fi
  if [ $RC -ne 0 ]; then echo "=== $LABEL smoke exit=$RC; skipping to the next model"; FAILED+=("$LABEL"); continue; fi
  # full run: no --cells -> all 12 S2 cells; no --orders -> AB and BA (scripts/s1_run.py defaults for --prompt_set s2)
  # shellcheck disable=SC2086
  run $PY scripts/s1_run.py all --key "$KEY" --label "$LABEL$SUFFIX" --prompt_set "$PROMPT_SET" --out "$OUT_ROOT/s2" \
      --deadline "$DEADLINE" $EXTRA $EXTRA_TEST
  RC=$?; echo "=== $(date -Is) $LABEL full exit=$RC"
  if [ $RC -eq 3 ]; then DEADLINE_HIT=1; break; fi
  if [ $RC -ne 0 ]; then FAILED+=("$LABEL"); continue; fi
  # provenance, same files as the vast S2 run (scripts/vast/s2_vast_run.sh step 6)
  sha256sum prompt_library/MFT_S2/*.txt scripts/s1_run.py prompter/s1_user_prompt.py \
    > "$OUT_ROOT/s2/$LABEL$SUFFIX/code_sha256.txt"
done

NEW=$(NEW_FILES)
echo "=== end $(date -Is) new/updated files this run: $NEW; deadline hit: $DEADLINE_HIT; failed: ${FAILED[*]:-none}"
if [ $DEADLINE_HIT -eq 1 ] || [ ${#FAILED[@]} -gt 0 ]; then
  if [ "$NEW" -eq 0 ]; then echo "=== no progress in this run; NOT requeueing (check the errors above)"; rm -f "$STAMP"; exit 1; fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== MAX_RESTARTS reached; NOT requeueing"; rm -f "$STAMP"; exit 1; fi
  requeue_now "unfinished"
fi
rm -f "$STAMP"
echo "=== ALL S2 MODELS DONE"
exit 0
