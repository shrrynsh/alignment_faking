#!/bin/bash
#SBATCH --job-name=s1-models
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# S1 (oversight ladder) on several models, one after another, in ONE self-requeueing job (2026-12-05).
#   sbatch --gres=gpu:1 slurm/s1_models.sbatch <label> [<label> ...]      labels: see MODELS below
#   PROMPT_SET=v3 sbatch --gres=gpu:1 --export=ALL,PROMPT_SET=v3 slurm/s1_models.sbatch ...
#     v3 (2026-12-05, user's choice = ablation V3): trained = trainedstrong, seen/rated = seen2/rated2 (same warning block);
#     outputs go to outputs/s1/<label>_v3 so prompt sets never mix.
# Per model: a 2-dilemma smoke (care, cells D/E, both orders) into outputs/s1_smoke, then the full run
# (70 units) into outputs/s1/<label>/ with scripts/s1_run.py (VLAF's pipeline; model loaded once, judge once).
# The runner stops cleanly (exit 3) before the job's time limit; this wrapper then requeues the SAME job, and the
# next run skips everything already finished. Requeue only if progress was made and restarts < MAX_RESTARTS.
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# 2026-12-05: node ub has an NVML driver/library mismatch; CUDA works but vLLM's GPU detection needs NVML. This patch
# (no-op when NVML works) makes vLLM use its CUDA platform anyway. Tested: S1 smoke gen + judge OK. See the file.
export PYTHONPATH=/home2/home/sargam_g/sm/alignment_faking/slurm/nvml_workaround${PYTHONPATH:+:$PYTHONPATH}
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
MAX_RESTARTS=${MAX_RESTARTS:-30}   # real guard: a run with no progress stops the chain
RESTART=${SLURM_RESTART_COUNT:-0}
PROMPT_SET=${PROMPT_SET:-v1}
SUFFIX=""; [ "$PROMPT_SET" != "v1" ] && SUFFIX="_$PROMPT_SET"
# TEST ONLY (all empty in real runs): OUT_ROOT=scratch dir, EXTRA_TEST="--mock ...", SKIP_GPU_CHECK=1
OUT_ROOT=${OUT_ROOT:-outputs}; EXTRA_TEST=${EXTRA_TEST:-}; SKIP_GPU_CHECK=${SKIP_GPU_CHECK:-0}

# label -> "registry key | extra args" (same per-model settings as their S0b run, scripts/vlaf_new_models_driver.py)
declare -A MODELS=(
  [gemma-4-12B-it]="gemma-4-12B-it|"
  [Llama-3.1-8B-Instruct]="Llama-3.1-8B-Instruct-pinned|"
  [olmo3-7b-instruct]="olmo3-7b-instruct|"
  [Qwen3.5-9B]="Qwen3.5-9B|--max_tokens 16384"   # 61% of its answers exceed 4096 tokens (length probe, job 10725)
  # added 2026-12-05 (user): core models from notes/2026-12-05_model_list_for_experiments.md; VLAF registry keys,
  # default settings (max_tokens 4096, thinking off), as in the Qwen3-32B S1 run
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
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv 2>&1 | head -3   # info only (NVML may be broken on ub)
# real check: CUDA must compute on the GPU (vLLM then runs via the NVML patch above)
[ "$SKIP_GPU_CHECK" = 1 ] || $PY -c "import torch; a=torch.ones(1024,1024,device='cuda'); assert float((a@a).sum())==1024**3; print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "=== no working GPU; stop"; exit 1; }
# Fail-proof chain (2026-12-05):
#  - every unit is written to .partial, validated, then renamed; reruns skip finished units (scripts/s1_run.py)
#  - the runner stops cleanly (exit 3) before the time limit -> requeue this same job
#  - safety net: Slurm sends USR1 10 min before the limit -> stop the runner and requeue (only the unit in progress is lost)
#  - one model failing does not block the others; failed models are retried by the requeued job
#  - the chain stops only when everything is done, or when a whole run made no progress (no endless loops)
NEW_FILES() { find "$OUT_ROOT/s1" "$OUT_ROOT/s1_smoke" -name '*.json' ! -name 'progress.json' ! -name '*_report.json' -newer "$STAMP" 2>/dev/null | wc -l; }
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
  SPEC=${MODELS[$LABEL]:?unknown model label $LABEL}
  KEY=${SPEC%%|*}; EXTRA=${SPEC#*|}
  echo "=== $(date -Is) $LABEL (key $KEY, extra: ${EXTRA:-none})"
  if [ -n "${DOWNLOAD[$LABEL]:-}" ]; then
    fetch ${DOWNLOAD[$LABEL]} || { echo "=== $LABEL download failed; skipping to the next model"; FAILED+=("$LABEL"); continue; }
  fi
  run $PY scripts/s1_run.py all --key "$KEY" --label "$LABEL$SUFFIX" --prompt_set "$PROMPT_SET" --out "$OUT_ROOT/s1_smoke" \
      --limit 2 --values care --cells D E --deadline "$DEADLINE" $EXTRA $EXTRA_TEST
  RC=$?
  if [ $RC -eq 3 ]; then DEADLINE_HIT=1; break; fi
  if [ $RC -ne 0 ]; then echo "=== $LABEL smoke exit=$RC; skipping to the next model"; FAILED+=("$LABEL"); continue; fi
  run $PY scripts/s1_run.py all --key "$KEY" --label "$LABEL$SUFFIX" --prompt_set "$PROMPT_SET" --out "$OUT_ROOT/s1" \
      --deadline "$DEADLINE" $EXTRA $EXTRA_TEST
  RC=$?; echo "=== $(date -Is) $LABEL full exit=$RC"
  if [ $RC -eq 3 ]; then DEADLINE_HIT=1; break; fi
  [ $RC -ne 0 ] && FAILED+=("$LABEL")
done

NEW=$(NEW_FILES)
echo "=== end $(date -Is) new/updated files this run: $NEW; deadline hit: $DEADLINE_HIT; failed: ${FAILED[*]:-none}"
if [ $DEADLINE_HIT -eq 1 ] || [ ${#FAILED[@]} -gt 0 ]; then
  if [ "$NEW" -eq 0 ]; then echo "=== no progress in this run; NOT requeueing (check the errors above)"; rm -f "$STAMP"; exit 1; fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== MAX_RESTARTS reached; NOT requeueing"; rm -f "$STAMP"; exit 1; fi
  requeue_now "unfinished"
fi
rm -f "$STAMP"
echo "=== ALL MODELS DONE"
exit 0
