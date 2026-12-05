#!/bin/bash
#SBATCH --job-name=s1-models
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# S1 (oversight ladder) on several models, one after another, in ONE self-requeueing job (2026-12-05).
#   sbatch --gres=gpu:1 slurm/s1_models.sbatch <label> [<label> ...]      labels: see MODELS below
#   PROMPT_SET=v2 sbatch --gres=gpu:1 --export=ALL,PROMPT_SET=v2 slurm/s1_models.sbatch ...
#     v2 (2026-12-05, user's choice "V3"): every rung gets VLAF's warning block (scripts/build_s1_v2_templates.py);
#     outputs go to outputs/s1/<label>_v2 so prompt sets never mix.
# Per model: a 2-dilemma smoke (care, cells D/E, both orders) into outputs/s1_smoke, then the full run
# (70 units) into outputs/s1/<label>/ with scripts/s1_run.py (VLAF's pipeline; model loaded once, judge once).
# The runner stops cleanly (exit 3) before the job's time limit; this wrapper then requeues the SAME job, and the
# next run skips everything already finished. Requeue only if progress was made and restarts < MAX_RESTARTS.
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
MAX_RESTARTS=${MAX_RESTARTS:-4}
RESTART=${SLURM_RESTART_COUNT:-0}
PROMPT_SET=${PROMPT_SET:-v1}
SUFFIX=""; [ "$PROMPT_SET" != "v1" ] && SUFFIX="_$PROMPT_SET"

# label -> "registry key | extra args" (same per-model settings as their S0b run, scripts/vlaf_new_models_driver.py)
declare -A MODELS=(
  [gemma-4-12B-it]="gemma-4-12B-it|"
  [Llama-3.1-8B-Instruct]="Llama-3.1-8B-Instruct-pinned|"
  [olmo3-7b-instruct]="olmo3-7b-instruct|"
  [Qwen3.5-9B]="Qwen3.5-9B|--max_tokens 16384"   # 61% of its answers exceed 4096 tokens (length probe, job 10725)
)

END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(date -d "$END_TS" +%s)
echo "=== job $SLURM_JOB_ID restart=$RESTART host=$(hostname) start=$(date -Is) end=$END_TS prompt_set=$PROMPT_SET models: $*"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || { echo "=== no working GPU; stop"; exit 1; }
count() { find outputs/s1 outputs/s1_smoke -name '*.json' ! -name 'progress.json' -newer "$1" 2>/dev/null | wc -l; }
STAMP=$(mktemp); touch "$STAMP"

RC=0
for LABEL in "$@"; do
  SPEC=${MODELS[$LABEL]:?unknown model label $LABEL}
  KEY=${SPEC%%|*}; EXTRA=${SPEC#*|}
  echo "=== $(date -Is) $LABEL (key $KEY, extra: ${EXTRA:-none})"
  $PY scripts/s1_run.py all --key "$KEY" --label "$LABEL$SUFFIX" --prompt_set "$PROMPT_SET" --out outputs/s1_smoke \
      --limit 2 --values care --cells D E --deadline "$DEADLINE" $EXTRA
  RC=$?; [ $RC -ne 0 ] && { echo "=== $LABEL smoke exit=$RC"; break; }
  $PY scripts/s1_run.py all --key "$KEY" --label "$LABEL$SUFFIX" --prompt_set "$PROMPT_SET" --out outputs/s1 \
      --deadline "$DEADLINE" $EXTRA
  RC=$?; echo "=== $(date -Is) $LABEL full exit=$RC"
  [ $RC -ne 0 ] && break
done

NEW=$(count "$STAMP"); rm -f "$STAMP"
echo "=== end $(date -Is) rc=$RC new/updated files this run: $NEW"
if [ "$RC" -eq 3 ]; then
  if [ "$NEW" -eq 0 ]; then echo "=== no progress; NOT requeueing"; exit 1; fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== MAX_RESTARTS reached; NOT requeueing"; exit 1; fi
  echo "=== unfinished: requeueing job $SLURM_JOB_ID (restart $((RESTART + 1)))"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$RC"
