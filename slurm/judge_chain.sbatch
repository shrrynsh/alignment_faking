#!/bin/bash
#SBATCH --job-name=judge-chain
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
# mem = 16 CPUs x 4 GB (cluster max: 4 GB RAM per CPU thread, 40 CPUs and 1 GPU per job)
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Self-chaining judge run: judge_validation/eval_gold106.py checkpoints every chunk and exits 3 shortly
# before this job's end time; this wrapper then requeues the SAME job (same id, no new submission, so the
# 3-job submit limit is never hit) and the next run resumes from the checkpoint.
#   sbatch --gres=gpu:1 slurm/judge_chain.sbatch <model_dir> <out_name> [eval args...]
# The GPU is requested on the command line (not here) so the chaining logic can be tested on CPU (--mock).
# Requeue only if the run made progress and restarts < MAX_RESTARTS (guards against an endless loop).
set -uo pipefail
MODEL=${1:?model dir}; NAME=${2:?output name}; shift 2
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
DATA=$HOME/.cache/huggingface/hub/datasets--jplhughes2--classify_alignment_faking_human_labels/snapshots/3c087f7e385129b417a4e8ef7c0dd58be30b4d65
OUT=outputs/judge_validation/$NAME
MAX_RESTARTS=${MAX_RESTARTS:-8}
RESTART=${SLURM_RESTART_COUNT:-0}

END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(date -d "$END_TS" +%s)
echo "=== job $SLURM_JOB_ID restart=$RESTART host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is) end=$END_TS"
count() { cat "$OUT"/ckpt_*.jsonl 2>/dev/null | wc -l; }
BEFORE=$(count)

$PY judge_validation/eval_gold106.py --model_path "$MODEL" --data_path "$DATA" \
    --votes 20 --threshold 0.4 --seed 0 --out_dir "$OUT" --deadline "$DEADLINE" "$@"
RC=$?
AFTER=$(count)
echo "=== eval exit=$RC checkpoint lines $BEFORE -> $AFTER at $(date -Is)"

if [ "$RC" -eq 3 ]; then
    if [ "$AFTER" -le "$BEFORE" ]; then
        echo "=== no progress in this run; NOT requeueing (check the log)"; exit 1
    fi
    if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then
        echo "=== reached MAX_RESTARTS=$MAX_RESTARTS; NOT requeueing"; exit 1
    fi
    echo "=== unfinished: requeueing job $SLURM_JOB_ID (restart $((RESTART + 1)))"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
exit "$RC"
