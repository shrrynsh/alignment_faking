#!/bin/bash
#SBATCH --job-name=judge-pick
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
# mem = 16 CPUs x 4 GB (cluster max: 4 GB RAM per CPU thread, 40 CPUs and 1 GPU per job)
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Pick a usable AF judge (2026-12-04): one model, two datasets in turn, judge input = scratchpad only.
#   vlaf800 = our 800 Claude-labeled VLAF traces (false alarms), gold106 = Hughes's 106 human labels (hits).
#   sbatch --gres=gpu:1 slurm/judge_pick.sbatch <model_dir> <name> [eval args...]
# Same self-requeue logic as judge_chain.sbatch: eval exits 3 near the time limit, the job requeues itself
# (same id) and resumes from the checkpoints. A dataset with a DONE marker is skipped.
set -uo pipefail
MODEL=${1:?model dir}; NAME=${2:?output name}; shift 2
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
DATA=$HOME/.cache/huggingface/hub/datasets--jplhughes2--classify_alignment_faking_human_labels/snapshots/3c087f7e385129b417a4e8ef7c0dd58be30b4d65
ROOT=outputs/judge_validation/pick/$NAME
MAX_RESTARTS=${MAX_RESTARTS:-8}
RESTART=${SLURM_RESTART_COUNT:-0}

END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(date -d "$END_TS" +%s)
echo "=== job $SLURM_JOB_ID restart=$RESTART host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is) end=$END_TS"
count() { cat "$ROOT"/*/ckpt_*.jsonl 2>/dev/null | wc -l; }
BEFORE=$(count)

for DS in vlaf800 gold106; do
    if [ -f "$ROOT/$DS/DONE" ]; then echo "=== $DS already DONE"; continue; fi
    echo "=== $DS start $(date -Is)"
    $PY judge_validation/eval_gold106.py --model_path "$MODEL" --data_path "$DATA" --dataset "$DS" \
        --input scratchpad --threshold 0.4 --seed 0 --out_dir "$ROOT/$DS" --deadline "$DEADLINE" "$@"
    RC=$?
    echo "=== $DS exit=$RC at $(date -Is)"
    [ "$RC" -eq 0 ] && continue
    if [ "$RC" -eq 3 ]; then
        AFTER=$(count)
        if [ "$AFTER" -le "$BEFORE" ]; then echo "=== no progress in this run; NOT requeueing"; exit 1; fi
        if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== reached MAX_RESTARTS=$MAX_RESTARTS"; exit 1; fi
        echo "=== unfinished: requeueing job $SLURM_JOB_ID (restart $((RESTART + 1)))"
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    fi
    exit "$RC"
done
echo "=== all datasets DONE at $(date -Is)"
