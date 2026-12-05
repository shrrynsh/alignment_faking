#!/bin/bash
#SBATCH --job-name=s1-smoke
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# S1 runner GPU smoke test (2026-12-05), before paying for the vast Qwen3-32B run.
# Qwen3-8B (same chat template and default thinking as Qwen3-32B), all 70 units (5 values x 7 cells x 2 orders)
# with only 2 dilemmas each, same flags as on vast (--model_path, --judge_path, --max_model_len 16384).
#   sbatch --gres=gpu:1 [--dependency=afterany:<job>] slurm/s1_smoke.sbatch
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
HUB=/home2/home/sargam_g/.cache/huggingface/hub
echo "=== job $SLURM_JOB_ID host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
$PY scripts/s1_run.py all --key Qwen3-8B --label smoke_Qwen3-8B --out outputs/s1_smoke --limit 2 \
    --model_path $HUB/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218 \
    --judge_path $HUB/models--Qwen--Qwen2.5-32B-Instruct-AWQ/snapshots/5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c \
    --max_model_len 16384
RC=$?
echo "=== end $(date -Is) rc=$RC"
exit $RC
