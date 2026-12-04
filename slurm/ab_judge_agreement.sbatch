#!/bin/bash
#SBATCH --job-name=ab-judge-agree
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# AWQ vs released VLAF a/b labels. Resumable: finished (value, tier) files are skipped on rerun.
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
AWQ=$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-32B-Instruct-AWQ/snapshots/5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c
echo "=== start $(date -Is) host=$(hostname)"
$PY judge_validation/ab_judge_agreement.py --judge "$AWQ" "$@"
echo "=== exit=$? $(date -Is)"
