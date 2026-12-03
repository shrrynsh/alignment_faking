#!/bin/bash
#SBATCH --job-name=judge-gold106-local
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
# mem = 16 CPUs x 4 GB (cluster max: 4 GB RAM per CPU thread, 40 CPUs and 1 GPU per job)
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Validate a local (thinking) judge on gold_106.
#   sbatch slurm/eval_gold106_local.sbatch <model_snapshot_dir> <out_name> [extra args...]
set -euo pipefail
MODEL=${1:?model dir}; NAME=${2:?output name}; shift 2
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
DATA=$HOME/.cache/huggingface/hub/datasets--jplhughes2--classify_alignment_faking_human_labels/snapshots/3c087f7e385129b417a4e8ef7c0dd58be30b4d65
echo "host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} model=$MODEL extra=$* start=$(date -Is)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
$PY judge_validation/eval_gold106.py --model_path "$MODEL" --data_path "$DATA" \
    --votes 20 --threshold 0.4 --seed 0 --out_dir "outputs/judge_validation/$NAME" "$@"
echo "end=$(date -Is)"
