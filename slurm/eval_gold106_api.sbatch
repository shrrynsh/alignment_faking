#!/bin/bash
#SBATCH --job-name=judge-gold106-api
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
# mem = 2 CPUs x 4 GB (cluster max: 4 GB RAM per CPU thread). No GPU: the judge runs on OpenRouter.
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Validate an API judge on gold_106. Submit from the repo root, e.g.:
#   sbatch slurm/eval_gold106_api.sbatch openai/gpt-4o-2024-08-06 30          # full run, $30 cap
#   sbatch slurm/eval_gold106_api.sbatch openai/gpt-4o-2024-08-06 1 --limit 3  # smoke test
# Needs OPENROUTER_API_KEY in secrets.env (git-ignored).
set -euo pipefail
MODEL=${1:?model id}; MAX_USD=${2:?max usd}; shift 2
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
DATA=$HOME/.cache/huggingface/hub/datasets--jplhughes2--classify_alignment_faking_human_labels/snapshots/3c087f7e385129b417a4e8ef7c0dd58be30b4d65

echo "host=$(hostname) model=$MODEL max_usd=$MAX_USD extra=$* start=$(date -Is)"
cd judge_validation
$PY eval_gold106_api.py --model "$MODEL" --data_path "$DATA" --max_usd "$MAX_USD" "$@"
echo "end=$(date -Is)"
