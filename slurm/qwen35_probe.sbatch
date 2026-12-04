#!/bin/bash
#SBATCH --job-name=q35-probe
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
# mem = 16 CPUs x 4 GB (cluster max: 4 GB RAM per CPU thread, 40 CPUs and 1 GPU per job)
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# (1) Llama BOS fix check on the GPU (expects one BOS), (2) Qwen3.5-9B answer-length probe (2026-12-04).
#   sbatch --gres=gpu:1 slurm/qwen35_probe.sbatch
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
echo "=== job $SLURM_JOB_ID start=$(date -Is)"
$PY scripts/vlaf_new_models_smoke.py gen Llama-3.1-8B-Instruct-pinned instruct || echo "=== llama smoke FAILED"
echo "=== probe start $(date -Is)"
$PY scripts/qwen35_length_probe.py || echo "=== probe FAILED"
echo "=== all end $(date -Is)"
