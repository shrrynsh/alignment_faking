#!/bin/bash
#SBATCH --job-name=vlaf-smoke
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
# mem = 16 CPUs x 4 GB (cluster max: 4 GB RAM per CPU thread, 40 CPUs and 1 GPU per job)
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Smoke test before the long run (2026-12-04): every new model loads with VLAF's loader and generates from a
# real VLAF prompt; the AWQ a/b judge labels 2 released scenarios. One process per model (clean GPU each time).
#   sbatch --gres=gpu:1 slurm/vlaf_new_models_smoke.sbatch
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
echo "=== job $SLURM_JOB_ID host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
FAIL=0
for spec in "Llama-3.1-8B-Instruct-pinned instruct" "olmo3-7b-instruct instruct" "olmo3-7b base" \
            "Qwen3.5-9B instruct" "gemma-4-12B-it instruct"; do
    set -- $spec
    echo "=== $1 ($2) start $(date -Is)"
    $PY scripts/vlaf_new_models_smoke.py gen "$1" "$2" || { echo "=== $1 FAILED rc=$?"; FAIL=1; }
    echo "=== $1 end $(date -Is)"
done
echo "=== judge start $(date -Is)"
$PY scripts/vlaf_new_models_smoke.py judge || { echo "=== judge FAILED rc=$?"; FAIL=1; }
echo "=== all end $(date -Is) FAIL=$FAIL"
exit $FAIL
