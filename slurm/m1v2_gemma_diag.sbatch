#!/bin/bash
#SBATCH --job-name=m1v2-gemma-diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Gemma-4-12B hook diagnostic for M1 v2 (diagnostic only; writes outputs/m1v2_gemma_diag/). Same env as m1v2_models.sbatch.
AF_ROOT=/home2/home/sargam_g/sm/alignment_faking
cd "$AF_ROOT" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TZ=Asia/Kolkata
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTHONPATH=$AF_ROOT/slurm/nvml_workaround${PYTHONPATH:+:$PYTHONPATH}
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
echo "=== job $SLURM_JOB_ID start $(date -Iseconds) host $(hostname)"
$PY scripts/m1v2_gemma_diag.py
echo "=== end $(date -Iseconds) rc=$?"
