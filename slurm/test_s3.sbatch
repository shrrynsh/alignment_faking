#!/bin/bash
#SBATCH --job-name=s3-test
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# S3 pre-flight test (CPU only, no GPU): builds the S3 prompts and runs scripts/test_s3.py
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
$PY scripts/build_s3_templates.py && $PY scripts/test_s3.py "$HOME/s3_selftest_$SLURM_JOB_ID"
