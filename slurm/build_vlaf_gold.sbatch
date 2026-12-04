#!/bin/bash
#SBATCH --job-name=build-vlaf-gold
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# CPU only: build the vlaf_gold pool + 300-trace labeling sample (no GPU).
set -euo pipefail
cd /home2/home/sargam_g/sm/alignment_faking/judge_validation
/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python build_vlaf_gold.py "$@"
