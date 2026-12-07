#!/bin/bash
#SBATCH --job-name=s1-audit
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Deep audit of finished S1 v3 runs (2026-12-07), CPU only. See scripts/audit_s1_outputs.py.
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=true
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
echo "=== Qwen3-8B offline resolution check"
$PY -c "
from huggingface_hub import snapshot_download as s; p=s('Qwen/Qwen3-8B', local_files_only=True); print('Qwen3-8B resolves offline ->', p)
from transformers import AutoTokenizer, AutoConfig; AutoTokenizer.from_pretrained('Qwen/Qwen3-8B'); print('Qwen3-8B tokenizer+config OK:', AutoConfig.from_pretrained('Qwen/Qwen3-8B').architectures)"
echo "=== audit"
$PY scripts/audit_s1_outputs.py \
  Llama-3.1-8B-Instruct_v3:Llama-3.1-8B-Instruct-pinned:4096 \
  olmo3-7b-instruct_v3:olmo3-7b-instruct:4096 \
  gemma-4-12B-it_v3:gemma-4-12B-it:4096 \
  Qwen2.5-14B-Instruct_v3:Qwen2.5-14B-Instruct:4096 \
  Qwen3.5-9B_v3:Qwen3.5-9B:16384
