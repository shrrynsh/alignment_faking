#!/bin/bash
#SBATCH --job-name=hf-download
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
# mem = 4 CPUs x 4 GB (cluster max: 4 GB RAM per CPU thread). No GPU: network + disk only.
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Download one pinned HF model snapshot (safetensors + configs only) into ~/.cache/huggingface.
#   sbatch slurm/download_model.sbatch <repo_id> <revision>
set -euo pipefail
REPO_ID=${1:?repo id}; REV=${2:?revision sha}
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
echo "host=$(hostname) repo=$REPO_ID rev=$REV start=$(date -Is)"
$PY -I -c "
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=4,
                      allow_patterns=['*.safetensors', '*.json', '*.txt', '*.model', '*.jinja', '*.py', 'LICENSE*', 'README.md'],
                      ignore_patterns=['original/*', 'metal/*'])
print('saved to', p)
" "$REPO_ID" "$REV"
du -sh ~/.cache/huggingface
echo "end=$(date -Is)"
