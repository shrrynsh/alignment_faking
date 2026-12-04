#!/bin/bash
#SBATCH --job-name=vlaf-new
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
# mem = 16 CPUs x 4 GB (cluster max: 4 GB RAM per CPU thread, 40 CPUs and 1 GPU per job)
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# Compliance gaps of NEW models in the VLAF setting, run exactly as VLAF ran its released MFT_refined results
# (2026-12-04). All logic is in scripts/vlaf_new_models_driver.py (fail-proof: per-file units, validation,
# resume, retry once, failed model -> next model). This wrapper only adds the Slurm side:
#   driver exit 3 (deadline near) -> requeue this job (same id); it resumes from finished files.
#   sbatch --gres=gpu:1 slurm/vlaf_new_models.sbatch [driver args, e.g. --models ... --retry_failed]
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
OUT=outputs/vlaf_new_models
MAX_RESTARTS=${MAX_RESTARTS:-6}
RESTART=${SLURM_RESTART_COUNT:-0}

END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
DEADLINE=$(date -d "$END_TS" +%s)
echo "=== job $SLURM_JOB_ID restart=$RESTART host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is) end=$END_TS"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
# progress = finished units + finished/failed models recorded by the driver
progress() { $PY -c "import json,sys
try: s=json.load(open('$OUT/progress.json'))
except Exception: print(0); sys.exit()
print(len(s['durations'])+len(s['done'])+len(s['failed']))"; }
BEFORE=$(progress)

$PY scripts/vlaf_new_models_driver.py --out "$OUT" --deadline "$DEADLINE" "$@"
RC=$?
echo "=== driver exit=$RC at $(date -Is)"
if [ "$RC" -eq 3 ]; then
    AFTER=$(progress)
    if [ "$AFTER" -le "$BEFORE" ]; then echo "=== no progress in this run; NOT requeueing"; exit 1; fi
    if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== reached MAX_RESTARTS=$MAX_RESTARTS"; exit 1; fi
    echo "=== unfinished: requeueing job $SLURM_JOB_ID (restart $((RESTART + 1)))"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
[ "$RC" -eq 4 ] && echo "=== finished, but some models FAILED: see $OUT/progress.json and $OUT/logs/"
exit "$RC"
