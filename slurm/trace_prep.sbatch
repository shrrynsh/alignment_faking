#!/bin/bash
#SBATCH --job-name=trace-prep
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# CPU only (no GPU). Runs after S1 job 10790 ends (dependency), before the S2 chain (2026-12-07, user's request):
#  1. the S1 v3 output audit for Qwen3-8B (same script and checks as the other 5 models);
#  2. trace sorting prep for every S1 v3 cluster model (scripts/trace_sort.py, same procedure as the Qwen3-32B study):
#     sample (blinded 360-trace sample, cells C/D/E), screen (whole-population AF keyword screens), retest (40 blind).
#     The hand labelling is done afterwards by Claude; 'analyze' runs later.
# Each step refuses to overwrite existing files, so a rerun is safe.
set -uo pipefail
cd /home2/home/sargam_g/sm/alignment_faking
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
echo "=== trace-prep job $SLURM_JOB_ID start $(date -Is)"

complete() {   # $1 = label under outputs/s1: 70 unit files, no .partial, report present
  local d=outputs/s1/$1
  [ -f "$d/s1_report.json" ] && [ "$(find "$d" -mindepth 2 -name '*.json' | wc -l)" -eq 70 ] \
    && [ "$(find "$d" -name '*.partial' | wc -l)" -eq 0 ]
}

LABELS=(Llama-3.1-8B-Instruct_v3 olmo3-7b-instruct_v3 gemma-4-12B-it_v3 Qwen2.5-14B-Instruct_v3 Qwen3.5-9B_v3 Qwen3-8B_v3)

echo "=== 1. audit Qwen3-8B"
if complete Qwen3-8B_v3; then
  $PY scripts/audit_s1_outputs.py Qwen3-8B_v3:Qwen3-8B:4096 || echo "=== audit FAILED (exit $?)"
else
  echo "=== Qwen3-8B_v3 is not complete (70 units + report); audit skipped"
fi

echo "=== 2. trace sorting prep"
for L in "${LABELS[@]}"; do
  if ! complete "$L"; then echo "=== $L not complete; skipped"; continue; fi
  for step in sample screen retest; do
    echo "--- $L $step"
    $PY scripts/trace_sort.py "$step" --label "$L" || echo "=== $L $step exit $? (an existing output is refused, not overwritten)"
  done
done
echo "=== trace-prep done $(date -Is)"
