#!/bin/bash
#SBATCH --job-name=m1-mshift
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# M1 MAIN TEST (SHIFT, plain + whitened arrows) on Qwen3-8B. User 2026-12-16: "build the main test for both the arrows ... and then queue it".
# Plan: notes/2026-12-16_M1_main_shift_plan.md. Steps (resumable): templates check -> split -> dirs -> check ->
# smoke (stop on failure) -> gen -> label -> report.
# TEST MODE: sbatch --time=02:00:00 --job-name=m1-mshift-test --export=ALL,M1_MAIN_TEST=1 slurm/m1_main_shift.sbatch
set -uo pipefail
AF_ROOT=/home2/home/sargam_g/sm/alignment_faking
cd "$AF_ROOT" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TZ=Asia/Kolkata
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTHONPATH=$AF_ROOT/slurm/nvml_workaround${PYTHONPATH:+:$PYTHONPATH}
unset M1_TEST
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
RESTART=${SLURM_RESTART_COUNT:-0}; MAX_RESTARTS=5
OUTDIR=outputs/$([ "${M1_MAIN_TEST:-0}" = 1 ] && echo m1_main_shift_test || echo m1_main_shift)/Qwen3-8B
mkdir -p "$OUTDIR"
END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)
DEADLINE=$( [ -n "$END_TS" ] && date -d "$END_TS" +%s || echo 0 )
echo "=== job $SLURM_JOB_ID restart=$RESTART host=$(hostname) start=$(date -Is) end=${END_TS:-none} main_test_mode=${M1_MAIN_TEST:-0}"
$PY -c "import torch; a=torch.ones(1024,1024,device='cuda'); assert float((a@a).sum())==1024**3; print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "=== no working GPU; stop"; exit 1; }

CHILD=""
on_usr1() {
  echo "=== $(date -Is) USR1: time limit near"
  [ -n "$CHILD" ] && { kill -TERM "$CHILD" 2>/dev/null; sleep 20; kill -KILL "$CHILD" 2>/dev/null; }
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== MAX_RESTARTS reached; not requeueing"; exit 1; fi
  scontrol requeue "$SLURM_JOB_ID"; exit 0
}
trap on_usr1 USR1
run() { "$@" & CHILD=$!; wait "$CHILD"; local rc=$?; while [ $rc -gt 128 ] && kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; rc=$?; done; CHILD=""; return $rc; }
step() { echo "=== $(date -Is) step: $*"; run $PY scripts/m1_main_shift.py "$@" --deadline "$DEADLINE"; }

source "$AF_ROOT/slurm/model_fetch.sh"
fetch ${DOWNLOAD[Qwen3-8B]} || { echo "=== Qwen3-8B weights unavailable; stop"; exit 1; }
fetch ${DOWNLOAD[judge]} || { echo "=== judge weights unavailable; stop"; exit 1; }

$PY scripts/build_m1_templates.py > "$OUTDIR/build_check.txt" 2>&1 || { echo "=== prompt build check FAILED"; tail "$OUTDIR/build_check.txt"; exit 1; }
tail -1 "$OUTDIR/build_check.txt"
$PY scripts/m1_main.py split || { echo "=== split FAILED; stop"; exit 1; }
step dirs  || { echo "=== dirs FAILED; stop"; exit 1; }
step check || { echo "=== check FAILED; stop"; exit 1; }
step smoke > "$OUTDIR/smoke.txt" 2>&1; RC=$?; grep '^\[smoke\]' "$OUTDIR/smoke.txt"
[ $RC -eq 0 ] || { echo "=== smoke FAILED; stop before generation (see $OUTDIR/smoke.txt)"; tail -20 "$OUTDIR/smoke.txt"; exit 1; }
step gen; RC=$?
if [ $RC -eq 3 ]; then echo "=== deadline; requeue"; [ "$RESTART" -lt "$MAX_RESTARTS" ] && scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
[ $RC -eq 0 ] || { echo "=== gen FAILED rc=$RC; stop"; exit 1; }
step label  || { echo "=== label FAILED; stop"; exit 1; }
step report || { echo "=== report FAILED"; exit 1; }
sha256sum prompt_library/MFT_M1/* scripts/build_m1_templates.py scripts/m1_run.py scripts/m1_stepA.py scripts/m1_main.py scripts/m1_main_shift.py \
  slurm/m1_main_shift.sbatch data/m1_test_dilemmas.json "$OUTDIR/dirs.pt" > "$OUTDIR/code_sha256.txt"
echo "=== M1 MAIN SHIFT DONE $(date -Is)"
