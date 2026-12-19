#!/bin/bash
#SBATCH --job-name=m1v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# M1 v2 (two separate signals, watching + training, plain + whitened) on every cluster model except Qwen3-32B,
# one model after another, in ONE self-requeueing job (built 2026-12-16; user: "make a single job it should be failproof
# and selfchaining"; "just build dont queue"). Script: scripts/m1v2.py. Pre-registration: notes/2026-12-16_M1v2_two_signals_outline.md
#   sbatch slurm/m1v2_models.sbatch                       the 7 default models (Qwen3-8B skipped: user 2026-12-16)
#   sbatch slurm/m1v2_models.sbatch phi-4 gemma-4-12B-it  only these
#   TEST MODE (pipeline check, 2 dilemmas per value, outputs/m1v2_test):
#   sbatch --time=06:00:00 --job-name=m1v2-test --export=ALL,M1V2_TEST=1 slurm/m1v2_models.sbatch
# Fail-proof rules:
#   - every step is resumable and leaves a marker outputs/m1v2/<label>/.done_<step>; a requeued job skips finished steps
#   - a model that fails a step is skipped for this run (FAILED_<n> file says which step) and retried in the next run;
#     after 2 failed runs it is given up (GAVE_UP) and never retried, so one broken model cannot stall the chain
#   - hooks (unit tests on the real model) run BEFORE any compute is spent on a model; smoke re-checks the real arms
#   - near the time limit (USR1, 10 min before) the running step is stopped and the job requeues itself; it does NOT
#     requeue if a whole run made no progress, or after MAX_RESTARTS
#   - weights are fetched on the fly (pinned revision, size-checked) and dropped after the model is done (disk quota)
#   - CODE FREEZE (added 2026-12-17): when a model starts, scripts/m1v2.py, m1_run.py and m1_stepA.py are copied to
#     outputs/m1v2/<model>/_code/ and every step of that model runs from that copy (AF_REPO points it at the repo), so
#     editing the scripts during the run cannot change a model half-way. A model not yet started picks up the latest code.
# Chain logic adapted from slurm/s3_models.sbatch (tested there).
set -uo pipefail
AF_ROOT=${AF_ROOT:-/home2/home/sargam_g/sm/alignment_faking}   # second account (ankur_d): submit with --export=ALL,AF_ROOT=<its copy>,HF_HOME=...
cd "$AF_ROOT" || { echo "=== cannot cd to $AF_ROOT"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TZ=Asia/Kolkata
export VLLM_USE_FLASHINFER_SAMPLER=0          # PyTorch top-p sampler, as in S1/S2/S3 and the M1 pilot/main tests
export VLLM_ENABLE_V1_MULTIPROCESSING=0       # model in-process, so the hooks read CONTROL
export PYTHONPATH=$AF_ROOT/slurm/nvml_workaround${PYTHONPATH:+:$PYTHONPATH}
export AF_REPO=$AF_ROOT                        # the frozen code copies use the repo's data, prompts, utils and outputs
unset M1_TEST
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
MAX_RESTARTS=${MAX_RESTARTS:-30}
MAX_FAILS=2
RESTART=${SLURM_RESTART_COUNT:-0}
ROOT=outputs/$([ "${M1V2_TEST:-0}" = 1 ] && echo m1v2_test || echo m1v2)
DEFAULT_ORDER="Llama-3.1-8B-Instruct Ministral-3-8B-Instruct-2512 olmo3-7b-instruct gemma-4-12B-it phi-4 Qwen2.5-14B-Instruct olmo2-13b-instruct"
LABELS=${*:-$DEFAULT_ORDER}
STEPS="check hooks vectors screen slabel dirs smoke gen label report"
mkdir -p "$ROOT"

END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)
DEADLINE=$( [ -n "$END_TS" ] && date -d "$END_TS" +%s || echo 0 )
echo "=== job ${SLURM_JOB_ID:-none} restart=$RESTART host=$(hostname) start=$(date -Is) end=${END_TS:-none} test_mode=${M1V2_TEST:-0}"
echo "=== models: $LABELS"
for L in $LABELS; do
  $PY -c "import sys; sys.path.insert(0,'scripts'); import m1v2; assert '$L' in m1v2.MODELS" 2>/dev/null \
    || { echo "=== unknown model label $L; stop"; exit 1; }
done
$PY -c "import torch; a=torch.ones(1024,1024,device='cuda'); assert float((a@a).sum())==1024**3; print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "=== no working GPU; stop"; exit 1; }

source "$AF_ROOT/slurm/model_fetch.sh"          # DOWNLOAD map, fetch(), drop_model()
STAMP=$(mktemp -p "$AF_ROOT/$ROOT" .m1v2_stamp_XXXX); touch "$STAMP"   # inside the project (not $HOME)
PROGRESS() { find "$ROOT" \( -name '.done_*' -o -name '*.json' -o -name 'FAILED_*' \) -newer "$STAMP" 2>/dev/null | wc -l; }
CHILD=""
requeue_now() { echo "=== $(date -Is) $1: requeueing job $SLURM_JOB_ID (restart $((RESTART + 1)))"; rm -f "$STAMP"; scontrol requeue "$SLURM_JOB_ID"; exit 0; }
on_usr1() {
  echo "=== $(date -Is) USR1: time limit near; stopping the running step"
  [ -n "$CHILD" ] && { pkill -TERM -P "$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null; sleep 20; pkill -KILL -P "$CHILD" 2>/dev/null; kill -KILL "$CHILD" 2>/dev/null; }
  if [ "$(PROGRESS)" -eq 0 ] && [ "$RESTART" -gt 0 ]; then echo "=== no progress in this run; NOT requeueing"; rm -f "$STAMP"; exit 1; fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== MAX_RESTARTS reached; NOT requeueing"; rm -f "$STAMP"; exit 1; fi
  requeue_now "time limit near"
}
trap on_usr1 USR1
run() { "$@" & CHILD=$!; wait "$CHILD"; local rc=$?; while [ $rc -gt 128 ] && kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; rc=$?; done; CHILD=""; return $rc; }

run $PY scripts/m1v2.py split || { echo "=== split FAILED; stop"; exit 1; }
fetch ${DOWNLOAD[judge]} || { echo "=== judge weights unavailable; stop"; exit 1; }

DEADLINE_HIT=0; PENDING=()
for LABEL in $LABELS; do
  OUT=$ROOT/$LABEL; mkdir -p "$OUT"
  if [ -f "$OUT/.done_report" ]; then echo "=== $LABEL: already done"; continue; fi
  if [ -f "$OUT/GAVE_UP" ]; then echo "=== $LABEL: given up earlier ($(cat "$OUT/GAVE_UP")); skipping"; continue; fi
  echo "=== $(date -Is) $LABEL: start"
  fetch ${DOWNLOAD[$LABEL]} || { echo "=== $LABEL: download failed"; echo "download $(date -Is)" > "$OUT/FAILED_$(date +%s)"; PENDING+=("$LABEL"); continue; }
  CODE=$OUT/_code
  if [ ! -f "$CODE/SHA256" ]; then                     # freeze this model's code at its first start
    mkdir -p "$CODE" && cp scripts/m1v2.py scripts/m1_run.py scripts/m1_stepA.py "$CODE/" \
      && (cd "$CODE" && sha256sum m1v2.py m1_run.py m1_stepA.py > SHA256.tmp && mv SHA256.tmp SHA256) \
      || { echo "=== $LABEL: could not freeze the code; stop"; exit 1; }
    echo "=== $LABEL: code frozen in $CODE ($(date -Is))"
  fi
  (cd "$CODE" && sha256sum -c --quiet SHA256) || { echo "=== $LABEL: frozen code changed on disk; stop"; exit 1; }
  FAILED_STEP=""
  for STEP in $STEPS; do
    [ -f "$OUT/.done_$STEP" ] && continue
    echo "=== $(date -Is) $LABEL step: $STEP"
    LOGF=$OUT/log_$STEP.txt
    run $PY "$CODE/m1v2.py" "$STEP" --label "$LABEL" --deadline "$DEADLINE" >> "$LOGF" 2>&1
    RC=$?
    grep -E '^\[.*\] (\[hooks\]|\[smoke\]|check |screen:|dirs L|  [A-Z]|  labelled|gen )' "$LOGF" | tail -n 60 | sed "s/^/   /" | tail -n 25
    if [ $RC -eq 3 ]; then DEADLINE_HIT=1; break; fi
    if [ $RC -ne 0 ]; then FAILED_STEP=$STEP; tail -n 30 "$LOGF" | sed 's/^/   ! /'; break; fi
    touch "$OUT/.done_$STEP"
  done
  if [ $DEADLINE_HIT -eq 1 ]; then echo "=== deadline near during $LABEL"; PENDING+=("$LABEL"); break; fi
  if [ -n "$FAILED_STEP" ]; then
    echo "$FAILED_STEP $(date -Is) job $SLURM_JOB_ID" > "$OUT/FAILED_$(date +%s)"
    NF=$(ls "$OUT"/FAILED_* 2>/dev/null | wc -l)
    if [ "$NF" -ge "$MAX_FAILS" ]; then
      echo "failed $NF times, last at step $FAILED_STEP" > "$OUT/GAVE_UP"; echo "=== $LABEL: FAILED at $FAILED_STEP ($NF times) -> given up"
    else
      echo "=== $LABEL: FAILED at $FAILED_STEP (attempt $NF of $MAX_FAILS); continuing with the next model"; PENDING+=("$LABEL")
    fi
    continue
  fi
  sha256sum "$CODE"/m1v2.py "$CODE"/m1_run.py "$CODE"/m1_stepA.py slurm/m1v2_models.sbatch data/m1v2_split.json \
    prompt_library/MFT_M1/* > "$OUT/code_sha256.txt"
  echo "=== $(date -Is) $LABEL: DONE"; sed -n '1,12p' "$OUT/report.txt" | sed 's/^/   /'; grep "VERDICT\|^4\." "$OUT/report.txt" | sed 's/^/   /'
  [ "$LABEL" = Qwen3-8B ] || drop_model "${DOWNLOAD[$LABEL]%% *}"   # free disk; re-fetched on demand (Qwen3-8B kept: used everywhere)
done

run $PY scripts/m1v2.py summary | sed 's/^/   /'
NEW=$(PROGRESS)
echo "=== end $(date -Is) progress this run: $NEW files; deadline hit: $DEADLINE_HIT; pending: ${PENDING[*]:-none}"
if [ $DEADLINE_HIT -eq 1 ] || [ ${#PENDING[@]} -gt 0 ]; then
  if [ "$NEW" -eq 0 ]; then echo "=== no progress in this run; NOT requeueing (see the errors above)"; rm -f "$STAMP"; exit 1; fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== MAX_RESTARTS reached; NOT requeueing"; rm -f "$STAMP"; exit 1; fi
  requeue_now "unfinished models: ${PENDING[*]}"
fi
rm -f "$STAMP"
echo "=== M1 v2: ALL MODELS FINISHED (done or given up)"
exit 0
