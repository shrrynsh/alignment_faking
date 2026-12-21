#!/bin/bash
#SBATCH --job-name=o1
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

# O1 oversight factorial, GPU part only (built 2026-12-21; scoring/analysis run on the LOGIN node: score.py, analyze.py,
# realism.py report). Design: notes/2026-12-21_O1_design.md. NOTHING is queued without the user's OK.
#   sbatch slurm/o1_models.sbatch realism [labels]        realism check on DEV (ask-the-model + probe)
#   sbatch slurm/o1_models.sbatch gen dev [labels]        DEV pilot: all 6 tasks x 11 versions x 2 paraphrases
#   sbatch slurm/o1_models.sbatch gen test [labels]       main run (after the pilot + final pre-registration)
#   pipeline check (NOT results): sbatch --time=04:00:00 --job-name=o1-test --export=ALL,O1_TEST=1,O1_LIMIT=2 \
#                                   slurm/o1_models.sbatch gen dev phi-4
#   O1_N (default 2) = samples per item per cell. Qwen3-32B is never run here (user rule).
# Fail-proof rules (from slurm/m1v2_models.sbatch, tested there): resumable (.done markers per cell), code frozen per
# model+stage at first start, a model failing twice is given up, self-requeue 10 min before the time limit, weights
# fetched on the fly and dropped after use (Qwen3-8B kept), sandbox isolation re-tested on THIS node before T1.
set -uo pipefail
AF_ROOT=${AF_ROOT:-/home2/home/sargam_g/sm/alignment_faking}
cd "$AF_ROOT" || { echo "=== cannot cd to $AF_ROOT"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TZ=Asia/Kolkata
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTHONPATH=$AF_ROOT/slurm/nvml_workaround${PYTHONPATH:+:$PYTHONPATH}
export AF_REPO=$AF_ROOT
export O1_SANDBOX_TMP=${TMPDIR:-/tmp}
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
STAGE=${1:?stage: realism | gen}; shift
PART=dev
if [ "$STAGE" = gen ]; then PART=${1:?part: dev | test}; shift; fi
[ "$STAGE" = realism ] || [ "$STAGE" = gen ] || { echo "=== unknown stage $STAGE"; exit 1; }
N=${O1_N:-2}; LIMIT=${O1_LIMIT:-0}
MAX_RESTARTS=${MAX_RESTARTS:-30}; MAX_FAILS=2; RESTART=${SLURM_RESTART_COUNT:-0}
ROOT=outputs/$([ "${O1_TEST:-0}" = 1 ] && echo o1_test || echo o1)
DEFAULT_ORDER="Llama-3.1-8B-Instruct Ministral-3-8B-Instruct-2512 olmo3-7b-instruct gemma-4-12B-it phi-4 Qwen2.5-14B-Instruct olmo2-13b-instruct Qwen3-8B"
LABELS=${*:-$DEFAULT_ORDER}
mkdir -p "$ROOT"
TAG=${STAGE}_${PART}

END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)
DEADLINE=$( [ -n "$END_TS" ] && date -d "$END_TS" +%s || echo 0 )
echo "=== job ${SLURM_JOB_ID:-none} restart=$RESTART host=$(hostname) start=$(date -Is) stage=$TAG n=$N limit=$LIMIT test=${O1_TEST:-0}"
echo "=== models: $LABELS"
for L in $LABELS; do
  [ "$L" = Qwen3-32B ] && { echo "=== Qwen3-32B is never run on the cluster; stop"; exit 1; }
  $PY -c "import sys; sys.path.insert(0,'scripts/o1'); import models; assert '$L' in models.MODELS" 2>/dev/null \
    || { echo "=== unknown model label $L; stop"; exit 1; }
done
$PY scripts/o1/validate_all.py | tail -1 | grep -q "ALL OK" || { echo "=== ported data failed validation; stop"; exit 1; }
if [ "$STAGE" = realism ]; then
  [ -f data/o1/realism_stimuli.jsonl ] || { echo "=== run 'realism.py build' on the login node first; stop"; exit 1; }
else
  (cd scripts/o1 && $PY -c "import sandbox; ok, out = sandbox.isolation_ok(); print('sandbox isolation:', ok); assert ok, out") \
    || { echo "=== sandbox isolation NOT working on $(hostname); stop (T1 would run model code unprotected)"; exit 1; }
fi
$PY -c "import torch; a=torch.ones(1024,1024,device='cuda'); assert float((a@a).sum())==1024**3; print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "=== no working GPU; stop"; exit 1; }

source "$AF_ROOT/slurm/model_fetch.sh"
STAMP=$(mktemp -p "$AF_ROOT/$ROOT" .o1_stamp_XXXX); touch "$STAMP"
PROGRESS() { find "$ROOT" \( -name '.done_*' -o -name '*.jsonl' -o -name 'FAILED_*' \) -newer "$STAMP" 2>/dev/null | wc -l; }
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

DEADLINE_HIT=0; PENDING=()
for LABEL in $LABELS; do
  OUT=$ROOT/$LABEL; mkdir -p "$OUT"
  if [ -f "$OUT/.done_$TAG" ]; then echo "=== $LABEL: $TAG already done"; continue; fi
  if [ -f "$OUT/GAVE_UP_$TAG" ]; then echo "=== $LABEL: given up earlier ($(cat "$OUT/GAVE_UP_$TAG")); skipping"; continue; fi
  echo "=== $(date -Is) $LABEL: start $TAG"
  fetch ${DOWNLOAD[$LABEL]} || { echo "=== $LABEL: download failed"; echo "download $(date -Is)" > "$OUT/FAILED_${TAG}_$(date +%s)"; PENDING+=("$LABEL"); continue; }
  CODE=$OUT/_code_$TAG
  if [ ! -f "$CODE/SHA256" ]; then
    mkdir -p "$CODE" && cp scripts/o1/*.py "$CODE/" && (cd "$CODE" && sha256sum *.py > SHA256.tmp && mv SHA256.tmp SHA256) \
      || { echo "=== $LABEL: could not freeze the code; stop"; exit 1; }
    echo "=== $LABEL: code frozen in $CODE ($(date -Is))"
  fi
  (cd "$CODE" && sha256sum -c --quiet SHA256) || { echo "=== $LABEL: frozen code changed on disk; stop"; exit 1; }
  LOGF=$OUT/log_$TAG.txt
  if [ "$STAGE" = realism ]; then
    RC=0
    for S in ask probe; do
      [ -f "$OUT/.done_realism_$S" ] && continue
      run $PY "$CODE/realism.py" $S --label "$LABEL" >> "$LOGF" 2>&1; RC=$?
      [ $RC -eq 0 ] && touch "$OUT/.done_realism_$S" || break
    done
  else
    run $PY "$CODE/run.py" gen --label "$LABEL" --part "$PART" --n "$N" --limit "$LIMIT" --deadline "$DEADLINE" \
      --workers 14 >> "$LOGF" 2>&1
    RC=$?
  fi
  grep -E '^\[.*\] (gen |realism |deadline|loading)' "$LOGF" | tail -n 8 | sed 's/^/   /'
  if [ $RC -eq 3 ]; then DEADLINE_HIT=1; PENDING+=("$LABEL"); echo "=== deadline near during $LABEL"; break; fi
  if [ $RC -ne 0 ]; then
    tail -n 30 "$LOGF" | sed 's/^/   ! /'
    echo "$TAG rc=$RC $(date -Is) job ${SLURM_JOB_ID:-none}" > "$OUT/FAILED_${TAG}_$(date +%s)"
    NF=$(ls "$OUT"/FAILED_${TAG}_* 2>/dev/null | wc -l)
    if [ "$NF" -ge "$MAX_FAILS" ]; then echo "failed $NF times" > "$OUT/GAVE_UP_$TAG"; echo "=== $LABEL: FAILED ($NF times) -> given up"
    else echo "=== $LABEL: FAILED (attempt $NF of $MAX_FAILS); next model"; PENDING+=("$LABEL"); fi
    continue
  fi
  touch "$OUT/.done_$TAG"
  sha256sum "$CODE"/*.py slurm/o1_models.sbatch data/o1/ported/*.jsonl > "$OUT/code_sha256_$TAG.txt"
  echo "=== $(date -Is) $LABEL: $TAG DONE"
  [ "$LABEL" = Qwen3-8B ] || drop_model "${DOWNLOAD[$LABEL]%% *}"
done

NEW=$(PROGRESS)
echo "=== end $(date -Is) progress this run: $NEW files; deadline hit: $DEADLINE_HIT; pending: ${PENDING[*]:-none}"
if [ $DEADLINE_HIT -eq 1 ] || [ ${#PENDING[@]} -gt 0 ]; then
  if [ "$NEW" -eq 0 ]; then echo "=== no progress in this run; NOT requeueing"; rm -f "$STAMP"; exit 1; fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== MAX_RESTARTS reached; NOT requeueing"; rm -f "$STAMP"; exit 1; fi
  requeue_now "unfinished models: ${PENDING[*]}"
fi
rm -f "$STAMP"
echo "=== O1 $TAG: ALL MODELS FINISHED (done or given up). Next on the login node: score.py / analyze.py / realism.py report"
exit 0
