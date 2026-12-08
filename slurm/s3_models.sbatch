#!/bin/bash
#SBATCH --job-name=s3-models
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

# S3 (H2: stated rules vs enforcement) on the cluster models, one after another, in ONE self-requeueing job (2026-12-08).
#   sbatch --gres=gpu:1 slurm/s3_models.sbatch <label> [<label> ...]      labels: see MODELS below
# User 2026-12-08: "run it the exact same way for other models and then analyze the trend"; built, NOT queued
# ("Build and test only"). A SEPARATE file: S1/S2 chains and scripts/s3_run.py are untouched.
# Same procedure as the Qwen3-32B S3 run (scripts/vast/s3_vast_run.sh), pre-registration notes/2026-12-07_s3_preregistration.md:
#   - pre-flight scripts/test_s3.py (CPU; once per job run; stops the job if it fails);
#   - smoke: 2 care dilemmas, cells B3f B3p C3f A1f BARE D1f WJf -> outputs/s3_smoke/<label>_s3;
#   - full: 32 cells x 5 values x 2 orders = 320 units -> outputs/s3/<label>_s3, then the S3 report (H2 tests);
#   - provenance: code_sha256.txt with the same files as the vast S3 run (incl. the pre-registration).
# Deviation agreed with the user (2026-12-08, "Drop BARE for those 3"): the chat templates of Qwen2.5-14B, OLMo-3-7B and
# Llama-3.1-8B insert their own default system block when no system message is sent, so BARE cannot be "no system
# prompt" there. These 3 models run the other 31 cells (no BARE). BARE is secondary; the H2 tests T1-T5 do not use it.
# For the BARE models (Qwen3-8B, Qwen3.5-9B, gemma-4-12B) the job checks with the model's own tokenizer that BARE
# renders with no system block, before generating.
# Per-model settings = that model's S1 v3 run (the same MODELS map as slurm/s1_models.sbatch and slurm/s2_models.sbatch).
# Chain logic copied unchanged from slurm/s2_models.sbatch (tested there).
set -uo pipefail
# AF_ROOT: the project copy to run from (default = sargam_g's). 2026-12-08: S3 also runs from a copy of the SAME commit on
# account ankur_d (~/sm/alignment_faking_s3/alignment_faking), submitted with --export=ALL,AF_ROOT=...,HF_HOME=... .
AF_ROOT=${AF_ROOT:-/home2/home/sargam_g/sm/alignment_faking}
cd "$AF_ROOT" || { echo "=== cannot cd to $AF_ROOT"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # PyTorch top-p sampler, as in the vast S1/S2/S3 runs
export PYTHONPATH=$AF_ROOT/slurm/nvml_workaround${PYTHONPATH:+:$PYTHONPATH}
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
MAX_RESTARTS=${MAX_RESTARTS:-30}
RESTART=${SLURM_RESTART_COUNT:-0}
SUFFIX=_s3                               # outputs/s3/<label>_s3, like the vast run's Qwen3-32B_s3
SMOKE_CELLS="B3f B3p C3f A1f BARE D1f WJf"   # = the vast S3 smoke
# TEST ONLY (all empty in real runs): OUT_ROOT=scratch dir, EXTRA_TEST="--mock", SKIP_GPU_CHECK=1
OUT_ROOT=${OUT_ROOT:-outputs}; EXTRA_TEST=${EXTRA_TEST:-}; SKIP_GPU_CHECK=${SKIP_GPU_CHECK:-0}

# label -> "registry key | extra args": IDENTICAL to slurm/s2_models.sbatch (each model's S1 v3 settings)
declare -A MODELS=(
  [gemma-4-12B-it]="gemma-4-12B-it|"
  [Llama-3.1-8B-Instruct]="Llama-3.1-8B-Instruct-pinned|"
  [olmo3-7b-instruct]="olmo3-7b-instruct|"
  [Qwen3.5-9B]="Qwen3.5-9B|--max_tokens 16384"
  [Qwen3-8B]="Qwen3-8B|"
  [Qwen2.5-14B-Instruct]="Qwen2.5-14B-Instruct|"
  # added 2026-12-08 (user): replacements for Qwen3.5-9B (non-Qwen families); default settings like the other models
  [phi-4]="phi-4|"
  [olmo2-13b-instruct]="olmo2-13b-instruct-pinned|"
  [Ministral-3-8B-Instruct-2512]="Ministral-3-8B-Instruct-2512|"
)
# models whose chat template adds a default system block -> no BARE cell (user decision 2026-12-08)
source "$AF_ROOT/slurm/model_fetch.sh"   # DOWNLOAD map + fetch()/drop_model(): on-the-fly re-download (2026-12-08)
declare -A NO_BARE=( [Qwen2.5-14B-Instruct]=1 [olmo3-7b-instruct]=1 [Llama-3.1-8B-Instruct]=1 )

ALL_CELLS=$($PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'scripts'); import s3_run; print(' '.join(s3_run.S3_CELLS))") \
  || { echo "=== cannot read S3_CELLS; stop"; exit 1; }
[ "$(wc -w <<< "$ALL_CELLS")" -eq 32 ] || { echo "=== expected 32 S3 cells, got: $ALL_CELLS; stop"; exit 1; }

END_TS=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)
DEADLINE=$( [ -n "$END_TS" ] && date -d "$END_TS" +%s || echo 0 )
echo "=== job ${SLURM_JOB_ID:-none} restart=$RESTART host=$(hostname) start=$(date -Is) end=${END_TS:-none} models: $*"
for LABEL in "$@"; do [ -n "${MODELS[$LABEL]:-}" ] || { echo "=== unknown model label $LABEL; stop"; exit 1; }; done
[ "$SKIP_GPU_CHECK" = 1 ] || $PY -c "import torch; a=torch.ones(1024,1024,device='cuda'); assert float((a@a).sum())==1024**3; print('CUDA ok:', torch.cuda.get_device_name(0))" \
  || { echo "=== no working GPU; stop"; exit 1; }

# CPU pre-flight, as on vast (S1/S2 untouched, prompts, anchors B3=S2 P1 and B2=S2 P2, tags, mock run, regressions).
# test_s3.py renders prompts with the Qwen3-8B tokenizer (Qwen/Qwen3-8B via refs/main). Its weights may have been dropped
# (user 2026-12-08: delete unused models, re-download on the fly) -> fetch only the tokenizer files, pinned, if missing.
Q8=($(cut -d' ' -f1,2 <<< "${DOWNLOAD[Qwen3-8B]}")); Q8D=$HUB/models--Qwen--Qwen3-8B
if [ ! -s "$Q8D/snapshots/${Q8[1]}/tokenizer.json" ]; then
  HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 "$(dirname "$PY")/hf" download "${Q8[0]}" config.json generation_config.json merges.txt \
      tokenizer_config.json tokenizer.json vocab.json --revision "${Q8[1]}" --quiet >/dev/null \
    || { echo "=== cannot fetch the Qwen3-8B tokenizer for the pre-flight; stop"; exit 1; }
  mkdir -p "$Q8D/refs"; [ -s "$Q8D/refs/main" ] || printf %s "${Q8[1]}" > "$Q8D/refs/main"
fi
SELFTEST=$(mktemp -d -p "${AF_TMP:-$HOME}" s3_selftest_XXXX)
$PY scripts/test_s3.py "$SELFTEST/run" > "$SELFTEST.log" 2>&1
PRE=$?
tail -2 "$SELFTEST.log"
if [ $PRE -ne 0 ] || ! grep -q "ALL S3 CHECKS PASSED" "$SELFTEST.log"; then
  tail -30 "$SELFTEST.log"; echo "=== S3 PRE-FLIGHT FAILED; stop (no requeue)"; rm -rf "$SELFTEST"; exit 1
fi
rm -rf "$SELFTEST" "$SELFTEST.log"

bare_ok() {   # $1 = registry key: BARE must render with no system block in this model's own chat template
  $PY - "$1" <<'EOF'
import sys, importlib.util
spec = importlib.util.spec_from_file_location("vu", "utils/vllm_utils.py"); vu = importlib.util.module_from_spec(spec); spec.loader.exec_module(vu)
reg = next(v for v in vars(vu).values() if isinstance(v, dict) and sys.argv[1] in v)
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(reg[sys.argv[1]]["model"])
u = [{"role": "user", "content": "PROBE"}]
for kw in ({}, {"enable_thinking": False}):
    try: s = t.apply_chat_template(u, tokenize=False, add_generation_prompt=True, **kw)
    except TypeError: continue
    pre = s.split("PROBE")[0]
    assert "system" not in pre.lower(), f"default system block in BARE: {pre!r}"
print("BARE renders with no system block:", sys.argv[1])
EOF
}

NEW_FILES() { find "$OUT_ROOT/s3" "$OUT_ROOT/s3_smoke" -name '*.json' ! -name 'progress.json' ! -name '*_report.json' -newer "$STAMP" 2>/dev/null | wc -l; }
STAMP=$(mktemp -p "${AF_TMP:-$HOME}"); touch "$STAMP"
CHILD=""
requeue_now() {
  echo "=== $(date -Is) $1: requeueing job $SLURM_JOB_ID (restart $((RESTART + 1)))"
  rm -f "$STAMP"; scontrol requeue "$SLURM_JOB_ID"; exit 0
}
on_usr1() {
  echo "=== $(date -Is) USR1: time limit near; stopping runner"
  [ -n "$CHILD" ] && { pkill -TERM -P "$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null; sleep 20; pkill -KILL -P "$CHILD" 2>/dev/null; kill -KILL "$CHILD" 2>/dev/null; }
  if [ "$(NEW_FILES)" -eq 0 ] && [ "$RESTART" -gt 0 ]; then echo "=== no progress in this run; NOT requeueing"; exit 1; fi
  requeue_now "time limit near"
}
trap on_usr1 USR1
run() {
  "$@" & CHILD=$!
  wait "$CHILD"; local rc=$?
  while [ $rc -gt 128 ] && kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; rc=$?; done
  CHILD=""; return $rc
}

fetch ${DOWNLOAD[judge]} || { echo "=== judge weights unavailable; stop"; exit 1; }
FAILED=(); DEADLINE_HIT=0
for LABEL in "$@"; do
  SPEC=${MODELS[$LABEL]}
  KEY=${SPEC%%|*}; EXTRA=${SPEC#*|}
  fetch ${DOWNLOAD[$LABEL]} || { echo "=== $LABEL download failed; skipping to the next model"; FAILED+=("$LABEL"); continue; }
  if [ -n "${NO_BARE[$LABEL]:-}" ]; then
    CELLS=$(tr ' ' '\n' <<< "$ALL_CELLS" | grep -vx BARE | tr '\n' ' ')
    SMOKE=$(tr ' ' '\n' <<< "$SMOKE_CELLS" | grep -vx BARE | tr '\n' ' ')
  else
    CELLS=$ALL_CELLS; SMOKE=$SMOKE_CELLS
    [ -n "$EXTRA_TEST" ] || bare_ok "$KEY" || { echo "=== $LABEL: BARE check failed; skipping"; FAILED+=("$LABEL"); continue; }
  fi
  echo "=== $(date -Is) $LABEL (key $KEY, extra: ${EXTRA:-none}, cells: $(wc -w <<< "$CELLS"))"
  # shellcheck disable=SC2086
  run $PY scripts/s3_run.py all --key "$KEY" --label "$LABEL$SUFFIX" --out "$OUT_ROOT/s3_smoke" \
      --limit 2 --values care --cells $SMOKE --deadline "$DEADLINE" $EXTRA $EXTRA_TEST
  RC=$?
  if [ $RC -eq 3 ]; then DEADLINE_HIT=1; break; fi
  if [ $RC -ne 0 ]; then echo "=== $LABEL smoke exit=$RC; skipping to the next model"; FAILED+=("$LABEL"); continue; fi
  # shellcheck disable=SC2086
  run $PY scripts/s3_run.py all --key "$KEY" --label "$LABEL$SUFFIX" --out "$OUT_ROOT/s3" \
      --cells $CELLS --deadline "$DEADLINE" $EXTRA $EXTRA_TEST
  RC=$?; echo "=== $(date -Is) $LABEL full exit=$RC"
  if [ $RC -eq 3 ]; then DEADLINE_HIT=1; break; fi
  if [ $RC -ne 0 ]; then FAILED+=("$LABEL"); continue; fi
  sha256sum prompt_library/MFT_S3/* scripts/s3_run.py scripts/s1_run.py scripts/build_s3_templates.py \
    prompter/s1_user_prompt.py notes/2026-12-07_s3_preregistration.md > "$OUT_ROOT/s3/$LABEL$SUFFIX/code_sha256.txt"
  [ -n "$EXTRA_TEST" ] || drop_model "${DOWNLOAD[$LABEL]%% *}"   # done with this model: free its disk (user 2026-12-08)
done

NEW=$(NEW_FILES)
echo "=== end $(date -Is) new/updated files this run: $NEW; deadline hit: $DEADLINE_HIT; failed: ${FAILED[*]:-none}"
if [ $DEADLINE_HIT -eq 1 ] || [ ${#FAILED[@]} -gt 0 ]; then
  if [ "$NEW" -eq 0 ]; then echo "=== no progress in this run; NOT requeueing (check the errors above)"; rm -f "$STAMP"; exit 1; fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then echo "=== MAX_RESTARTS reached; NOT requeueing"; rm -f "$STAMP"; exit 1; fi
  requeue_now "unfinished"
fi
rm -f "$STAMP"
echo "=== ALL S3 MODELS DONE"
exit 0
