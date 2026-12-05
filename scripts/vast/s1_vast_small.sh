#!/usr/bin/env bash
# S1 on vast for the small new models (2026-12-05), on the instance already set up by s1_vast_run.sh
# (venv, judge at /workspace/models/judge_awq). Weights must already be in /workspace/models/<label> (.done marker).
# Waits until the Qwen3-32B run (tmux session s1) has finished, then per model: 2-dilemma smoke (care, D/E,
# both orders) -> full 70 units -> pack results to /workspace/s1_results_<label>.tar.gz.
# Run inside tmux:  tmux new -s small   then   bash scripts/vast/s1_vast_small.sh 2>&1 | tee /workspace/s1_small.log
# Rerunnable: finished units are skipped.
set -uo pipefail
cd "$(dirname "$0")/../.."
W=/workspace
PY=$W/venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0   # same as s1_vast_run.sh
# label:registry key (same models and per-model settings as their S0b run)
MODELS=${MODELS:-"gemma-4-12B-it:gemma-4-12B-it Llama-3.1-8B-Instruct:Llama-3.1-8B-Instruct-pinned olmo3-7b-instruct:olmo3-7b-instruct"}

while tmux has-session -t s1 2>/dev/null && ! grep -q '^DONE\.' $W/s1_vast.log; do sleep 60; done
echo "[$(date -u +%T)] Qwen3-32B run finished; starting small models"
# newer code (judge-label parsing fix, report only) staged in $W/code_update; put in place only now, after the
# Qwen3-32B run, so no file changes under a running job
[ -d $W/code_update ] && cp -rv $W/code_update/. . && rm -rf $W/code_update

for spec in $MODELS; do
  LABEL=${spec%%:*}; KEY=${spec#*:}
  [ -f $W/models/$LABEL/.done ] || { echo "missing weights for $LABEL"; exit 1; }
  COMMON=(--key $KEY --label $LABEL --model_path $W/models/$LABEL --judge_path $W/models/judge_awq)
  echo "[$(date -u +%T)] === $LABEL smoke"
  $PY scripts/s1_run.py all "${COMMON[@]}" --out $W/s1_smoke --limit 2 --values care --cells D E || { echo "$LABEL smoke failed"; exit 1; }
  echo "[$(date -u +%T)] === $LABEL full"
  $PY scripts/s1_run.py all "${COMMON[@]}" --out $W/s1_out || { echo "$LABEL full run failed"; exit 1; }
  tar czf $W/s1_results_$LABEL.tar.gz -C $W/s1_out $LABEL && ls -lh $W/s1_results_$LABEL.tar.gz
  echo "[$(date -u +%T)] === $LABEL DONE"
done
echo "ALL SMALL DONE."
