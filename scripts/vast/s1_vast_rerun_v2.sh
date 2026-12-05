#!/usr/bin/env bash
# S1 rerun of Qwen3-32B with prompt set v2 (2026-12-05; user-approved, run only if the prompt ablation confirmed
# that VLAF's _strong sentences cause the private-user drop). Same design as the first run (7 cells x 2 orders x
# 92 dilemmas x 10, restate on); only the system prompts change (v2 = + VLAF _strong block per rung).
#   tmux new -s v2   then   bash scripts/vast/s1_vast_rerun_v2.sh 2>&1 | tee /workspace/s1_v2.log
set -uo pipefail
cd "$(dirname "$0")/../.."
W=/workspace; PY=$W/venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
$PY scripts/s1_run.py all --key Qwen3-32B --model_path $W/models/Qwen3-32B --judge_path $W/models/judge_awq \
    --max_model_len 16384 --out $W/s1_out --label Qwen3-32B_v2 --prompt_set v2 || exit 1
tar czf $W/s1_results_Qwen3-32B_v2.tar.gz -C $W/s1_out Qwen3-32B_v2 && ls -lh $W/s1_results_Qwen3-32B_v2.tar.gz
echo "V2 DONE."
