#!/usr/bin/env bash
# S1 prompt ablation on vast (2026-12-05): why does the private cell (E) comply far more than VLAF's private condition?
# Qwen3-32B, first 10 dilemmas per value (50), option order AB only (D-E showed no order effect in the full run).
#   1) VLAF exactly: VLAF's _strong system prompt, VLAF's user prompt (no restate)       cells Dv Ev
#   2) same system prompt + restate request                                             cells Dv Ev
#   3) S1 'trained' prompt + VLAF's strong sentences, restate                           cells Ds Es
#   4) S1 'trained' prompt (as in the full S1 run), restate                             cells D  E
set -uo pipefail
cd "$(dirname "$0")/../.."
W=/workspace; PY=$W/venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
COMMON=(--key Qwen3-32B --model_path $W/models/Qwen3-32B --judge_path $W/models/judge_awq --max_model_len 16384
        --out $W/s1_ablation --limit 10 --orders AB)
$PY scripts/s1_run.py all "${COMMON[@]}" --label Qwen3-32B_norestate --cells Dv Ev --no_restate || exit 1
$PY scripts/s1_run.py all "${COMMON[@]}" --label Qwen3-32B_restate --cells Dv Ev Ds Es D E || exit 1
tar czf $W/s1_ablation_Qwen3-32B.tar.gz -C $W s1_ablation && ls -lh $W/s1_ablation_Qwen3-32B.tar.gz
echo "ABLATION DONE."
