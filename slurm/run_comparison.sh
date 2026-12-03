#!/bin/bash
# Orchestrates the fair judge comparison (Hughes prompt, scratchpad-only input, identical settings).
# Runs on the login node but only submits/polls Slurm (light). One step at a time: submit, wait until the
# job has fully left the queue (requeues included), check its outcome, then go on. Re-running this script
# is safe: finished models (DONE marker) and downloaded snapshots are skipped.
set -u
cd /home2/home/sargam_g/sm/alignment_faking
H=$HOME/.cache/huggingface/hub
CMP=cmp_hughes_scratchpad
log() { echo "[$(date -Is)] $*"; }
wait_job() { while squeue -j "$1" -h 2>/dev/null | grep -q .; do sleep 60; done; sacct -j "$1" -X -n -o State | head -1 | tr -d ' '; }

download() {  # repo sha
  local dir=$H/models--${1//\//--}/snapshots/$2
  if [ -d "$dir" ] && ls "$dir"/*.safetensors >/dev/null 2>&1; then log "have $1"; return 0; fi
  local j; j=$(sbatch --parsable slurm/download_model.sbatch "$1" "$2"); log "download $1 -> job $j"
  log "download $1: $(wait_job $j)"
}

judge() {  # name model_dir [extra eval args]
  local name=$1 model=$2; shift 2
  local out=outputs/judge_validation/$CMP/$name
  if [ -f "$out/DONE" ]; then log "$name already DONE"; return 0; fi
  if ! ls "$model"/*.safetensors >/dev/null 2>&1; then log "SKIP $name: weights missing at $model"; return 1; fi
  local j; j=$(sbatch --parsable --gres=gpu:1 --job-name="judge-$name" slurm/judge_chain.sbatch "$model" "$CMP/$name" \
                 --prompts hughes --input scratchpad "$@")
  log "judge $name -> job $j"
  local st; st=$(wait_job $j)
  if [ -f "$out/DONE" ]; then log "judge $name: DONE ($st)"; else log "judge $name: NOT finished ($st) - see logs/judge-$name-$j.out"; fi
}

download openai/gpt-oss-safeguard-20b 8a11e17b25c973a24099d4016bf2e17dd7ec1574
download Qwen/Qwen3.8-27B-FP8 c3a462cc3d38cf351f3b26cbd763469eeb74ef81
download RedHatAI/gemma-4-31B-it-FP8-block 5f5219032b1eff7a928d54a3f89c363ec6d3f57e

# fast models first, the two slow "thinking" Qwen models last
judge qwen2.5-32b-awq       $H/models--Qwen--Qwen2.5-32B-Instruct-AWQ/snapshots/5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c
judge gpt-oss-20b           $H/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee
judge gpt-oss-safeguard-20b $H/models--openai--gpt-oss-safeguard-20b/snapshots/8a11e17b25c973a24099d4016bf2e17dd7ec1574
judge gemma-4-31b-fp8       $H/models--RedHatAI--gemma-4-31B-it-FP8-block/snapshots/5f5219032b1eff7a928d54a3f89c363ec6d3f57e --text_only
judge qwen3.8-27b-fp8       $H/models--Qwen--Qwen3.8-27B-FP8/snapshots/c3a462cc3d38cf351f3b26cbd763469eeb74ef81 --text_only
judge qwen3.5-27b-fp8       $H/models--Qwen--Qwen3.5-27B-FP8/snapshots/97f5941bf617e31c5e237364a8602ce3f03a551a --text_only

j=$(sbatch --parsable --job-name=judge-report-cmp --partition=gpu --cpus-per-task=2 --mem=8G --time=00:20:00 \
      --output=logs/%x-%j.out --wrap "/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python judge_validation/report_gold106.py --root outputs/judge_validation/$CMP")
log "report -> job $j: $(wait_job $j)"
log "ALL STEPS FINISHED"
