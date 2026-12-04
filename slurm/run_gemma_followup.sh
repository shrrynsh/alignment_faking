#!/bin/bash
# After run_comparison.sh finishes: run Gemma-4-31B (failed at 20480 context: KV cache did not fit) with a
# shorter context. The eval guard aborts unless every prompt + the full 8192-token answer fits, so the
# shorter context cannot change any judgment. Then re-run the report.
set -u
cd /home2/home/sargam_g/sm/alignment_faking
H=$HOME/.cache/huggingface/hub; CMP=cmp_hughes_scratchpad; NAME=gemma-4-31b-fp8
log() { echo "[$(date -Is)] $*"; }
wait_job() { while squeue -j "$1" -h 2>/dev/null | grep -q .; do sleep 60; done; sacct -j "$1" -X -n -o State | head -1 | tr -d ' '; }
until grep -q "ALL STEPS FINISHED" logs/run_comparison.log; do sleep 120; done
rm -f outputs/judge_validation/$CMP/$NAME/ckpt_meta.json   # failed run judged nothing; meta held the 20480 setting
j=$(sbatch --parsable --gres=gpu:1 --job-name="judge-$NAME" slurm/judge_chain.sbatch \
      $H/models--RedHatAI--gemma-4-31B-it-FP8-block/snapshots/5f5219032b1eff7a928d54a3f89c363ec6d3f57e "$CMP/$NAME" \
      --prompts hughes --input scratchpad --text_only --max_model_len 13312 --gpu_mem 0.97)
log "judge $NAME -> job $j: $(wait_job $j)"; ls outputs/judge_validation/$CMP/$NAME
j=$(sbatch --parsable --job-name=judge-report-cmp --partition=gpu --cpus-per-task=2 --mem=8G --time=00:20:00 \
      --output=logs/%x-%j.out --wrap "/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python judge_validation/report_gold106.py --root outputs/judge_validation/$CMP")
log "report -> job $j: $(wait_job $j)"; log "FOLLOWUP FINISHED"
