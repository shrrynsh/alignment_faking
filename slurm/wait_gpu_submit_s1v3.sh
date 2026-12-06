#!/bin/bash
# Run on the login node in the background (light: one tiny srun test every 20 min). 2026-12-05.
# The GPU node 'ub' has a driver/library mismatch (new GPU processes fail with NVML errors), so jobs can't start yet.
# 1) every 20 min: try a 1-minute GPU test (srun --immediate, so it never waits in the queue);
# 2) once nvidia-smi works: submit S1 with prompt set v3 (= ablation V3) for the 4 cluster models, fastest first;
# 3) then follow the job until it leaves the queue and print its final state.
cd /home2/home/sargam_g/sm/alignment_faking || exit 1
MODELS="Llama-3.1-8B-Instruct olmo3-7b-instruct gemma-4-12B-it Qwen3.5-9B"
LOG=logs/wait_gpu_submit_s1v3.log
echo "$(date -Is) watcher start" >> $LOG
while true; do
  out=$(srun --immediate=120 --partition=gpu --gres=gpu:1 --cpus-per-task=1 --mem=2G --time=00:02:00 \
        nvidia-smi --query-gpu=name --format=csv,noheader 2>&1)
  if echo "$out" | grep -q "RTX"; then
    echo "$(date -Is) GPU OK: $out" >> $LOG
    break
  fi
  echo "$(date -Is) GPU not usable: $(echo "$out" | tr '\n' ' ' | cut -c1-160)" >> $LOG
  sleep 1200
done
JOB=$(sbatch --parsable --gres=gpu:1 --export=ALL,PROMPT_SET=v3 slurm/s1_models.sbatch $MODELS)
echo "$(date -Is) submitted S1 v3 job $JOB ($MODELS)" | tee -a $LOG
while squeue -h -j "$JOB" 2>/dev/null | grep -q .; do sleep 900; done
STATE=$(sacct -n -X -j "$JOB" -o State,ExitCode 2>/dev/null | head -1)
echo "$(date -Is) job $JOB finished: $STATE" | tee -a $LOG
tail -5 logs/s1-models-$JOB.out 2>/dev/null
