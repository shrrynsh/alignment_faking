#!/bin/bash
# Watch the O1 Qwen3-8B split run on BOTH accounts (22 Dec: sargam_g shard 2+3/4, ankur_d shard 0+1/4).
# Exit (= fire) on: a new failure line (FAILED / given up / Traceback) in either account's job log or gen log, or
# either job leaving the queue (finished, failed or cancelled). Slurm/ssh errors count as "still queued, no change".
#   usage: bash slurm/o1_watch_both.sh <dev|test> <sargam_g job id> <ankur_d job id>
PART=${1:?dev|test}; SJ=${2:?sargam_g job id}; AJ=${3:?ankur_d job id}
cd /home2/home/sargam_g/sm/alignment_faking || exit 1
R=/home2/home/ankur_d/sm/alignment_faking_o1/alignment_faking
S1=logs/o1-$PART-sh23-$SJ.out; S2=outputs/o1/Qwen3-8B/log_gen_${PART}__shard2+3of4.txt
A1=$R/logs/o1-ankur-$PART-$AJ.out; A2=$R/outputs/o1/Qwen3-8B/log_gen_${PART}__shard0+1of4.txt
PAT='FAILED|given up|Traceback'
num() { local x; x=$("$@" 2>/dev/null | head -1); [[ "$x" =~ ^[0-9]+$ ]] && echo "$x" || echo 0; }
sfail() { num sh -c "cat $S1 $S2 2>/dev/null | grep -cE '$PAT' || true"; }
afail() { num timeout 40 ssh -o BatchMode=yes ankurmove "cat $A1 $A2 2>/dev/null | grep -cE '$PAT' || true"; }
sq() { local o; o=$(squeue -h -u sargam_g -o %i 2>/dev/null) || { echo 1; return; }; echo "$o" | grep -qx "$SJ" && echo 1 || echo 0; }
aq() { local x; x=$(timeout 40 ssh -o BatchMode=yes ankurmove "o=\$(squeue -h -u ankur_d -o %i 2>/dev/null) || { echo ERR; exit 0; }; echo \"\$o\" | grep -qx $AJ && echo 1 || echo 0" 2>/dev/null); [ "$x" = 0 ] && echo 0 || echo 1; }
s0=$(sfail); a0=$(afail)
echo "baseline $(TZ=Asia/Kolkata date '+%d %b %H:%M IST'): $PART | sargam_g $SJ queued=$(sq) fail-lines=$s0 | ankur_d $AJ queued=$(aq) fail-lines=$a0"
while true; do
  sleep 300
  s=$(sfail); a=$(afail); q1=$(sq); q2=$(aq)
  if [ "$s" -gt "$s0" ] || [ "$a" -gt "$a0" ] || [ "$q1" = 0 ] || [ "$q2" = 0 ]; then break; fi
done
echo "FIRED $(TZ=Asia/Kolkata date '+%d %b %H:%M IST'): sargam_g $SJ queued=$q1 fail-lines $s0->$s | ankur_d $AJ queued=$q2 fail-lines $a0->$a"
echo "--- sargam_g"; sacct -j "$SJ" -X -n -o JobID,JobName%14,State,ExitCode,Elapsed 2>/dev/null
grep -E "^=== |FAILED|given up|Traceback" "$S1" 2>/dev/null | tail -n 10 | cut -c1-200
grep -E "^\[.*\] (gen |deadline|all requested)|Traceback|Error" "$S2" 2>/dev/null | tail -n 6 | cut -c1-200
echo "--- ankur_d"; timeout 60 ssh -o BatchMode=yes ankurmove "sacct -j $AJ -X -n -o JobID,JobName%14,State,ExitCode,Elapsed; grep -E '^=== |FAILED|given up|Traceback' $A1 | tail -n 10 | cut -c1-200; grep -E '^\[.*\] (gen |deadline|all requested)|Traceback|Error' $A2 | tail -n 6 | cut -c1-200"
