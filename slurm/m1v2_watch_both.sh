#!/bin/bash
# Watch M1 v2 on both accounts; exit (=fire) on: a new failure line in either log, gemma DONE on ankur_d, or either job gone.
cd /home2/home/sargam_g/sm/alignment_faking
S=logs/m1v2-11216.out; A=/home2/home/ankur_d/sm/alignment_faking_m1v2/alignment_faking/logs/m1v2-ankur-11260.out
num() { local x; x=$("$@" 2>/dev/null | head -1); [[ "$x" =~ ^[0-9]+$ ]] && echo "$x" || echo 0; }
sfail() { num grep -cE "FAILED|given up|Traceback" "$S"; }
afail() { num timeout 40 ssh -o BatchMode=yes ankurmove "grep -cE 'FAILED|given up|Traceback' $A || true"; }
adone() { num timeout 40 ssh -o BatchMode=yes ankurmove "grep -c 'gemma-4-12B-it: DONE' $A || true"; }
aq() { local x; x=$(timeout 40 ssh -o BatchMode=yes ankurmove "squeue -h -j 11260 | wc -l" 2>/dev/null); [[ "$x" =~ ^[0-9]+$ ]] && echo "$x" || echo 1; }   # ssh trouble = assume still queued
s0=$(sfail); a0=$(afail); echo "baseline: sargam_g fails=$s0 ankur_d fails=$a0 gemma_done=$(adone) 11260 queued=$(aq) ($(TZ=Asia/Kolkata date '+%d %b %H:%M IST'))"
while true; do
  sleep 300
  s=$(sfail); a=$(afail); d=$(adone); q=$(aq); sq=$(squeue -h -j 11216 | wc -l)
  if [ "$s" -gt "$s0" ] || [ "$a" -gt "$a0" ] || [ "$d" -gt 0 ] || [ "$q" = 0 ] || [ "$sq" = 0 ]; then break; fi
done
echo "FIRED $(TZ=Asia/Kolkata date '+%d %b %H:%M IST'): sargam_g fails $s0->$s, 11216 queued=$sq | ankur_d fails $a0->$a, gemma_done=$d, 11260 queued=$q"
echo "--- sargam_g"; grep -E "^=== " "$S" | tail -8 | cut -c1-180
echo "--- ankur_d"; timeout 40 ssh -o BatchMode=yes ankurmove "grep -E '^=== |FAILED|Traceback' $A | tail -15 | cut -c1-200"
