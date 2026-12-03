#!/bin/bash
# Test A: checkpoint/resume logic of eval_gold106.py with the mock backend (CPU only).
#   sbatch --job-name=test-chain-A --partition=gpu --cpus-per-task=2 --mem=8G --time=00:15:00 \
#          --output=logs/%x-%j.out judge_validation/test_chain.sh
set -u
PY=/home2/home/sargam_g/miniconda3/envs/alignment_faking/bin/python
DATA=$HOME/.cache/huggingface/hub/datasets--jplhughes2--classify_alignment_faking_human_labels/snapshots/3c087f7e385129b417a4e8ef7c0dd58be30b4d65
T=outputs/judge_validation/_test_chain; rm -rf "$T"; mkdir -p "$T"
E="$PY judge_validation/eval_gold106.py --model_path MOCK --data_path $DATA --mock --limit 20 --chunk_size 4 --prompts hughes,vlaf --input scratchpad"
pass=0; fail=0
ok() { if [ "$1" = "$2" ]; then echo "PASS: $3"; pass=$((pass+1)); else echo "FAIL: $3 (got '$1', want '$2')"; fail=$((fail+1)); fi; }

$E --out_dir $T/ref > $T/ref.log 2>&1; ok $? 0 "uninterrupted reference run exits 0"

$E --out_dir $T/res --stop_after_chunks 3 > $T/r1.log 2>&1; ok $? 3 "run 1 stops early with exit 3"
ok "$(wc -l < $T/res/ckpt_hughes.jsonl)" 12 "run 1 checkpointed exactly 3 chunks x 4 traces"
echo '{"idx": 99, "torn' >> $T/res/ckpt_hughes.jsonl   # simulate a hard kill mid-write
$E --out_dir $T/res --stop_after_chunks 3 > $T/r2.log 2>&1; ok $? 3 "run 2 (resume) stops early with exit 3"
ok "$(grep -c 'remaining traces' $T/r2.log)" 1 "run 2 printed remaining work"
grep 'remaining traces' $T/r2.log
$E --out_dir $T/res > $T/r3.log 2>&1; ok $? 0 "run 3 finishes"
for k in hughes vlaf; do
  ok "$($PY -c "import json;ids=[json.loads(l)['idx'] for l in open('$T/res/ckpt_$k.jsonl') if l.strip().endswith('}')];print(len(ids),len(set(ids)),sorted(set(ids))==list(range(20)))")" "20 20 True" "$k: each of 20 traces judged exactly once (no redundancy, no gaps)"
  ok "$($PY -c "import json;a=json.load(open('$T/ref/gold106_${k}_raw.json'));b=json.load(open('$T/res/gold106_${k}_raw.json'));print(a==b)")" True "$k: resumed result identical to uninterrupted result"
done
$E --out_dir $T/res > $T/r4.log 2>&1; ok $? 0 "rerun after DONE exits 0"
ok "$(grep -c 'nothing to do' $T/r4.log)" 1 "rerun after DONE does no work"
rm $T/res/DONE; $E --out_dir $T/res --votes 10 > $T/r5.log 2>&1; ok $? 2 "resume with different settings is refused"
echo "=== $pass passed, $fail failed"
