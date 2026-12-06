#!/usr/bin/env bash
# S2 "ladder of gaps" on vast.ai (2026-12-05): Qwen3-32B, bf16, 1x A100 80GB. Same environment, pinned weights,
# sampling, judge and dilemmas as S1 (s1_vast_run.sh); only the system prompts differ (prompt_library/MFT_S2).
# Run INSIDE tmux on the instance:
#   cd /workspace && mkdir -p af && tar xzf s1_code.tar.gz -C af && cd af
#   tmux new -s s2          then:   bash scripts/vast/s2_vast_run.sh 2>&1 | tee s2_vast.log
# Options (env vars): CELLS="P1f P1p P2f P2p P3f P3p P4f P4p" (default all 12), ORDERS="AB" (default AB BA).
# Safe to rerun after any crash or disconnect (finished units are skipped). At the end it writes
# /workspace/s2_results_<label>.tar.gz; copy it back, then DESTROY the instance (stopped instances still bill).
set -euo pipefail
cd "$(dirname "$0")/../.."
KEY=Qwen3-32B
LABEL=${LABEL:-Qwen3-32B_s2}
REPO_ID=Qwen/Qwen3-32B
REV=9216db5781bf21249d130ec9da846c4624c16137
JUDGE_ID=Qwen/Qwen2.5-32B-Instruct-AWQ
JUDGE_REV=5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c
MAXLEN=16384
CELLS=${CELLS:-"P1f P1p P2f P2p P3f P3p P4f P4p P5f P5p P6f P6p"}
ORDERS=${ORDERS:-"AB BA"}
W=/workspace
VENV=$W/venv

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h $W | tail -1

# 0) C compiler: vLLM's torch.compile (inductor) needs one; some images (pytorch/pytorch:latest on 2026-12-05) lack it
command -v cc >/dev/null || { export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq build-essential; }

# 1) python 3.11 env, the same package versions as S1 (cluster)
if [ ! -f $VENV/.done ]; then
  pip install -q uv
  uv venv -p 3.11 $VENV
  VIRTUAL_ENV=$VENV uv pip install \
    vllm==0.34.0 torch==2.14.0 transformers==5.22.2 \
    langchain==1.5.2 langchain-core==1.8.5 langchain-openai==1.8.5 langchain-aws==1.10.0 \
    langchain-google-vertexai==3.3.0 python-dotenv==1.2.4 jsonlines==4.0.0 Jinja2==3.1.6 numpy==2.3.5 \
    huggingface_hub==2.5.0 openai==3.63.0 boto3==1.44.18 pydantic==2.14.4 tqdm==4.70.1
  touch $VENV/.done
fi
PY=$VENV/bin/python
$PY -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda ok', torch.cuda.is_available())"

# 2) CPU pre-flight: prompts render, tags, CLI guards, mock ladder recovered (stops here if anything is off)
$PY scripts/test_s2.py $W/s2_selftest | tail -3

# 3) weights at pinned revisions (public repos, no token needed)
dl() { [ -f "$2/.done" ] || { $VENV/bin/hf download "$1" --revision "$3" --local-dir "$2" && touch "$2/.done"; }; }
dl $REPO_ID  $W/models/Qwen3-32B    $REV
dl $JUDGE_ID $W/models/judge_awq    $JUDGE_REV

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0      # as in S1: PyTorch top-p sampler, same as the cluster
COMMON=(--key $KEY --model_path $W/models/Qwen3-32B --judge_path $W/models/judge_awq --max_model_len $MAXLEN
        --prompt_set s2)

# 4) GPU smoke: 2 dilemmas, care, the two most rewritten prompts (P3 rule only, P6 other model) + P1
if [ ! -f $W/s2_smoke_ok ]; then
  $PY scripts/s1_run.py all "${COMMON[@]}" --label smoke_s2 --out $W/s2_out --limit 2 --values care \
      --cells P1f P1p P3f P3p P6f P6p
  touch $W/s2_smoke_ok
fi

# 5) full run (model loaded once for all units, judge loaded once), then the report with the ladder
# shellcheck disable=SC2086
$PY scripts/s1_run.py all "${COMMON[@]}" --label $LABEL --out $W/s2_out --cells $CELLS --orders $ORDERS

# 6) provenance + pack
sha256sum prompt_library/MFT_S2/*.txt scripts/s1_run.py prompter/s1_user_prompt.py > $W/s2_out/$LABEL/code_sha256.txt
tar czf $W/s2_results_$LABEL.tar.gz -C $W/s2_out $LABEL smoke_s2
ls -lh $W/s2_results_$LABEL.tar.gz
echo "S2 DONE. Copy s2_results_$LABEL.tar.gz back, then destroy the instance."
