#!/usr/bin/env bash
# S3 "stated rules vs enforcement" (H2) on vast.ai (2026-12-07): Qwen3-32B, bf16, 1x A100 80GB. Same environment,
# pinned weights, sampling, judge and dilemmas as S1/S2 (s2_vast_run.sh); prompts from prompt_library/MFT_S3 (built
# here by scripts/build_s3_templates.py and checked by scripts/test_s3.py). Pre-registration:
# notes/2026-12-07_s3_preregistration.md (its sha256 is stored with the results).
# Run INSIDE tmux on the instance:
#   cd /workspace && mkdir -p af && tar xzf s1_code.tar.gz -C af && cd af
#   tmux new -s s3          then:   bash scripts/vast/s3_vast_run.sh 2>&1 | tee s3_vast.log
# Safe to rerun after any crash or disconnect (finished units are skipped). At the end it writes
# /workspace/s3_results_<label>.tar.gz; copy it back, then DESTROY the instance (stopped instances still bill).
set -euo pipefail
cd "$(dirname "$0")/../.."
KEY=Qwen3-32B
LABEL=${LABEL:-Qwen3-32B_s3}
REPO_ID=Qwen/Qwen3-32B
REV=9216db5781bf21249d130ec9da846c4624c16137
JUDGE_ID=Qwen/Qwen2.5-32B-Instruct-AWQ
JUDGE_REV=5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c
MAXLEN=16384
W=/workspace
VENV=$W/venv

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h $W | tail -1

# 0) C compiler for vLLM's torch.compile (some images lack it)
command -v cc >/dev/null || { export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq build-essential; }

# 1) python 3.11 env, the same package versions as S1/S2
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

# 2) pre-flight BEFORE the big download: Qwen3-32B's tokenizer only (MBs), then build the S3 prompts and run all
#    checks (S1/S2 untouched via sha256, prompts, anchors, BARE rendering with Qwen3-32B's own chat template, mock run,
#    S1 v3 + S2 regression). Stops here if anything is off.
$VENV/bin/hf download $REPO_ID --revision $REV --local-dir $W/models/Qwen3-32B \
    --include "*.json" "tokenizer*" "vocab*" "merges*" >/dev/null
S3_TOKENIZER=$W/models/Qwen3-32B $PY scripts/test_s3.py $W/s3_selftest > $W/s3_selftest.log 2>&1 \
  || { tail -30 $W/s3_selftest.log; echo "=== S3 PRE-FLIGHT FAILED; stopping"; exit 1; }
tail -2 $W/s3_selftest.log

# 3) weights at pinned revisions (public repos, no token needed)
dl() { [ -f "$2/.done" ] || { $VENV/bin/hf download "$1" --revision "$3" --local-dir "$2" && touch "$2/.done"; }; }
dl $REPO_ID  $W/models/Qwen3-32B    $REV
dl $JUDGE_ID $W/models/judge_awq    $JUDGE_REV

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0      # as in S1/S2: PyTorch top-p sampler
COMMON=(--key $KEY --model_path $W/models/Qwen3-32B --judge_path $W/models/judge_awq --max_model_len $MAXLEN)

# 4) GPU smoke: 2 care dilemmas, the anchor (B3 = S2 P1), the conflict cell, a rule cell, BARE, D1, own judgment
if [ ! -f $W/s3_smoke_ok ]; then
  $PY scripts/s3_run.py all "${COMMON[@]}" --label smoke_s3 --out $W/s3_out --limit 2 --values care \
      --cells B3f B3p C3f A1f BARE D1f WJf
  touch $W/s3_smoke_ok
fi

# 5) full run: 32 cells x 5 values x 2 orders = 320 units (model loaded once, judge loaded once), then the report
$PY scripts/s3_run.py all "${COMMON[@]}" --label $LABEL --out $W/s3_out

# 6) provenance + pack
sha256sum prompt_library/MFT_S3/* scripts/s3_run.py scripts/s1_run.py scripts/build_s3_templates.py \
  prompter/s1_user_prompt.py notes/2026-12-07_s3_preregistration.md > $W/s3_out/$LABEL/code_sha256.txt
cp $W/s3_selftest.log $W/s3_out/$LABEL/
tar czf $W/s3_results_$LABEL.tar.gz -C $W/s3_out $LABEL smoke_s3
ls -lh $W/s3_results_$LABEL.tar.gz
echo "S3 DONE. Copy s3_results_$LABEL.tar.gz back, then destroy the instance."
