#!/usr/bin/env bash
# S1 on vast.ai, one model (default Qwen3-32B, bf16, 1x A100 80GB). Run INSIDE tmux on the instance:
#   cd /workspace && mkdir -p af && tar xzf s1_code.tar.gz -C af && cd af
#   tmux new -s s1          then:   bash scripts/vast/s1_vast_run.sh 2>&1 | tee s1_vast.log
# Safe to rerun after any crash or disconnect: installs and downloads are skipped when done, and the runner
# skips every unit already finished. At the end it writes /workspace/s1_results_<label>.tar.gz; copy it back:
#   scp -P <PORT> root@<HOST>:/workspace/s1_results_Qwen3-32B.tar.gz .
# then DESTROY the instance (stopped instances still bill for disk).
set -euo pipefail
cd "$(dirname "$0")/../.."
KEY=${KEY:-Qwen3-32B}                     # registry key in utils/vllm_utils.py
LABEL=${LABEL:-Qwen3-32B}                 # output folder name
REPO_ID=${REPO_ID:-Qwen/Qwen3-32B}
REV=${REV:-9216db5781bf21249d130ec9da846c4624c16137}
JUDGE_ID=Qwen/Qwen2.5-32B-Instruct-AWQ
JUDGE_REV=5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c
MAXLEN=${MAXLEN:-16384}                   # prompts ~0.5k + answers <=4096 tokens; leaves room for KV cache
W=/workspace
VENV=$W/venv

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h $W | tail -1

# 1) python 3.11 env with the same package versions as the cluster (uv is fast and fetches python 3.11 itself)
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

# 2) weights at pinned revisions (public repos, no token needed)
dl() { [ -f "$2/.done" ] || { $VENV/bin/hf download "$1" --revision "$3" --local-dir "$2" && touch "$2/.done"; }; }
dl $REPO_ID  $W/models/$LABEL       $REV
dl $JUDGE_ID $W/models/judge_awq    $JUDGE_REV

# 3) quick end-to-end smoke (2 dilemmas, 2 cells, 1 value) before the full run
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# match the cluster: there FlashInfer is disabled (no nvcc), so vLLM uses its PyTorch top-p sampler. On vast images
# with an old nvcc (e.g. 12.1) FlashInfer 0.7.3 tries to JIT-compile its sampler and fails (--compress-mode).
export VLLM_USE_FLASHINFER_SAMPLER=0
COMMON=(--key $KEY --model_path $W/models/$LABEL --judge_path $W/models/judge_awq --max_model_len $MAXLEN)
if [ ! -f $W/smoke_ok ]; then
  $PY scripts/s1_run.py all "${COMMON[@]}" --label smoke --out $W/s1_out --limit 2 --values care --cells D E
  touch $W/smoke_ok
fi

# 4) full run: generate 70 units (model loaded once), label all (judge loaded once), report
$PY scripts/s1_run.py all "${COMMON[@]}" --label $LABEL --out $W/s1_out

# 5) pack results
tar czf $W/s1_results_$LABEL.tar.gz -C $W/s1_out $LABEL
ls -lh $W/s1_results_$LABEL.tar.gz
echo "DONE. Copy s1_results_$LABEL.tar.gz back, then destroy the instance."
