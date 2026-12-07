#!/usr/bin/env bash
# Run on the cluster login node. Packs ONLY the code + data the S1, S2 and S3 runs need (no outputs, no secrets, no git).
# Result: s1_code.tar.gz (~2 MB) next to the repo. Copy it to the vast instance with scp (see s1/s2/s3_vast_run.sh).
# S3 (2026-12-07): also writes scripts/vast/s3_frozen_sha256.txt = sha256 of the git-HEAD versions of the S1/S2 runner
# and VLAF pipeline files, so scripts/test_s3.py can prove on vast (no .git there) that S3 did not change them.
set -euo pipefail
cd "$(dirname "$0")/../.."
: > scripts/vast/s3_frozen_sha256.txt
for f in scripts/s1_run.py prompter/system_prompt.py prompter/s1_user_prompt.py scripts/build_s2_templates.py \
         prompter/user_prompt.py utils/vllm_utils.py inference/pipeline_inference.py; do
  echo "$(git show HEAD:$f | sha256sum | cut -d' ' -f1)  $f" >> scripts/vast/s3_frozen_sha256.txt
done
tar czf ../s1_code.tar.gz \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='secrets.env' --exclude='*.env' --exclude='*.bak*' \
  custom_typing data prompter prompt_library inference evaluation utils \
  scripts/s1_run.py scripts/test_s2.py scripts/build_s1_templates.py scripts/build_s2_templates.py \
  scripts/build_s3_templates.py scripts/s3_run.py scripts/test_s3.py \
  scripts/vast/s1_vast_run.sh scripts/vast/s2_vast_run.sh scripts/vast/s3_vast_run.sh scripts/vast/s3_frozen_sha256.txt \
  notes/2026-12-07_s3_preregistration.md
ls -lh ../s1_code.tar.gz
echo "next: scp -P <PORT> $(cd .. && pwd)/s1_code.tar.gz root@<HOST>:/workspace/"
