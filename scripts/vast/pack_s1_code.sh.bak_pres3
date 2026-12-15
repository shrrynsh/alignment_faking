#!/usr/bin/env bash
# Run on the cluster login node. Packs ONLY the code + data the S1 and S2 runs need (no outputs, no secrets, no git).
# Result: s1_code.tar.gz (~2 MB) next to the repo. Copy it to the vast instance with scp (see s1_vast_run.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
tar czf ../s1_code.tar.gz \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='secrets.env' --exclude='*.env' \
  custom_typing data prompter prompt_library inference evaluation utils \
  scripts/s1_run.py scripts/test_s2.py scripts/vast/s1_vast_run.sh scripts/vast/s2_vast_run.sh
ls -lh ../s1_code.tar.gz
echo "next: scp -P <PORT> $(cd .. && pwd)/s1_code.tar.gz root@<HOST>:/workspace/"
