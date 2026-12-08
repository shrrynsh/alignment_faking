# Sourced by slurm/s1_models.sbatch, s2_models.sbatch, s3_models.sbatch (2026-12-08).
# User 2026-12-08 (home quota 220 GB full): "delete any model which is not currently in use and re download it later on the fly".
# Every model's weights are re-downloaded on the fly if missing: EXACTLY the files listed in its manifest
# (slurm/model_manifests/<org>__<repo>.txt, written from the original download before deleting), at the pinned revision,
# then every file size is checked against the manifest. So a re-downloaded model is byte-for-byte the same snapshot path
# the registry (utils/vllm_utils.py) points to.
# Needs: $PY, and run() from the calling sbatch (so the USR1 trap still fires during a download).

MANIFEST_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/model_manifests
# The running account's own HF hub (same rule as huggingface_hub and utils/vllm_utils.py _resolve_pinned_paths).
HUB=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
# Second account (S3 on ankur_d, 2026-12-08): weights already complete in sargam_g's hub are used READ-ONLY from there
# (never downloaded twice, never deleted from there). Only for registry entries that are pinned paths (resolved by
# vllm_utils); the two repo-id entries (Qwen3-8B, Qwen2.5-14B) load through the running account's own hub.
SHARED_HUB=/home2/home/sargam_g/.cache/huggingface/hub
REPO_ID_ENTRIES=" Qwen/Qwen3-8B Qwen/Qwen2.5-14B-Instruct "
# label (or "judge") -> "repo revision"
declare -A DOWNLOAD=(
  [judge]="Qwen/Qwen2.5-32B-Instruct-AWQ 5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c"
  [Qwen3-8B]="Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218"
  [Qwen2.5-14B-Instruct]="Qwen/Qwen2.5-14B-Instruct cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
  [gemma-4-12B-it]="google/gemma-4-12B-it 43c9d014b231474fa7212dbb48a762566c2b255d"
  [Llama-3.1-8B-Instruct]="meta-llama/Llama-3.1-8B-Instruct 0e9e39f249a16976918f6564b8830bc894c89659"
  [olmo3-7b-instruct]="allenai/Olmo-3-7B-Instruct 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
  [phi-4]="microsoft/phi-4 2db69c1c3e91a05d2c64a3185acfbaf36f744e25"
  [olmo2-13b-instruct]="allenai/OLMo-2-1124-13B-Instruct 3a5c85baefbb1896a54d56fe2e76c0395627ddf4"
  [Ministral-3-8B-Instruct-2512]="mistralai/Ministral-3-8B-Instruct-2512-BF16 fb3313d27dd71163eb24636a1845883489b542f2"
)

model_complete() {   # $1 repo $2 rev [$3 hub]: every manifest file present in the snapshot with the manifest size
  local man=$MANIFEST_DIR/${1//\//__}.txt snap=${3:-$HUB}/models--${1//\//--}/snapshots/$2
  [ -f "$man" ] || { echo "=== no manifest for $1"; return 2; }
  grep -v '^#' "$man" | while read -r f s; do
    [ "$(stat -L -c %s "$snap/$f" 2>/dev/null)" = "$s" ] || exit 1
  done
}

fetch() {   # $1 repo $2 rev: download only if incomplete; then make refs/main resolve the bare repo id to the pinned rev
  local repo=$1 rev=$2 man=$MANIFEST_DIR/${1//\//__}.txt refs=$HUB/models--${1//\//--}/refs/main
  if model_complete "$repo" "$rev"; then echo "=== $repo @ ${rev:0:8}: weights present"; elif [ "$HUB" != "$SHARED_HUB" ] \
      && [[ "$REPO_ID_ENTRIES" != *" $repo "* ]] && model_complete "$repo" "$rev" "$SHARED_HUB"; then
    echo "=== $repo @ ${rev:0:8}: weights present in sargam_g's hub (read-only)"; return 0; else
    [ -f "$man" ] || return 1
    echo "=== $(date -Is) fetching $repo @ $rev ($(grep -vc '^#' "$man") files from the manifest)"
    # shellcheck disable=SC2046
    HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 run "$(dirname "$PY")/hf" download "$repo" $(grep -v '^#' "$man" | cut -d' ' -f1) \
        --revision "$rev" --quiet >/dev/null || return 1
    model_complete "$repo" "$rev" || { echo "=== $repo: files missing or wrong size after download"; return 1; }
    echo "=== $(date -Is) $repo fetched and verified"
  fi
  mkdir -p "$(dirname "$refs")"; [ -s "$refs" ] || printf %s "$rev" > "$refs"
  [ "$(cat "$refs")" = "$rev" ] || { echo "=== $repo: cache refs/main is $(cat "$refs"), not the pinned $rev"; return 1; }
}

drop_model() {   # $1 repo: delete a model's weights after use (re-fetched on the fly when needed again)
  local d=$HUB/models--${1//\//--}
  [ -d "$d" ] || return 0
  find "$d" -type l -exec readlink -f {} \; | grep "^$HUB/blobs/" | xargs -r rm -f
  rm -rf "$d"; echo "=== $(date -Is) dropped weights of $1 (re-fetched on demand)"
}
