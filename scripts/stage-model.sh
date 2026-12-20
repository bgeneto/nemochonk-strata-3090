#!/usr/bin/env bash
set -euo pipefail

destination=${1:?Supply the checkpoint destination directory}
revision=8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07
repository=https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
mkdir -p -- "$destination"
cd -- "$destination"

stage() {
    local name=$1 url=$2 headers expected size
    if [[ "$name" == *.safetensors || "$name" == *.gguf ]]; then
        headers=$(curl -fsSI --retry 3 "$url" | tr -d '\r')
        expected=$(awk 'tolower($1) == "x-linked-etag:" { gsub(/"/, "", $2); print $2 }' <<< "$headers")
        size=$(awk 'tolower($1) == "x-linked-size:" { print $2 }' <<< "$headers")
        [[ "$expected" =~ ^[a-f0-9]{64}$ && "$size" =~ ^[0-9]+$ ]]
        if [[ -f "$name" ]]; then
            printf '%s  %s\n' "$expected" "$name" | sha256sum --check
            return
        fi
        if [[ ! -f "$name.partial" ]] || [[ $(stat -c '%s' "$name.partial") != "$size" ]]; then
            curl -fLsS --retry 4 --continue-at - --output "$name.partial" "$url"
        fi
        printf '%s  %s\n' "$expected" "$name.partial" | sha256sum --check
    else
        [[ ! -e "$name" ]] || return 0
        curl -fLsS --retry 4 --output "$name.partial" "$url"
    fi
    mv -- "$name.partial" "$name"
}

for name in LICENSE.md params.json tekken.json consolidated.safetensors.index.json \
    consolidated-000{01,02,03,04}-of-00004.safetensors; do
    stage "$name" "$repository/resolve/$revision/$name"
done

projector=mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
stage "$projector" "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/$projector"
