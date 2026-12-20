#!/usr/bin/env bash
# Stage NemoChonk-Nano-95B-A7B .strata packs (Compact or Ultra), DMTP5, Vision, and tokenizer files.
# Verifies pinned byte sizes and SHA-256 checksums from Strata 0.2.35 nemochonk_family.py.
# Usage: bash scripts/stage-compact-strata.sh [DEST_DIR]
# Reads DEST_DIR from $1, then MODEL_DIR env var, then .env (MODEL_DIR=...) if present.
set -euo pipefail
umask 022

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

read_env_model_dir() {
    local env_file="$REPO_ROOT/.env"
    [[ -f "$env_file" ]] || return 0
    local line
    line="$(grep -E '^[[:space:]]*MODEL_DIR=' "$env_file" | tail -n 1 || true)"
    [[ -n "$line" ]] || return 0
    line="${line#*=}"
    line="${line%$'\r'}"
    line="${line#\"}"
    line="${line%\"}"
    line="${line#\'}"
    line="${line%\'}"
    printf '%s' "$line"
}

DEST="${1:-${MODEL_DIR:-$(read_env_model_dir)}}"
if [[ -z "$DEST" ]]; then
    echo "Usage: bash scripts/stage-compact-strata.sh <DEST_DIR> (or set MODEL_DIR in env / .env)" >&2
    exit 2
fi

HF_REVISION="d3b310494081437ae27c6617e733d733ce43a098"
BASE="https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/${HF_REVISION}"
VERIFY_SHA="${STAGE_VERIFY_SHA:-0}"
PACK_NAME="${STRATA_PACK:-NemoChonk-Nano-95B-A7B-Compact.strata}"
DMTP5_NAME="${DMTP5_FILE-NemoChonk-Nano-95B-A7B-DMTP5.strata}"
VISION_NAME="${VISION_PACK-NemoChonk-Nano-95B-A7B-Vision.strata}"

mkdir -p "$DEST/tokenizer"

curl_auth=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    curl_auth=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

file_size() {
    stat -c '%s' "$1"
}

fetch() {
    local rel="$1" expected_size="$2" expected_sha="$3"
    local out="$DEST/$rel"
    local part="$out.part"
    if [[ -f "$out" ]]; then
        local cur_size
        cur_size="$(file_size "$out")"
        if [[ "$cur_size" == "$expected_size" && "$VERIFY_SHA" != "1" ]]; then
            echo "[ok] $rel (size verified)"
            return 0
        fi
        if [[ "$cur_size" == "$expected_size" ]]; then
            local got
            got="$(sha256sum "$out" | awk '{print $1}')"
            if [[ "$got" == "$expected_sha" ]]; then
                echo "[ok] $rel (sha256 verified)"
                return 0
            fi
            echo "[warn] SHA-256 mismatch on existing $rel; re-downloading"
        else
            echo "[warn] size mismatch on existing $rel (got $cur_size expected $expected_size); re-downloading"
        fi
        rm -f "$out"
    fi

    echo "[dl] $rel ($expected_size bytes)"
    mkdir -p "$(dirname "$out")"
    curl -fL --retry 5 --retry-delay 5 -C - "${curl_auth[@]}" -o "$part" "$BASE/$rel"

    local got_size
    got_size="$(file_size "$part")"
    if [[ "$got_size" != "$expected_size" ]]; then
        echo "[fail] size mismatch for $rel: got $got_size expected $expected_size" >&2
        exit 1
    fi
    local got
    got="$(sha256sum "$part" | awk '{print $1}')"
    if [[ "$got" != "$expected_sha" ]]; then
        echo "[fail] SHA-256 mismatch for $rel: got $got expected $expected_sha" >&2
        exit 1
    fi
    mv "$part" "$out"
    echo "[ok] $rel ($got)"
}

fetch_optional_by_name() {
    local name="$1"
    [[ -n "$name" ]] || return 0
    case "$name" in
        NemoChonk-Nano-95B-A7B-Compact.strata)
            fetch "$name" "38153666560" "27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812"
            ;;
        NemoChonk-Nano-95B-A7B-Ultra.strata)
            fetch "$name" "50699124736" "ee07f145f15acf958082bae3028c328d13b88d1acc2140597dc1cffc2c84eb1c"
            ;;
        NemoChonk-Nano-95B-A7B-DMTP5.strata)
            fetch "$name" "1075544064" "af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a"
            ;;
        NemoChonk-Nano-95B-A7B-Vision.strata)
            fetch "$name" "1742110720" "61441ddcea8bba6e78495407f3e85ce6b2d04b9c15a16012b664d32c4b7259bf"
            ;;
        *)
            if [[ -f "$DEST/$name" || -f "$name" ]]; then
                echo "[ok] custom file present: $name"
            else
                echo "[fail] unknown pack/file '$name' and not found in $DEST" >&2
                exit 1
            fi
            ;;
    esac
}

fetch "tokenizer/chat_template.jinja"    "3117"     "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"
fetch "tokenizer/generation_config.json" "168"      "cb53cc295b30798eca63e152db641fd89ef51bc06908fb1d99327d1a90998906"
fetch "tokenizer/tokenizer.json"         "22176222" "d1a79d6979bfe8037c6ef5cb42812ce9e0740261cdcdcd3e42e6e0d7d81547e3"
fetch "tokenizer/tekken.json"            "33528416" "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
fetch_optional_by_name "$DMTP5_NAME"
fetch_optional_by_name "$VISION_NAME"
fetch_optional_by_name "$PACK_NAME"
echo "[done] All requested Strata files staged and verified in $DEST"
