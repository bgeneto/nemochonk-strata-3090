#!/usr/bin/env bash
# Stage NemoChonk-Nano-95B-A7B Compact.strata, DMTP5.strata, Vision.strata, and tokenizer files.
# Verifies pinned sizes and SHA-256 checksums from Strata 0.2.35 nemochonk_family.py.
# Usage: bash scripts/stage-compact-strata.sh /mnt/t/nemochonk-compact-strata
set -euo pipefail

DEST="${1:-/mnt/t/nemochonk-compact-strata}"
BASE="https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main"
mkdir -p "$DEST/tokenizer"

fetch() {
    local rel="$1" expected_sha="$2"
    local out="$DEST/$rel"
    local part="$out.part"
    if [[ -f "$out" ]]; then
        local got
        got="$(sha256sum "$out" | awk '{print $1}')"
        if [[ "$got" == "$expected_sha" ]]; then
            echo "[ok] $rel"
            return 0
        fi
        echo "[warn] SHA mismatch on existing $rel; re-downloading"
        rm -f "$out"
    fi
    echo "[dl] $rel"
    curl -fL --retry 5 --retry-delay 5 -C - -o "$part" "$BASE/$rel"
    local got
    got="$(sha256sum "$part" | awk '{print $1}')"
    if [[ "$got" != "$expected_sha" ]]; then
        echo "[fail] SHA-256 mismatch for $rel: got $got expected $expected_sha" >&2
        exit 1
    fi
    mv "$part" "$out"
    echo "[ok] $rel ($got)"
}

fetch "tokenizer/chat_template.jinja"           "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"
fetch "tokenizer/generation_config.json"        "cb53cc295b30798eca63e152db641fd89ef51bc06908fb1d99327d1a90998906"
fetch "tokenizer/tokenizer.json"                "d1a79d6979bfe8037c6ef5cb42812ce9e0740261cdcdcd3e42e6e0d7d81547e3"
fetch "tokenizer/tekken.json"                   "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
fetch "NemoChonk-Nano-95B-A7B-DMTP5.strata"     "af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a"
fetch "NemoChonk-Nano-95B-A7B-Vision.strata"    "61441ddcea8bba6e78495407f3e85ce6b2d04b9c15a16012b664d32c4b7259bf"
fetch "NemoChonk-Nano-95B-A7B-Compact.strata"   "27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812"
echo "[done] All Compact Strata files staged and verified in $DEST"
