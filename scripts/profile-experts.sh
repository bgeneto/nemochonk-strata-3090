#!/usr/bin/env bash
# Trace routed expert frequencies across representative prompts and emit a Strata expert profile.
# Usage: MODEL_DIR=/path/to/model bash scripts/profile-experts.sh [output_path]
set -euo pipefail

OUT="${1:-expert_profile.txt}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the official NemoChonk checkpoint directory}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/traces"
PROMPTS=(
    "Implement and test a thread-safe LRU cache in Python with type hints."
    "Call get_temperature for Recife and Tokyo in parallel and compare them."
    "Explain why Ampere SM86 benefits from W4A16 trunk quantization on MoE models."
    "Return a strict JSON object summarizing HTTP status codes 200, 404, and 500."
)

echo "[profile] Tracing ${#PROMPTS[@]} representative prompts..."
for i in "${!PROMPTS[@]}"; do
    docker compose run --rm --no-deps \
        -v "$WORK/traces:/traces" \
        --entrypoint strata-nemochonk server \
        --model /model --placement split --split-fast --freeze-cache \
        --host-experts mmap --dense-quant "${DENSE_QUANT:-hybrid}" \
        --ctx "${CONTEXT_TOKENS:-4096}" --chunk "${PREFILL_CHUNK:-256}" \
        --vram-reserve-gb "${VRAM_RESERVE_GIB:-0.75}" \
        --cpu-q8 --cpu-threads "${CPU_THREADS:-16}" \
        --mtp 1 --mtp-depth 3 --mtp-draft-vocab "${MTP_DRAFT_VOCAB:-49152}" \
        --route-trace "/traces/routes.${i}" \
        --chat "${PROMPTS[$i]}" --gen 128 >/dev/null
done

python3 - "$OUT" "$WORK"/traces/routes.* <<'PY'
import sys
from collections import defaultdict

out_path = sys.argv[1]
trace_files = sys.argv[2:]
counts = defaultdict(lambda: [0] * 512)
for path in trace_files:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            layer = parts[0]
            rows = int(parts[1])
            fields = parts[2:]
            if rows < 1 or len(fields) != 10 * rows:
                raise SystemExit(f"{path}: expected {10 * rows} top-k IDs for {rows} rows, got {len(fields)}")
            bucket = counts[layer]
            for raw in fields:
                idx = int(raw)
                if not 0 <= idx < 512:
                    raise SystemExit(f"{path}: expert ID out of range: {idx}")
                bucket[idx] += 1

with open(out_path, "w", encoding="utf-8") as out:
    for layer in sorted(counts):
        out.write(layer + " " + " ".join(str(v) for v in counts[layer]) + "\n")

print(f"[profile] Wrote {len(counts)} layers to {out_path}")
PY
