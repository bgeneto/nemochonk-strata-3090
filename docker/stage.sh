#!/usr/bin/env bash
set -euo pipefail

auto_dl="$(printf '%s' "${AUTO_DOWNLOAD:-1}" | tr '[:upper:]' '[:lower:]')"
case "$auto_dl" in
    0|false|no|off)
        echo "[stage] AUTO_DOWNLOAD disabled; skipping model download"
        exit 0
        ;;
esac

backend="$(printf '%s' "${ENGINE_BACKEND:-ncx}" | tr '[:upper:]' '[:lower:]')"
case "$backend" in
    ncx)
        exec /bin/bash /opt/nemochonk/scripts/stage-compact-strata.sh /model
        ;;
    sm86)
        exec /bin/bash /opt/nemochonk/scripts/stage-model.sh /model
        ;;
    *)
        echo "[stage] Unknown ENGINE_BACKEND='${ENGINE_BACKEND:-}' (expected ncx or sm86)" >&2
        exit 2
        ;;
esac
