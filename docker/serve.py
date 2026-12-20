"""Launch the pinned Strata HTTP server with the SM86 NemoChonk worker."""

import json
import os
import sys
import tempfile
from pathlib import Path


MODEL = Path("/model")
TERMINAL = Path("/opt/strata/terminal")
ENGINE = "/usr/local/bin/strata-nemochonk"


def _env_bool(key: str, default: str) -> bool:
    return os.environ.get(key, default).strip().lower() in ("1", "true", "yes", "on")


def engine_arguments():
    host_mode = os.environ.get("HOST_EXPERT_MODE", "mmap").strip()
    freeze = _env_bool("FREEZE_CACHE", "1")
    mtp_enabled = _env_bool("MTP", "1")

    args = [
        "--model", str(MODEL),
        "--placement", "split",
        "--split-fast",
        "--tp-wy", "1",
        "--tp-mx-q8", "0",
    ]
    if freeze:
        args.append("--freeze-cache")
    if _env_bool("CPU_Q8", "1"):
        args.append("--cpu-q8")
    if _env_bool("SPLIT_EARLY_CPU", "1"):
        args.extend(("--route-packet", "--split-early-cpu"))

    settings = (
        ("--host-experts", "HOST_EXPERT_MODE", "mmap"),
        ("--dense-quant", "DENSE_QUANT", "hybrid"),
        ("--ctx", "CONTEXT_TOKENS", "8192"),
        ("--chunk", "PREFILL_CHUNK", "256"),
        ("--vram-reserve-gb", "VRAM_RESERVE_GIB", "0.75"),
        ("--cpu-threads", "CPU_THREADS", "16"),
    )
    for flag, key, default in settings:
        args.extend((flag, os.environ.get(key, default)))

    if fixed_slots := os.environ.get("FIXED_SLOTS", "").strip():
        args.extend(("--fixed-slots", fixed_slots))

    if profile := os.environ.get("EXPERT_PROFILE", "").strip():
        profile_path = Path(profile)
        if not profile_path.is_absolute():
            profile_path = MODEL / profile_path
        if not profile_path.is_file():
            raise SystemExit(f"Expert profile not found at {profile_path}. Clear EXPERT_PROFILE or mount the file.")
        args.extend(("--expert-profile", str(profile_path)))

    if host_mode == "ram" and not freeze:
        for flag, key in (
            ("--stage-min", "STAGE_MIN"),
            ("--stage-batch", "STAGE_BATCH"),
            ("--cache-warm", "CACHE_WARM"),
            ("--cache-budget", "CACHE_BUDGET"),
        ):
            val = os.environ.get(key, "").strip()
            if val and val != "0":
                args.extend((flag, val))

    if mtp_enabled:
        args.extend(("--mtp", "1"))
        args.extend(("--mtp-depth", os.environ.get("MTP_DEPTH", "3")))
        args.extend(("--mtp-floor", os.environ.get("MTP_FLOOR", "0.65")))
        args.extend(("--mtp-draft-vocab", os.environ.get("MTP_DRAFT_VOCAB", "49152")))
        args.extend(("--mtp-sample", "1" if _env_bool("MTP_SAMPLE", "1") else "0"))
    else:
        args.extend(("--mtp", "0"))

    return args


def main():
    args = engine_arguments()
    if sys.argv[1:] and sys.argv[1] == "--bench":
        os.execv(ENGINE, [ENGINE, *args, *sys.argv[1:]])
    if sys.argv[1:]:
        raise SystemExit("Unexpected arguments. Use --bench for an explicit benchmark run.")

    projector = os.environ.get("MMPROJ_FILE", "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf")
    if projector:
        path = MODEL / projector
        if not path.resolve().is_relative_to(MODEL) or not path.is_file():
            raise SystemExit(f"Pixtral projector is missing at {path}. Put it in MODEL_DIR or set MMPROJ_FILE to an empty string for text-only use.")
        args.extend(("--mmproj", str(path)))

    runtime = Path(tempfile.mkdtemp(prefix="nemochonk-"))
    config_path = runtime / "config.json"
    config = {
        "arch": "nemochonk",
        "exe": ENGINE,
        "args": args,
        "cwd": str(TERMINAL),
        "model_name": os.environ.get("MODEL_ALIAS", "nemochonk-nano-95b-a7b"),
        "tokenizer": str(runtime / "tokenizer"),
        "reasoning_effort": os.environ.get("REASONING_EFFORT", "low"),
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    if not os.environ.get("STRATA_API_KEY", "").strip():
        os.environ.pop("STRATA_API_KEY", None)

    os.chdir(TERMINAL)
    os.execv(sys.executable, [sys.executable, "-m", "serve.server", "--engine", "strata",
                             "--config", str(config_path), "--host", "0.0.0.0", "--port", "8096",
                             "--offline", "--strict-model"])


if __name__ == "__main__":
    main()
