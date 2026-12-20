"""Launch the pinned Strata HTTP server with the SM86 NemoChonk worker."""

import json
import os
import sys
import tempfile
from pathlib import Path


MODEL = Path("/model")
TERMINAL = Path("/opt/strata/terminal")
ENGINE = "/usr/local/bin/strata-nemochonk"


def engine_arguments():
    args = ["--model", str(MODEL), "--placement", "split", "--split-fast", "--freeze-cache"]
    settings = (
        ("--host-experts", "HOST_EXPERT_MODE", "mmap"),
        ("--dense-quant", "DENSE_QUANT", "q6trunk"),
        ("--ctx", "CONTEXT_TOKENS", "4096"),
        ("--chunk", "PREFILL_CHUNK", "32"),
        ("--vram-reserve-gb", "VRAM_RESERVE_GIB", "1.25"),
        ("--cpu-threads", "CPU_THREADS", "12"),
        ("--mtp", "MTP", "0"),
        ("--mtp-depth", "MTP_DEPTH", "3"),
    )
    for flag, key, default in settings:
        args.extend((flag, os.environ.get(key, default)))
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
