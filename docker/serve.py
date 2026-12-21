"""Launch the pinned Strata HTTP server with either SM86 MXFP4 or Strata 0.2.35 ncx (.strata) backend."""

import json
import os
import sys
import tempfile
from pathlib import Path


MODEL = Path("/model")
TERMINAL = Path("/opt/strata/terminal")
SM86_ENGINE = "/usr/local/bin/strata-nemochonk"
NCX_ENGINE = "/usr/local/bin/strata-nemochonk-ncx"


def _env_bool(key: str, default: str) -> bool:
    return os.environ.get(key, default).strip().lower() in ("1", "true", "yes", "on")


def _sampling_defaults() -> dict:
    """Build Strata's optional config['sampling'] block from env vars (per-request fields always win)."""
    float_keys = (
        ("TEMPERATURE", "temperature"),
        ("TOP_P", "top_p"),
        ("MIN_P", "min_p"),
        ("PRESENCE_PENALTY", "presence_penalty"),
        ("REPETITION_PENALTY", "repetition_penalty"),
        ("FREQUENCY_PENALTY", "frequency_penalty"),
    )
    int_keys = (
        ("TOP_K", "top_k"),
        ("PENALTY_LAST_N", "penalty_last_n"),
        ("SEED", "seed"),
    )
    out = {}
    for env_key, cfg_key in float_keys:
        raw = os.environ.get(env_key, "").strip()
        if raw:
            out[cfg_key] = float(raw)
    for env_key, cfg_key in int_keys:
        raw = os.environ.get(env_key, "").strip()
        if raw:
            out[cfg_key] = int(raw)
    return out


def sm86_arguments():
    host_mode = os.environ.get("HOST_EXPERT_MODE", "ram").strip()
    freeze = _env_bool("FREEZE_CACHE", "0")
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
        ("--host-experts", "HOST_EXPERT_MODE", "ram"),
        ("--dense-quant", "DENSE_QUANT", "hybrid"),
        ("--ctx", "CONTEXT_TOKENS", "16384"),
        ("--chunk", "PREFILL_CHUNK", "256"),
        ("--vram-reserve-gb", "VRAM_RESERVE_GIB", "0.35"),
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
        args.extend(("--mtp-draft-vocab", os.environ.get("MTP_DRAFT_VOCAB", "0")))
        args.extend(("--mtp-sample", "1" if _env_bool("MTP_SAMPLE", "1") else "0"))
    else:
        args.extend(("--mtp", "0"))

    return args


def _resolve_model_file(env_key: str, default_name: str, required: bool = False) -> str | None:
    name = os.environ.get(env_key, default_name).strip()
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute():
        path = MODEL / path
    if not path.is_file():
        if required:
            raise SystemExit(f"Required file for {env_key} not found at {path}.")
        return None
    return str(path)


def ncx_arguments():
    pack = _resolve_model_file("STRATA_PACK", "NemoChonk-Nano-95B-A7B-Compact.strata", required=True)
    ram_gib = os.environ.get("NCX_RAM_GIB", "32").strip()
    args = [
        "--model", pack,
        "--trunk-quant", os.environ.get("TRUNK_QUANT", "hybrid").strip(),
        "--ctx", os.environ.get("CONTEXT_TOKENS", "65536").strip(),
        "--ram-gib", ram_gib,
        "--vram-reserve-mib", os.environ.get("VRAM_RESERVE_MIB", "256").strip(),
        "--prefix-cache", "1" if _env_bool("PREFIX_CACHE", "1") else "0",
        "--spec", "1" if _env_bool("NCX_SPEC", "1") else "0",
        "--spec-sample", "1" if _env_bool("NCX_SPEC_SAMPLE", "1") else "0",
        "--gpu-sample", "1" if _env_bool("NCX_GPU_SAMPLE", "1") else "0",
        "--kv-type", os.environ.get("NCX_KV_TYPE", "q8_0").strip().lower(),
        "--gdp-hist-bf16", "1" if _env_bool("NCX_GDP_HIST_BF16", "1") else "0",
        "--dmtp-head-quant", os.environ.get("NCX_DMTP_HEAD_QUANT", "q4").strip().lower(),
    ]
    cpu_experts = os.environ.get("NCX_CPU_EXPERTS", "auto").strip()
    if cpu_experts and cpu_experts.lower() != "auto":
        args.extend(("--cpu-experts", cpu_experts))
    if dmtp := _resolve_model_file("DMTP5_FILE", "NemoChonk-Nano-95B-A7B-DMTP5.strata"):
        args.extend(("--dmtp5", dmtp))
    return args


def main():
    backend = os.environ.get("ENGINE_BACKEND", "ncx").strip().lower()
    extra_config = {}
    if backend == "ncx":
        engine = NCX_ENGINE
        args = ncx_arguments()
        if sys.argv[1:] and sys.argv[1] in ("run", "s5check", "spec2", "spectest", "sampletest", "kvtest", "gdptest", "dmtpbench", "--bench"):
            sub = "run" if sys.argv[1] == "--bench" else sys.argv[1]
            os.execv(engine, [engine, sub, *args, *sys.argv[2:]])
        if sys.argv[1:]:
            raise SystemExit("Unexpected arguments for ncx backend. Use run/s5check/spec2.")
        if _env_bool("NCX_ELASTIC_KV", "0"):
            os.environ["NCX_ELASTIC_KV"] = "1"
        else:
            os.environ.pop("NCX_ELASTIC_KV", None)
        ram_gib = os.environ.get("NCX_RAM_GIB", "32").strip()
        extra_config["user_args"] = ["--ram-gib", ram_gib]
        if dmtp := _resolve_model_file("DMTP5_FILE", "NemoChonk-Nano-95B-A7B-DMTP5.strata"):
            extra_config["nemochonk_dmtp5"] = dmtp
            if _env_bool("NCX_SPEC", "1"):
                os.environ.setdefault("NCX_SPEC_MTP", "1")
        if vision := _resolve_model_file("VISION_PACK", "NemoChonk-Nano-95B-A7B-Vision.strata"):
            mode = os.environ.get("VISION_MODE", "cpu").strip().lower()
            args.extend(("--vision", vision, "--vision-mode", mode))
            extra_config["nemochonk_vision"] = vision
            if mode in ("cpu", "gpu"):
                extra_config["nemochonk_vision_device"] = mode
            if mode == "cpu":
                extra_config["nemochonk_vision_ram_gib"] = 3.5
        runtime = Path(tempfile.mkdtemp(prefix="nemochonk-ncx-"))
        tokenizer = str(runtime / "tokenizer")
    elif backend == "sm86":
        engine = SM86_ENGINE
        args = sm86_arguments()
        if sys.argv[1:] and sys.argv[1] == "--bench":
            os.execv(engine, [engine, *args, *sys.argv[1:]])
        if sys.argv[1:]:
            raise SystemExit("Unexpected arguments. Use --bench for an explicit benchmark run.")
        projector = os.environ.get("MMPROJ_FILE", "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf")
        if projector:
            path = MODEL / projector
            if not path.resolve().is_relative_to(MODEL) or not path.is_file():
                raise SystemExit(
                    f"Pixtral projector is missing at {path}. Put it in MODEL_DIR or set MMPROJ_FILE to an empty string for text-only use."
                )
            args.extend(("--mmproj", str(path)))
        runtime = Path(tempfile.mkdtemp(prefix="nemochonk-"))
        tokenizer = str(runtime / "tokenizer")
    else:
        raise SystemExit(f"Unknown ENGINE_BACKEND '{backend}' (expected sm86 or ncx).")

    config_path = runtime / "config.json"
    config = {
        "arch": "nemochonk",
        "exe": engine,
        "args": args,
        "cwd": str(TERMINAL),
        "model_name": os.environ.get("MODEL_ALIAS", "nemochonk-nano-95b-a7b"),
        "tokenizer": tokenizer,
        "log": str(runtime / "engine.log"),
        "reasoning_effort": os.environ.get("REASONING_EFFORT", "low"),
        **extra_config,
    }
    if sampling_defaults := _sampling_defaults():
        config["sampling"] = sampling_defaults
    config_path.write_text(json.dumps(config), encoding="utf-8")
    if not os.environ.get("STRATA_API_KEY", "").strip():
        os.environ.pop("STRATA_API_KEY", None)

    os.chdir(TERMINAL)
    os.execv(sys.executable, [sys.executable, "-m", "serve.server", "--engine", "strata",
                             "--config", str(config_path), "--host", "0.0.0.0", "--port", "8096",
                             "--offline", "--strict-model"])


if __name__ == "__main__":
    main()
