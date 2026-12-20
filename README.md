# NemoChonk Strata on RTX 3090

This repository currently packages the native Strata SM86 benchmark engine. Its pinned source is [alesha-pro/Strata `5876228`](https://github.com/alesha-pro/Strata/commit/5876228bdf55d9b6a699731255db049396f0d8ea). The Docker build applies the patches in filename order and compiles CUDA for SM86. Model files are mounted read-only and stay outside the repository.

## Build and test on Debian WSL2

```sh
bash scripts/stage-model.sh /mnt/g/nemochonk-strata-3090-model
cp .env.example .env
# Set MODEL_DIR in .env to the checkpoint directory above.
docker compose build benchmark
docker compose run --rm --entrypoint mmap_check benchmark /model
docker compose run --rm --entrypoint nc_unit_test benchmark
docker compose run --rm --entrypoint lowbit_test benchmark
DENSE_QUANT=q6trunk docker compose run --rm benchmark
DENSE_QUANT=q4trunk docker compose run --rm benchmark
```

The staging script pins the official Mistral checkpoint revision and checks SHA-256 on each tensor shard before publishing its final filename. An interrupted download can be resumed by rerunning the same command. [Official checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)

Both trunk presets select the GDP projections and shared and dense FFNs. `q6trunk` uses block-32 Q6, while `q4trunk` uses block-64 Q4 with a Walsh–Hadamard transform. The engine uses packed SM86 decode kernels for small batches and expands into BF16 scratch for larger batches. Both presets use the existing Q8 policy for the remaining eligible linear weights and the LM head. The routed experts follow the original MXFP4 loader. `--freeze-cache` avoids keeping an additional host copy of permanently resident experts and gives a stable placement for repeated comparisons.

Compose defaults to `HOST_EXPERT_MODE=mmap`, a 256-token context, a 32-token prefill chunk, and an 8 GiB container memory limit. The mmap path reads cold MXFP4 weights and scales directly from the official safetensors so Linux can reclaim file-cache pages under pressure. For a machine with enough private RAM, set `HOST_EXPERT_MODE=ram` and raise `HOST_MEMORY_LIMIT` to compare the original arena. Mapped mode requires static expert placement with staging disabled. It checks `VRAM_RESERVE_GIB` before explicit device allocations, including temporary buffers used when packing the trunk.

## Upstream findings

- Strata 0.2.35 resolves to commit [`1503ce9`](https://github.com/Niko1221/Strata/commit/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2). It ships a native Pixtral tower and HTTP serving with a one-slot NemoChonk endpoint. The SM86 branch is the baseline for its Ampere split path and has a local CLI and line protocol. [Release notes](https://www.stratat.com/en/releases/v0.2.35)
- The SM86 branch's PR 45 adds packed trunk loading and embedded MTP for the ggml-org GGUF distribution. This build takes the official safetensors path to retain the native checkpoint and has no dependency on the PR. [Strata PR 45](https://github.com/alesha-pro/Strata/pull/45)
- TandemEngine's 49,152-row draft projection is 18.75% of Strata's 262,144-token vocabulary. A Strata port can map shortlist row indices back to original token IDs before verification. The split verifier must continue to score the full vocabulary and preserve its existing rollback. If adaptive confidence uses only shortlist logits, its normalization and thresholds need independent calibration. Tandem's NVFP4 implementation targets a different GPU class. An SM86 experiment can use the same shortlist with the native packed linear kernels, then measure acceptance, draft time, verification time, and final token equality against full-head greedy decoding. [TandemEngine NemoChonk notes](https://tandemengine.0xbakeer.com/latest/nemochonk-nano-95b-a7b/)

## ARROW results

| Check | Observed result |
| --- | --- |
| CUDA compile and link | CUDA 12.8.93 under Debian WSL2. `cuobjdump` listed two `sm_86` cubins in `strata-nemochonk`. |
| Upstream CUDA suite | Passed on the RTX 3090. The two-GPU peer test was skipped. |
| Packed Q4 and Q6 float-output dispatch | Both passed for K = 384, 1536, 3072, 4096, and 12288 with one to five rows. Maximum absolute errors across this deterministic fixture were 0.187439 for Q4 and 0.023376 for Q6. |
| CUDA linear timing, N = K = 3072 | Q4/Q6 took 15.55/15.63 µs at one row, 15.01/14.48 µs at four rows, and 63.58/64.70 µs at five rows. Each result is the mean of 200 calls after 20 warmup calls. |
| Official checkpoint and mapped experts | All four shards passed SHA-256 verification. A CPU-only test in Debian/Docker matched the mapped MXFP4 payloads and scales byte for byte against ordinary reads for one expert group per shard, including an MTP expert. The native engine reported 60,861 tensors in the four shards. |

Full-checkpoint decode, model quality, and sustained generation throughput still need measurement. The OpenAI HTTP integration, native image requests, tool calling, SSE, and multi-sequence scheduling are pending.
