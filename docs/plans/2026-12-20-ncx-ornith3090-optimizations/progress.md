# Progress Report: `ornith3090` Optimizations & DMTP5 GEMV Acceleration (`ncx`)

- **Branch:** `plan/ncx-ornith3090-optimizations` (from `main` `7eb5693`)
- **Last updated:** 2026-12-20
- **Test hardware (dev):** 1× RTX 3090 SM86 (24 GB VRAM) + WSL2 Debian (31 GiB RAM, `MODEL_DIR=T:\nemochonk-compact-strata`)
- **Validation policy (per maintainer):** No `262K` context length tests on this dev machine (avoids WSL2 paging). Every wave runs: CUDA/C++ unit tests & microbenchmarks, `64K` auto-reserve `'QUIT'` boot (`CONTEXT_TOKENS=65536`, `NCX_ELASTIC_KV=0`, `VRAM_RESERVE_MIB=256`, `DMTP5` + `Vision cpu`), `S1` **10/10** OpenAI smoke (`--case all` + `--case reasoning --reasoning-level high`), and warm-hit (`16K`, `NCX_RAM_GIB=22`, no vision) 3-repeat prose + coding A/B.
- **Note on WSL2 9P I/O:** On 31 GiB WSL2, `NCX_RAM_GIB=22` leaves `~8.72 GiB` of cold experts on the Windows `T:\` 9P mount. Cold misses dominate `B3` coding prompts (`hit ~ 0.89–0.91`), whereas repeated prose (`hit ~ 0.99`) isolates pure GPU/engine gains. Re-verify full zero-paging `B1–B4` (including `262K` needle & slots) on the **128 GB native Debian Linux** server.

---

## Wave Status Overview

| Wave | Optimization | Patch | Status | Key Measured Evidence | Commit |
| --- | --- | --- | --- | --- | --- |
| **0** | Baseline harness + `NCX_SPEC_MTP=1` on Ampere | — | **DONE (BASELINE)** | `ncx_bench_suite.py`, `S1` 10/10, 16K/32K/262K baseline captured | `ff6e99a` |
| **1** | `#1` Lossless non-greedy speculative rejection sampling (`temp > 0`) | `0004` | **KEEP** | `spectest` 10/10 (`TV≤0.01202`, `χ²p≥0.1853`); `Q1` 3/3 exact; `S1` 10/10; warm `B2b` **`+47.2%` HTTP / `+188%` eng** (`67.6→194.8 tok/s`, `mtp 84/85`), `B2a` **`+69.7%` eng** (`69.9→118.6 tok/s`) | `be9d94c` |
| **2** | `#2` Sort-free on-device CUDA sampler (`512T`, `float4`, radix `top_k`) | `0005` | **KEEP** | `sampletest --bench` 10/10 (`max_dp≤2.6e-8`): **`M=1` `7.14×`** (`503.6→70.6 µs/row`), **`M=6` `32.41×`** (`448.9→13.9 µs/row`); `64K` boot `6,314` slots; `S1` 10/10; warm `B2b` **`56.31→94.24 tok/s` (`+67.4%`)**, `B3_s` `+3.9%` HTTP / `+11.0%` eng, host `sample=0.00ms` | `6197b0b` |
| **3** | `#3` `Q8_0` DSA KV cache (default `NCX_KV_TYPE=q8_0`) | `0006` | **KEEP** | `kvtest` 8/8 (`cos=0.999979–0.999981`); **`1,280→800 B/tok/layer` (−37.5%)**; **`+116` hot slots @64K** (`6,314→6,430`, `~+464` @262K / `+1.05 GiB`); `16K` needle PASS; `S1` 10/10; 0% engine regression (`B1` `164.1` vs `163.9`, `mtp 63/63`) | `1ab3f37` |
| **4A** | `#4A` `BF16` GDP `ssm_hist` (verify rollback snapshots) | `0007` | **KEEP** | `gdptest_4a` PASS (1,000 steps + random rollback, `max_relL2=3.66e-3`); **`−96 MiB`**, **`+47` hot slots @64K** (`6,430→6,477`); `S1` 10/10; **all 5 A/B cases faster**: `B1` `+11.0%`, `B2a` `+5.6%`, `B2b` `+5.4%`, `B3_g` `+3.2%`, `B3_s` `+3.8%` | `11efc5c` |
| **4B** | `#4B` `BF16` live `g.ssm` | — | **DROP** | Roofline ceiling only `12 MiB / 936 GB/s = 12.8 µs/tok` (`0.16%` of 8 ms step, `~5` slots) — `12×` below `+2%` gate, plus long-ctx drift risk across `nc_gdp_t1_fused` / `nc_gdp_wy` | `11efc5c` |
| **5** | `#5` Dynamic verify window `HIST_SLOTS 8→16` (`consec_sat≥2`) | `dropped/0008` | **DROP** | Fixed `logit_rows=HIST_SLOTS` & `M<=16` in `run_lowbit`; `wintest` 7/7 & `S1` 10/10 passed, but `B3_g −7.7%`, `B3_j −5.3%`, `B3_s +6.6%` HTTP (`+8.6%` eng) < `+15%` gate and costs `−47` slots (`−96 MiB`). Archived to `dropped/`. | `6560300` |
| **6** | `Bonus` Quantized `DMTP5` 32K draft head (`Q4_H64` vs `Q6_B32`) | `0009` | **KEEP (`q4`)** | `dmtpbench` PASS: `Q4_H64` **`M=1` `72.8 µs` (`3.14×`)**, `M=4` `132.8 µs` (`1.74×`), **`54 MiB` (`−138 MiB`)**; **`+66` hot slots @64K** (`6,477→6,543`); `mtp 63/63` (100% accept!); `B2a` **`165.6→168.6` eng**, `B2b` **`165.2→168.0` eng**, `B3_g` **`+12.5%` eng**; `S1` 10/10 PASS. | *Wave 6* |

---

## Cumulative `64K` VRAM / Hot-Expert-Slot Progression (Dev RTX 3090, `VRAM_RESERVE_MIB=256`, `DMTP5` + `Vision cpu`)

| Stage | State Plan (GiB) | Hot Expert Slots (+128 scratch) | Delta vs Wave 2 |
| --- | ---: | ---: | ---: |
| **Wave 2** (`bf16` KV, `fp32` `ssm_hist`, `HIST_SLOTS=8`) | `0.86` (`0.65` actual) | `6,314` (`6,442/14,336`) | — |
| **Wave 3** (`q8_0` KV, `fp32` `ssm_hist`, `HIST_SLOTS=8`) | `0.63` (`0.42` actual) | `6,430` (`6,558/14,336`) | **`+116` slots** (`~+464` @262K) |
| **Wave 4A** (`q8_0` KV, `bf16` `ssm_hist`, `HIST_SLOTS=8`) | `0.54` (`0.42` actual) | **`6,477` (`6,605/14,336`)** | **`+163` slots** (`−96 MiB` vs W3) |
| **Wave 5** (`q8_0` KV, `bf16` `ssm_hist`, `HIST_SLOTS=16` — *dropped*) | `0.65` (`0.42` actual) | `6,430` (`6,558/14,336`) | `+116` slots *(gave back W4A's +47)* |
| **Wave 6 (Final, `q4` DMTP5 head, `HIST_SLOTS=8`)** | **`0.54` (`0.42` actual)** | **`6,543` (`6,671/14,336`)** | **`+229` slots (`~+577` @262K!)** |

---

## Key Technical Notes & Findings

1. **Ampere `NCX_SPEC_MTP` default:** Upstream `ncx_arch.hpp` leaves `spec_mtp = false` on RTX 3090/Ampere unless `NCX_SPEC_MTP=1`. Fixed in Wave 0.
2. **Non-greedy speculative decoding (`0004`):** Exact Leviathan rejection sampling works for both point-mass (`PRED`/`LOOK`) and 32K sparse (`DMTP5`) proposals with `0` diff on greedy (`temp=0`).
3. **GPU sort-free sampler (`0005`):** Eliminated `1.05 MiB/row` D2H + CPU `partial_sort(262144)` (`7.14×` at `M=1`, `32.41×` at `M=6`, host `sample` time → `0.00 ms`).
4. **Flag collision caught (`0006`):** Upstream already used `--kv` for `--info --kv`. Added `--kv-type` (and guarded `--kv` outside `info` mode).
5. **Env-vs-CLI precedence (`0007`+):** Moved `getenv("NCX_GDP_HIST_BF16")` and `getenv("NCX_SPEC_MAX_T")` before CLI parsing so explicit CLI flags override container env vars.
6. **Status:** **COMPLETE (`Status: done`).** All Waves `0 → 6` executed sequentially with explicit KEEP/DROP decisions. Final kept patch stack: `patches-ncx/0001..0007` + `0009`. Re-verify full zero-paging `B1–B4` at `262K` on the 128 GB native Debian Linux server.
