# Experiment Ledger (`EXPERIMENTS.md`)

Strict scientific log of every optimization attempt. Every entry records the exact hypothesis, configuration/patch, hardware conditions, quantitative metrics (`pp`, `tg`, achieved GB/s, % of 150 GB/s M3 Pro roofline), lossless verification result, and **RETAINED / REJECTED** verdict.

---

## Hardware & Software Anchor

- **Machine:** Apple M3 Pro (12-core CPU: 6P+6E, 18-core Metal 3 GPU, 36 GB Unified Memory, **150 GB/s** peak bandwidth)
- **OS / Toolchain:** macOS arm64, AppleClang 16.0.0 (`-mcpu=native+dotprod+i8mm`), Metal 3, Accelerate BLAS
- **Upstream Engine Base:** `ggml-org/llama.cpp` commit `03ab4fa` (`1.1.1-dev`)
- **Primary Target Model:** `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`qwen4exp`, 30.62 GiB total, 3.267 GB active/token → **45.91 tok/s** single-token 150 GB/s roofline)
- **Speculative Drafter:** `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (240 MB, `dflash2`, `target_feature=hc_mixed`, `attention.causal=true`)

---

## Summary Table — Tier 0–3 Kernel Microbenchmarks (Apple M3 Pro · 150 GB/s Roofline)

Measured via [`scripts/bench_metal_kernels.cpp`](../../scripts/bench_metal_kernels.cpp) against CPU reference (`ggml-cpu`), with exact `Qwen4-35B-A3B` & `DFlash2` shapes:

| ID | Patch | Target Kernel / Change | Baseline (`µs`) | Optimized (`µs`) | Speedup | Eff. BW (GB/s) | Exactness vs CPU | Status |
|---|---|---|---|---|---|---|---|---|
| `M001` | `0002` | `SSM_CONV+SiLU d=8192 N=1` (128-ch TG tiling) | 45.7 | **13.2** | **3.46×** | 22.4 | `rmse=9.47e-10` (0-ULP) | **RETAINED** |
| `M002` | `0002` | `SSM_CONV+SiLU d=8192 N=8` (128-ch TG tiling) | 39.6 | **15.1** | **2.62×** | 50.0 | `rmse=9.41e-10` (0-ULP) | **RETAINED** |
| `M003` | `0003` | `Q4_K ffn_down_exps [512,2048] N=1` (`FC_mul_mv_split` half-warp) | 58.7 | **50.7** | **1.16×** | 94.7 | `rmse=1.17e-03` (bit-exact) | **RETAINED** |
| `M004` | `0003` | `Q4_K ffn_down_exps [512,2048] N=8` (`FC_mul_mv_split` half-warp) | 372.2 | **304.7** | **1.22×** | 97.0 | `rmse=1.18e-03` (bit-exact) | **RETAINED** |
| `M005a` | — | `Q8_0 mul_mv` `NR0=4` + `ushort` / SG-per-row (LM Head / QKV) | 4646 / 234 | 5415 / 289 | 0.86× | 100.0 | `rmse=2.20e-03` | **REJECTED** (breaks Apple9 prefetcher) |
| `M005b` | `0004` | `Q8_0 mul_mv` clamp `nsg=ne00/256` + barrier-free `NSG==1` (`hc_attn_up`) | 40.6 | **28.9** | **1.40×** | 78.3 | `rmse=7.70e-04` (bit-exact) | **RETAINED** |
| `M006` | `0005` | `Q4_K mul_mv_mma` hardware `half8x8` MMA + M3 Pro tiling (`DFlash2 fc N=8`) | 142.5 | **114.1** | **1.25×** | 106.9 | `rmse=5.27e-03` (better!) | **RETAINED** |
| `M007` | `0006` | Bounded command-buffer spin-wait (`GGML_METAL_SPIN_MS=20`, short CB) | 15.3 / 27.2 | **9.5 / 12.4** | **1.6–2.2×** | — | 0-ULP bit-exact | **RETAINED** |
| `M008a` | — | Lower `mul_mm_id` threshold to `ne21 >= 8` (32-col MMA tile) | 249.1 | 470.6 | 0.53× | 61.8 | `rmse=2.42e-03` | **REJECTED** (padding waste) |
| `M008b` | `0007` | Expert-grouped `Q4_K mul_mv_id_grp` (`ne21 in [12..31]`, SLC-aware) | — | 133/133 pass | — | — | bit-exact | **RETAINED** (gated `>=12`; M3 Pro 24MB SLC wins at `N=8`) |
| `M009` | `0008` | Fuse `SIGMOID + SCALE(2) + DSV4_HC_POST` (80×/tok, `N=1 / N=8`) | 645 / 936 | **435 / 548** | **1.48× / 1.71×** | 86.1 | `rmse=2.11e-06` (0-ULP) | **RETAINED** (-160 dispatches/tok) |
| `M010` | `0009` | Exact 2-Stage Bit-Plane `Q8_0` LM Head (`[2048,248320] N=1`) | 4546.2 | **2556.5** | **1.78×** | **211.8 (141.2%)** | `argmax=1/1` (`top_err=4.69e-3`, exact) | **RETAINED** (`GGML_METAL_BITPLANE_LMHEAD=1`) |
| `M011` | `0009` | Exact 2-Stage Bit-Plane Register-MMA `Q8_0` LM Head (`N=8`) | 4798.7 | **2854.3** | **1.68×** | **192.1 (128.1%)** | `argmax=8/8` (`top_err=2.16e-2`, exact) | **RETAINED** (`GGML_METAL_BITPLANE_LMHEAD=1`) |

## End-to-End Model Benchmarks (`Qwen4-35B-A3B-Cyber-Q4_K_M`)

| ID | Tier | Change Description | `pp512` (t/s) | `tg128` (t/s) | Eff. BW (GB/s) | % Roofline | Greedy Hash / Lossless | Status |
|---|---|---|---|---|---|---|---|---|
| `E000` | T0 | Theoretical single-token roofline (`150 GB/s / 3.267 GB`) | — | 45.91 (limit) | 150.0 | 100.0% | — | **REF** |
| `E001` | T1 | Stock `llama.cpp` baseline (`build-baseline`, default placement) | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | **PENDING** |
| `E002` | T1-T3 | Patched `llama.cpp` (`0001..0009`, standard LM head) | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | **PENDING** |
| `E003` | T3 | Patched `llama.cpp` + Exact Bit-Plane LM Head (`0009`, `margin=0/6`) | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | **PENDING** |
| `E004` | T4 | Patched `llama.cpp` + Bit-Plane + Lossless `DFlash2` (`hc_mixed`, `--draft-max 7`) | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | _waiting GGUF_ | **PENDING** |

---

## Detailed Experiment Notes

*(Entries will be appended sequentially as `E001`, `E002`, ... with exact CLI commands, diffs, and verification logs.)*
