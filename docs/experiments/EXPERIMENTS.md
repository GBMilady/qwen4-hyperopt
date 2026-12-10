# Experiment Ledger (`EXPERIMENTS.md`)

Strict scientific log of every optimization attempt. Every entry records the exact hypothesis, configuration/patch, hardware conditions, quantitative metrics (`pp`, `tg`, achieved GB/s, % of 150 GB/s M3 Pro roofline), lossless verification result, and **RETAINED / REJECTED** verdict.

---

## Hardware & Software Anchor

- **Machine:** Apple M3 Pro (12-core CPU: 6P+6E, 18-core Metal 3 GPU, 36 GB Unified Memory, **150 GB/s** peak bandwidth)
- **OS / Toolchain:** macOS arm64, AppleClang 16.0.0 (`-mcpu=native+dotprod+i8mm`), Metal 3, Accelerate BLAS
- **Upstream Engine Base:** `ggml-org/llama.cpp` commit `03ab4fa` (`1.1.1-dev`)
- **Primary Target Model:** `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`qwen4exp`, 30.62 GiB total, 3.17 GB active/token → **47.3 tok/s** single-token 150 GB/s roofline)
- **Speculative Drafter:** `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (240 MB, `dflash2`, `target_feature=hc_mixed`, `attention.causal=true`)

---

## Summary Table

| ID | Tier | Change Description | `pp512` (t/s) | `tg128` (t/s) | Eff. BW (GB/s) | % Roofline | Greedy Hash / Lossless | Status |
|---|---|---|---|---|---|---|---|---|
| `E000` | T0 | Theoretical single-token roofline (`150 GB/s / 3.17 GB`) | — | 47.30 (limit) | 150.0 | 100.0% | — | **REF** |
| `E001` | T1 | Stock `llama.cpp` baseline (`-ngl 99`, default placement) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | **PENDING** |
| `E002` | T1 | CPU/mmap offload of sparse tables (`per_layer_token_embd`, `token_embd`) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | **PENDING** |

---

## Detailed Experiment Notes

*(Entries will be appended sequentially as `E001`, `E002`, ... with exact CLI commands, diffs, and verification logs.)*
