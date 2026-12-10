# Local Hyperoptimization Inference Framework

Production-grade multi-model local LLM hyperoptimization engine, patch overlay, and benchmarking framework.
Currently anchored on **Apple Silicon (M3 Pro · 18-core GPU · 36 GB Unified Memory · 150 GB/s)** with flagship target **`Qwen4-35B-A3B-Cyber-Q4_K_M` (`qwen4exp`) + lossless `DFlash2` speculative decoding**, designed to generalize across dense, MoE, hybrid SSM/attention, VLM, and future model lineages without further weight quantization.

## Core Design Principles

1. **Roofline-First Engineering:** Every model begins with an exact GGUF byte-level audit (`scripts/inspect_gguf.py`) computing active bytes/token, sparse CPU-offloadable tables, GPU-wired working set, and physical memory-bandwidth ceiling.
2. **Zero Further Quantization:** All optimizations preserve exact weight precision and target model output distribution. Any change that alters greedy outputs or degrades KL/perplexity beyond floating-point accumulation noise is rejected.
3. **Hypothesis → Diff → Measure → Verify:** Every kernel tweak, runtime flag, memory-placement rule, and speculative drafter is recorded in [`docs/experiments/EXPERIMENTS.md`](docs/experiments/EXPERIMENTS.md) with reproducible commands, achieved GB/s (% of roofline), and lossless verification hashes.
4. **Clean Upstream Overlay:** Upstream `llama.cpp` stays clean; our custom Metal kernels, architecture fixes (e.g., `qwen4exp` `hc_mixed` DFlash2 hook), and M3 Pro optimizations are exported as reproducible git patches under [`patches/`](patches/).

## Repository Structure

```text
.
├── README.md                                  # Framework overview & quickstart
├── docs/
│   ├── architecture/
│   │   ├── framework-design.md                # Multi-model optimization methodology & tiers
│   │   └── metal-qwen4-kernel-audit.md        # Deep audit of ggml-metal + qwen4exp + DFlash2
│   ├── experiments/
│   │   └── EXPERIMENTS.md                     # Quantitative experiment log (keep/reject ledger)
│   └── references/
│       └── strata-analysis.md                 # Architectural study of Niko1221/Strata
├── patches/                                   # Versioned patches applied over upstream llama.cpp
├── scripts/
│   ├── inspect_gguf.py                        # Universal GGUF byte-audit & roofline calculator
│   └── bench_suite.py                         # Reproducible benchmark + lossless equivalence verifier
├── benchmarks/                                # Machine-readable JSON benchmark artifacts
└── llama.cpp/                                 # (gitignored) Local engine build tree
```

## Target Hardware Profile (Reference Node)

| Parameter | Value |
|---|---|
| SoC | Apple M3 Pro (ARM64) |
| CPU | 12 cores (6 Performance + 6 Efficiency), `dotprod` + `i8mm` + Apple AMX |
| GPU | 18-core Apple GPU (Metal 3, Dynamic Caching, SIMD width 32) |
| Unified Memory | 36 GB LPDDR5-6400 (192-bit bus) |
| Peak Memory Bandwidth | **150 GB/s** |
| Default Wired GPU Cap | ~75% of RAM (~27 GB when `iogpu.wired_limit_mb=0`) |

## Quickstart

```bash
# 1. Inspect any GGUF and calculate its physical roofline
python3 scripts/inspect_gguf.py Qwen4-35B-A3B-Cyber-Q4_K_M.gguf --bw 150

# 2. Run reproducible benchmark + lossless greedy-output verification
python3 scripts/bench_suite.py --tag baseline --model Qwen4-35B-A3B-Cyber-Q4_K_M.gguf
```
