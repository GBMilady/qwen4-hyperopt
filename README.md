# Local Hyperoptimization Inference Framework

Production-grade multi-model local LLM hyperoptimization engine, patch overlay, cross-platform engineering knowledge base, and benchmarking framework.

Currently anchored on **Apple Silicon (M3 Pro · 18-core Apple9 Metal 3 GPU · 36 GB Unified Memory · 150 GB/s · macOS 14.6.1)** with flagship target **`Qwen4-35B-A3B-Cyber-Q4_K_M` (`qwen4exp`) + lossless `DFlash2` speculative decoding**, designed to generalize across dense, MoE, hybrid SSM/attention, VLM, and distributed non-Mac inference deployments **without further weight quantization**.

---

## Core Design Principles

1. **Roofline-First Engineering:** Every model begins with an exact GGUF byte-level audit ([`scripts/inspect_gguf.py`](scripts/inspect_gguf.py)) computing active bytes/token, sparse CPU-offloadable tables, GPU-wired working set, and physical memory-bandwidth ceiling.
2. **Zero Further Quantization:** All optimizations preserve exact weight precision and target output distribution. Any change that alters greedy outputs or degrades KL/perplexity beyond floating-point accumulation noise is rejected and logged.
3. **Hypothesis → Diff → Measure → Verify:** Every kernel tweak, runtime flag, memory-placement rule, and speculative drafter is recorded in [`docs/experiments/EXPERIMENTS.md`](docs/experiments/EXPERIMENTS.md) with reproducible commands, achieved GB/s (% of roofline), negative results, and lossless verification hashes.
4. **Clean Upstream Overlay:** Upstream `llama.cpp` (`03ab4fa`) stays clean; all 10 verified Metal/architecture optimizations are exported as reproducible git patches under [`patches/`](patches/) and rebuilt via [`scripts/apply_patches.sh`](scripts/apply_patches.sh).
5. **Cross-Project & Cross-Platform Reuse:** Both Apple Silicon findings ([`docs/architecture/metal-optimization-playbook.md`](docs/architecture/metal-optimization-playbook.md)) and non-Mac / multi-GPU / distributed findings ([`docs/architecture/cross-platform-distributed-findings.md`](docs/architecture/cross-platform-distributed-findings.md)) are explicitly tagged by verification status (`[VERIFIED-M3PRO]`, `[OBSERVED-STRATA-SRC]`, `[UNVERIFIED-DESIGN]`) for direct reuse across parallel projects.

---

## Measured End-to-End Results (`Qwen4-35B-A3B-Cyber-Q4_K_M`, M3 Pro · 36 GB · 150 GB/s)

| Profile | Decode Speed | Speedup vs Stock | % of 1-Tok 150 GB/s Roofline (`45.91 t/s`) | Lossless Verification |
|---|---|---|---|---|
| **Stock `llama.cpp` (`03ab4fa`)** | `25.71` (`bench`) / `26.30` (`cli` avg) | `1.00×` | `56.0–57.3%` | Canonical baseline |
| **Patched Metal AR (`0001..0010`)** | `27.47 t/s` (`cli` avg) | `1.05×` | `59.8%` | Exact AR kernels |
| **+ Exact Bit-Plane LM Head (`0009`)** | `28.97 t/s` (`cli` avg) | `1.10×` | `63.1%` | **3/3 greedy SHA-256 100% identical** |
| **Full Stack Chat (`DFlash2 n=5 + BP + N_CB=2`)** | **`47.80 t/s`** avg (peak **`52.3 t/s`** math) | **`1.82×`** (`1.96×` math) | **`104.1%`** (`113.9%` math) | **3/3 greedy SHA-256 100% identical** |
| **Full Stack Code (`DFlash2 n=5 + BP + N_CB=2`)** | **`66.61 t/s`** (`64.94%` accept) | **`2.59×`** | **`145.1%`** | **0/949 draft diffs (`308/200 == 308/200`)** |
| **Multimodal Vision (`mmproj-BF16` + Bit-Plane AR)** | **`28.2 t/s`** gen (`229.5 t/s` img) | `1.10×` | `61.4%` | Accurately read benchmark chart PNG |

---

## Verified Patch Overlay (`patches/0001..0010`)

| # | Patch | Verified Impact (M3 Pro · 150 GB/s) |
|---|---|---|
| `0001` | `DFlash2` `dflash.target_feature=hc_mixed` + all-SWA drafter `is_swa_bounded` fix | Unlocks lossless `DFlash2` speculative decoding (`--spec-draft-n-max 5` optimal on M3 Pro MoE) |
| `0002` | `SSM_CONV` 128-channel threadgroup tiling (`ne1 < 128`) | **45.7 → 11.8 µs (3.87×)** `N=1`; **39.6 → 15.1 µs (2.62×)** `N=8` |
| `0003` | `Q4_K` compile-time `FC_mul_mv_split` half-warp dual-row (`ne00 == 512`) | `ffn_down_exps` **58.7 → 49.0 µs (+20%)** `N=1`; **372.2 → 300.5 µs (+24%)** `N=8` |
| `0004` | `Q8_0 mul_mv` `nsg = min(4, max(1, ne00/256))` + barrier-free `NSG==1` | `hc_attn_up` **40.6 → 28.9 µs (+40%)**; `ssm_out` up to **145 GB/s (96.6% peak)** |
| `0005` | Hardware `simdgroup_half8x8` `Q4_K mul_mv_mma` + M3 Pro 18-core `NSG` tiling | `DFlash2 fc N=8` **142.5 → 114.9 µs (+24%)**, lower RMSE |
| `0006` | Bounded command-buffer spin-wait (`GGML_METAL_SPIN_MS=20`, ARM64 `yield`) | Short CB sync **15.3 → 9.5 µs** (`N=1`), **27.2 → 12.4 µs** (`N=8`) |
| `0007` | Expert-grouped `Q4_K mul_mv_id_grp` gated to M3 Pro SLC crossover `ne21 ∈ [12..31]` | Zero-padding expert reuse (`133/133` tests passing) |
| `0008` | Graph fusion `SIGMOID + SCALE(2.0) + DSV4_HC_POST` (`FC_dsv4_hc_post_sig2`) | **-160 Metal dispatches/tok**; **645 → 437 µs (1.48×)** `N=1`, **936 → 545 µs (1.72×)** `N=8` |
| `0009` | Exact 2-Stage Bit-Plane `Q8_0` LM Head (`N=1` scalar + `N=2..8` direct-register MMA) | **4546 → 2557 µs (1.78×, 212 GB/s eff)** `N=1`; **4799 → 2804 µs (1.71×, 196 GB/s eff)** `N=8`; **100% exact argmax** |
| `0010` | macOS 14+ `useResource:` GPU residency keep-alive (`250 ms`) with VM pressure backoff | Eliminates 400–1000 ms post-idle GPU page eviction stalls on Sonoma & Sequoia |

---

## Repository Structure

```text
.
├── README.md                                          # Framework overview, patch catalog & quickstart
├── docs/
│   ├── architecture/
│   │   ├── framework-design.md                        # 5-tier multi-model optimization methodology
│   │   ├── metal-qwen4-kernel-audit.md                # Deep audit of ggml-metal + qwen4exp + DFlash2
│   │   ├── metal-optimization-playbook.md             # Apple Silicon Metal wins & rejected dead-ends
│   │   └── cross-platform-distributed-findings.md     # CUDA/HIP/XPU & distributed inference knowledge base
│   ├── experiments/
│   │   └── EXPERIMENTS.md                             # Quantitative experiment log (keep/reject ledger)
│   └── references/
│       └── strata-analysis.md                         # Full source audit of Niko1221/Strata (0.2.29)
├── patches/                                           # 10 versioned git patches over llama.cpp (03ab4fa)
├── scripts/
│   ├── apply_patches.sh                               # Reproducible patch-apply + native Release builder
│   ├── run_qwen4_m3pro.sh                             # Turnkey lossless launcher (CLI / Server / Vision)
│   ├── inspect_gguf.py                                # Universal GGUF byte-audit & roofline calculator
│   ├── bench_suite.py                                 # End-to-end llama-bench + greedy SHA-256 verifier
│   ├── bench_metal_kernels.cpp                        # Exact-shape Metal microbenchmark + CPU verifier
│   └── bench_bitplane_lmhead.mm                       # Standalone bit-plane Q8_0 LM head math verifier
├── benchmarks/                                        # Microbenchmark & end-to-end result snapshots
├── build-baseline/                                    # (gitignored) Pristine stock llama.cpp for A/B testing
├── llama.cpp/                                         # (gitignored) Patched engine build tree
└── references/                                        # (gitignored) Cloned reference engines (Strata)
```

---

## Quickstart

```bash
# 1. Build patched native Apple Silicon binaries (add REAPPLY=1 to replay from upstream 03ab4fa)
RUN_TESTS=1 ./scripts/apply_patches.sh

# 2. Inspect any GGUF and calculate its physical roofline
python3 scripts/inspect_gguf.py Qwen4-35B-A3B-Cyber-Q4_K_M.gguf --bw 150

# 3. Launch Qwen4-35B-A3B with full lossless acceleration (DFlash2 + Bit-Plane LM Head + Keep-Alive)
./scripts/run_qwen4_m3pro.sh --mode dflash2-max -- -p "Explain Apple9 simdgroup MMA:" -n 256

# 4. Launch OpenAI-compatible server with vision support
./scripts/run_qwen4_m3pro.sh --mode server --vision --port 8080

# 5. Run reproducible end-to-end A/B benchmark + greedy SHA-256 equivalence check
python3 scripts/bench_suite.py --tag patched --model Qwen4-35B-A3B-Cyber-Q4_K_M.gguf
```
