# Local Hyperoptimization Inference Framework

Production-grade multi-model local LLM hyperoptimization engine, patch overlay, cross-platform engineering knowledge base, and benchmarking framework.

Currently anchored on **Apple Silicon (M3 Pro · 18-core Apple9 Metal 3 GPU · 36 GB Unified Memory · 150 GB/s · macOS 14.6.1)** with flagship target **`Qwen4-35B-A3B-Cyber-Q4_K_M` (`qwen4exp`) + lossless `DFlash2` speculative decoding**, designed to generalize across dense, MoE, hybrid SSM/attention, VLM, and distributed non-Mac inference deployments **without further weight quantization**.

---

## Core Design Principles

1. **Roofline-First Engineering:** Every model begins with an exact GGUF byte-level audit ([`scripts/inspect_gguf.py`](scripts/inspect_gguf.py)) computing active bytes/token, sparse CPU-offloadable tables, GPU-wired working set, and physical memory-bandwidth ceiling.
2. **Zero Further Quantization:** All optimizations preserve exact weight precision and target output distribution. Any change that alters greedy outputs or degrades KL/perplexity beyond floating-point accumulation noise is rejected and logged.
3. **Hypothesis → Diff → Measure → Verify:** Every kernel tweak, runtime flag, memory-placement rule, and speculative drafter is recorded in [`docs/experiments/EXPERIMENTS.md`](docs/experiments/EXPERIMENTS.md) with reproducible commands, achieved GB/s (% of roofline), negative results, and lossless verification hashes.
4. **Clean Upstream Overlay:** Upstream `llama.cpp` (`03ab4fa`) stays clean; all 19 verified Metal/architecture optimizations are exported as reproducible git patches under [`patches/`](patches/) and rebuilt via [`scripts/apply_patches.sh`](scripts/apply_patches.sh).
5. **Cross-Project & Cross-Platform Reuse:** Both Apple Silicon findings ([`docs/architecture/metal-optimization-playbook.md`](docs/architecture/metal-optimization-playbook.md)) and non-Mac / multi-GPU / distributed findings ([`docs/architecture/cross-platform-distributed-findings.md`](docs/architecture/cross-platform-distributed-findings.md)) are explicitly tagged by verification status (`[VERIFIED-M3PRO]`, `[OBSERVED-STRATA-SRC]`, `[UNVERIFIED-DESIGN]`) for direct reuse across parallel projects.

---

## Measured End-to-End Results (`Qwen4-35B-A3B-Cyber-Q4_K_M`, M3 Pro · 36 GB · 150 GB/s)

| Profile | Decode Speed | Speedup vs Stock | % of 1-Tok 150 GB/s Roofline (`45.91 t/s`) | Lossless Verification |
|---|---|---|---|---|
| **Stock `llama.cpp` (`03ab4fa`)** | `25.71` (`bench`) / `26.30` (`cli` avg) | `1.00×` | `56.0–57.3%` | Canonical baseline |
| **Patched Metal AR (`0001..0010`)** | `27.47 t/s` (`cli` avg) | `1.05×` | `59.8%` | Exact AR kernels |
| **+ Exact Bit-Plane AR (`0001..0016`)** | **`30.34 t/s`** (`bench tg128`; `pp2048: 491.8`) | **`1.18×`** | **`66.1%`** | **3/3 greedy SHA-256 100% identical** |
| **Full Stack Chat (`0001..0018 + DFlash2 n=5 p=0.45 N_CB=1`)** | **`50.1 t/s`** canonical avg (`53.0 t/s` json; peak **`77.8 t/s`** math!) | **`1.90×`** (**`2.95×`** math!) | **`109.1%`** (**`169.5%`** math!) | `math` & `json` SHA-256 bit-identical |
| **Full Stack Code (`0001..0018 + DFlash2 n=5 N_CB=1`)** | **`67.37 t/s`** @ `58.4%` accept (**`58.04 ms/step`**, **`~72.8 t/s`** @ `64.9%`!) | **`2.62×`** (**`~2.83×`** eq.) | **`146.7%`** (**`~158.6%`** eq.) | Target GPU **`54.61 ms`** (`-7.57 ms` vs R1); **0/334 draft diffs** |
| **Multimodal Vision (`mmproj-BF16` + Bit-Plane AR)** | **`28.2 t/s`** gen (`229.5 t/s` img) | `1.10×` | `61.4%` | Accurately read benchmark chart PNG |

---

## Verified Patch Overlay (`patches/0001..0019`)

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
| `0011` | Fused Metal `DFlash2` dynamic depthwise conv (`360→20` ops) + skip anchor pos-0 logits/top-k | **-340 dispatches/draft step**, `-16.7%` drafter LM head/top-k work, `0` draft divergence |
| `0012` | 2-stage distributed-register SIMD parallel `TOP_K` (`160` TGs, 1 DRAM pass) | `DFlash2` `TOP_K [248320,5]` **1103.7 → 92.7 µs (11.91×, `-1.01 ms/step`)**, `534/534` pass |
| `0013` | `Q4_K` split `N_R0=8` register-cached `y` reuse (`ne00 == 512`) | `ffn_down_exps` **209.6 → 138.6 µs (1.51×, `-2.84 ms/step`, `179+ GB/s` eff)**, `275/275` pass |
| `0014` | Apple9 `Q8_0` (`nt=1,nsg=8` `K≥1024`; `nt=2,nsg=4` `K<1024`) + `BF16` `nt≤2` MMA tiling | Target GPU **60.65 → 56.71 ms (`-3.94 ms/step`)**, `ssm_out` `150.7 GB/s`, `377/377` pass |
| `0015` | `32×16` bank-conflict-free tiled coalesced F32 2D transpose copy (`nb01 == 4`) | 30× GDN `CONT conv_input` **24.9 → 7.4 µs (3.36×, `-0.53 ms/step`)**, `91/91` pass |
| `0016` | Opt-in `GGML_METAL_PROFILE=1` hardware `GPUStartTime/GPUEndTime` per-op profiler | Zero overhead when unset; exact microsecond GPU breakdown for any GGUF model |
| `0017` | Cold-DRAM `Q4_K` MoE `nr4_nsg4` (`T≥2`), `nsg=16` MMA tiling, Bit-Plane FP16 round-up bounds, 3 fusions (`-220` ops), dedicated `ka_queue` | `ffn_gate/up` **`1.50×`** (`-3.28 ms`), `hc_attn_dn` **`2.62×`**, 3 fusions **`-1.52 ms`**, target GPU **`54.61 ms`** (`-7.57 ms` vs R1), **`58.04 ms/step`** |
| `0018` | 2-level ARM64 NEON block-max pure-greedy argmax + profiler non-empty node advance fix | CPU greedy sampling **`61.9 → 30.3 ms` (`2.04×`)**, exact first-index tie-break, profiler parity fixed |
| `0019` | Barrier-free `NSG==1` `RMS_NORM`, `norm_gated` & `sigmoid_mul` fusions, Bit-Plane `simd_ballot`/coalesced `float4` Stage 2, `ka_queue` `in_flight` `IOGPU` guard, macOS `F_NOCACHE` MoE cache unlock | Target `N=6` median **`59.59 → 58.52 ms` (`-1.07 ms`)**, `RMS_NORM [128,16]` **`-13%`**, zero concurrent `IOGPU` keep-alive contention, `125/125` `Q8_0` + `61/61` `RMS_NORM` pass |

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
├── patches/                                           # 18 versioned git patches over llama.cpp (03ab4fa)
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
