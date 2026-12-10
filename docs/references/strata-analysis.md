# Strata Inference Engine: Production Engineering Analysis & Transferability Reference

**Target Repository:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License)  
**Analyzed Snapshot:** Commit `7db5058` · Release `0.2.29` · Engine `0.1.78` (`0.1.75.1-metal`)  
**Local Mirror:** `/Volumes/External NVMe/Models/references/strata`  
**Audience:** Engineering team building our **Multi-Model Local Hyperoptimization Inference Framework** (primary target: Apple Silicon M3 Pro — 18-core GPU, 36 GB Unified Memory, 150 GB/s — plus `llama.cpp` / `ggml-metal`, `qwen4exp` / Qwen4-35B-A3B without further weight quantization, and portable generalization across NVIDIA/AMD/Apple GPUs and future dense/MoE/hybrid/VLM lineages).

---

## 1. Executive Summary & Lineage

### 1.1 What Strata Is
Strata is a production, MIT-licensed C++20 multi-backend local LLM inference engine (`CUDA`, `HIP`, `Metal`, `SYCL`, `CPU`) designed specifically to run ultra-sparse Mixture-of-Experts (MoE) and hybrid linear-attention/SSM models at high speed on consumer hardware where full weights exceed VRAM or unified memory.

Unlike thin wrappers around `llama.cpp`, Strata owns its entire hot path:
- **Zero-`ggml` Release Engine:** On Metal (`engine/metal/CMakeLists.txt:192-201`) and x86/ARM CPU (`-DSTRATA_OWN_CPU_QUANT=ON`, `engine/CMakeLists.txt:188-193`), release builds link **zero `ggml-base` / `ggml-cpu`** and **zero `llama.cpp` MMQ** (`engine/CMakeLists.txt:111-112`, enforced by CI in `tools/test_check_no_ggml.py` and `tools/test_check_no_mmq.py`). Vendored `third_party/strata-ggml` (pinned to `llama.cpp` `3cf03257`) is retained strictly as a bit-exact test oracle and legacy fallback.
- **First-Class `qwen4exp` (`Qwen4-35B-A3B`) & Hybrid SSM Support:** Strata directly implements Qwen3.8-Flash-Next (`48L, 512E top-10`), **Qwen4-35B-A3B (`q4_lite`: `40L, 256E top-8, n_embd=2048, n_ff=512, hc=4, hc_lr=256, 32 GDN value heads / 16 key heads, 10 QSA layers 16:2 heads, PLE n-gram table`)**, Qwen3.6-35B-A3B (`qwen35moe`), Tencent Hy4-Flash (`LatentMoE` + engram), Inkling 2 Mini, and Ling32.
- **Dual Runtime Paths for Qwen4:**
  1. `strata` compiled with `-DSTRATA_GEOMETRY=q4_lite` (reads GGUF weights — Unsloth `UD-*`, ISTA-DASLab `GSQ-RCO-*` — or `.strata` Q4S experts via `STRATA_HAVE_Q4S`).
  2. `strata-q4-lite` (`engine/src/q4lite/`, 153 files) — a dedicated hyper-optimized Qwen4-35B-A3B engine for `.strata` packs featuring Blackwell/Ampere/RDNA3/Strix Halo specializations (`SealKV`, `SpecMoEOff++`, `MonoMoE SwapAB`, 2-sublayer PDL megakernels, CoW radix paged KV arena, DFlash2).

### 1.2 Target Hardware & Measured Baselines
| Platform | Backend | Architecture Coverage | Key Measured Highlights in Repo |
| --- | --- | --- | --- |
| **Apple Silicon (M1–M5)** | `engine/metal` (`metal-cpp` + ObjC++ `mtl_rt.mm`) | Resident unified memory (`mmap` + `newBufferWithBytesNoCopy`) & SSD-streamed expert arena (`stream.cpp`) | M5 Max 128 GB: Qwen3.8 Q2_0 **119.5 tok/s** decode vs `llama.cpp` 56.6 tok/s (**2.11x**); 4K/32K prefill **1,430–1,460 tok/s** vs 887/809 (`docs/MAC.md:189-206`). M4 32 GB (streamed): Q2_0 **14.1 tok/s** vs `llama.cpp` 6.3 tok/s (**2.24x**). |
| **NVIDIA (sm_60 – sm_121)** | `engine/src/kernels/cuda` + `engine/src/q4lite` | Pascal (`sm_60`), Volta (`sm_70`), Turing (`sm_75`), Ampere (`sm_80/86`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120`, DGX Spark `sm_121`) | RTX 5090 Qwen4-35B-A3B `GSQ-RCO-IQ2_S`: **552–586 tok/s** decode with MTP (`docs/QWEN4_35B.md:417`). 3× V100 Qwen4 Q4_K_M: **104 tok/s** c=1, **477 tok/s** aggregate c=16, **1M context** live (`docs/QWEN4_35B.md:68-76,270`). |
| **AMD (gfx906, gfx1030, gfx1100/1151, gfx1200/1201)** | `engine/src/` via `hip_compat/` + RDNA3/4 kernels | Wave64 MI50 (`gfx906`), RDNA2/3/3.5 (Strix Halo `gfx1151`), RDNA4 (`R9700`/`RX 9070`) | R9700 32 GB Qwen4 `GSQ-RCO-IQ2_S`: **157.5 tok/s** code decode (`docs/QWEN4_35B.md:414`). Strix Halo (`STRATA_HALO_Q4_EXACT=1`): +15–21% decode & MTP, 11 GB less RAM (`docs/QWEN4_35B.md:448`). |
| **Intel Arc (Linux)** | `engine/sycl` (`icpx` + oneMKL) | Xe / XMX (`xmx_dense_gemm`, `xmx_moe`) | Experimental port (`docs/INTEL_ARC.md`). |

### 1.3 Lineage & Ecosystem Attribution
Grounded directly in `docs/HOW_IT_WORKS.md:60-77`, `docs/DETAILS.md:1626-1652`, `docs/release-notes-0.2.7.md:19`, and `engine/src/quant/UPSTREAM.md`:
- **Upstream Roots & Algorithmic Inspirations:**
  - `llama.cpp / ggml` (MIT, pinned commit `3cf03257`): block format definitions (`strata-quant-common.h`), CPU SIMD bit-oracles (`src/quant/`), and `gguf-py`.
  - Architectural & kernel ideas explicitly credited to **`Splash`** (`incoai/splash`), **`ninfer`** (`Neroued/ninfer`), and **`HyperQwen`** (`syv-ai/HyperQwen`).
  - Quantization & drafting ecosystem: **ISTA-DASLab** (GSQ-RCO quantizations), **Unsloth** (`UD-*` dynamic GGUFs), **agentionai** (Gyro trellis `TQ2_T`/`TQK6`/`TQK7`), **RadixArk** (`Qwen4-35B-A3B-Dflash2`), **nazeshinjite** (Q4_0 DFlash2 selector codebooks).
- **Forks & Cross-Pollination (`Strata` ↔ `Maya` ↔ downstream forks):**
  - `Niko1221/Strata` is the root open-source engine. Community branches and sister projects cross-pollinated specific features back into Strata — e.g., **Project Maya v1.1.28** (`docs/release-notes-0.2.7.md:19`, DeepSeek 512K/1M context), `alesha-pro/Strata` (`qwen4-opt`, `Looped-Qwen3.8-Flash-Next`), and `eddoursul/Strata` (UD-Q4_K_XL).
  - *Note on Tintero:* `Tintero` does not appear anywhere inside `Niko1221/Strata`'s source tree; any `Strata -> Maya -> Tintero` lineage is downstream of `Niko1221/Strata`. Every factual claim in this document is strictly verified against `Niko1221/Strata` commit `7db5058`.

---

## 2. Codebase Architecture & Build System

```
engine/
├── CMakeLists.txt                   # Master build: CUDA / HIP / SYCL / CPU / tests
├── cmake/
│   ├── strata_geometry.cmake        # Compile-time model shape injection (-DSTRATA_GEOMETRY=q4_lite)
│   └── backends/{cpu,quant,cuda,hip,metal,mgpu,comm,bridge}.cmake
├── include/strata/
│   ├── artifact/                    # Header-only GGUF reader, split view, .strata v1.x layout (4K/16K)
│   ├── core/geometries/             # flash_next.hpp, q4_lite.hpp, q4_mid.hpp, q4_big.hpp, q4_deep.hpp
│   ├── quant/                       # Clean-room quant traits, ISA dispatch, S_K codecs (sk_codecs.hpp)
│   ├── kernels/                     # Shared C++ kernel interfaces (gdn, gr, qsa, iq, vhead, ple, sampler)
│   ├── ngram/                       # ple_reader.hpp, hy4_engram_reader.hpp
│   └── spec/                        # controller.hpp, suffix_drafter.hpp, ubtree.hpp, draft_policy.hpp
├── src/
│   ├── core/                        # ExpertCache, Verifier, MTP, DFlash2, ConversationCache, GraphRegistry
│   ├── kernels/cuda/                # 70+ .cu/.cuh kernels (native_mmvq, iq_kernels, vhead_bitplane, dflash2, ...)
│   ├── prefill/                     # Chunked prefill planner, KVA, fused INT8 MoE, chunked GDN, hipBLASLt/rocBLAS tuning
│   ├── q4lite/                      # Dedicated Qwen4-35B-A3B engine (SealKV, SpecMoEOff++, MonoMoE, PDL mega, RadixKV)
│   ├── quant/{x86,arm}/             # Clean-room AVX/AVX2/AVX-512 & ARM NEON dot/act kernels
│   ├── ngram/                       # Async DirectFile PleReader + 8-way RowCache + SSD keep-alive
│   └── spec/                        # CostModel Controller, ShadowSam + NumericProgression, UBTree
└── metal/                           # Standalone macOS CMake project (ZERO ggml in release builds!)
    ├── include/metal_compat/        # CUDA runtime shim headers so ../src host code compiles unchanged
    ├── src/mtl_rt.mm                # ObjC++ Metal runtime (keepalive, spin-wait, run_graph_flat/seg, ICB, wrap)
    ├── src/engine/                  # window.cpp, dflash2.inc, prompt_chain.inc, stream.cpp, arena_budget.h
    └── kernels/ & src/engine/msl/   # 35+ MSL shaders (gemv, moe, gdn, gdn_prompt, gr, qsa, q4m_*, dflash2, ple, mtp_chain, sample)
```

### Key Build & Engineering Invariants
1. **Compile-Time Geometry Specialization (`engine/cmake/strata_geometry.cmake`):** Generates `<build>/strata_geometry/strata/core/geometry_selected.hpp` injected `BEFORE` include paths. Constants (`N`, `HC`, `LR`, `NFF`, `TOPK`, `NEXP`, `HK`, `HV`, `QH`, `QKV`) become `constexpr` across C++ and MSL preludes (`engine/metal/src/engine/geo.h`), eliminating dynamic stride math and enabling full register/loop unrolling.
2. **Shared Host Code via Compat Shims:** `engine/metal/include/metal_compat/` and `engine/include/strata/platform/hip_compat/` expose `cuda_runtime.h` types so `src/core/*`, `src/prefill/*`, and `src/spec/*` compile unchanged across CUDA, HIP, SYCL, and Metal.
3. **Strict Numerical Contracts & Opt-In Policy (`AGENTS.md:96-100`, `mtl_rt.mm:269-285`):**
   - Every new optimization is **opt-in** until proven faster across interleaved A/B pairs with verified KL/top-1 or 0-ULP bitwise parity.
   - Metal compiles with `MTLMathModeSafe` by default (`mtl_rt.mm:331-349`) with explicit `fma(...)` so multi-token verify windows are bitwise identical to `T=1` decode.
   - CI enforces register-spill budgets (`tools/check_cuda_spills.py` + `tools/test_check_cuda_spills.py`), zero accidental `ggml`/`mmq` linkage, and ISA guards (`tools/test_check_isa_guard.py`).

---

## 3. Comprehensive Catalog of Performance Techniques & Architectural Patterns

### 3.1 Apple Silicon / Metal Runtime & Command-Buffer Engineering

| Technique | Exact Source Files & Symbols | Mechanism & Measured Impact |
| --- | --- | --- |
| **Single-CB Concurrent Graph + Explicit Barriers + PSO Deduplication** | `engine/metal/src/mtl_rt.mm`: `Context::run_graph_flat`, `encode_flat`, `alloc_untracked` (`L247-264, 589-643`) | Encodes an entire verify window (all 40–48 layers + head + argmax) into **1 `MTLCommandBuffer`** using `commandBufferWithUnretainedReferences`, `MTLDispatchTypeConcurrent`, and `MTLResourceHazardTrackingModeUntracked`. Inserts `[enc memoryBarrierWithScope:MTLBarrierScopeBuffers]` only on true data dependencies (`ds[i].barrier`); skips redundant `setComputePipelineState:` when `next_pso == cur_pso`. |
| **Pre-Baked Dispatch Graph Cache** | `engine/metal/src/engine/window.cpp`: `Window::wcache_` (`L580-588`) | Caches the full encoded `std::vector<mtl::Dispatch>` per `(T, head, hp_)` tuple. On steady-state steps, the host only patches position scalars for QSA (`qsa` index list), eliminating per-step graph construction overhead. |
| **Command-Buffer Spin-Wait** | `engine/metal/src/mtl_rt.mm`: `run_graph_flat` / `run_graph` (`L618-670`), `STRATA_METAL_SPIN` | Spins on `cb.status < MTLCommandBufferStatusCompleted` for up to 20 ms before falling back to `[cb waitUntilCompleted]`. Eliminates ~0.5 ms macOS thread-wake latency per decode window (**+5% decode tok/s** on M5 Max Q2_0, bit-identical). |
| **macOS GPU Idle-Eviction Keep-Alive** | `engine/metal/src/mtl_rt.mm`: `Impl::start_keepalive`, `strata_keepalive`, `under_pressure` (`L47-146`) | After ~1 s idle, macOS un-wires GPU allocations, causing **0.9–1.1 s stalls** on M5 Ultra and **+285 ms** (155→440 ms) on M5 Max. `MTLResidencySet` alone failed to prevent this (`#6078`). Strata submits a 1-thread dummy kernel every 250 ms (`STRATA_METAL_KEEPALIVE_MS`) for up to 120 s that explicitly calls `[en useResource:x usage:MTLResourceUsageRead]` on every tracked `MTLBuffer`, pausing automatically if `kern.memorystatus_vm_pressure_level > 1`. |
| **Lazy GDN Commit Fold** | `engine/metal/src/engine/window.cpp`: `pend_fold_`, `STRATA_METAL_LAZY_FOLD` (`L551-555`) | Defers the GDN state fold of accepted speculative tokens from `commit(n_keep)` to the beginning of the *next* verify window's command buffer — saving one full GPU submit + synchronize roundtrip every speculative round. |
| **Segmented Graph + `MTLSharedEvent` + ALU-Only DVFS Clock Filler** | `engine/metal/src/mtl_rt.mm`: `Context::run_graph_seg`, `Context::Filler`, `seg_fill` (`L734-1071`) | Splits one command buffer at layer cuts using `encodeSignalEvent` / `encodeWaitForEvent` so the CPU can stream missed experts mid-window while independent GPU work overlaps between `cut` and `wait`. Optional `seg_fill` kernel runs a pure-ALU LCG loop (zero memory loads) during host cuts to prevent Apple Silicon GPU DVFS downclocking. |
| **macOS VM Compressor & Watchdog Budget Model** | `engine/metal/src/engine/arena_budget.h`: `footprint_cap`, `resident_cap`, `arena_avail`, `arena_grow` (`L52-188`) | Distinguishes **clean file-backed `mmap` pages** (count as file cache, cleanly droppable, capped at `resident_cap` = 70% RAM) from **anonymous Metal/arena buffers** (compressed/swapped when exceeding `phys - vm.vm_page_filecache_min`, capped at `footprint_cap` = 60% RAM on ≥64 GB Macs or `phys - max(7 GB, 15%)` below 64 GB). Fills streaming arenas in 1.5 GB steps checking live `arena_avail` (free + purgeable + `min(inactive+speculative, file)`), then `mlock`s the arena to prevent idle compressor storms. |
| **Overlapping Zero-Copy Multi-Buffer File Wrapping** | `engine/metal/src/mtl_rt.mm`: `Context::wrap`, `BO` (`L151-163, 451-511`) | Wraps arbitrarily large `mmap`'d GGUF files (> `maxBufferLength`) via `newBufferWithBytesNoCopy` into overlapping chunks with stride `maxlen - max_span` so every tensor lies contiguously inside at least one `MTLBuffer` with zero copies. |
| **Silent Metal Dispatch-Drop Guard** | `engine/metal/src/mtl_rt.mm`: `require_fit` (`L418-428`); `gdn.metal:56` | Metal silently skips dispatches when `threadsPerThreadgroup > ps.maxTotalThreadsPerThreadgroup` (`#2323` on M2 Max). Strata both annotates heavy kernels with `[[max_total_threads_per_threadgroup(N)]]` and aborts loudly in `require_fit`. |

---

### 3.2 Quantization, Weight Layout, Repacking & Bit-Packing

| Technique | Exact Source Files & Symbols | Mechanism & Measured Impact |
| --- | --- | --- |
| **Pre-Scaled Activation Planes (`xprep` Mask Trick)** | `engine/metal/kernels/units.metal`: `xprep`, `Dec<T_Q2_0>`, `Dec<T_Q4_K>`, `Dec<T_Q5_K>`, `Dec<T_Q6_K>`, `Dec<T_Q3_K>` (`L31-300`); `gdn.metal:168-179`; `gr.metal:261-279` | Eliminates bit-shifts inside inner GEMV loops. Producers (`gr_up`, `gdn_step`, `qsa_merge`, `xprep`) emit 4 float planes: raw (`XK_RAW`), `x * 4^-(i%8)` (`XK_Q2`), `x * 2^-(8*(i%4))` (`XK_P4`), `x * 2^-(8*(i%2))` (`XK_P2`), plus per-16 sums `s16` (`sum(x)` for asymmetric `dmin*m` subtraction). Weight decoders simply `AND` bitfields in place and cast to float/half — exact in IEEE-754. |
| **FP16 Decode GEMV Path (`gemv16`)** | `engine/metal/kernels/gemv.metal:183-245` (`gemv16`), `gdn.metal:20-28` (`put_x16`), `window.cpp:164-200` (`STRATA_METAL_F16`) | Decodes weights to `half`, reads 3 pre-scaled `half` activation planes, accumulates inner unit products in `half`, and multiplies scales + outer reduction in `float`. **+9–15% decode** on M5 Max (Q2_0/IQ3_S) and **56–60 → 40–41 ms** window time on M1 Max (mean KL 0.009–0.016, 61-task quality suite identical). |
| **Apple Silicon Fragment-Order Q4_0 / Q8_0 SoA Repacking** | `engine/metal/src/engine/dflash2.inc`: `df2_load_pack` (`L252-288`), `df2_bind` (`L345-378`) | Repacks Q4_0/Q8_0 matrices at load time into Apple Silicon `simdgroup_matrix` lane order (`qid = lane>>2`, `fm = (qid&4)+((lane>>1)&3)`, `fn = (qid&2)*2+(lane&1)*2`), storing 8 nibbles (`uint32_t`) or 8 `int8` (`uint2`) contiguously per lane, with `half` scales separated into a parallel SoA array `[row_tile][block][8 rows]`. Achieves **3x fewer cycles** on the draft LM head vs raw Q6_K GEMV. |
| **Exact 2-Stage Bit-Plane LM Head (`vhead_bitplane`)** | `engine/src/kernels/cuda/vhead_bitplane.cu`: `BitplaneHeadHandle`, `repack_q8_0_tiled_kernel` (`L1-160`); `engine/src/q4lite/q4_vhead_bw.hpp` | **Zero-loss exact greedy argmax at ~half DRAM bandwidth.** At load time, extracts only the top 4 bits (`hi4 in [-8..7]`, 254 MiB for `248K × 2048`) into tiled layout plus 8-group per-row residual L2 norm upper bounds `rho_sb` (3.8 MiB, fp16 rounded UP). Stage 1 streams only `hi4` across `T=1..16` tokens, computing exact Cauchy-Schwarz tile upper bounds `tile_hi[t][tile]` and tracking approximate top-1 `d_seed_best[t]`. Seed pass (~1.5 µs) evaluates exact dot of `d_seed_best` to tighten lower bound `d_max_lo[t]` (halving pruning margin). Stage 2 evaluates full exact weights **only** on surviving 16-row tiles (`tile_hi >= d_max_lo`). **100.000% exact argmax**, zero false negatives, works on Q8_0/Q6_K/Q4_K/Q5_K without re-quantizing weights. |
| **Interleaved Multi-Column `q8_1` Activations (`native_mmvq_il`)** | `engine/src/kernels/cuda/q8_1_il.cuh`: `Q81Il<NC, PM>`; `native_mmvq.cu`; `docs/MMVQ_IL_TABLE.md` | Transposes `2..8` `q8_1` activation columns into block-major (`bm`) and position-major (`pm`) interleaved vectors so a warp loads all `NC` columns via single `int4`/`float4` `__ldg` instructions. Uses architecture-specific `(type, ncols, row_class) -> rows_per_warp` lookup tables (`kIlRowsShared`, `kIlRows_120`, `kIlRows_89`, `kIlRows_80`), plus hoisted weight-load variants (`STRATA_MMVQ_IL_PF`). Example: Q5_K head at 5 tokens **899 → 491 µs** on RTX PRO 5000 (bit-exact). |
| **EXPDEC Shared-Memory Activation Staging** | `engine/src/kernels/cuda/iq_kernels.cu`: `expdec_gu_kernel`, `expdec_down_kernel`; `docs/EXPERTDEC.md` | Stages `q8_1` activations of a routed expert group in shared memory in bank-conflict-free split planes (replacing 9 scattered 4-byte global loads per 36-byte block with two 16-byte smem loads), stages IQ3 codebooks in smem, and computes `R` rows/lane amortizing staging across `rb` rows/block. **-11% to -23% gate/up kernel time** on RTX 2080 Ti (default ON on RDNA4 HIP), bit-exact. |
| **`.strata` Binary Format & `S_K` FWHT-128 Codecs** | `engine/include/strata/artifact/strata_layout.hpp`, `engine/include/strata/quant/sk_codecs.hpp`, `engine/metal/kernels/q4m_moe.metal`, `q4m_mm.metal` | 4 KiB / 16 KiB page-aligned 6-section container (`STRATA\x00\x01`). Per-expert selectable 256-weight superblock codecs (`S1_25`, `S1_5` base-3 ternary, `S2_K`–`S6_K`, `S8_K`, `S2_E8P`, lossless `SF4`/NVFP4, `MX8`/MXFP8, `GGUF_RAW`) operating in normalized **FWHT-128 Hadamard domain** (`q4m_fwht128_simd`: 4 values/lane via `simd_shuffle_xor`, `1/sqrt(128)`). Supports per-expert `S_xd` activation channel scaling. |
| **Clean-Room CPU SIMD Quant Layer (x86 & ARM NEON)** | `engine/src/quant/arm/dot_neon.cpp`, `engine/src/quant/x86/dot_avx{,2,512}.cpp`, `UPSTREAM.md` | Compiles NEON with `-march=armv8.2-a+dotprod+fp16+i8mm` using `vdotq_s32` and `vqtbl1q_u8` scale unpack (`dn_scales_k`, `dn_summin`), bit-exact against `ggml-cpu`. Fixed ARM gate/up store-forwarding stall (`OWN-2N2`), achieving 0.992× of `ggml-cpu` with zero `ggml` dependency. On x86 AVX-512 VNNI, `STRATA_NO_KQ512` runs 512-bit VNNI lanes for ≥8-token groups (`DETAILS.md:1221`). |

---

### 3.3 Fusion Strategies & GPU Microarchitecture Kernels

| Technique | Exact Source Files & Symbols | Mechanism & Measured Impact |
| --- | --- | --- |
| **Fused All-in-One GDN Decode Kernel** | `engine/metal/kernels/gdn.metal`: `gdn_step_t<IB>` (`gdn_step`, `gdn_step8`); `engine/src/kernels/cuda/fused_gdn.cu`, `megakernel_gdn.cu` | 1 threadgroup per value head (`IB*128` threads), holds the entire `128×128` state `S` in **thread registers** (`float st[RPT]`). Fuses: 4-tap causal conv + SiLU + `q`/`k` L2 norm + Kahan `softplus` gate + `sigmoid` beta + `kv = S^T k` + `delta` + `S = gS + k delta^T` + `o = S^T q / sqrt(128)` + RMSNorm + `sigmoid(z)` + **direct 4-plane + half-plane `xprep` + `s16` output** across all `GDN_NTOK` window tokens in ONE dispatch. Supports in-place prefix commit (`commit = 0x100 | k`) and ping-pong `hist`/`hist_out` to avoid cross-TG race on shared `q`/`k` channels (`hk = h % h_k`). |
| **WY / UT Chunked GDN Prefill with `simdgroup_matrix`** | `engine/metal/kernels/gdn_prompt.metal`: `gdn_cprep2`, `gdn_cstate2` (`L603-789`); `engine/src/prefill/gdn_chunk.cu`, `gdn_tc.cuh`, `q4_gdn_wmma.cu` | Expresses 32-token GDN chunks (`GC=32`) as `(I+A)D = B -> [U|W]`, `delta = U - W S0`, `o = (G q S0 + M delta)/sqrt(128)`, `S_L = G_L S0 + K^T delta'`. On Metal, `gdn_cstate2` holds state `S` in `simdgroup_float8x8 st[4][4]` across chunks, stores once per chunk to `threadgroup Sm[128][32]`, computes BOTH `W S0` and `Q S0` sharing `Sm` tiles, folds intra-chunk `M delta` (zero `delta` DRAM buffer, zero `gdn_cout` kernel), and updates `S` via `simdgroup_multiply_accumulate`. Works on **all Apple Silicon (M1–M5)** via standard `simdgroup_float8x8` (no macOS 26 MPP needed!). |
| **Fused GDN Input GEMM & Fused Scan+Post** | `engine/metal/src/engine/window.cpp:105-111` (`gdn_fused_inputs`, `GDN_LD`); `gdn_prompt.metal:340-439` (`gdn_scan_f`) | Merges `attn_qkv`, `attn_gate(z)`, `ssm_alpha`, `ssm_beta` into ONE GEMM with stride `GDN_LD` (3.09→2.87 ms/layer on M5 Max). `gdn_scan_f` folds `gdn_post` (RMSNorm + `sigmoid(z)` + fp16 write) directly into the scan so intermediate `o` never touches DRAM. |
| **Fused Hyper-Connection Read + Load Batching + Q8_0 HC** | `engine/metal/kernels/gr.metal`: `gr_norm2`, `gr_down_f`, `gr_up_f` (`L66-293`); `engine/src/kernels/cuda/fused_gr.cu` (`STRATA_HC_UPMIX`, `STRATA_GR_V3`, `STRATA_HC_Q8`) | `gr_norm2` fuses previous sublayer's residual injection (`R'[c] = R[c] + bo * 2*sigmoid(inj/hc)`) + per-stream RMSNorm, **batching all `NJ` loads of `R`, `bo`, `w_norm` before any store to `R`** to eliminate store-to-load dependency chains (`STRATA_METAL_LDB`). `gr_down_f` fuses `w_down` + `w_inject` with 2-unit prefetch (`PF=1`). `gr_up_f` fuses `w_up` + sigmoid + stream average + direct `xprep` output. Converting BF16 HC weights to Q8_0 (`STRATA_HC_Q8`, default ON on Metal) halves HC bandwidth at mean KL `0.0007`, top-1 `98.9–99.1%`. |
| **Dual-Matrix & TG-Staged GEMV Fusions** | `engine/metal/kernels/gemv.metal`: `gemv_pair` (`L125-172`), `gemv_cat` (`L251-292`), `gemv_x` (`L303-349`) | `gemv_pair`: shared expert gate + up + SwiGLU in 1 dispatch. `gemv_cat`: concatenates two equal-`n_in` projections (`ssm_alpha` + `ssm_beta`) in 1 dispatch. `gemv_x`: stages all `NTOK` activation rows + `s16` in threadgroup memory once per TG to eliminate repeated L1 traffic. |
| **FP16 Hi+Lo Dual-Pass MMA Precision** | `engine/metal/kernels/q4m_mm.metal`: `qm_gu_body`, `qm_dn_body`, `q4m_mm_gather` (`L16, 44, 76-77, 137-153`, `Q4M_PF_HL=1`) | Splits FP32 activations into `hi = half(x)` and residual `lo = half(x - float(hi))`, running two FP16 MMA passes against the *same* already-decoded weight cooperative tensor — recovering near-FP32 precision at FP16 matrix-unit throughput. |
| **Mirage-Style 2-Sublayer Static PDL Megakernels** | `engine/src/q4lite/q4_sublayer_mega.cuh`: `k_q4_attn_or_gdn_sublayer`, `k_q4_moe_hc_sublayer`, `mega_poll_and_rearm_v4` | On `sm_89/90/100/120`: prefetches GDN state `S_h` into registers *before* polling `0xFFFFFFFF`-armed inputs; immediately self-rearms `0xFFFFFFFF` for zero-`cudaMemset` CUDA Graph replay; signals `done_cnt` *before* HBM state writeback; triggers Hopper/Blackwell PDL (`griddepcontrol.launch_dependents`) + `prefetch.global.L2` for upcoming MoE router & shared expert weights. |
| **Graph Side-Branching (`STRATA_SIDE_MIXER`)** | `docs/DETAILS.md:1319, 1508-1511`; `engine/src/core/verify.cpp` | Places input-only mixer projections (e.g., `alpha`/`beta`/`z` or indexer `k`/`q`) onto parallel CUDA graph branches so small projections overlap on under-utilized SMs (**+9–10% decode** on RTX 5090 Qwen4 IQ3_S, bit-exact). |

---

### 3.4 MoE Routing, Expert Scheduling & Memory Tiering

| Technique | Exact Source Files & Symbols | Mechanism & Measured Impact |
| --- | --- | --- |
| **Deterministic Atomic-Free GPU Router + Indirect MoE Dispatch** | `engine/metal/kernels/moe.metal`: `moe_route`, `route_tok<NL>`, `plan_body`, `moe_gu`, `moe_down` (`L69-322`) | One 512-thread TG runs per-token softmax + top-K + renormalization (`route_tok`) AND builds the distinct-expert CSR group plan (`plan_body` via `simd_prefix_exclusive_sum`, zero atomics), writing indirect threadgroup grids `P_IGU`/`P_IDN` straight into device memory. `moe_gu` & `moe_down` launch via `dispatchThreadgroupsWithIndirectBuffer` with `grid.y = exact_distinct_experts`. Weights are decoded once per `(expert, row)` and dotted across `NE` grouped tokens (template-specialized `case 1..4` in registers); `moe_gu` fuses gate + up + SwiGLU. |
| **MonoMoE Weight-Major SwapAB + Folded Shared Expert** | `engine/src/q4lite/q4_monomoe_swapab.cuh`: `MonoMoePlan`, `MonoMoeWorkItem`, `kMonoSharedId=256` | Folds the shared expert into the routed MoE work queue as virtual expert `256` with `tok_w = sigmoid(sg[m])` (eliminating separate launch + combine). Orders work items ascending by `tok_cnt` (`W2_TABLE`, shared last) for wave balance. Swaps A/B on `mma.m16n8k32` so 16-row weight tile is `A` and `M <= 8` tokens are `B` (zero Tensor Core padding waste). Prefetches `LAST-32` cross-step expert headers into L2. |
| **Ragged Expert Subtile Grouping (Prefill)** | `engine/metal/kernels/q4m_mm.metal` (`MS` 16-row subtiles), `window.cpp:228-229` (`v6`) | Groups up to `MS` (2 or 4) 16-row subtiles of one expert into a single tile so weight dequantization is amortized across up to `64` tokens per decode pass. |
| **Adaptive VRAM/Unified Expert Cache & Admission** | `engine/src/core/expert_cache.cpp`, `docs/DETAILS.md:147, 274-301, 1281-1283` | Exponentially decayed per-expert hit counts (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`). `STRATA_ADAPT_FETCH=2` promotes hot PCIe-streamed misses directly into cold resident slots in-flight (**+10.2% decode** on RTX PRO 5000, hit rate 54→78%). `STRATA_EXCHANGE_ROTATE=1` swaps host/device buffer ownership instead of copying evicted blobs (+5–15% decode). `STRATA_DISJOINT_ADAPT=1` prevents duplicate slots across multi-GPU helper tiers (+15.5%). `STRATA_RAM_ADAPT` adapts the RAM tier against SSD (+16.5%). |
| **Hybrid GPU/CPU/PCIe Dynamic Splitting & Prefetch** | `engine/src/q4lite/q4_specmoeoff.hpp` (`SpecMoEOffEngine`), `docs/DETAILS.md:1218-1222, 1288` | **Auto PCIe Fraction:** Measures CPU pool rate `R` and PCIe link `L`, converging `pcie_frac = L / (L + k R)` in 3 windows (+12–30%). **SpecMoEOff++ Multi-Hit Split:** Experts hit by `>= 2` tokens in a verify window DMA to GPU double-buffered slabs; single-hit misses execute in parallel on CPU SIMD pool via mapped-host doorbell. **MoRE / L3 Prefetch (`STRATA_Q4_MORE_PREFETCH`, `STRATA_L3_PF=1`):** Runs layer `l+1`'s router on layer `l`'s input (`CKA=0.91`, layers 0..23) to prefetch upcoming uncached experts into CPU L3 (+6% decode) or GPU DMA slab. **Prefill CPU Share (`STRATA_PREFILL_CPU_SHARE`):** CPU pool computes sparse low-token-count experts (`<= 8..64` tokens) in parallel with GPU dense/heavy experts (-20% to -51% prompt latency for 1K–8K prompts). |
| **Contiguous Single-Read SSD Expert File (`STRX`) & Linux File-Tier Gate** | `engine/metal/src/engine/stream.cpp:95-160` (`.experts`, `F_NOCACHE`, `F_RDAHEAD=0`, size-class LRU pools); `docs/DETAILS.md:310-359` | Packs `[gate | up | down]` per expert contiguously into `<model>.experts` (`STRX`), reducing 3 random SSD reads to **1 contiguous read** (**+17% decode, +30% prefill** on 32 GB M4; SSD throughput 2.30→2.97 GB/s). Merges mixed-quant layer sizes into bounded-waste (≤15%) LRU size classes. On Linux: zero-copy `mincore` page-cache compute (`STRATA_COLD_OVERLAP`), 8-thread `pread` look-ahead (`STRATA_IO_PREFETCH`), and hysteresis decode gate (`STRATA_IO_PF_GATE`, off <55% / on >65% capacity) yield **1.7–2.88x** decode when RAM < model size. |
| **Routed-Only Prefill Expert Streaming** | `docs/DETAILS.md:1343-1355` (`STRATA_PREFILL_ROUTED_STREAM=1`), `engine/include/strata/prefill/routed_stream.hpp` | Limits prefill PCIe issuer queue depth to 16 and drops any expert not routed by any token in the current chunk (**23% fewer experts transferred** at 2K prompt, **-18% to -20%** prompt latency, bit-exact). |
| **CPU Worker Pinning, Hybrid P/E Core Calibration & NUMA** | `docs/DETAILS.md:1394-1470` (`--pool-workers`, `--pool-affinity measure`, `--host-core`, `--aux-cpus`, `STRATA_NUMA_POOL`) | Pins 1 spinning worker per physical core (never SMT siblings), reserves host core for GPU interrupts (`--host-core last`: +8%), moves helper/driver threads off host/worker cores (`--aux-cpus auto`: +11%, context switches 43.8k→2.8k), auto-benchmarks `all` vs `p-cores` on hybrid CPUs (Core i7-13700K: 148→191 tok/s), and splits expert rows across 2 NUMA sockets (+9.7–14%). |

---

### 3.5 Attention (QSA), KV Cache, PLE N-Gram Table & Conversation Caching

| Technique | Exact Source Files & Symbols | Mechanism & Measured Impact |
| --- | --- | --- |
| **QSA Sparse Attention & Identity-Budget Short-Circuit** | `engine/metal/kernels/qsa.metal`: `qsa_prep`, `qsa_score`, `qsa_topk`, `qsa_attn`, `qsa_merge`; `window.cpp:557-566` (`STRATA_METAL_FUSE`) | Fuses Q/K/V/indexer-Q norm+RoPE + per-64 int8 KV quantization + 4-token block-pooled indexer keys into `qsa_prep`. Deterministic 4-pass 8-bit radix select (`qsa_topk`, ties to lowest cell, ascending). Split-K `qsa_attn` + `qsa_merge` writes directly into `xprep` planes. When `pos < 2051` (within selection budget), **skips `qsa_score` and `qsa_topk` completely** using a static identity index list. On CUDA (`sm_80+`), `STRATA_SELECT_TWO_PASS` scores blocks in fast 1×TF32 with per-block error bounds and re-scores in 3×TF32 only where bounds cross top-k (+5.2% 256K prefill, exact). |
| **SealKV (`Seal4` / `Seal2`) Orthogonal Rotated KV Cache** | `engine/src/q4lite/q4_sealkv_bw.hpp`: `SealBlock4` (1136 B), `SealBlock2` (624 B), `SealKvState` | Compresses Qwen4's 10 QSA layers from 20,480 B/tok (FP16, 5.0 GiB @ 256K) to **5,680 B/tok (Seal4, 1.39 GiB @ 256K, 100% Top-1 match)** or **3,120 B/tok (Seal2, 0.76 GiB @ 256K)**. Keeps `[0, 128)` FP16 attention sink + 256-tok FP16 rolling ring (32-tok seal lag so `<=16`-tok speculative rollbacks never touch sealed blocks). Seals 16-tok blocks via 4-bit mean + Rademacher/FWHT-128 + Lloyd-Max. Orthogonality allows `<q_rot, k_seal>` and rotated `v_seal` accumulation with **ZERO per-token inverse FWHT** (only 1 FWHT on `q` and 1 inverse FWHT on final output). |
| **CoW Radix Paged KV Arena (`0` VM Unmaps)** | `engine/src/q4lite/q4_radix_arena.hpp`: `StrixRadixPagedArena` (`kTokensPerPage=64`, `kQsaPagesPerMacro=16`) | Allocates ONE static physical pool per layer, partitioned into 64-tok macro-pages (= 16 contiguous 4-tok QSA pages, native to `page_table[cell/4]`) with an O(1) internal freelist (zero GPU VM unmap faults on unified/WDDM drivers) + 64-bit FNV-1a Copy-on-Write prefix sharing across concurrent slots. |
| **KV Streaming & Elastic KV Growth** | `docs/DETAILS.md:253-254`, `engine/src/kernels/cuda/kv_stream.cu`, `engine/src/core/vmm.cpp`, `q4_kv_elastic.cu` | `--kv-streaming` pins full KV in RAM (13.7 KB/tok @ Flash-Next; 10.56 KB/tok @ Qwen4 int8 → 3.09 GiB for 1M context!) and keeps only resident window on GPU. `--kv-grow` dynamically trades 2 MiB VMM slabs between KV cache and cold expert cache slots (+2.3% decode, enables 262K where static allocation OOMs). |
| **Async Direct-I/O PLE Reader + Speculative Batch GPU Dequant** | `engine/src/ngram/ple_reader.cpp` (`PleReader`, `RowCache`, `queue_keepalive`), `engine/metal/src/engine/msl/ple.metal`, `engine/src/q4lite/q4_specmoeoff.hpp:119-121, 219-226` | Keeps the 11.5–28.8 GB `per_layer_token_embd.weight` on SSD (`--ple-io direct`, `F_NOCACHE`/`O_DIRECT`). Dedicated I/O worker thread coalesces same-page misses into one 4 KiB read, serves hits from a bounded 8-way set-associative `RowCache`, and issues random keep-alive reads to prevent NVMe sleep stalls. `STRATA_Q4_PLE_SPEC_BATCH` prefetches `16*(k+1)` rows per verify round, transfers compact 72-byte IQ4_NL rows, and dequantizes on GPU (`ple_iq4nl_dequant_gpu`, 0-ULP exact). |
| **Conversation Parking, Geometric Checkpoints & Rewind-Keep** | `docs/DETAILS.md:855-963`, `engine/src/core/conversation_cache.hpp`, `conversation_snapshot.cpp` | Stores GDN state + QSA KV + indexer tail in host RAM/SSD (`--conversation-spill-persist`). `--prompt-cache-spread` thins checkpoints geometrically so agent history edits resume near the edit (10.2 s vs 40.0 s). `--conversation-cache-rewind-keep N` avoids full KV copy when a client strips trailing reasoning tokens. `strata_prefix` pins document boundaries for multi-question RAG. |

---

### 3.6 Speculative Decoding (MTP, DFlash2, Suffix/Numeric, UBTree, Cost Controller)

| Technique | Exact Source Files & Symbols | Mechanism & Measured Impact |
| --- | --- | --- |
| **Single-CB Full-GPU MTP Draft Chain** | `engine/metal/src/engine/msl/mtp_chain.metal` (`mtp_pick`, `mtp_embed_<F>`), `window.cpp:384-388`, `terminal/tools/qwen4_mtp_rt.py` | Keeps an entire multi-step MTP draft round inside **1 Metal command buffer** (GPU argmax + softmax probability + quantized `token_embd` lookup for step `j+1`), eliminating per-draft-step CPU roundtrips. For Qwen4-35B-A3B, `blk.40` (0.49 GB) or sidecar `MTP` is packed directly (`+15% to +65%` decode speedup, e.g., R9700 85.9→153.7 tok/s, 5090 337.9→552.4 tok/s). |
| **DFlash2 Block Drafter & Qwen4 `block-input` Tap** | `engine/metal/src/engine/dflash2.inc`, `engine/src/core/dflash2.cpp`, `engine/src/q4lite/q4_dflash2_bw.cu`, `engine/include/strata/core/tap_plan.hpp`, `docs/QWEN4_35B.md:258-350` | 5-layer GQA block drafter (width 8 = anchor + 7 masks) conditioned on 5 tapped target layers (`[19,23,27,31,35]` for `RadixArk/Qwen4-35B-A3B-Dflash2`). **Critical Qwen4 discovery:** Flash-Next DFlash2 taps completed layer *output* (mean of HC streams, `df2_tap`), whereas **Qwen4 DFlash2 was trained on the *next* layer's post-HC-mix + GemmaRMSNorm `block-input`** (`layer + 1`, `df2_tap_block`, `--draft-tap block-input`)! Uses a fixed **2064-slot ring KV** (~84 MB, independent of context), Q4_0 selector codebooks (-174 MiB), fragment-order repacked Q4_0/Q8_0 weights, fused `half` producer outputs (`d.fuse_h`), and a 10.6 MiB `half` `rowlog` per parked conversation to rebuild DFlash2 KV without re-running target layers. |
| **Draft Vocabulary Subsetting** | `docs/DETAILS.md:390`, `engine/metal/src/engine/dflash2.inc:315-397`, `terminal/tools/draft_vocab.py` | Restricts draft LM head to language-appropriate subset (`en`, `latin`, `cyrillic`, default w/ CJK), shrinking draft head by ~110 MiB and cutting draft latency while improving acceptance (+10–26% tok/s on Russian/German/French/Spanish). |
| **Zero-Cost Suffix Automaton + Polynomial Numeric Drafter** | `engine/src/spec/suffix_drafter.cpp`: `ShadowSam`, `numeric_progression_draft`, `prefix_lines` | `ShadowSam` builds an `O(N)` suffix automaton over prompt + diff-prefixed (`+`/`-`) shadow lines for instant longest-match lookup drafting (`--lookup-max-t 12`: **+11–18% on file rewrites/agent edits**). `numeric_progression_draft` fits degree 0–3 finite-difference tables across periodic multi-column numeric sequences (line numbers, JSON IDs, tables) to draft structured progressions at zero GPU cost. |
| **Compact Best-First UBTree + Heavy-Child-Last DFS for SSM/GDN** | `engine/include/strata/spec/ubtree.hpp`: `TreePlan`, `select_ubtree_host`, `best_prefix_for_cost`, `pack_tree_dfs_ops`, `ubtree_exact_qsa_cap` | Best-first `T <= 8` tree expansion with Dinkelbach renewal-reward pruning (`best_prefix_for_cost`, piecewise slopes `c_slope_lo` / `c_slope_hi`). **Breakthrough for GDN/SSM tree verification (`pack_tree_dfs_ops`):** precomputes a heavy-child-last DFS traversal schedule packed into `T` 32-bit ops that **provably bounds peak recurrent-state stack depth to `<= 2` for ANY rooted tree of size `T <= 14`**! `ubtree_exact_qsa_cap` guarantees 0-ULP bitwise parity while `pos0 + cap <= qsa_cap`. |
| **Cost-Aware Speculation Controllers** | `engine/src/spec/controller.cpp` (`CostModel`, `Controller`), `engine/src/q4lite/q4_specmoeoff.hpp` (`DynDraftKController`) | Explicitly models MoE verify cost (dense scaling + distinct-expert growth `U(n)` + extra-use cost + sync + draft latency) and online EMA acceptance rates to pick both drafter (`Lookup` vs `MTP` vs `None`) and optimal depth `k*` maximizing `E[accepted] / step_ms` (**+2.1–6.2% decode** on Qwen4 `GSQ-RCO`, identical text). |

---

### 3.7 Sampling, Profiling & Validation Discipline

- **Window-Size-Invariant GPU Sampler (`engine/metal/kernels/sample.metal`, `engine/src/kernels/cuda/sampler.cu`):** Two-stage (`samp_part` + `samp_pick`) bias → penalties → top-k → top-p → min-p → temperature → **Philox 4×32-10 RNG keyed on `(seed, token_position)`**, ensuring sampled text is identical regardless of speculative window partitioning, with lowest-ID tie-breaking and NaN exclusion.
- **In-Situ Marginal Kernel Profiling (`window.cpp:567-575`):** `STRATA_METAL_STEPPROF=T` executes prefixes of the actual cached dispatch graph ending at each barrier group (median of 5 reps) and prints exact marginal GPU ms, weight bytes read (from routed IDs), and achieved GB/s per stage — avoiding misleading isolated microbenchmarks.
- **Standardized Frozen Benchmark Protocol (`docs/BENCHMARK_PROTOCOL.md`):** SHA-256-verified frozen JSON prompt bundle (`standard-v1`), warm-up excluded, 3 interleaved reps across short / 4K / 16K + 12 deterministic functional sanity checks (`I1-4`, `R1-4`, `T1-4`) + KL/top-1 logit dumps (`STRATA_LOGITS_DUMP`, `STRATA_METAL_LOGPOS`).

---

## 4. Explicit Transferability Matrix for Our Multi-Model Hyperoptimization Framework

### Hardware & Target Context
- **Primary Local Target:** Apple M3 Pro (18-core GPU, 36 GB Unified Memory, 150 GB/s memory bandwidth, macOS; **no macOS 26 M5 Neural Accelerator MPP hardware** — uses `simdgroup_matrix` `half8x8`/`float8x8` + SIMD ALU).
- **Primary Model Constraint:** `qwen4exp` (Qwen4-35B-A3B: 40 layers, 256 experts top-8, 32 GDN value heads / 16 key heads, 10 QSA full-attention layers 16:2 heads, 4-stream Hyper-Connections `hc_lr=256`, 11.5 GB PLE n-gram table, DFlash2 `block-input` taps `[19,23,27,31,35]`) **WITHOUT further weight quantization**.
- **Important M3 Pro Sizing Reality:** At 36 GB unified memory, `resident_cap` ≈ 25–28 GB (`recommendedMaxWorkingSetSize` ≈ 27 GB). A ~20–23 GB Qwen4 trunk fits **fully resident in unified memory** via zero-copy `mmap` (`newBufferWithBytesNoCopy`), **provided** the 11.5 GB PLE n-gram table stays on SSD (`--ple-io direct` + bounded `RowCache`) and KV + scratch stay lean (`int8` or `Seal4` KV). Decode is strictly **memory-bandwidth bound at 150 GB/s**: ~2.5–3.5 GB active weights/token (dense + 8 active experts + 248K LM head) → naive `T=1` ceiling ~42–60 tok/s, making **bandwidth reduction without re-quantization** (bit-plane exact LM head, multi-token speculative amortization via DFlash2/MTP/UBTree, fused kernels) and **dispatch-overhead elimination** the decisive levers.

### Transferability Matrix

| Strata Technique / Pattern | (a) Apple Silicon M3 Pro / Metal & `llama.cpp` (`ggml-metal`) | (b) `qwen4exp` (Qwen4-35B-A3B) *Without* Further Weight Quantization | (c) Cross-Model (Dense, MoE, Hybrid, VLM) & Cross-GPU (NV/AMD/Apple) | Notes / Adaptation Caveats |
| --- | --- | --- | --- | --- |
| **1. Single-CB Concurrent Dispatch + `Untracked` Buffers + PSO Dedup + Spin-Wait** (`mtl_rt.mm`) | **DIRECT (High)** — `ggml-metal` currently uses multiple encoders/CBs & blocking `waitUntilCompleted`. Spin-wait + untracked buffers + minimal barriers cut CPU/driver overhead immediately. | **DIRECT (100% Exact)** — Zero impact on weights/numerics. Saves ~0.5–1.5 ms/step across 40 layers. | **UNIVERSAL** — Maps to CUDA Graphs / HIP Graphs / Metal ICB or flat CB. | Add `STRATA_METAL_KEEPALIVE_MS` (`useResource:` every 250 ms) to eliminate macOS 1 s idle eviction stalls in agentic tool loops. |
| **2. DFlash2 `block-input` Tap + Fixed 2064 Ring KV + Fragment-Order Repack + Fused `half` Producers** (`dflash2.inc`, `q4_dflash2_bw.cu`) | **DIRECT (High)** — `dflash2.inc` already proves `simdgroup_matrix` (`df2_mma4s` / `df2_mma8`) on M1–M5 Metal in 1 CB per draft round. | **DIRECT (Flagship Win)** — Uses published `RadixArk/Qwen4-35B-A3B-Dflash2` (223 MB w/ Q4_0 selector). **Must tap layer `target+1` post-HC-mix + GemmaRMSNorm (`block-input`), NOT layer output.** Target weights untouched! | **HIGH** — Generalizes to any model with a DFlash/DFlash2/EAGLE block drafter on CUDA/HIP/Metal. | On M3 Pro (150 GB/s), verifying 4–6 tokens in 1 pass amortizes dense + LM head reads across ~3–4.5 accepted tokens (**2.0–2.8x decode speedup**). |
| **3. Exact 2-Stage Bit-Plane LM Head (`vhead_bitplane`)** (`vhead_bitplane.cu`) | **DIRECT (High, Port to MSL)** — Port 4-bit `hi_tiled` + 8-group Cauchy-Schwarz `rho_sb` + seed pass to Metal (`simdgroup_matrix` or `gemv`). | **DIRECT (100% Exact, Zero Weight Loss)** — Qwen4's 248,320×2048 LM head is ~420–540 MB (2.8–3.6 ms/step on M3 Pro @ 150 GB/s). Streaming only 4-bit `hi4` + tiny surviving tiles cuts LM-head time ~1.7–2.0× with **0% quality loss** (greedy/low-temp). | **UNIVERSAL** — Any large-vocab model (128K–256K vocab: Qwen3/4, Gemma, DeepSeek) on CUDA/HIP/Metal. | Requires ~254 MiB extra unified memory for `hi_tiled` + 3.8 MiB `rho_sb` (fits easily in 36 GB). Only for greedy argmax (or top-K bound variant for sampling). |
| **4. Fused All-in-One GDN Decode Kernel + Lazy Commit Fold** (`gdn.metal:gdn_step_t`, `window.cpp:pend_fold_`) | **DIRECT (High)** — `gdn.metal` is ready-to-study MSL for Apple Silicon (`[[max_total_threads_per_threadgroup]]`, register-resident 128×128 state). | **DIRECT (100% Exact)** — Eliminates 5–7 separate `ggml` ops per GDN layer × 30 GDN layers (= 150–210 dispatches + DRAM roundtrips per step!). | **HIGH** — Generalizes to Qwen3.5/3.6/3.8/4, Kimi-Linear, Mamba2/DeltaNet hybrids across all GPUs. | Must honor `hk = h % h_k` (Qwen4/Flash-Next modulo pairing, NOT `h / VPK`!) and ping-pong conv history buffer. |
| **5. WY/UT Chunked GDN Prefill via `simdgroup_float8x8`** (`gdn_prompt.metal:gdn_cprep2`/`gdn_cstate2`) | **DIRECT (High)** — Uses standard Metal `simdgroup_float8x8` (supported on **M1–M5**, zero macOS 26 MPP requirement!). | **DIRECT (Prefill Win)** — Turns sequential GDN prefill scan on 30 layers into matrix-unit GEMMs sharing `Sm[128][32]` loads across `W S0` & `Q S0`, eliminating `delta` DRAM traffic. | **HIGH** — Transfers to all GDN/DeltaNet models on CUDA (`gdn_rec_tc`), HIP (`gdn_wmma`), and Metal (`simdgroup_float8x8`). | Reordered FP32 summation (non-bitwise vs sequential scan, verified `<2e-3` norm max vs FP64 oracle). |
| **6. Fused Hyper-Connection Read (`gr_norm2` Load Batching + `gr_down_f` + `gr_up_f`)** (`gr.metal`) | **DIRECT (High)** — Directly applicable to `ggml-metal` for `qwen4exp`; eliminates store-to-load stalls and merges 4–6 small HC dispatches per sublayer (× 80 sublayers/step!). | **DIRECT (100% Exact if weights stay BF16/original)** — Do **NOT** apply `STRATA_HC_Q8` if strictly forbidding weight requantization; keep BF16/original weight type in `gr_down_f`/`gr_up_f` and still capture all fusion + load-batching wins. | **MEDIUM-HIGH** — Transfers to all Hyper-Connection / mHC architectures (Qwen3.8/4, DeepSeek-mHC) across CUDA/HIP/Metal. | On M3 Pro, 80 sublayers × 3–5 eliminated HC dispatches = 240–400 fewer dispatches/step! |
| **7. Deterministic Atomic-Free GPU MoE Router + Indirect Dispatch + Grouped `moe_gu`/`moe_down`** (`moe.metal`) | **DIRECT (High)** — `ggml-metal` `mul_mat_id` often launches over all `n_expert` or wastes work on empty experts; `moe_route` + `plan_body` + `dispatchThreadgroupsWithIndirectBuffer` launches **only** distinct active experts and amortizes expert weights across all `T` tokens in a verify window. | **DIRECT (100% Exact)** — Huge win for speculative verification (`T=4..8`) on Qwen4's 256 experts top-8: overlapping experts across draft tokens are read from unified memory **once**, not `T` times! | **UNIVERSAL (MoE)** — Applies to every sparse MoE (Qwen3/4, DeepSeek, Mixtral, GLM, Hy4, Inkling) on Metal/CUDA/HIP. | Fold shared expert into the same work queue (`MonoMoE` virtual expert `256`) to cut another 40 dispatches/step! |
| **8. Pre-Scaled Activation Planes (`xprep`) + `gemv16` FP16 Decode Math** (`units.metal`, `gemv.metal`) | **DIRECT (Medium-High)** — Reduces ALU/bit-unpack latency in `ggml-metal` quantized GEMV (`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_0`). `gemv16` gave +9–15% on M5 Max & ~30% faster window GPU time on M1 Max. | **PARTIAL / CONDITIONAL** — `xprep` is **100% bit-exact** (no weight quantization change, pure activation pre-scaling!). `gemv16` uses FP16 inner dots (KL ~0.009, no weight change — make opt-in `FAST` mode). | **HIGH** — Transfers to all GGUF K-quant / IQ-quant models on Apple Silicon & AMD/NVIDIA SIMT GEMVs. | Most impactful when ALU-bound (M1/M3/M4 on Q3_K/IQ3_S/Q4_K); verify register pressure on M3 Pro's 18 cores. |
| **9. Async Direct-I/O `PleReader` + Bounded `RowCache` + Speculative Batch GPU IQ4_NL Dequant** (`ple_reader.cpp`, `ple.metal`, `q4_specmoeoff.hpp`) | **DIRECT (High)** — Essential on 36 GB M3 Pro! Keeps 11.5 GB `per_layer_token_embd` off RAM via `F_NOCACHE` background thread + 8-way `RowCache` (~0.5 GB) + GPU `ple_iq4nl_dequant_gpu` + `ple.metal` GPU post-ops. | **DIRECT (100% Exact, Critical for 36 GB Fit)** — Without offloading PLE to direct SSD I/O + bounded cache, 22 GB trunk + 11.5 GB PLE = 33.5 GB → triggers macOS VM compressor death spiral! | **MEDIUM** — Transfers to any model with large external embedding/engram/n-gram tables (Qwen3.8/4, DeepSeek Engram, Hy4-Flash). | Also add NVMe keep-alive reads and speculative batch prefetch of `16*(k+1)` rows overlapped with GPU execution. |
| **10. Compact Best-First UBTree + Heavy-Child-Last DFS GDN Verification + Cost-Aware Controller** (`ubtree.hpp`, `controller.cpp`, `suffix_drafter.cpp`) | **DIRECT (High)** — Host-side C++ headers (`ubtree.hpp`, `controller.cpp`, `suffix_drafter.cpp`) are **100% backend-agnostic**! | **DIRECT (100% Exact)** — Enables true tree speculative decoding on Qwen4's **GDN recurrent layers** with peak state stack depth `<= 2` (tiny overhead!), plus zero-cost `ShadowSam` + `numeric_progression_draft` for code/JSON/tables and dynamic `k*` cost control. | **UNIVERSAL** — Works across dense, MoE, and hybrid SSM models on every GPU backend. | Huge advantage over linear-only speculation on bandwidth-limited 150 GB/s M3 Pro when verifying `T=6..8` nodes. |
| **11. SealKV (`Seal4`) Orthogonal Rotated KV + CoW Radix Paged KV Arena** (`q4_sealkv_bw.hpp`, `q4_radix_arena.hpp`) | **DIRECT (High, Port to MSL)** — Eliminates KV bandwidth at long context and prevents memory fragmentation / OOM under multi-slot serving. | **DIRECT (No Weight Re-Quantization)** — Compresses Qwen4's 10 QSA layers from 5.0 GiB → **1.39 GiB @ 256K** with **100% Top-1 match**, rollback-safe 256-tok FP16 ring, and 0 per-token inverse FWHT. | **UNIVERSAL** — Applies to all Transformer/Hybrid/VLM KV caches on NVIDIA/AMD/Apple. | Keep `fp16`/`int8` as default `EXACT` tier and `Seal4` as opt-in long-context tier. |
| **12. macOS VM Footprint/Compressor Budget Guard + `STRX` Contiguous SSD Expert Streamer** (`arena_budget.h`, `stream.cpp`) | **DIRECT (High)** — Prevents macOS watchdog panics and compressor freezes when running larger models (>26 GB on 36 GB M3 Pro) or concurrent apps. | **CONDITIONAL** — Not needed when Qwen4 trunk fits resident (~20–23 GB); becomes **mandatory** if running Qwen4 Q6_K/Q8_0 or >35B MoE models on 36 GB M3 Pro. | **HIGH (UMA Systems)** — Transfers to Apple Silicon, AMD Strix Halo, and NVIDIA DGX Spark UMA budgeting. | Implement `arena_avail` + `resident_cap` vs `footprint_cap` in framework memory planner from day one. |
| **13. Metal 4 MPP `matmul2d` (`q4m_mm.metal`) & FP16 Hi+Lo Split** | **DEFERRED / M5-ONLY** — Requires macOS 26 `MetalPerformancePrimitives` (M5 neural accelerators). On M3 Pro, use `simdgroup_half8x8` (`q4m_moe.metal` `sxsg` path) instead. | **PARTIAL** — FP16 Hi+Lo residual split (`a.hl`) works with `simdgroup_half8x8` on M3 Pro too! | **PORTABLE CONCEPT** — Maps to Tensor Cores (CUDA), WMMA/MFMA (HIP), `simdgroup_matrix` (M1–M4), and MPP (M5+). | Keep runtime feature probe (`supports_metal4()`) so framework auto-selects `simdgroup_matrix` on M1–M4 and MPP on M5+. |
| **14. CUDA-Specific: PDL Megakernels, SwapAB `m16n8k32`, PCIe-vs-CPU Hybrid Offload, `S_K` Re-Quantization** (`q4_sublayer_mega.cuh`, `q4_monomoe_swapab.cuh`, `sk_codecs.hpp`) | **NOT APPLICABLE to M3 Pro Metal** (no discrete PCIe bus, no PTX PDL, no `m16n8k32` INT8 TC; UMA means GPU reads RAM directly at 150 GB/s without PCIe bottleneck). | **NO on `S_K` weight re-quantization** (violates no-further-quant constraint). **YES on folded shared expert + W2_TABLE ordering** (weight-agnostic!). | **HIGH for NVIDIA/AMD Backends** — Directly informs our framework's discrete-GPU backend (RTX 30/40/50, RDNA3/4). | Do not copy CPU-offload complexity onto Apple UMA; DO adopt folded shared expert & queue ordering everywhere. |
| **15. Lossy Approximations (`STRATA_KVA`, `STRATA_ROUTE_TAIL_SKIP`, `STRATA_ROUTE_PRIOR`, `STRATA_HC_Q8`)** | **OPT-IN ONLY / SKIP BY DEFAULT** — Strata itself reverted `ROUTE_TAIL_SKIP`, `ROUTE_PRIOR`, and `KVA` to OFF by default after measuring extraction/agent regressions (`DETAILS.md:1239, 1303`; `KVA.md:16-30`). | **SKIP for Exact Mode** — Violates zero-degradation target; never enable silently. | **CAUTIONARY LESSON** — Only expose behind explicit lossy flags gated by agent/extraction evals, not just perplexity/needle tests. | Huge engineering lesson: needle-in-a-haystack passes even when multi-fact extraction & agent tool loops fail! |

---

## 5. Prioritized Engineering Action Items for Our Framework

Ordered by **Expected Speedup / ROI vs Engineering Effort** on Apple Silicon M3 Pro (36 GB, 150 GB/s) + `qwen4exp` (without further weight quantization), while keeping clean abstractions for multi-model / multi-GPU generalization.

### Tier 1 — Immediate High-ROI Wins (Low Effort, High Impact)

1. **Metal Runtime Hygiene: Spin-Wait, Untracked Buffers, Single-CB Concurrent Encoding, and macOS Idle Keep-Alive**
   - **Reference:** `engine/metal/src/mtl_rt.mm` (`run_graph_flat`, `alloc_untracked`, `start_keepalive`, `require_fit`).
   - **Action:**
     - Switch hot decode command buffers to `commandBufferWithUnretainedReferences` + `MTLDispatchTypeConcurrent` + `MTLResourceHazardTrackingModeUntracked` + explicit minimal `MTLBarrierScopeBuffers` + PSO deduplication.
     - Add bounded spin-wait (up to 15–20 ms) before `waitUntilCompleted` (configurable via env flag).
     - Add the 250 ms `useResource:` keep-alive thread with `kern.memorystatus_vm_pressure_level` pause guard to eliminate ~0.3–1.0 s macOS GPU residency eviction stalls between agent turns.
     - Add `require_fit` threadgroup-size assertions to prevent silent Metal dispatch drops.
   - **Expected Impact:** **+5–10% steady decode tok/s** and **elimination of 300–1,000 ms inter-turn TTFT spikes** across *all* models on Apple Silicon. Effort: **1–2 days**.

2. **Direct-I/O Async PLE Table Reader (`F_NOCACHE`) + Bounded 8-Way `RowCache` + GPU PLE Post-Ops**
   - **Reference:** `engine/src/ngram/ple_reader.cpp`, `engine/metal/src/engine/msl/ple.metal`, `engine/src/q4lite/q4_specmoeoff.hpp:119-121`.
   - **Action:**
     - Never `mmap` the 11.5 GB `per_layer_token_embd.weight` into the 36 GB M3 Pro working set. Serve it from a dedicated background I/O thread using `F_NOCACHE` + `F_RDAHEAD=0`, page-aligned coalescing, a bounded ~512 MiB 8-way set-associative `RowCache`, and NVMe keep-alive reads.
     - Port `ple_iq4nl_dequant_gpu` and `ple.metal` (`ple_gnorm`, `ple_gate_norm`, `ple_conv_add`) to run PLE dequant + gated conv on GPU, overlapping SSD speculative batch prefetch (`16*(k+1)` rows) with GPU compute.
   - **Expected Impact:** **Unlocks full-resident 22 GB Qwen4 trunk on 36 GB M3 Pro with zero macOS VM compression/swap**, preventing a 2–5× memory-pressure collapse. Effort: **2–3 days**.

3. **Zero-Cost Drafters (`ShadowSam` + `numeric_progression_draft`) & Cost-Aware Speculation Controller**
   - **Reference:** `engine/src/spec/suffix_drafter.cpp`, `engine/src/spec/controller.cpp`, `engine/src/q4lite/q4_specmoeoff.hpp:124-168`.
   - **Action:**
     - Integrate Strata's backend-agnostic `ShadowSam` (including diff-prefixed lines for code edits) and `numeric_progression_draft` (degree 0–3 polynomial tables) alongside a MoE-aware `Controller` that tracks online per-position EMA acceptance and step latency buckets (`k*` selection).
     - Adopt Strata's deterministic position-keyed Philox sampler (`sample.metal`) and frozen A/B + KL/top-1 verification harness (`docs/BENCHMARK_PROTOCOL.md`, `STRATA_METAL_STEPPROF`).
   - **Expected Impact:** **+10–18% on code-edit / agentic / structured outputs** immediately, **+2–6% across general workloads** once paired with MTP/DFlash2, 100% lossless. Effort: **2–3 days**.

---

### Tier 2 — Core Kernel & Speculation Breakthroughs (Medium Effort, Transformative Impact)

4. **DFlash2 Block Drafter on Metal with Qwen4 `block-input` Tap & Fragment-Order Repacked Weights**
   - **Reference:** `engine/metal/src/engine/dflash2.inc`, `engine/metal/src/engine/msl/dflash2.metal`, `docs/QWEN4_35B.md` §13.
   - **Action:**
     - Implement `df2_tap_block` capturing **layer `target + 1`'s post-HC-mix + GemmaRMSNorm input** for taps `[19, 23, 27, 31, 35]` (exact contract of `RadixArk/Qwen4-35B-A3B-Dflash2`).
     - Use the fixed 2064-slot ring KV (~84 MB), Q4_0 selector codebooks (223 MB total pack), load-time fragment-order `simdgroup_matrix` repacking of draft Q4_0/Q8_0 weights, fused `half` producer outputs, draft vocabulary subsetting (`draft_vocab.bin`), and 10.6 MiB `rowlog` lineage cache.
     - Encode the entire 5-layer draft block + head + top-16 + selector walk into **1 Metal command buffer**.
   - **Expected Impact:** **+80% to +160% decode tok/s on M3 Pro** (amortizing 150 GB/s dense + LM head reads across 3–5 accepted tokens per verify pass; target ~80–120+ tok/s on Qwen4-35B-A3B without touching target weights). Effort: **1–2 weeks**.

5. **Fused GDN Decode Kernel (`gdn_step`) + Lazy Commit Fold + Fused Load-Batched Hyper-Connections (`gr_norm2`/`gr_down`/`gr_up`)**
   - **Reference:** `engine/metal/kernels/gdn.metal`, `engine/metal/kernels/gr.metal`, `engine/metal/src/engine/window.cpp:551-565`.
   - **Action:**
     - Replace multi-op `ggml` GDN decode subgraph with a single register-resident Metal kernel (`128×128` state in registers, conv4 + SiLU + L2 norm + delta update + gated RMSNorm + ping-pong history + `commit = 0x100|k`) across all `T` verify tokens, deferring commit folds to the next window's CB.
     - Replace multi-op Hyper-Connection sublayer ops with fused `gr_norm2` (explicit load batching before `R` store), `gr_down_f` (fused `w_down` + `w_inject` with 2-unit prefetch), and `gr_up_f` (keeping original weight dtype for zero quantization loss).
   - **Expected Impact:** **Eliminates ~400–550 kernel dispatches and dozens of MB of intermediate activation DRAM traffic per verify step** → **+15–30% decode speedup** on Qwen4-35B-A3B. Effort: **1–2 weeks**.

6. **Exact 2-Stage Bit-Plane LM Head (`vhead_bitplane`) Ported to Metal**
   - **Reference:** `engine/src/kernels/cuda/vhead_bitplane.cu` (`BitplaneHeadHandle`).
   - **Action:**
     - At model load, build the 4-bit `hi_tiled` plane (~254 MiB for `248K × 2048`) + 8-group rounded-UP fp16 Cauchy-Schwarz residual bounds `rho_sb` (3.8 MiB) from the model's existing `output.weight` (Q8_0/Q6_K/Q4_K/Q5_K).
     - Run Stage 1 (`hi4` tiled GEMV/MMA + per-tile upper bounds + seed top-1) → Seed exact pass → Stage 2 exact evaluation on surviving tiles only, for greedy (and optionally top-K-bounded sampled) decode across `T=1..8` verify tokens.
   - **Expected Impact:** Cuts LM-head DRAM traffic by **~45–50%** (**~1.3–1.8 ms saved every single decode/verify step** on M3 Pro 150 GB/s = **+8–15% end-to-end decode** with **100.000% exact argmax**, zero weight loss). Effort: **1 week**.

7. **Deterministic Atomic-Free GPU MoE Planner + Indirect Grouped Expert Kernels + Folded Shared Expert**
   - **Reference:** `engine/metal/kernels/moe.metal` (`moe_route`, `plan_body`, `moe_gu`, `moe_down`), `engine/src/q4lite/q4_monomoe_swapab.cuh` (`kMonoSharedId`, `W2_TABLE`).
   - **Action:**
     - Fuse Softmax + Top-8 + expert CSR grouping + indirect grid write (`P_IGU`/`P_IDN`) in one TG; launch `moe_gu` (fused gate+up+SwiGLU) and `moe_down` indirectly over **only** distinct active experts, decoding weights once per `(expert, row)` across all `NE` tokens routed to that expert in the verify window.
     - Fold the shared expert into the same MoE work queue (virtual expert `256`) and combine pass.
   - **Expected Impact:** **+20–35% faster MoE verification** at `T=4..8` (critical multiplier for DFlash2/MTP/UBTree), 100% bit-exact. Effort: **1–2 weeks**.

---

### Tier 3 — Prefill, Tree Verification & Long-Context Overhauls (Medium-High Effort)

8. **WY/UT Chunked GDN Prefill on Metal `simdgroup_float8x8` + Fused GDN Input Projections**
   - **Reference:** `engine/metal/kernels/gdn_prompt.metal` (`gdn_cprep2`, `gdn_cstate2`), `window.cpp:105-111`.
   - **Action:**
     - Implement `GC=32` WY/UT chunked GDN prefill using `simdgroup_float8x8` (fully supported on M3 Pro — no macOS 26 MPP dependency!), sharing `Sm[128][32]` state tiles across `W S0` and `Q S0` and folding `M @ delta` into the state kernel.
     - Fuse `qkv + z + alpha + beta` input projections into a single GEMM during prefill.
   - **Expected Impact:** **2–4× faster GDN recurrence prefill** on M3 Pro across 4K–64K+ prompts. Effort: **1–2 weeks**.

9. **Compact UBTree Speculative Verification with Heavy-Child-Last GDN State DFS (`max_stack <= 2`)**
   - **Reference:** `engine/include/strata/spec/ubtree.hpp` (`select_ubtree_host`, `best_prefix_for_cost`, `pack_tree_dfs_ops`, `ubtree_exact_qsa_cap`).
   - **Action:**
     - Upgrade linear DFlash2 verification to `T <= 8` best-first UBTree verification with Dinkelbach cost pruning.
     - Implement the `pack_tree_dfs_ops` stack-depth-`<=2` state save/restore inside the fused GDN verify kernel so arbitrary branching trees verify in 1 pass on hybrid SSM models with only 2 extra scratch slots per value head.
   - **Expected Impact:** **+15–25% higher accepted tokens per verify round** over linear DFlash2 chains, especially on higher-entropy reasoning/prose. Effort: **1–2 weeks**.

10. **Pre-Scaled Activation Planes (`xprep`) + Opt-In `gemv16` + FP16 Hi+Lo Split Prefill GEMMs**
    - **Reference:** `engine/metal/kernels/units.metal`, `gemv.metal`, `q4m_mm.metal`.
    - **Action:**
      - Fuse `xprep` plane emission into `gr_up`, `gdn_step`, and `qsa_merge` so quantized GEMVs (`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`) use shift-free in-place masking.
      - Expose `gemv16` (FP16 inner dot, FP32 scale/outer sum) as an opt-in `FAST` profile gated by KL `< 0.02`.
      - Use FP16 hi+lo split (`a.hl`) on `simdgroup_half8x8` prefill GEMMs where FP16 alone degrades long-context logits.
    - **Expected Impact:** **+10–15% decode** on K-quant / IQ-quant weights (`gemv16` + `xprep`) and cleaner prefill precision. Effort: **2 weeks**.

11. **SealKV (`Seal4`) Orthogonal Rotated KV Cache + CoW Radix Paged KV Arena + macOS Footprint Planner**
    - **Reference:** `engine/src/q4lite/q4_sealkv_bw.hpp`, `q4_radix_arena.hpp`, `engine/metal/src/engine/arena_budget.h`, `engine/metal/kernels/qsa.metal`.
    - **Action:**
      - Implement QSA `qsa_prep`/`qsa_score`/`qsa_topk` with identity-budget bypass (`pos < 2051`) and static 64-tok CoW Radix Paged KV Arena (0 VM unmaps) + conversation checkpoint spreading (`--prompt-cache-spread`).
      - Port `Seal4` (128-tok FP16 sink + 256-tok FP16 rollback-safe ring + 16-tok FWHT-128 Lloyd-Max sealed blocks, zero per-token inverse FWHT) for 128K–256K+ contexts on 36 GB M3 Pro (**1.39 GiB @ 256K**, 100% Top-1 match).
      - Embed `arena_budget.h` (`resident_cap` vs `footprint_cap`, `arena_avail`) in the framework's unified memory manager to prevent macOS compressor stalls.
    - **Expected Impact:** Enables **128K–256K+ contexts and multi-slot agentic serving on 36 GB M3 Pro** with near-zero KV bandwidth overhead and zero OOM/watchdog risk. Effort: **2–3 weeks**.

---

### Tier 4 — Multi-GPU & Future Discrete GPU Backend Patterns (Cross-Platform Roadmap)

12. **Discrete-GPU Backend Architecture (NVIDIA CUDA / AMD HIP):**
    - Adopt Strata's `native_mmvq_il` interleaved `q8_1` activations + per-arch autotuned row-per-warp tables (`MMVQ_IL_TABLE.md`), `EXPDEC` smem-staged MoE activations, `STRATA_SIDE_MIXER` graph branching, `SpecMoEOff++` multi-hit DMA vs single-hit CPU split + `MoRE` 1-layer-ahead router prefetch, `STRATA_PREFILL_ROUTED_STREAM` unrouted-expert skip, and Hopper/Blackwell 2-sublayer PDL megakernels (`q4_sublayer_mega.cuh`) with self-rearming `0xFFFFFFFF` sentinels.
    - Enforce Strata's CI discipline across all backends: automated register-spill regression checks (`check_cuda_spills.py`), interleaved A/B benchmark gates, and mandatory functional extraction + agent-loop suites (never relying on perplexity or needle tests alone).
