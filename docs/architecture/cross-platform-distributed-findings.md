# Cross-Platform & Distributed Inference Architectural Knowledge Base

**Scope:** Portable, production-grade architectural findings, kernel portability mappings, single-node multi-GPU memory/offload laws, and distributed/multi-node starting points distilled from our Apple M3 Pro `qwen4exp` (`Qwen4-35B-A3B`) + `DFlash2` hyperoptimization campaign (`Patches 0001..0010`) and source-level analysis of `Niko1221/Strata` (commit `7db5058`, release `0.2.29`) and `ggml-org/llama.cpp` (commit `03ab4fa`).

**Cross-Linked Local References (avoid duplication — read these for M3 Pro deep-dives):**
- M3 Pro Kernel Audit & Exact Byte Roofline: [metal-qwen4-kernel-audit.md](./metal-qwen4-kernel-audit.md)
- M3 Pro Optimization Playbook & Negative Results: [metal-optimization-playbook.md](./metal-optimization-playbook.md)
- M3 Pro Empirical Experiment Ledger (`M001..M014`): [EXPERIMENTS.md](../experiments/EXPERIMENTS.md)
- Strata Codebase Analysis & Transferability Matrix: [strata-analysis.md](../references/strata-analysis.md)

---

## 1. Verification Status Discipline

Every finding, metric, table row, and architectural proposal in this document is explicitly tagged with its epistemic provenance so downstream teams never conflate local measurements with external observations or untested designs:

| Tag | Meaning | Evidence Standard |
|---|---|---|
| `[VERIFIED-M3PRO]` | Empirically measured on our local Apple M3 Pro (18-core Apple9 GPU, 36 GB UM, 150 GB/s, macOS 14.6.1) via `bench_metal_kernels.cpp` / `test-backend-ops` / `inspect_gguf.py`. | Exact µs, GB/s, RMSE, and `test-backend-ops` pass counts logged in [EXPERIMENTS.md](../experiments/EXPERIMENTS.md). |
| `[OBSERVED-STRATA-SRC]` | Verified directly in `Niko1221/Strata` source code (`7db5058`), `llama.cpp` backend code (`03ab4fa`), or Strata's repo benchmark reports; **not yet executed locally on non-Mac hardware**. | Exact file paths, line numbers, symbols, and cited hardware conditions. |
| `[UNVERIFIED-DESIGN]` | First-principles architectural extrapolation, bandwidth/collective math, or distributed protocol starting point for future non-Mac / multi-node projects. | Must pass local roofline + exactness gates (Section 6) before promotion. |

---

## 2. Patch Portability Matrix (`0001..0010` → CUDA / HIP / Vulkan / SYCL / Distributed)

### 2.1 Master Portability Table

Reference anchor: `Patches 0001..0010` applied to `llama.cpp` (`03ab4fa`) for `Qwen4-35B-A3B-Cyber-Q4_K_M` (`40L = 30 GDN + 10 QSA`, `256E top-8`, `n_embd=2048`, `d_ff=512`, `hc=4`, `V=248,320`) + `DFlash2` (`block_size=8`).

| Patch | Optimization & M3 Pro Proof `[VERIFIED-M3PRO]` | NVIDIA CUDA (`SM80/89/90/100/120`) `[OBSERVED-STRATA-SRC]` | AMD ROCm / HIP (`RDNA2/3/4`, `CDNA2/3`) `[OBSERVED-STRATA-SRC]` | Intel XPU / SYCL (`Arc A/B`, `Xe2/3`) `[OBSERVED-STRATA-SRC]` | Vulkan (`ggml-vulkan`) `[OBSERVED-STRATA-SRC]` | Distributed / Multi-Node Impact `[UNVERIFIED-DESIGN]` |
|---|---|---|---|---|---|---|
| **`0001`** | `DFlash2` `target_feature="hc_mixed"` (`attn_mix.cur`) + all-SWA `is_swa_bounded` fix (`--draft-max 7`). | **PORTABLE (0 backend code)** — Pure host graph & `common/speculative.cpp` fix. Note: Strata CUDA supports `--draft-tap block-input` (`core/tap_plan.hpp`, `q4_dflash2_bw.cu`, `sm_75+`). | **PORTABLE (0 backend code)** in `llama.cpp`. Strata HIP currently lacks Qwen4 DFlash2 UI path (falls back to MTP). | **PORTABLE (0 backend code)** in `llama.cpp`; Strata `strata-inkling` SYCL already runs DFlash2 (`--draft dflash2`, `2048`-entry ring). | **PORTABLE (0 backend code)** — Host graph fix unlocks lossless `K=8` verify on Vulkan too. | **PP/TP:** Must tap post-HC-mix hidden states on ranks owning layers `[20,24,28,32,36]` and gather `5 × 2048` (`20 KiB` FP16/tok) to the drafter rank (see Strata `src/comm/split_dflash2.hpp`). |
| **`0002`** | `SSM_CONV` 128-ch TG tiling (`45.7→11.8 µs` `N=1`, `3.87×`; `39.6→15.1 µs` `N=8`, `2.62×`). | **ALREADY NATIVE** — `ggml-cuda/ssm-conv.cu:218-246` already launches `threads=128`, `blocks=(n_s, nr/128, 1)` for `n_t<=32` + `ssm_conv_state_f32` history fusion (`fusion.cu:2079-2268`). | **ALREADY NATIVE** via HIP compile of `ggml-cuda/ssm-conv.cu` (`threads=128` = 4×wave32 on RDNA, 2×wave64 on CDNA — zero waste!). | **CHECK/PORT** — `ggml-sycl/fusion.cpp:267-355` fuses `SSM_CONV+BIAS+SILU`; verify `SG16`/`SG32` channel tiling for `n_t<=16` (`ne01=8192`). | **ALREADY NATIVE** — `ggml-vulkan.cpp:4709-4711` dispatches `{32, 16, 1}` (512 threads) with fused `silu` & `bias+silu`. | **TP:** Embarrassingly parallel across channel shard `8192 / P` (zero comm); each rank maintains its own `(d_conv-1)` history slice. |
| **`0003`** | `Q4_K` `FC_mul_mv_split` compile-time half-warp dual-row for `ne00=512` (`nb=2`, `+20%` `N=1`, `+24%` `N=8`). | **PARTIAL / AUDIT NEEDED** — `ggml-cuda/vecdotq.cuh:505` uses `VDR_Q4_K_Q8_1_MMVQ=2` (`QR4_K=2`, `QI4_K=64` → 16 threads/superblock on warp32 → `nb=2` fills all 32 lanes!). **HOWEVER**, check `mmvq` `nwarps` K-stride on `ne00=512`: `2` blocks across `nwarps=4` still idles warps if K-split > 2! | **CRITICAL ON CDNA WAVE64 (`gfx906/90a/942`)** — On wave64 (64 lanes), 16 lanes/superblock × `nb=2` = only 32 active lanes (**50% wave64 idle** unless dual-row-per-wave64 is specialized!). RDNA wave32 matches CUDA warp32. | **CHECK `SG16`/`SG32`** — Intel Arc `SG16` fits 1 superblock/SG cleanly (`nb=2` → 2 SGs or 2 iters/SG); avoid `SG32` K-splitting beyond 2 blocks. | **AUDIT `mul_mat_vec_q4_k.comp`** — Verify `subgroup_size` (32 vs 64 on AMD Vulkan) does not idle upper lanes when `nb=2`. | **TP/EP:** Under **EP**, expert `d_ff=512` stays intact (`nb=2`, full benefit). Under **TP** across `P>=2` ranks, `ffn_down` splits to `512/P = 256` (`nb=1`!), making narrow-`K` specialization even more critical! |
| **`0004`** | `Q8_0` `mul_mv` clamp `nsg = min(4, max(1, ne00/256))` + barrier-free `NSG==1` (`hc_attn_up` `+40%`). | **PARTIAL** — `ggml-cuda/mmvq.cu` uses 1 warp/row (`ncols_dst=1`) or `nwarps` across rows (`nrows_dst`), so narrow `K=256` (`nb=8` blocks of 32) naturally fits 1 warp (`VDR=2` → 4 iters/warp, zero idle warps, zero shmem barrier). Verify multi-warp K-reductions aren't triggered for `K=256`. | **CDNA WAVE64 WATCHOUT** — `K=256` = 8 `Q8_0` blocks × 4 lanes/block (`VDR=2`) = 32 lanes active → **50% idle on wave64** unless 2 rows/wave64. RDNA wave32 is full-width. | **NATIVE (`SG16`/`SG32`)** — `K=256` fits 1 subgroup with zero inter-SG barrier. | **AUDIT `mul_mat_vec_q8_0.comp`** — Clamp workgroup K-split to `<= nb/8` to avoid idle subgroups on `hc_attn_up` (`[256, 8192]`). | **TP:** Replicating `hc_*` (`179 MB` Q8_0 + `338 MB` BF16) vs sharding `hc_attn_up` (`K=256`): never split `K=256` across ranks; split output `N=8192` if sharding. |
| **`0005`** | Hardware `simdgroup_half8x8 × float8x8` `Q4_K mul_mv_mma` + 18-core `NSG` (`DFlash2 fc N=8` `+25%`). | **SUPERSEDED BY `mmq-few` / `native_mmvq_il`** — `llama.cpp` `ggml-cuda/mmq-few.cu` & `mmq.cu` already use `dp4a` / INT8 `mma.sync.m16n8k32` (`sm_80+`) for `Q4_K`. Strata `native_mmvq_il` (`q8_1_il.cuh`, `MMVQ_IL_TABLE.md`) uses per-SM-gen (`80/89/120`) rows/warp + interleaved `int4` loads (`5-tok Q5_K 899→491 µs`). | **PORT TO RDNA3/4 WMMA & CDNA MFMA** — `llama.cpp` HIP uses `dp4a` MMVQ / WMMA MMQ (`gfx1100/1151/1201`) and MFMA (`gfx90a/942`). Strata `STRATA_PF_FUSED=1` & `hip_unsloth_wmma.hpp` show large wins on `gfx1100/1151`. RDNA2 (`gfx1030`) has **no** matrix cores (`dp4a` only). | **PORT TO XMX `joint_matrix`** — Strata `strata-inkling` SYCL achieves full throughput via 2-term `BK=16` exact GGUF MoE & INT8/FP16 XMX `joint_matrix` (`INTEL_ARC.md:208,226`). | **PORT VIA `VK_KHR_cooperative_matrix`** — `ggml-vulkan` coopmat2 (`NV_cooperative_matrix2`) or coopmat1 for `N=2..16` `Q4_K` (verify `dequant` register pressure). | **TP:** Smaller per-rank `N/P` reduces grid waves — **always retune `NSG`/tile size for `N/P`** (same lesson as M3 Ultra `nsg=16` → M3 Pro `nsg=4..8`!). |
| **`0006`** | Bounded CB spin-wait (`GGML_METAL_SPIN_MS=20`, ARM64 `yield`, short CB `15.3→9.5 µs`). | **SUPERSEDED BY CUDA GRAPHS** — `ggml-cuda.cu:3124-3243` captures the decode graph into `cudaGraphExec_t` (single launch, ~5–15 µs total CPU overhead) + `cudaEventBlockingSync` off (`cudaDeviceScheduleSpin` / busy-wait stream sync). | **HIP GRAPHS + `STRATA_SPLIT_OVERLAP`** — HIP Graphs eliminate per-kernel launch latency; on multi-GPU HIP, `STRATA_SPLIT_OVERLAP=1` removes 1 stream sync + 1 graph launch via GPU ready-flag polling (`MULTI_GPU.md:174-178`). | **LEVEL ZERO IMMEDIATE CMD LISTS + SYCL `command_graph`** — Strata enables `UR_LOADER_USE_LEVEL_ZERO_V2=1` + SYCL `command_graph` decode replay on Arc Battlemage (`INTEL_ARC.md:224`). | **VK TIMELINE SEMAPHORE / SPIN POLL** — Batch whole decode into 1 `VkCommandBuffer` and poll `vkGetFenceStatus` bounded (`<=20 ms`) before blocking wait. | **Multi-Node:** Replace blocking host wait with GPU-initiated doorbell / RDMA completion polling or `cudaStreamWaitValue32` (`STRATA_SPLIT_OVERLAP` / `q4_sublayer_mega.cuh` `0xFFFFFFFF` self-rearm). |
| **`0007`** | Expert-grouped `Q4_K mul_mv_id_grp` gated to `ne21 ∈ [12..31]` (SLC-aware crossover). | **NATIVE IN `mmq` / `mmq-few` + STRATA `MonoMoE SwapAB`** — `llama.cpp` CUDA `mmq-few.cu:1654` & `mmq.cu` group experts via `ids` sorting for `N>=8..16` (`get_mmvq_mmid_max_batch`). Strata `q4_monomoe_swapab.cuh` folds shared expert as virtual ID `256` and swaps A/B (`mma.m16n8k32`, weight=A, `M<=8` tokens=B) for **zero padding waste even at `N=2..8`!** | **HIGH-VALUE PORT** — Discrete RDNA3/4 (`Infinity Cache` 64–96 MB) has higher L3 hit rate than M3 Pro 24 MB SLC, shifting the crossover; RDNA4/CDNA `SwapAB` WMMA/MFMA avoids 32-col padding waste. | **HIGH-VALUE PORT** — Arc B70 has smaller L2 (~18 MB); expert grouping + `BN=128` XMX tiling pays earlier (`N>=4..8`). | **HIGH-VALUE PORT** — `ggml-vulkan` lacks zero-padding grouped `mul_mv_id` for `N=8..31`; gate empirically by GPU L2/LLC size! | **EP:** Under EP with `W` ranks, each rank sees `8/W` active experts/tok (`~35/W` unique at `N=8`) — lower unique count increases per-expert token reuse at high batch `c>=4`, shifting crossover down. |
| **`0008`** | Graph fusion `SIGMOID + SCALE(2.0) + DSV4_HC_POST` (`-160` dispatches/tok; `1.48× N=1`, `1.72× N=8`). | **ALREADY NATIVE** — `ggml-cuda/fusion.cu:3192-3200` ALREADY fuses both `{SCALE, SIGMOID, SCALE, DSV4_HC_POST}` and `{SIGMOID, SCALE, DSV4_HC_POST}` into `ggml_cuda_op_dsv4_hc_post`! | **ALREADY NATIVE** via HIP compile of `ggml-cuda/fusion.cu`. Strata HIP also fuses `gr_norm2`/`gr_down`/`gr_up` (`STRATA_HC_UPMIX=1`). | **MISSING — PORT** — `ggml-sycl/dsv4-hc.cpp:156` implements unfused `dsv4_hc_post` without `SIGMOID+SCALE` fusion in `ggml-sycl/fusion.cpp`. | **ALREADY NATIVE** — `ggml-vulkan.cpp:15910, 16909` already fuses `hc_post_sigmoid_gate_pattern`! | **TP:** Fuse `DSV4_HC_POST` right after the sublayer's `AllReduce` (or fuse `AllReduce + HC_POST` epilogue on NVLink/NCCL) to keep `4×` residual stream strictly local. |
| **`0009`** | Exact 2-Stage Bit-Plane `Q8_0` LM Head (`N=1: 1.78×, 212 GB/s eff`; `N=8: 1.71×, 196 GB/s eff`; 100% exact argmax). | **PROVEN IN STRATA (`vhead_bitplane.cu`) — PORT TO `llama.cpp` CUDA!** Strata uses INT8 `mma.sync.m16n8k32` (`sm_80+`), supports `Q8_0/Q6_K/Q4_K/Q5_K`, `T=1..16`, `254 MiB hi4 + 31.8 MiB d + 3.8 MiB rho` (`>=28 GiB` auto-on Blackwell). **Not yet in `llama.cpp` `ggml-cuda`.** | **HIGH-VALUE PORT (RDNA3/4 WMMA / CDNA MFMA / RDNA2 `dp4a`)** — Strata's `vhead_bitplane.cu:79-83` guards `STRATA_VHEAD_SM80` (`!__HIPCC__`), so HIP currently lacks the TC path. Porting to RDNA3/4 INT8 WMMA (`16×16×16`) or `dp4a` recovers the same ~1.7–1.9× exact speedup! | **HIGH-VALUE PORT (XMX INT8 `joint_matrix`)** — Intel Arc XMX natively runs `int8 × int8 → int32` `joint_matrix` (1:1 match with `hi4` nibble unpack + `q8_1` activations). | **HIGH-VALUE PORT (`dp4a` / `coopmat`)** — Same SoA `hi4 + d + rho` layout; `N=1` scalar `dp4a` + `N=2..8` coopmat. | **GAME-CHANGER FOR VOCAB-PARALLEL LM HEAD** — Slashes BOTH local DRAM reads (~1.75×) AND inter-node vocab `AllGather` traffic by **>1,000×** (Section 4.3)! |
| **`0010`** | macOS 14+ `useResource:` 250 ms GPU residency keep-alive + `vm_pressure_level` backoff. | **NOT NEEDED (Linux CUDA)** — Discrete VRAM is statically wired via `cudaMalloc`. **WINDOWS WDDM CAVEAT:** WDDM can evict idle/oversubscribed VRAM to shared RAM (`STRATA_ARENA_PIN_GIB=8` cap under WDDM, `MULTI_GPU.md:163`). | **LINUX UMA (`gfx1151` Strix Halo) NEEDS GTT GUARD** — Linux `amdgpu` TTM defaults to 50% RAM (`ttm.pages_limit` needed for 112 GiB GTT, `STRIX_HALO.md:65`); `mlock` prevents host swap. Discrete ROCm VRAM is static. | **XE DRIVER EVICTION HAZARD** — Intel `xe` driver silently spills VRAM oversubscription to host RAM (`INTEL_ARC.md:129`); enforce `1.5 GiB` headroom + `STRATA_VERIFY_NO_HOST=1`. | **OS-DEPENDENT** — macOS MoltenVK inherits Metal eviction; Linux discrete Vulkan stays wired; Windows Vulkan obeys WDDM residency budgets. | **Multi-Node:** Prevents **tail-latency amplification** on Mac nodes in heterogeneous clusters (one evicted Mac stalling the entire pipeline for 400–1000 ms!). |

### 2.2 Microarchitectural Porting Notes (Warp/Wave, Matrix Units & Bit-Plane Layout)

1. **Warp / Wave Width Asymmetry (`SSM_CONV` & Half-Warp `Q4_K` `ne00=512`)** `[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`:
   - **Apple Silicon Metal (`SIMD=32`), NVIDIA CUDA (`warp=32`), AMD RDNA2/3/4 (`wave32`):** All share 32-lane execution. For `Q4_K` with `QK_K=256`, `ne00=512` (`ffn_down_exps`) yields `nb = 2` superblocks. Assigning 16 lanes per superblock (or 2 rows × 16 lanes, `Patch 0003`) hits 100% lane utilization.
   - **AMD CDNA2/3 (`gfx90a`/`gfx942`) & GCN5 (`gfx906` MI50) (`wave64`):** Fixed 64-lane wavefronts double the minimum work needed to avoid lane idling. On `ne00=512` (`nb=2`) `Q4_K` or `ne00=256` (`nb=8`) `Q8_0`, a naive 1-row/wave64 kernel leaves **50% of every wave64 idle**. Porting `Patch 0003` & `0004` to CDNA requires **2–4 rows per wave64** (`row_sub = lane >> 5`, `sub_lane = lane & 31`) with zero cross-half reductions.
   - **Intel Xe / Battlemage (`SG16` / `SG32`):** Native `SG16` maps 1:1 to a single `Q4_K` superblock (16 lanes × 16 weights = 256) with zero wasted lanes even at `nb=1` (`K=256`, e.g., under TP=2!).
2. **Matrix-Unit Mapping (`Patch 0005` & `Patch 0009`)** `[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`:
   - **Metal Apple9 (`Patch 0009`):** Lacks INT8 `simdgroup_matrix`; uses `simdgroup_half8x8 × simdgroup_float8x8` with the IEEE-754 FP16 `1024.0h + q` bias-free nibble trick (direct-register `NT=4` = 32 rows/TG, zero smem/barriers in K-loop) achieving **2.80 ms** at `N=8` (`195.6 GB/s` effective = `130.4%` of 150 GB/s peak).
   - **NVIDIA Ampere/Ada/Hopper/Blackwell (`sm_80..121`, Strata `vhead_bitplane.cu:122-130`):** Uses native INT8 PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` against `Q8_1` activations (`uint2 hi_tiled` packed directly into `m16n8k32` `A` fragment order, `T=1..8` = 1 `N`-tile, `T=9..16` = 2 `N`-tiles), eliminating FP16 conversion entirely and supporting `Q8_0`, `Q6_K`, `Q5_K`, and `Q4_K` in one unified 4-bit `hi_tiled` layout (`254 MiB` + `31.8 MiB d_tiled` + `3.8 MiB rho_sb` for `248,320 × 2048`).
   - **AMD RDNA3/4 (`gfx1100/1151/1201`) & CDNA2/3 (`gfx90a/942`):** Map Stage 1 to `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` (RDNA3/4) or `v_mfma_i32_16x16x16i8` / `16x16x32` (CDNA2/3), tiling `16` vocab rows × `16` tokens in a single wave!
   - **Intel Arc (`bmg-g21/g31`):** Map Stage 1 to SYCL `ext::oneapi::experimental::matrix::joint_matrix` (`int8 × int8 → int32` on XMX, `8×16×32`).
3. **Graph Capture & Launch-Overhead Elimination (`Patch 0006`)** `[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`:
   - **Metal:** No native whole-graph capture without ICB limits; best practice is **1 concurrent `MTLCommandBuffer`** + `Untracked` buffers + explicit `MTLBarrierScopeBuffers` + PSO dedup (`mtl_rt.mm`) + bounded spin-wait (`Patch 0006`, `GGML_METAL_SPIN_MS=20`).
   - **CUDA / HIP:** `cudaGraph` / `hipGraph` replay cuts 2,500+ kernel launches to one host call (~5–15 µs). On Hopper/Blackwell (`sm_90/100/120`), Strata goes further with **2-sublayer static PDL megakernels** (`q4_sublayer_mega.cuh`: `griddepcontrol.launch_dependents`, `0xFFFFFFFF` self-rearming sentinels for zero-`cudaMemset` graph replay, L2 prefetch of upcoming router/shared-expert weights) and **side-branching** (`STRATA_SIDE_MIXER=1/2`: **+9–10%** on RTX 5090 Qwen4 IQ3_S, **+6.7%** on DGX Spark GB10, bit-exact — note: measured `-63%` on AMD R9700, so keep backend-gated!).
   - **SYCL (Intel Arc):** `UR_LOADER_USE_LEVEL_ZERO_V2=1` (immediate command lists) + SYCL `command_graph` decode replay (`INTEL_ARC.md:224`).

---

## 3. Non-Mac Single-Node & Multi-GPU Findings (CUDA, HIP/ROCm, Intel Arc, NUMA)

### 3.1 Memory Hierarchy & Bandwidth Reality Check `[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`

Active decode bytes for `Qwen4-35B-A3B-Cyber-Q4_K_M` (`30.62 GiB` total; `19.89 GiB` trunk + `10.73 GiB` PLE): **`3.267 GB/tok`** at `N=1` (`2.701 GB` dense/LM-head + `0.566 GB` 8/256 MoE experts).

| Hardware Class | Representative GPU / SoC | Local Mem / Bandwidth | Host Link (PCIe / Fabric) | `N=1` Roofline (`3.267 GB/tok`) | Dominant Bottleneck & Primary Lever |
|---|---|---|---|---|---|
| **Apple UMA (Mid)** | M3 Pro 36 GB (18c) `[VERIFIED-M3PRO]` | 36 GB / **150 GB/s** | On-die (0 PCIe) | **45.9 tok/s** | Dense `Q8_0` BW → Bit-Plane LM head (`+1.78×` head) + `DFlash2` `N=8` amortization + Lazy SSD PLE. |
| **Apple UMA (High)** | M5 Max 128 GB `[OBSERVED-STRATA-SRC]` | 128 GB / ~546 GB/s | On-die (0 PCIe) | ~167 tok/s | Launch/sync overhead + thermal/busy-age clock drop after 7.5 s (`draft_policy.hpp:76-90`). |
| **AMD UMA (x86)** | Strix Halo `gfx1151` 128 GB `[OBSERVED-STRATA-SRC]` | 112 GiB GTT / ~256 GB/s | On-die (0 PCIe) | ~78 tok/s | GTT `ttm.pages_limit` cap + WMMA prefill + `STRATA_HALO_Q4_EXACT=1` (+15–21% decode, -11 GB RAM). |
| **NVIDIA UMA (ARM64)** | DGX Spark `GB10` (`sm_121`) 128 GB `[OBSERVED-STRATA-SRC]` | 121.6 GB / ~273 GB/s | On-die NVLink-C2C | ~84 tok/s | `STRATA_PF_FUSED` + `STRATA_SIDE_MIXER=2` (+6.7%) + **never lock PLE if it starves expert page cache** (`137 vs 1,252 tok/s`!). |
| **Discrete Mid (12–16 GB)** | RTX 3060 12 GB / 5070 12 GB / V100 16 GB `[OBSERVED-STRATA-SRC]` | 12–16 GB / 360–900 GB/s | PCIe 3/4/5 x16 (**16–64 GB/s**) | **PCIe/CPU-bound** (trunk > VRAM) | **15–30× VRAM-to-PCIe cliff!** Must use Hybrid VRAM+RAM Expert Arena, `SpecMoEOff++` CPU/PCIe split, and Residency-First drafter dropping. |
| **Discrete High (24–32 GB)** | RTX 4090 / 5090 32 GB, RX 7900 XTX 24 GB, R9700 32 GB, Arc Pro B70 32 GB `[OBSERVED-STRATA-SRC]` | 24–32 GB / **450–1,792 GB/s** | PCIe 4/5 x16 (32–64 GB/s) | **138–548 tok/s** (if trunk fits!) | Full `19.89 GiB` trunk fits in 24–32 GB **only if PLE stays off-GPU**! RTX 5090 reaches **552–586 tok/s** (`IQ2_S` + MTP); R9700 **157.5 tok/s**; Arc B70 **158–212 tok/s** (Inkling-2). |
| **Multi-GPU (2×–4× Discrete)** | 2× A6000 48 GB / 3× V100 16 GB / 4× R9700 32 GB `[OBSERVED-STRATA-SRC]` | 48–128 GB agg / 1.5–2.7 TB/s | PCIe x8/x16 (no P2P needed) | **200–400+ tok/s** (all-cards split) | Layer split (`MULTI_GPU.md`) adds capacity; All-cards TP/EP split (`SPLIT_ENGINE.md`) multiplies bandwidth (**195→394 tok/s** on 2× A6000). |

### 3.2 Hybrid VRAM + Host RAM + Direct NVMe MoE Expert Arena `[OBSERVED-STRATA-SRC]`

When total expert weights exceed discrete VRAM (`18.12 GB` `Q4_K` on Qwen4-35B; `50–68 GB` on Flash-Next), naive `llama.cpp` layer-offloading stalls on PCIe (`16–64 GB/s`). Strata's three-tier architecture establishes five quantitative laws:

1. **Adaptive LRU Residency & Zero-Copy Ownership Swaps (`engine/src/core/expert_cache.cpp`, `DETAILS.md:274-301`):**
   - Tracks exponentially decayed per-expert hit counts (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`).
   - `STRATA_ADAPT_FETCH=2`: promotes hot PCIe-streamed misses directly into cold resident VRAM slots *in-flight* (**+10.2% decode** on RTX PRO 5000; expert hit rate `54% → 78%`).
   - `STRATA_EXCHANGE_ROTATE=1`: exchanges host/device buffer ownership instead of copying evicted blobs (**+5–15% decode**).
   - `STRATA_DISJOINT_ADAPT=1` (`DISJOINT_EXPERT_CACHE.md`): prevents primary GPU adaptive promotion from duplicating experts already held on a helper GPU via live `RemoteExperts::holds` checks (eliminated `1,900–2,000` duplicate slots on 2× RTX 3080 20 GB → **+15.5% decode**, `81.5 → 94.1 tok/s`).
   - **Elastic VMM Cache (`VRAM_ELASTIC.md`):** Allocates the CUDA expert cache in `cuMemCreate` 512 MiB segments (`--vram-elastic`) so external workloads / on-demand vision encoders can reclaim/restore VRAM in ~78 ms without restarting.
2. **Dynamic PCIe vs CPU SIMD Splitting (`SpecMoEOff++`, `engine/src/q4lite/q4_specmoeoff.hpp`):**
   - Auto-calibrates `pcie_frac = L / (L + k·R)` in 3 verify windows from measured PCIe link `L` and CPU SIMD pool rate `R` (**+12–30%**).
   - **Multi-Hit Split:** Within a speculative verify window (`N=4..8`), missed experts routed by **`>= 2` tokens** DMA to GPU double-buffered slabs (amortizing the PCIe transfer across multiple tokens), while **single-hit misses (`m=1`)** execute concurrently on the AVX-512 / AVX2 / NEON CPU pool via mapped-host doorbell!
   - **1-Layer-Ahead Router Prefetch (`MoRE`, `STRATA_Q4_MORE_PREFETCH`, `STRATA_L3_PF=1`):** Runs layer `l+1`'s router on layer `l`'s residual (`CKA = 0.91` on layers `0..23`) to prefetch upcoming uncached experts into CPU L3 (**+6% decode**) or GPU DMA slab.
   - **Prefill Routing Optimization (`STRATA_PREFILL_ROUTED_STREAM=1`, `STRATA_PREFILL_CPU_SHARE`):** Drops any expert unrouted in the current chunk (**23% fewer PCIe transfers** at 2K prompt, **-18–20% prompt latency**, bit-exact) and offloads sparse low-token experts (`<= 8..64` tokens) to CPU (**-20% to -51% prompt latency** for 1K–8K prompts).
3. **Direct NVMe Contiguous Expert Packing (`STRX`, `engine/metal/src/engine/stream.cpp:95-160`):**
   - Packing `[gate | up | down]` contiguously per expert into `<model>.experts` cuts 3 random NVMe reads to **1 contiguous read** (`F_NOCACHE` / `O_DIRECT`, bounded ≤15% size-class waste) → **+17% decode, +30% prefill** on 32 GB M4 (SSD throughput `2.30 → 2.97 GB/s`).
   - On Linux when RAM < model size: `mincore` page-cache zero-copy compute (`STRATA_COLD_OVERLAP`) + 8-thread `pread` look-ahead (`STRATA_IO_PREFETCH`) + hysteresis gate (`STRATA_IO_PF_GATE`: off `<55%` / on `>65%` capacity) yields **1.7–2.88× decode**.
   - **Linux `mmap` / HugePage Safety (`ple_residency.hpp:50-138`):** Never blindly allocate an anonymous expert arena when `MemAvailable < need` (caused complete host reclaim wedges requiring power-cycle, `#4051/#4846`); credit `HugePages_Free - HugePages_Rsvd` ONLY when the 2 MiB `MAP_HUGETLB` pool covers 100% of the arena (`#5327`).
4. **Why Lossy Routing Approximations Are OFF by Default (Cautionary Evidence!):**
   - **`STRATA_ROUTE_PRIOR=1.5`** (`DETAILS.md:1303, 1541`): Biases the router toward VRAM-resident experts on `<= 13 GiB` GPUs. Gave `+15%` story / `+37%` code on RTX 3060 12 GB, **AND passed 80 short tasks with 0 copy/code errors** — yet **was reverted to OFF in `0.2.8`** (`#4402`) because it caused **repetition loops and degraded multi-step agent success from `5.6/10` down to `4.5/10`** (at `2.0`, overt copy/code corruption appeared). Even at `0.5`, KL jumped `10×` (`0.0126` vs `0.0012` floor).
   - **`STRATA_ROUTE_TAIL_SKIP`** (`DETAILS.md:1239, 1753`): Skips lowest-weight routed experts. Passed HumanEval (`76–78/82`) and showed tiny perplexity drift (`1.005–1.011×`), yet **reverted to OFF by default in `0.2.17`** due to extraction/agentic regressions.
   - **`STRATA_KVA`** (`KVA.md:16-30`): Dropped to opt-in for the same reason — needle-in-a-haystack passes even when multi-fact structured extraction degrades.
   - **Lossless Alternatives That Win Without Quality Risk:** `STRATA_ADAPT_FETCH=2`, `SpecMoEOff++` multi-hit DMA/CPU split, `MoRE` lookahead prefetch, `STRATA_DISJOINT_ADAPT=1`, `STRATA_PREFILL_ROUTED_STREAM=1`, and **exact** 2-stage bit-plane LM head (`Patch 0009` / `vhead_bitplane.cu`).

### 3.3 PLE (`per_layer_token_embd`, 10.73 GiB `IQ4_NL`) Placement Policy `[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`

`Qwen4-35B-A3B` touches only **16 rows/token** (`8 heads × 2 n-gram orders`, `blk.1` only) = **`1,152 B/tok`** (`9.2 KB` at `N=8`) out of `10.73 GiB` (`[128, 160003584] IQ4_NL`). Putting `10.73 GiB` in VRAM wastes `33–90%` of a consumer GPU for `1.1 KB/tok` of traffic!

| Placement Policy | Mechanism | Target Hardware / Budget | Measured Impact & Failure Modes |
|---|---|---|---|
| **GPU-Resident (NEVER on ≤48 GB)** | Load `10.73 GiB` into VRAM / Metal wired working set. | Only `>= 80 GB` H100/A100/MI300X or `>= 64 GB` UMA with spare headroom. | `[VERIFIED-M3PRO]` On 36 GB M3 Pro, pushes wired working set to `32.8 GiB > 28.3 GiB` `recommendedMaxWorkingSetSize` → macOS VM compressor thrashing! |
| **Lazy CPU `mmap` (`LLAMA_LAZY_MODE_AUTO`)** | `TENSOR_READ_LAZY` + `llama_prefetch_rows` (`madvise`) before graph entry; 1 tiny graph split at `blk.0/1`. | Default `llama.cpp` on 36–64 GB Mac/Linux with fast NVMe (`>= 15K rows/s`). | `[VERIFIED-M3PRO]` Keeps M3 Pro Metal residency at `19.89 GiB` trunk (`22 GiB` total). Watch for cold 4 KB random page faults (~0.5–1.5 ms/tok) over USB/TB external NVMe until OS page cache warms. |
| **Direct-I/O Async SSD (`--ple-io direct`)** | Dedicated I/O thread, `F_NOCACHE`/`O_DIRECT`, 4 KiB page coalescing, bounded 8-way `RowCache` (~512 MiB), NVMe sleep keep-alive, GPU IQ4_NL dequant (`ple_reader.cpp`). | **Best universal default** for 12–32 GB discrete GPUs & 32–36 GB UMA (prevents OS page-cache pollution / eviction of expert mmap). | `[OBSERVED-STRATA-SRC]` Essential when RAM is tight (`ple_residency.hpp`). **Fails hard on spinning HDDs** (`state D` 60 s stalls, `DETAILS.md:1593`); startup probe warns if `< 15K rows/s`. |
| **Locked Host RAM (`--ple-io ram`)** | `mlock` entire table in host RAM (auto-admitted ONLY if `available > table + experts_arena + headroom`, `ple_residency.hpp:25-30`). | Servers with `>= 96–128 GB` host RAM (or rotational disks with ample RAM). | `[OBSERVED-STRATA-SRC]` **+22.5% 8K prompt** on RDNA4 (`AMD_HIP.md:331`), **-2% to -18% prompt latency** on RTX PRO 5000 (`DETAILS.md:1757`). **CRITICAL TRAP:** Locking PLE when RAM is tight **collapsed DGX Spark NVFP4 from `1,252 → 137 tok/s` prefill and `39 → 26 tok/s` decode** by starving the expert file page cache (`DGX_SPARK_LINUX.md:80`), caused Windows `ERROR_WORKING_SET_QUOTA (1453)` (`ple_residency.hpp:18`), and disabled the conversation cache (`#4518`, where keeping conv cache saves 29 s vs 2–3% prompt gain from locking PLE!). |

### 3.4 KV Cache Streaming, Compression & Sparse Attention (`QSA` / `DSA`) `[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`

Because `qwen4exp` has only **10 full-attention (QSA) layers** (`2 KV heads × 256 dim`) and **30 GDN recurrent layers** (`O(1)` state = `30 × 2 MB = 60 MB` constant regardless of context!), Qwen4's KV footprint is extraordinarily lean:

| KV Format | Bytes / Token (10 QSA layers) | 32K Ctx | 256K Ctx | 1M Ctx | Quality / Speed Evidence |
|---|---:|---:|---:|---:|---|
| `FP16` | `20,480 B` | `0.62 GiB` | `5.00 GiB` | `20.0 GiB` | Exact baseline (`[VERIFIED-M3PRO]` & `[OBSERVED-STRATA-SRC]`). |
| `INT8` (per-64 scale) | `10,560 B` | `0.32 GiB` | `2.60 GiB` | `10.3 GiB` (or `3.09 GiB` pinned w/ compression/layout) | `[OBSERVED-STRATA-SRC]` **Recommended default** (`QWEN4_35B.md:85-89`): KL `0.0070` vs FP16, fastest 32K prefill (`3,604 vs 2,841 tok/s` on A6000), **1,035,830-token needle verified live on 3× V100 at `110 tok/s` decode**! |
| `FP8 E4M3` | `10,560 B` | `0.32 GiB` | `2.60 GiB` | `10.3 GiB` | `[OBSERVED-STRATA-SRC]` KL `0.0080` vs FP16 (`QWEN4_35B.md:88`). |
| `Seal4` (FWHT-128 Lloyd-Max) | `5,680 B` | `0.17 GiB` | `1.39 GiB` | `5.55 GiB` | `[OBSERVED-STRATA-SRC]` `q4_sealkv_bw.hpp`: `100%` Top-1 match, 128-tok FP16 sink + 256-tok rollback-safe FP16 ring, **0 per-token inverse FWHT**. |
| `Seal2` | `3,120 B` | `0.09 GiB` | `0.76 GiB` | `3.05 GiB` | `[OBSERVED-STRATA-SRC]` Extreme long-context tier (`q4_sealkv_bw.hpp`). |

**Key Sparse-Attention & Streaming Engineering Findings:**
1. **`ggml_internal_top_k_rows` Backend Gap (`[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`):** `llama.cpp` implements `ggml_internal_top_k_rows` **only** in `ggml-cpu/ops.cpp:12439` and `ggml-cuda/internal-ops.cu:665` — **missing in `ggml-metal`, `ggml-vulkan`, and `ggml-sycl`**. Without it, `qwen4exp.cpp:984-999` disables `cparams.fused_kv_rows` and falls back to dense `[n_kv, n_tokens]` F16 masks, destroying `O(2048)` sparse attention at long contexts (`n_kv >= 16K`). Implementing this single gather/dedup op immediately unlocks `ggml_flash_attn_ext_rows` on Metal/Vulkan/SYCL.
2. **Host-Offloaded KV Streaming (`--kv-streaming --kv-resident 20480`):** `[OBSERVED-STRATA-SRC]` Pins the full `INT8` KV cache in host RAM (`10.3 GiB` for 8 concurrent 128K slots = 1M total cells on 3× V100!) while keeping only the `20,480`-cell resident window + selected `top_k=2048` blocks in VRAM (`QWEN4_35B.md:73-76, 114`). Pairs with `--kv-grow` to dynamically trade 2 MiB VMM slabs between KV and cold expert cache slots.
3. **Register-Resident QSA Block Scoring (`STRATA_QSA_ROWS=1`, `QSAROWS.md`):** `[OBSERVED-STRATA-SRC]` Keeping `NQ=1..4` queries in registers and using a 6-shuffle scatter reduction instead of 20 shuffles cuts `131K` QSA scoring per-row cost from **`+18.0 → +6.1 µs`** on RTX 2080 Ti and **`+40.0 → +22.3 µs`** on RTX 3060 (bitwise identical).
4. **Zero-Cost Short-Context Bypass (`window.cpp:557-566`):** When `pos < 2051` (within the 2048-token budget), skip `qsa_score` and `qsa_topk` completely via a static identity index list.

### 3.5 Speculative Decoding (`DFlash2` + MTP + Lookup) Economics: Discrete GPU vs UMA `[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`

1. **Why Higher-FLOP / Higher-BW GPUs Love Wider `block_size`:**
   - **Arithmetic Intensity Crossover:** In `qwen4exp`, verifying `N` tokens reads dense `Q8_0`/`BF16` weights (`2.701 GB`) **once**, while routed MoE traffic grows sub-linearly as `256 · (1 - (248/256)^N)` unique experts (`1×` at `N=1`, `~4.4×`–`6.1×` at `N=8` with real text skew) — **only if** experts are grouped (`Patch 0007` / `MonoMoE SwapAB`).
   - On **150 GB/s M3 Pro UMA** (`[VERIFIED-M3PRO]`): `N=8` cuts dense cost from `2.70 GB/tok` to `0.338 GB/tok`; `DFlash2` (`240 MB`, `block_size=8`, `--draft-max 7`) runs in ~2–3 ms and unlocks **2.0–2.8×** lossless speedup over the 45.9 tok/s single-token ceiling.
   - On **1.79 TB/s RTX 5090 / high-FLOP Blackwell** (`[OBSERVED-STRATA-SRC]`): Compute-to-bandwidth ratio is huge, so `N=6..8` verification costs barely more than `N=1` (`strata` defaults to `--spec 6 --draft-conf 0.35` for Qwen4 DFlash2 across `sm_86/89/120`, `QWEN4_35B.md:312`), pushing RTX 5090 Qwen4 `IQ2_S` from `337.9 → 552.4–586.5 tok/s` and R9700 from `92.1 → 157.5 tok/s` (`QWEN4_35B.md:414-417`).
2. **Strata's Residency-First Drafter Rule (When Drafting HURTS!) `[OBSERVED-STRATA-SRC]`:**
   - A drafter occupies `223–405 MB` (`DFlash2` Q4_0) or `545–1,960 MB` (`MTP` `blk.40` / Q8_0 sidecar) of VRAM.
   - **Rule (`SETTINGS.md:943`, `MULTI_GPU.md:226`):** **Never let a drafter displace hot routed experts out of VRAM into PCIe/CPU offload!** On `<= 12 GB` discrete cards (`--mtp auto`), Strata **disables MTP by default** and gives that `0.5–2.0 GB` to the expert cache; under VRAM pressure in multi-GPU splits, dropping the drafter is **Step 3** (before shrinking prompt buffers or moving the LM head to host RAM). A 1.5× draft acceptance multiplier is instantly wiped out if evicting 400–1,000 expert slots adds 2× PCIe miss latency per verify round (where `N=8` triggers ~6× more unique experts per step!).
   - **Zero-VRAM Fallback:** Always keep `ShadowSam` + `numeric_progression_draft` (`engine/src/spec/suffix_drafter.cpp`) active — `0 bytes` VRAM, `+11–18%` on code edits/JSON/tables.
3. **Thermal / Busy-Age Speculation Distortion (`engine/include/strata/spec/draft_policy.hpp:76-90`) `[OBSERVED-STRATA-SRC]`:**
   - On Apple Silicon (M5 Max), sustained GPU load `> 7.5 s` throttles clocks unevenly by batch size (`N=5` slowed `+27%` vs `N=1` `+14%` after 75 s, flipping optimal `k*`), while a `0.5 s` pause restores peak clocks; discrete desktop GPUs / Radeon 780M stayed within `1%`. Online speculation controllers (`CostLearner` / `Controller`) must separate fresh vs steady-state busy samples and freeze a machine-calibrated cost table (`set_fixed_costs()`) whenever deterministic token-for-token reproducibility is required.

### 3.6 Single-Node Multi-GPU Topologies & CPU/NUMA Hygiene `[OBSERVED-STRATA-SRC]`

| Topology | Strata Reference | Mechanism | Measured Performance | When to Choose |
|---|---|---|---|---|
| **Pipeline Layer Split (`--layer-split auto`)** | `MULTI_GPU.md`, `QWEN4_35B.md` | Contiguous layer ranges across cards; faster card = **Main** (last stage: LM head + drafter). Pinned-RAM handoff (`~32–256 KiB/window`), **no NVLink/P2P needed**. `--trim-stage-weights` frees VRAM for experts. | **3× V100 16 GB** Qwen4 `Q4_K_M`: `104 tok/s` `c=1`, **`477 tok/s`** `c=16`, **1M ctx live**. With `--pipeline-windows 2` on **2× Arc Pro B65**: **+17–23% decode** (`71–83 tok/s`). | **Heterogeneous cards**, mixed PCIe widths (`x16+x4`), or when full model exceeds 1 card's VRAM. |
| **All-Cards TP/EP Split (`strata-split`)** | `SPLIT_ENGINE.md` (from `sFNX`) | Every card owns a shard of **every** layer so all cards read weights simultaneously. On NVIDIA, exchanges sums via **page-locked host memory** (zero CUDA P2P, zero IOMMU/BAR1 requirements, works on consumer GeForce!). On AMD `gfx1201`, probes direct kernel peer stores (`FNX_PEER`) or optional `dlopen` RCCL (`FNX_PF_RCCL=1`). | **2× RTX A6000 48 GB** (`UD-Q4_K_XL`, 128K ctx) vs layer split: code edit **`195 → 394 tok/s` (2.0×)**, prose **`93 → 146 tok/s` (+57%)**, 8K TTFT **`4.6 → 2.5 s`**, 6-user aggregate **`168 → 224 tok/s`**. | **2–4 identical large cards** where **100% of routed experts fit in combined VRAM** (bandwidth multiplication!). |
| **Disaggregated Prefill/Decode (`--split-serve`)** | `SPLIT_SERVE.md` | Full model on both cards (sharing 1 `/dev/shm` expert arena); prompts `>= 2048` tok run on prefill GPU, session (`~225 MiB + 14.7 MiB/1K tok`) handed over via `/dev/shm` to decode GPU. | **Loses `-4%` to `-48%` on identical cards** (2× A6000: 32K wall `9.82 s` layer vs `14.48 s` split; handoff `0.74 s`). **Wins only on extreme asymmetry** (`#4000`: RTX 3070 1,600 tok/s prefill + 2× MI50 40 tok/s decode). | **ONLY asymmetric compute-vs-VRAM pairings** (e.g., fast Tensor-Core prefill card + high-VRAM/slow-prefill card). |
| **CPU Pool Pinning & Dual-Socket NUMA** | `DETAILS.md:1394-1470` | 1 spinning worker per physical core (never SMT siblings), `--host-core last` (+8% by isolating GPU IRQs), `--aux-cpus auto` (+11%, context switches `43.8k → 2.8k`), P/E-core auto-bench (`i7-13700K`: **`148 → 191 tok/s`**), `STRATA_NUMA_POOL` splits expert rows across 2 NUMA sockets (**+9.7–14%**). | Up to **+30%** combined CPU-offload decode throughput. | Any hybrid GPU+CPU MoE offload or x86 hybrid (Intel P+E) / multi-socket EPYC/Xeon server. |

---

## 4. Distributed / Multi-Node Inference Starting Points (For Future Parallel Projects) `[UNVERIFIED-DESIGN]`

*(Anchored on exact `qwen4exp` tensor dimensions `[VERIFIED-M3PRO]` and Strata's `strata-split` / `uniep.hpp` / `hy4flash` MPI+NCCL implementations `[OBSERVED-STRATA-SRC]`.)*

### 4.1 Parallelism Strategy Selection for `qwen4exp` (`Qwen4-35B-A3B`)

`qwen4exp` combines **four distinct structural constraints** that break naive Transformer-only sharding:
1. **`hc = 4` Hyper-Connections (`[2048, 4]` = `8,192` residual width):** Every sublayer reads a 4-stream residual (`16 KiB` BF16 / `32 KiB` FP32 per token) and injects back into all 4 streams (`hc_lr = 256`).
2. **30 GDN Recurrent Layers (`16` key heads, `32` value heads, `d=128`, `conv=4`, `Q+K+V = 8192`):** Heads are trivially shardable across `P ∈ {2, 4, 8, 16}` ranks (`hk = h % 16` modulo pairing — **preserve `(hk, hv)` pairs on the same rank!** Specifically, rank `r` owns `hk ∈ [r·(16/P)..]` AND `hv ∈ {hk, hk+16}`!).
3. **10 QSA Full-Attention Layers (`16` Q heads, `2` KV heads, `4` indexer heads):** Only `2` KV heads! For `TP > 2`, **KV heads must be replicated** across `P/2` ranks (or use Ring/Context Parallelism for `>128K` prefill).
4. **256E Top-8 MoE (`18.12 GB` `Q4_K` = 91% of trunk bytes, only `566 MB/tok` active at `N=1`) + `V = 248,320` LM Head (`540.3 MB` `Q8_0`):** Weight capacity is dominated by MoE experts (`18.12 GB`), whereas `N=1` decode bandwidth is dominated by dense `Q8_0` + LM head (`2.70 GB/tok` = `82.7%`).

| Parallelism Mode | Best Interconnect | Memory Scaling (20 GB Trunk) | `N=1` Decode Latency Scaling | `hc=4` Trap / Design Requirement |
|---|---|---|---|---|
| **Pipeline Parallelism (PP)** | PCIe / TB4 / TB5 / 10–100GbE | Linear (`20 / P` GB/node) | `~1.0×` solo (unless `--pipeline-windows 2` speculative pipelining → **`1.2–1.5×`**); linear aggregate throughput at `c >= P` | **Cleanest `hc=4` boundary:** only `1` handoff of `[N, 4, 2048]` (`16–32 KiB/tok`) per stage cut per verify window. Pin `blk.1` (PLE) to Stage 0! |
| **Tensor Parallelism (TP)** | NVLink / NVSwitch / IB-400G / PCIe-shared-host (`2×` local) | Dense `2.7/P` + MoE `18.1/P` | **Best solo `N=1` speedup** (`1.5–1.9×` at `P=2`, `2.5–3.2×` at `P=4`) | **NEVER AllReduce the `4×` HC stream!** Replicate `hc_*` (`13 MB/layer`) or fuse `AllReduce` on the `n_embd=2048` sublayer output *before* `DSV4_HC_POST` (4× less comm!). Preserve GDN `hv = hk, hk+16` pairing! |
| **Expert Parallelism (EP)** | NVLink / RDMA / TB5 (`>= 80 Gbps`) | MoE `18.1/P` (dense replicated: `~2.7 GB`/node) | Weak solo `N=1` (dense `82.7%` not parallelized!); **strong for `N=8` verify & batched serving (`c >= 4`)** | Use **UniEP intra-rank multicast** (`uniep.hpp`) + fixed-slot deterministic combine (`STRATA_UNIEP_MULTICAST_EXACT=1`) so each token crosses each rank link **at most once**! |
| **Hybrid TP (Dense) + EP (MoE) + Vocab-Parallel LM Head** | NVLink intra-node + RDMA inter-node | Linear across all tensors | **Optimal for 4–8+ nodes / large `q4_mid`–`q4_deep` models** | TP inside fast domain (`P_tp = 2` matches `2` QSA KV heads cleanly!), EP across nodes, Vocab-Parallel Bit-Plane LM head across all ranks. |

### 4.2 Exact Communication Volume & Latency Math for `qwen4exp` `[UNVERIFIED-DESIGN]`

Per-token (`N=1`) and `DFlash2` verify-window (`N=8`) wire traffic across **`40` layers** (`80` sublayers: 40 mixer + 40 FFN), assuming **BF16 activations (`2 B/elem`)** on wire (FP32 = `2×`):

| Scheme | Collective / Transfer per Layer | Bytes / Token (`N=1`, BF16) | Bytes / Verify Window (`N=8`, BF16) | Collectives / Step | Wire Time @ `100 Gbps` RDMA (`12 GB/s`, `2 µs` RTT) | Wire Time @ `TB4` (`3 GB/s`, `15 µs` RTT) |
|---|---|---:|---:|---:|---:|---:|
| **TP (`P=2`, Clean `n_embd=2048` AllReduce)** | 2× Ring AllReduce (`2·(P-1)/P · 4 KiB` = `4 KiB` each) | `320 KiB` (40L) | `2.56 MiB` | `80` | `~0.19 ms` (`N=1`) / `~0.37 ms` (`N=8`) | `~1.3 ms` (`N=1`) / `~2.1 ms` (`N=8`) |
| **TP (`P=2`, Naive `hc=4` `8192`-dim AllReduce — ANTI-PATTERN!)** | 2× Ring AllReduce on full 4-stream residual (`16 KiB` each) | **`1.28 MiB` (4× worse!)** | **`10.24 MiB`** | `80` | `~0.27 ms` (`N=1`) / `~1.01 ms` (`N=8`) | `~1.6 ms` (`N=1`) / **`~4.6 ms`** |
| **EP (`W=2`, Naive All-to-All, `K=8` experts)** | Dispatch `8×4 KiB` + Combine `8×4 KiB` (`32+32 KiB/L`, `50%` remote) | `1.28 MiB` (40L) | `10.24 MiB` | `80` | `~0.27 ms` / `~1.01 ms` | `~1.6 ms` / `~4.6 ms` |
| **EP (`W=2`, Strata UniEP Multicast, `E[X]=1.992`)** `[OBSERVED-STRATA-SRC]` | At most 1 copy/token to remote rank (`-75.1%` dispatch + local pre-sum combine → `4+4 KiB/L`) | **`320 KiB`** (`-75%`!) | **`2.56 MiB`** | `80` | `~0.19 ms` / `~0.37 ms` | `~1.3 ms` / `~2.1 ms` |
| **EP (`W=4`, Strata UniEP Multicast, `E[X]=3.600`)** `[OBSERVED-STRATA-SRC]` | `2.7` remote copies/token avg (`-55.0%` vs `K=8` naive) | `864 KiB` (40L) | `6.91 MiB` | `80` | `~0.23 ms` / `~0.74 ms` | `~1.5 ms` / `~3.5 ms` |
| **PP (`S=2` stages, 1 cut)** | 1× P2P send of `[N, 4, 2048]` (`16 KiB/tok` BF16 or `32 KiB` FP32) | **`16–32 KiB`** | **`128–256 KiB`** | **`1`** | **`~0.005 ms`** / **`~0.02 ms`** | **`~0.03 ms`** / **`~0.10 ms`** |
| **Naive Vocab-Parallel LM Head `AllGather` (`V=248,320`)** | Gather full FP16 logits (`496.6 KiB/tok`) | **`496.6 KiB`** | **`3.97 MiB`** | `1` | `~0.04 ms` / `~0.33 ms` | `~0.18 ms` / **`~1.34 ms`** |
| **Distributed Exact Bit-Plane LM Head (Section 4.3)** | 1× `T`-float `AllReduce(MAX)` + 1× `T`-u64 `AllReduce(MAX)` | **`12 bytes`** (**41,000× less!**) | **`96 bytes`** (**41,000× less!**) | `2` | **`~0.004 ms`** (latency-only) | **`~0.03 ms`** (latency-only) |

**Key Mathematical Takeaway:**
- On **40 layers (`80` collectives/step)**, **latency dominates bandwidth** at `N=1`! Even at `15 µs` RTT (TB4 / Ethernet), `80 × 15 µs = 1.2 ms` pure collective RTT overhead, whereas at `100 µs` TCP/IP over Wi-Fi/1GbE, TP/EP spends `8 ms/tok` in barriers alone — making **PP (`1` transfer/step)** the only viable mode over high-latency links, and **TP (`n_embd=2048` clean cut) / UniEP** viable on NVLink, RDMA (`<= 2–5 µs`), or low-latency TB5 RDMA (`< 10 µs`).
- **Strata `hy4flash` Distributed EP Pattern (`DGX_SPARK_LINUX.md:143-160`):** For 2-node high-VRAM UMA boxes (e.g., 2× DGX Spark over 200GbE ConnectX-7 RDMA), Coordinator owns attention/KV/PLE/vision/sampling and splits routed experts via MPI+NCCL, summing returned expert outputs in deterministic router slot order.

### 4.3 Vocab-Parallel Distributed Exact 2-Stage Bit-Plane LM Head `[UNVERIFIED-DESIGN]`

Standard Vocab-Parallel LM heads split `output.weight` (`[2048, 248,320]`, `540.3 MB` `Q8_0`) across `P` ranks (`V/P` rows each), cutting DRAM reads by `P×`, **but** still read 100% of each rank's full `Q8_0` shard AND pay a `496.6 KiB/tok` (`3.97 MiB` at `N=8`) `AllGather` (or distributed softmax) to pick the winner.

Combining our `[VERIFIED-M3PRO]` SoA Bit-Plane LM head (`Patch 0009`) and Strata's `[OBSERVED-STRATA-SRC]` `vhead_bitplane.cu` with Vocab Parallelism yields a **multiplicative speedup** on BOTH memory bandwidth (`~1.75·P×`) and inter-node communication (`>1,000×`):

```
Given: P ranks, rank p owns contiguous vocab slice V_p = [p*(V/P), (p+1)*(V/P)),
       with local raw Q8_0 shard (540.3/P MB) + local SoA bit-plane (hi4 + d + rho = 290.0/P MB).
       Input hidden states X [K=2048, T] (T in 1..8) are replicated on all ranks (after final norm/HC_PRE).

Phase 0 (Local, 0 comm):
  Compute per-group L2 norms ||x_t[g]||_2 (8 groups) & block sums x_sum[t][nb32] locally on each rank.

Phase 1 (Local Stage 1, 0 comm, ~half DRAM reads):
  Each rank p streams ONLY its local hi4 + d + rho slice (290.0/P MB) using native matrix units
  (CUDA m16n8k32 / Metal simdgroup_half8x8 / HIP WMMA / SYCL XMX):
    - Writes local per-tile upper bounds tile_hi_p[t][tile]
    - Tracks local best approximate row d_seed_best_p[t] via packed atomicMax
  Each rank p immediately runs local Seed Exact Pass (1 warp/token, ~1.5 us):
    - Evaluates exact Q8_0 dot product of local d_seed_best_p[t] -> local_seed_exact_p[t]

Phase 2 (GLOBAL 1-SCALAR PRUNING SYNC — 4*T bytes total!):
  global_seed_max[0..T-1] = AllReduce_MAX(local_seed_exact_p[0..T-1])   // 32 bytes at T=8!
  (All ranks now share the EXACT global tight lower bound — strictly >= every local lower bound!)

Phase 3 (Local Exact Stage 2, 0 comm — super-linear pruning across ranks!):
  Each rank p scans local tile_hi_p[t][tile] >= global_seed_max[t] - margin:
    - Evaluates exact Q8_0 dot ONLY on surviving local rows.
    - Non-winning ranks typically have 0 surviving rows (total surviving across ALL P ranks stays ~60 rows,
      so average exact work per rank is ~60/P rows — near-zero!).

Phase 4 (Global Winner / Sparse Top-K Gather):
  - Greedy (margin = 0.0):
      Each rank packs u64 = (float_to_u32_ordered(local_best_val[t]) << 32) | (~global_row_id)
      global_winner[0..T-1] = AllReduce_MAX(u64_p[0..T-1])               // 64 bytes at T=8!
      --> 100.000% mathematically exact global greedy argmax (lowest global token ID wins ties!).
  - Stochastic Sampling (margin = 6.0..8.0, exact for all tokens with prob >= e^-margin of max):
      Each rank gathers only its local surviving (global_row_id, exact_logit) pairs (~60/P pairs/tok,
      <= 512 bytes/tok total across the cluster!) via sparse AllGatherv -> exact top-k/top-p/min-p
      sampling on coordinator with position-keyed Philox RNG.
```

**Why Phase 2 is a mathematical superpower:** Because `global_seed_max[t]` is the maximum across *all* `P` ranks, the global pruning threshold is **at least as tight as single-node Bit-Plane**, meaning total Stage 2 surviving rows do NOT grow with `P`! On a 4-node cluster (`P=4`), each node reads only **`72.5 MB`** of `hi4` (`~0.48 ms` on M3 Pro @ 150 GB/s!) and exchanges **`96 bytes`** total for an `N=8` verify window.

### 4.4 Heterogeneous Mac + Linux/CUDA Cluster Considerations `[UNVERIFIED-DESIGN]`

When pooling heterogeneous hardware (e.g., Apple Silicon Macs + Linux NVIDIA/AMD boxes over Thunderbolt 4/5, 10GbE, or RDMA using `llama.cpp` `ggml-rpc`, Exo, or a custom PP coordinator):

1. **Interconnect Regime Classification:**
   - **Thunderbolt 4 IP-over-TB (~2.5–3.5 GB/s, ~15–40 µs RTT) / 10GbE (~1.1 GB/s, ~50–100 µs):** **Use Pipeline Parallelism ONLY** (1 handoff of `128–256 KiB` per `N=8` verify window = `< 0.1 ms` wire time!). Avoid TP/EP (80 RTTs/step kills latency).
   - **Thunderbolt 5 RDMA / 100–400GbE RoCEv2 / InfiniBand (8–50 GB/s, `2–10 µs` RTT):** Supports both PP and **TP=2 (clean `n_embd=2048` cut) / UniEP** + **Vocab-Parallel Bit-Plane LM Head**.
2. **Stage Balancing Rules for `Qwen4-35B-A3B` (`30.62 GiB`):**
   - **Pin Layer 0–1 (and `10.73 GiB` PLE) to Stage 0** on the node with the fastest local NVMe or largest spare host RAM — never ship PLE rows over the network (`blk.1` is the ONLY PLE layer!).
   - **Pin the Final Stage + `540.3 MB` LM Head + `240 MB` DFlash2 Drafter** to the **highest-bandwidth / lowest-latency node** (Strata's `Main`-last rule, `MULTI_GPU.md:49, 129`), because every verify round and prompt chunk waits on the head + drafter.
   - **Weight Stage Boundaries by Active Decode Bytes, NOT Layer Count:** In `Qwen4-35B-A3B-Cyber-Q4_K_M`, GDN layers (`35.7 MB` `Q8_0` SSM + `8.5 MB` BF16 HC + `14.2 MB` active MoE = **`~66 MB/layer`**) cost more dense bandwidth than QSA layers (`29.0 MB` attn + `2.6 MB` indexer + `8.5 MB` HC + `14.2 MB` MoE = **`~62 MB/layer`**), while the final stage adds **`540.3 MB` LM head** (equivalent to **`~8.2` extra layers** of bandwidth — or **`~4.6` extra layers** with Bit-Plane `Patch 0009`!). Allocate `~5–8` fewer transformer layers to the head node when pairing equal-bandwidth nodes.
   - **Apply `Patch 0010` (`useResource:` Keep-Alive) on Every Mac Node:** Without it, a single macOS worker sitting idle for `> 1 s` while another node runs prefill or tool execution will evict its GPU buffers and inject a `400–1000 ms` pipeline stall on the very next token.
   - **Heterogeneous Numerics Guard:** Different backends (`Metal` FP16 MMA vs `CUDA` `dp4a`/INT8 TC vs `HIP` WMMA) have minor rounding differences (`~1e-3`). When mixing Mac + CUDA in a pipeline with `DFlash2`, run target verification and draft acceptance checks with identical FP32 accumulation contracts on logits/sampler (`sample.metal` / `sampler.cu` position-keyed Philox RNG) and verify cross-node state fingerprints (`SPLIT_SERVE.md:115-120`) at stage handoffs.

---

## 5. Reusable Cross-Project Engineering Invariants & Pitfall Registry

Direct checklist for any parallel or future local/distributed inference project:

### 5.1 Mandatory Engineering Invariants

1. **Roofline Audit Before Writing One Line of Shader Code (`[VERIFIED-M3PRO]`):**
   - Inspect exact per-token active weight bytes by tensor dtype (`scripts/inspect_gguf.py` equivalent) at both `N=1` and speculative `N=K` before prioritizing optimizations.
   - Example: On `Qwen4-35B-A3B`, assuming "MoE = 4-bit expert bound" would have missed that **`68.4%` of `N=1` traffic is `Q8_0` dense/LM-head** (`2.235 GB/tok`) and only `17.3%` is `Q4_K` experts!
2. **Exactness & Functional Regression Gates (`[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`):**
   - Kernel level: `test-backend-ops` + custom shape-exact CPU reference harness (`bench_metal_kernels.cpp`), checking max abs error, RMSE, and `0-ULP` or argmax `100.000%` parity.
   - End-to-end level: Greedy (`temp=0`) SHA-256 token hash identity across `N=1` vs speculative `N=K` + **multi-fact structured extraction & multi-turn agent tool-loop evals**. Never ship a lossy optimization based solely on perplexity or single-needle retrieval (both `STRATA_ROUTE_PRIOR` and `STRATA_ROUTE_TAIL_SKIP` passed needle/HumanEval while breaking agent tasks!).
   - All new optimizations default **opt-in** until proven faster on interleaved A/B pairs (`>= 3` pairs) with verified parity.
3. **Compile-Time Specialization Over Runtime Branching (`[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`):**
   - Never add a runtime `if (nb == 2)` or dynamic shape branch inside an inner GEMV/MMA loop — register pressure spills kill the *fast* path (`ffn_gate_exps` regressed `245 → 293 µs`, `EXPERIMENTS.md:M003`).
   - Always use Metal `[[function_constant]]`, C++/CUDA/HIP/SYCL `template<...>` + `if constexpr`, and compile-time geometry injection (`strata_geometry.cmake`).
   - Enforce automated CI register-spill checks (`tools/check_cuda_spills.py`), silent Metal dispatch-drop assertions (`require_fit`, `mtl_rt.mm:418`), and zero-accidental-P2P/dependency guards.
4. **Empirical Hardware-Cache Crossover Gating (`[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`):**
   - Never hardcode batch thresholds across GPUs (`ne21 >= 32` vs `ne21 >= 12` vs `ne21 >= 8`; `nsg = 16` M3 Ultra vs `nsg = 4..8` M3 Pro; `STRATA_SIDE_MIXER` `+10%` on 5090 vs `-63%` on R9700).
   - Gate every grouping/tiling/side-stream switch against the actual hardware's L2/SLC/Infinity-Cache size and SM/CU/core count via interleaved microbenchmarks.
5. **Residency-First Memory Budgeting (`[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]`):**
   - Never overcommit UMA (`resident_cap` vs `footprint_cap`, `arena_budget.h`; Linux `MemAvailable` minus 6–8 GiB headroom; Intel `xe` `1.5 GiB` headroom; macOS `recommendedMaxWorkingSetSize`).
   - Priority order under memory pressure: **(1) Dense trunk + KV working set > (2) Hot routed expert cache > (3) Conversation cache > (4) Speculative drafter > (5) Locked host RAM PLE table.**

### 5.2 Pitfall & Negative-Results Registry (Do Not Re-Try Blindly)

| Anti-Pattern / Pitfall | Observed Failure & Hardware | Root Cause | Verified Correct Alternative |
|---|---|---|---|
| **Ignoring `dflash.target_feature = "hc_mixed"`** `[VERIFIED-M3PRO]` | Silent acceptance collapse on `qwen4exp + DFlash2` (0 errors logged!). | Exporting unweighted `hc_stream_mean` instead of post-HC-mix `attn_mix.cur` (`layer+1` `block-input`). | Read `dflash.target_feature`, fail fast on unknown values, tap `attn_mix.cur` (`Patch 0001`). |
| **`Q8_0 mul_mv` `NR0=4` / `ushort` / SG-per-row on Apple9** `[VERIFIED-M3PRO]` | `-16%` LM Head (`4646→5415 µs`), `-23%` QKV (`234→289 µs`). | Breaks Apple9 dual-stream row prefetcher & native `int8` FMA codegen. | Keep `NR0=2, NSG=4`, only clamp `nsg = min(4, max(1, ne00/256))` (`Patch 0004`). |
| **Lowering `mul_mm_id` to `ne21 >= 8` (32-col tile)** `[VERIFIED-M3PRO]` | `-89%` (`249→471 µs`) on `ffn_gate_exps N=8`. | >95% padded MMA columns when avg tokens/expert ≈ `1.3`. | Zero-padding `mul_mv_id_grp` gated to `ne21 ∈ [12..31]` (`Patch 0007`) or Strata `SwapAB` (`M<=8` as `B`). |
| **Naive Multi-Token Bit-Plane Stage 1 (`N=8`)** `[VERIFIED-M3PRO]` | `14.5 ms` (unpacked register spill) / `7.5 ms` (smem strided loads) vs `4.8 ms` baseline. | Register spills & 16-byte strided cache-line amplification. | Direct-register `simdgroup_half8x8 × float8x8` (`1024+q`, zero smem/barriers in K-loop → `2.80 ms`, `Patch 0009`) or CUDA `m16n8k32` (`vhead_bitplane.cu`). |
| **Relying on `MTLResidencySet` on macOS 14 / `requestResidency` alone on macOS 15+** `[VERIFIED-M3PRO]` + `[OBSERVED-STRATA-SRC]` | Complete no-op on macOS 14.6.1; still evicts after `~1 s` idle on macOS 15+ (`+285–1000 ms` stalls, `#6078`). | XNU/AGX un-wires pages without active command-encoder resource usage. | 250 ms `useResource:` compute heartbeat with `vm_pressure_level` backoff (`Patch 0010`). |
| **Locking PLE in RAM when RAM is tight (`--ple-io ram`)** `[OBSERVED-STRATA-SRC]` | DGX Spark prefill collapsed `1,252 → 137 tok/s`; Windows `ERROR_WORKING_SET_QUOTA`; disabled conv cache (`#4518`). | Starves OS page cache for expert files and locks memory before KV/conv buffers are sized. | Use `--ple-io direct` (NVMe + `RowCache`) unless `available > table + arena + conv_cache + headroom` (`ple_residency.hpp`). |
| **Enabling `STRATA_ROUTE_PRIOR` or `STRATA_ROUTE_TAIL_SKIP` by default** `[OBSERVED-STRATA-SRC]` | Agent task success dropped `5.6/10 → 4.5/10`, repetition loops (`#4402`), despite passing needle & HumanEval. | Router bias compounds across autoregressive tool-calling steps. | Keep strictly opt-in; use lossless `ADAPT_FETCH=2`, `SpecMoEOff++`, and `MoRE` prefetch. |
| **Disaggregated Prefill/Decode (`--split-serve`) on identical GPUs** `[OBSERVED-STRATA-SRC]` | `-4%` to `-48%` slower than layer split on 2× A6000 (`0/6` wins). | Serializes cards + pays `0.4–0.74 s` `/dev/shm` session save/restore + halves per-engine VRAM cache. | Use All-Cards Split (`strata-split`) when weights fit, or Layer Split (`--layer-split auto`) otherwise. |
| **Assuming CUDA P2P works on consumer Linux PCs** `[OBSERVED-STRATA-SRC]` | GeForce drivers block CUDA P2P; IOMMU default mode breaks BAR1 direct peer writes. | Consumer driver & IOMMU restrictions. | Exchange inter-card sums via page-locked host memory (`SPLIT_ENGINE.md:59-65`) with automated CI no-P2P guard. |
| **Assuming `STRATA_SIDE_MIXER` / `STRATA_SH_STREAM` are universally positive** `[OBSERVED-STRATA-SRC]` | `STRATA_SIDE_MIXER=2` gave `+6.7–10%` on RTX 5090 / GB10 but **`-63%` on AMD R9700**; `STRATA_SH_STREAM=1` gave `+6.7%` on Linux Strix Halo but **`-6.9%` on Windows Strix Halo**. | Driver/scheduler queue serialization & WDDM submission overhead differ drastically by OS/vendor. | Always gate multi-stream/side-branching per `(vendor, arch, OS)` tuple via paired benchmarks. |
| **Fusing `MoE gate_exps + up_exps + SwiGLU` when `2 × active_experts > L2/SLC`** `[VERIFIED-M3PRO]` | Regressed `ffn_gate+up` from `11.24 ms → 16.06 ms` (**+43% slower**) at `N=6` on M3 Pro (`24 MB` SLC). | Single projection (`~43 × 576 KB = 24.8 MB`) fits SLC (`175 GB/s`); fusing doubles working set to `49.6 MB` (`0%` SLC reuse on duplicate experts!). | Keep separate when `2 × active_experts > L2/SLC`; only fuse at `N=1` (`9.2 MB`) or on large-L2 GPUs (H100/B200 50–100 MB L2, `[UNVERIFIED-DESIGN]`). |
| **Single-TG-per-row Radix Top-K on Large Vocab (`V ≥ 128K`) & Small Batch (`N ≤ 16`)** `[VERIFIED-M3PRO]` | `DFlash2` `TOP_K [248320, 5], k=16` took `1103.7 µs` (`18.3%` of entire drafter!) leaving 72% of M3 Pro cores idle. | 1 TG/row × 6 DRAM passes serializes `6 MB/row` on 5 cores. | 2-stage distributed-register warp/simdgroup Top-K (`32` tiles/row, **1.00× DRAM pass**, `Patch 0012` → `92.7 µs`, **11.9× faster**; transfers directly to CUDA `__ballot_sync` / `__shfl_up_sync` & HIP `64`-lane ballot `[UNVERIFIED-DESIGN]`). |
| **Low-`NR0` Short-`K` (`K=512`) MoE `ffn_down_exps` Launch Explosion** `[VERIFIED-M3PRO]` | `ffn_down_exps [512, 2048]` (`N=6`) took `209.6 µs` vs `139.9 µs` for identical-byte `ffn_gate_exps`. | `NR0=2` launched `24,576` tiny 1 KB TGs/layer, reloading the `2 KB` `y` vector `98,304` times (`196 MB` traffic). | Cache `y` once in registers and stream `NR0=8` (`4` rows/half-warp, `Patch 0013` → `138.6 µs`, **1.51× faster**; transfers directly to CUDA/HIP short-`K` MoE down-projections `[UNVERIFIED-DESIGN]`). |
| **M3-Ultra / High-SM `NT=4` MMA Tiling on Mid-Core GPUs (`≤20` cores)** `[VERIFIED-M3PRO]` | `Q8_0` `mul_mv_mma` dropped to `76–109 GB/s` across dense layers (`attn_qkv_gate`, `ssm_out`, `hc_attn_up`). | `NT=4` spills registers (`102 GB/s`); `NT=2, NSG=8` hits occupancy cliff (`96 GB/s`). | Use `NT=1, NSG=8` for `K≥1024` (`126–151 GB/s`) and `NT=2, NSG=4` for `K<1024` (`175 GB/s`, `Patch 0014` → **`-3.94 ms/step`**). |
| **Uncoalesced Strided 2D Transpose in `CONT` / `CPY` (GDN `conv_input`)** `[VERIFIED-M3PRO]` | `CONT conv_input [9, 8192]` spent `24.9 µs × 30 = 0.75 ms` (`12 GB/s`) with 3× 64-bit divisions per float. | Fast thread dim iterated along `32 KB`-strided `nb00` instead of unit-stride `nb01`. | Bank-conflict-free `32×16` shared-memory transpose tile (`Patch 0015` → `7.4 µs`, **3.36× faster**; identical pattern on CUDA/HIP/SYCL `[UNVERIFIED-DESIGN]`). |
