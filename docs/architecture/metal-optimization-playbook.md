# Apple Silicon Metal Hyperoptimization Playbook (M3 Pro / Apple9)

Reusable engineering reference distilled from empirical profiling, `test-backend-ops` exactness sweeps, and hardware roofline measurements on **Apple M3 Pro** (12-core CPU: 6P+6E, 18-core Metal 3 / `MTLGPUFamilyApple9` GPU, 36 GB Unified Memory, **150 GB/s** peak DRAM bandwidth, 24 MB System-Level Cache, macOS 14.6.1 Sonoma).

---

## 1. Fundamental Hardware Laws (Apple9 / M3 Pro)

1. **Roofline Discipline First:** Always audit exact per-token active bytes by tensor dtype (`scripts/inspect_gguf.py`) before touching a single shader. On `Qwen4-35B-A3B-Cyber-Q4_K_M`, single-token active weight traffic is **3.267 GB/tok** (`68.4% Q8_0`, `17.3% Q4_K`, `11.4% BF16`, `2.8% F32`), setting a hard single-token ceiling of **45.91 tok/s** at 150 GB/s.
2. **How to Beat the Single-Token DRAM Roofline Losslessly:**
   - **Exact 2-Stage Bit-Plane Pruning (Patch 0009):** Splits a large `Q8_0` LM head (`V=248320, K=2048 = 540.3 MB`) into a coalesced SoA 4-bit high-nibble + `fp16` scale + rounded-up group Cauchy-Schwarz residual bound (`rho`, total `290.0 MB`), evaluates exact `Q8_0` only on surviving rows (`~0.02–0.05%` of vocab). Achieves **207–212 GB/s effective bandwidth (`138–141%` of M3 Pro's hardware peak!)** at `N=1` and **192–196 GB/s (`128–130%` of peak!)** at `N=8` with **100% mathematically identical greedy argmax** (and exact top-k/top-p within `margin` logits).
   - **Lossless Speculative Block Verification (Patch 0001, `DFlash2`):** Because **82.7%** of active traffic in Qwen4 is dense/LM-head weights, verifying `N=8` tokens simultaneously (`--draft-max 7`) amortizes dense reads across `K` accepted tokens, breaking past the 45.9 tok/s single-token ceiling toward **75–100+ tok/s** with zero output divergence.
3. **Never Trust Intuitions About Apple9 Prefetcher or Register Files — Microbenchmark Every Shape:**
   - Always test exact production tensor shapes at both `N=1` (AR decode) and `N=8` (speculative verify) with CPU exactness verification (`scripts/bench_metal_kernels.cpp`).

---

## 2. Verified High-ROI Wins (Patches `0001..0010`)

| Patch | Technique | Scope / Generalizability | Measured Impact (M3 Pro) |
|---|---|---|---|
| `0001` | `DFlash2` `target_feature=hc_mixed` + all-SWA drafter `is_swa_bounded` fix | All `qwen4exp` + `dflash2` models | Unlocks lossless block-8 speculative decoding (`--draft-max 7`) |
| `0002` | `SSM_CONV` 128-channel threadgroup tiling (`ne1 < 128`) | All Mamba / GDN / Qwen3.5 / Qwen4 models | **45.7 → 11.8 µs (3.87×)** `N=1`; **39.6 → 15.1 µs (2.62×)** `N=8` |
| `0003` | `Q4_K` `FC_mul_mv_split` compile-time half-warp dual-row (`ne00 == 512`) | All MoE models with `d_ff = 512` (`ffn_down_exps`) | **58.7 → 49.0 µs (+20%)** `N=1`; **372.2 → 300.5 µs (+24%)** `N=8` |
| `0004` | `Q8_0` `mul_mv` `nsg = min(4, max(1, ne00/256))` + barrier-free `NSG==1` | All narrow-`K` `Q8_0` projections (`hc_*_up`) | **40.6 → 28.9 µs (+40%)**; `ssm_out` up to **145 GB/s (96.6% peak)** |
| `0005` | Hardware `simdgroup_half8x8 × float8x8` `Q4_K mul_mv_mma` + M3 Pro 18-core `NSG` | All `Q4_K` dense/DFlash2 projections at `N=2..16` | **142.5 → 114.9 µs (+24%)** `DFlash2 fc N=8`, lower RMSE |
| `0006` | Bounded command-buffer spin-wait (`GGML_METAL_SPIN_MS=20`, ARM64 `yield`) | All Metal models & short-CB graphs | Short CB sync **15.3 → 9.5 µs** (`N=1`), **27.2 → 12.4 µs** (`N=8`) |
| `0007` | Expert-grouped `Q4_K mul_mv_id_grp` gated to `ne21 in [12..31]` | All MoE models at mid-batch (`12..31`) | Zero-padding expert reuse where dup rate beats `map0+barrier` |
| `0008` | Graph fusion `SIGMOID + SCALE(2.0) + DSV4_HC_POST` (`FC_dsv4_hc_post_sig2`) | All DeepSeek-V4 / Qwen4 hyper-connection models | **-160 Metal dispatches/tok**; **645 → 437 µs (1.48×)** `N=1`, **936 → 545 µs (1.72×)** `N=8` |
| `0009` | Exact 2-Stage Bit-Plane `Q8_0` LM Head (`N=1` scalar + `N=2..8` direct-register MMA) | Any large-vocab `Q8_0` LM head (`V ∈ [64K..262K]`) | **4546 → 2557 µs (1.78×, 212 GB/s eff)** `N=1`; **4799 → 2804 µs (1.71×, 196 GB/s eff)** `N=8`; **100% exact argmax** |
| `0010` | macOS 14+ `useResource:` GPU residency keep-alive (`250 ms`) with VM pressure backoff | All Metal workloads on macOS 14 Sonoma & macOS 15+ | Eliminates 400–1000 ms post-idle GPU page eviction stalls |

---

## 3. Documented Dead-Ends & Anti-Patterns (Do Not Re-Try Blindly!)

1. **`Q8_0 mul_mv` `NR0 = 4` / `as_type<char2>` / SG-per-row (Rejected `M005a`):**
   - Regressed `Q8_0 LM Head` from `4646 → 5415 µs` (-16%) and `attn_qkv_gate` from `234 → 289 µs` (-23%).
   - **Why:** Apple9's shader compiler already emits optimal native `int8` FMA for the scalar loop, and `NR0 = 2, NSG = 4` keeps the hardware stream prefetcher locked onto 2 row streams per SIMDgroup.
2. **Runtime `if (nb == 2)` inside `Q4_K mul_mv` (Fixed in Patch `0003`):**
   - Regressed `ffn_gate_exps N=8` from `245 → 293 µs` due to register spills across the unused branch.
   - **Rule:** On Apple9 Metal, ALWAYS specialize structural kernel variants with compile-time `[[function_constant(...)]]` (`FC_mul_mv_split`).
3. **Lowering `mul_mm_id` threshold to `ne21 >= 8` (Rejected `M008a`):**
   - Regressed `ffn_gate_exps N=8` from `249 → 471 µs` (-89%) because 32-column MMA tiles waste >95% of columns when average tokens/active-expert is ~1.3.
4. **Gating `mul_mv_id_grp` at `ne21 >= 2` on M3 Pro (Tuned in Patch `0007`):**
   - At `N=8` (256E top-8, ~49/64 unique experts), `map0 + zero + barrier` (~25 µs) exceeded M3 Pro's 24 MB SLC cache savings on 15 duplicate hits (`249 → 276 µs`). Gated to `ne21 >= 12 && ne21 < 32`.
5. **Naive Multi-Token Unpacked Bit-Plane Stage 1 (`N=8`):**
   - Unpacking 32 `float4` nibbles + 8 token accumulators spilled registers (`14.5 ms`); naive threadgroup-memory MMA had non-coalesced 16-byte strided loads (`7.5 ms`).
   - **Solution (Patch `0009`):** Direct-register `simdgroup_half8x8 × simdgroup_float8x8` using `1024 + q` half trick (`NT=4` = 32 rows/TG, zero smem and zero barriers in the K-loop) → **2.80 ms (1.71× faster than stock `mul_mv_mma_q8_0`)**!
6. **Relying on `MTLResidencySet` on macOS 14 (Sonoma) or `requestResidency` Alone:**
   - `MTLResidencySet` is a complete no-op on macOS 14.6.1, and even on macOS 15+ `requestResidency` alone fails to prevent GPU page eviction after ~1 s of idle. Use Strata's `#6078` `useResource:` compute heartbeat with `kern.memorystatus_vm_pressure_level` backoff (Patch `0010`).

---

## 4. Runtime & OS Hygiene Checklist (Apple M3 Pro 36 GB)

- **`-t 6`:** Match M3 Pro's exact 6 Performance cores for CPU PLE lookup + sampling + speculative walk (avoid E-core stragglers).
- **`-fa on`:** Always enable Flash Attention (unlocks fused Metal QSA kernels and slashes KV scratch memory).
- **`--spec-draft-n-max 5`:** Empirical optimum for `Qwen4-35B-A3B` (`256E-top8` MoE) + `DFlash2` on 150 GB/s M3 Pro (beats full `n_max=7` on both chat and code due to the MoE birthday-problem expert-union bandwidth cliff!).
- **Lazy PLE:** Leave `per_layer_token_embd.weight` (`10.73 GiB IQ4_NL`) on lazy CPU mmap (`LLAMA_LAZY_MODE_AUTO`, only `1,152 B/tok` touched) so GPU working set stays at **19.9 GiB** (cleanly under macOS's `28.3 GiB` `recommendedMaxWorkingSetSize`).
- **Bit-Plane Margin:** Use `GGML_METAL_BITPLANE_MARGIN=0.0` for provably 100% exact greedy decoding AND `DFlash2` drafting (softer draft logits regress at `margin=6.0`; `margin=0.0` yields `0/949` draft-token divergence and `+8.4–13.4%` speedup!).
- **Hardware Profiling:** Set `GGML_METAL_PROFILE=1` (Patch `0016`, zero overhead when unset) to dump `MTLCommandBuffer` hardware `GPUEndTime - GPUStartTime` per op group across both target and drafter graphs.

---

## 5. Load-Time Lossless SoA Repacker Tradeoffs (`Q8_0` & `Q4_K`)

A load-time GPU repacker transforms GGUF's interleaved AoS blocks (`block_q8_0` = 34 B unaligned; `block_q4_K` = 144 B with 12-byte packed 6-bit scales/mins) into 16-byte-aligned SoA / MMA-swizzled planes with **0-bit weight loss**. Whether it is net-positive depends strictly on **tensor size**, **byte expansion**, and **bandwidth vs. ALU regime**:

| Variant | What It Does | Byte Overhead | Memory Model | M3 Pro (150 GB/s) Impact | Verdict for `Qwen4-35B-A3B` |
|---|---|---|---|---|---|
| **Bit-Plane SoA `Q8_0` LM Head** *(Patch `0009`)* | `block_q8_0` (540 MB) → SoA `hi4` + `d` + rounded-up `rho` (290 MB sidecar) | +290 MB VRAM sidecar, **-46% DRAM read/tok** | Sidecar alongside `mmap` | **+78% `N=1` (`212 GB/s` eff), +71% `N=8` (`196 GB/s` eff)** | **MASSIVE WIN (Already Landed)** |
| **Plain SoA `Q8_0` Dense** | Split `qs` (`int8`) + `d` (`fp16`) into 16B-aligned planes | `0%` (same `34 B / 32 w`) | Replaces `mmap` (anonymous RAM) | ~+3–6% `N=1` (`ssm_out` already 134–145 GB/s), cleaner `N≥8` MMA | **Low ROI on M3 Pro** (loses zero-copy `mmap`) |
| **Expanded SoA `Q4_K` (`fp16` scales)** | Unpack 12B 6-bit scales/mins → 32B `fp16` + lane-swizzled `qs` (Strata `q4m` style) | **+11.1% bytes** (`+1.73 GiB` on 15.6 GiB MoE!) | Must replace `mmap` (sidecar OOMs 36 GB!) | **Hurts `N=1` decode** (more DRAM bytes on 150 GB/s!), **+20–40% prefill (`pp`)** | **Skip for `tg`-first M3 Pro**; high ROI on `pp`-heavy or >=400 GB/s GPUs (M3/M4 Max, CUDA) |
| **Zero-Expansion SoA `Q4_K`** | Split `qs` (128B aligned/swizzled) + `[d,dmin,scales]` (16B) with 0 byte growth | `0%` (`144 B / 256 w`) | Replaces `mmap` (~2–4 s load repack) | ~+5–10% on `Q4_K` (`17.3%` of active traffic → **~+1–2% e2e `tg`**), **+15–25% `pp`** | **Optional Tier-3b** once `E001–E005` exposes exact `pp` vs `tg` split |

**Key Engineering Rule:** On a 150 GB/s unified-memory laptop, **never expand weight bytes** for ALU convenience during decode—only repack when it either **(a) slashes DRAM bytes via algorithmic pruning** (Patch `0009`), or **(b) targets compute-bound prefill (`pp`) / high-BW GPUs (≥400 GB/s)** without busting the wired RAM budget.

---

## 6. Quantization Fit Envelope on 36 GB M3 Pro (`Qwen4-35B-A3B`)

Because `Qwen4-35B-A3B-Cyber-Q4_K_M` keeps all quality-critical dense weights (GDN SSM, QSA Attention, Hyper-Connections, 248K LM Head) at **`Q8_0` / `BF16`** and quantizes only the 256 routed MoE experts (`Q4_K`) and lazy CPU PLE (`IQ4_NL`), **`Q4_K_M` is Pareto-optimal for 36 GB Unified Memory (`28.3 GiB` Metal working-set cap):**

| Quant | GPU Working Set (w/ Lazy PLE) | Fits 36 GB Safely? | `N=1` Active | `N=8` MoE Union (49E) | Verdict on 36 GB M3 Pro |
|---|---|---|---|---|---|
| **`Q4_K_M`** | **~19.9 GiB** (+8.4 GiB headroom) | **Yes** (room for KV + DFlash2 + Bit-Plane + `mmproj`) | **3.27 GB/tok** | **~3.4 GB MoE** | **Optimal** (already `Q8_0`/`BF16` on all dense/LM head; max DFlash2 speed) |
| **`Q5_K_M`** | ~22.8 GiB (+5.5 GiB headroom) | Tight (less long-ctx KV room) | ~3.39 GB/tok | ~4.2 GB MoE | Optional fidelity bump (-10–15% DFlash2 verify speed) |
| **`Q6_K`** | ~25.8 GiB (+2.5 GiB headroom) | Marginal (risks paging w/ KV + `mmproj`) | ~3.52 GB/tok | ~5.0 GB MoE | Too tight for full stack (DFlash2 + Bit-Plane + vision) |
| **`Q8_0`** | **~32.8 GiB** (>28.3 GiB cap!) | **No** (exceeds Metal cap → swap/Jetsam cliff) | ~3.80 GB/tok | ~6.4 GB MoE | Requires **48 GB+ Mac** (M3/M4 Max) |

---

## 7. Round-2 Profile-Driven Breakthroughs & Hardware Laws (`Patches 0011–0016`, `[VERIFIED-M3PRO]`)

Using `GGML_METAL_PROFILE=1` (`Patch 0016`), we captured true hardware `GPUEndTime - GPUStartTime` for every kernel in one `DFlash2` (`N=6`) step (`62.18 ms` target + `6.04 ms` draft + `0.33 ms` inject) and systematically eliminated the top remaining bottlenecks:

1. **Patch `0011` — Fused `DFlash2` Dynamic Depthwise Conv + Anchor Pos-0 Skip:**
   - Collapsed `build_dflash2_conv` (18 ggml ops × 20 calls = **360 Metal dispatches → 20 dispatches**) into `kernel_dflash2_conv_f32` (`GGML_OP_CUSTOM` with CPU fallback).
   - Sliced off discarded anchor pos 0 before `DFlash2` LM Head (`[248320, 6] → [248320, 5]`), `ggml_top_k`, and `selector_hidden` (`-16.7%` drafter head/top-k work, `0` draft divergence).
2. **Patch `0012` — 2-Stage Distributed-Register SIMD Parallel `TOP_K` (`11.9×` faster!):**
   - Upstream `kernel_top_k_f32_i32` launched only `ne01 = 5` threadgroups across 18 M3 Pro GPU cores (72% idle!) and scanned `248,320` floats **6 times** (`1103.7 µs` = `18.3%` of `DFlash2`!).
   - Replaced for `top_k <= 32, ncols >= 8192, nrows <= 64` with 32 tiles/row (`160` TGs) where each simdgroup maintains its descending top-K distributed across 32 lane registers (`simd_ballot` + `simd_shuffle_up`) in **1 single DRAM pass**, followed by a 1-simdgroup merge.
   - Measured: **`1103.7 µs → 92.7 µs` (`11.9×` speedup, `-1.01 ms/step`, `534/534` `test-backend-ops` pass)**.
3. **Patch `0013` — `Q4_K` Split `N_R0=8` Register-Cached `y` Reuse (`ffn_down_exps` `1.51×` faster!):**
   - `ffn_down_exps [512, 2048, 256]` (`N=6`) took `209.6 µs` (`8.38 ms`) vs `139.9 µs` (`5.60 ms`) for identical-byte `ffn_gate_exps` because `N_R0_Q4_K=2` launched `24,576` tiny 1 KB threadgroups/layer and reloaded the `2 KB` `y` vector `98,304` times (`196 MB` of `y` traffic!).
   - Bumped `N_R0_Q4_K_SPLIT = 8` (4 rows per 16-lane half-warp reusing `yl/yh/sumy` already in registers, `4×` fewer TGs and `4×` fewer `y` loads).
   - Measured: **`209.6 µs → 138.6 µs` (`8.38 ms → 5.54 ms`, `-2.84 ms/step`, `275/275` `MUL_MAT`/`MUL_MAT_ID` pass)** — now faster than `ffn_gate_exps`!
4. **Patch `0014` — Apple9 `Q8_0` & `BF16` `mul_mv_mma` Register-Pressure & Occupancy Tiling:**
   - A 17-variant standalone sweep (`scratch/bench_q8_n6.mm`) proved upstream M3-Ultra tiling (`nt=4, nsg=4` for `M>4096`; `nt=2, nsg=8` for `M<=4096`) spills registers (`102 GB/s`) and hits an occupancy cliff (`96 GB/s`) on 18-core M3 Pro.
   - Setting `nt=1, nsg=8` for `Q8_0 (rt=1, K>=1024)` (`126–151 GB/s`), `nt=2, nsg=min(4, nb/2)` for `Q8_0 (K<1024)` (`175 GB/s`), and capping `BF16` `nt<=2` cut target GPU time by **`-3.94 ms/step`** (`60.65 → 56.71 ms`, `377/377` unit tests pass).
5. **Patch `0015` — `32×16` Tiled Coalesced F32 2D Transpose Copy (`3.36×` faster!):**
   - `CONT conv_input [9, 8192]` across 30 GDN layers spent `24.9 µs × 30 = 0.75 ms` doing 32-way uncoalesced `32 KB`-strided reads + 3× 64-bit integer divisions per element.
   - Added bank-conflict-free `tile[16][33]` `kernel_cpy_f32_f32_2d_trans` for `nb01 == 4 && nb00 > 4`: **`24.9 µs → 7.4 µs` (`0.75 ms → 0.22 ms`, `-0.53 ms/step`, `91/91` `CPY/CONT` pass)**.
6. **Hardware Law Discovered (2 Negative Results — DO NOT RE-TRY on `N=6` 24 MB SLC):**
   - **The 24 MB SLC Working-Set Law for MoE Fusion:** At `N=6`, one MoE projection (`gate_exps` OR `up_exps`, `~43 × 576 KB = 24.8 MB`) fits right inside M3 Pro's 24 MB SLC, hitting **175–181 GB/s** on duplicate experts. Fusing `gate_exps + up_exps + SwiGLU` doubled the active working set to **`49.6 MB` (>2× SLC)**, thrashing SLC and regressing `11.24 ms → 16.06 ms` (**+43% slower** — REJECTED).
   - **Grouped `mul_mv_id_grp` at `N=6` (`GRP_MIN_N=4`):** Regressed `ffn_gate/up_exps` from `5.65/5.59 ms → 11.31/11.22 ms` (**2× slower** — REJECTED), confirming Patch `0007`'s `ne21 >= 12` gate is optimal on M3 Pro because the 24 MB SLC already deduplicates `N=6` experts for free without `map0` + barrier overhead.

---

## 8. Round-3 Cold-DRAM & Dispatch-Elimination Laws (`Patches 0017–0018`, `[VERIFIED-M3PRO]`)

Benchmarking on **100% cold DRAM** (>72 MB ring buffers bypassing the 24 MB SLC, `scratch/bench_cold_dram_r3.mm` & `scratch/bench_q4k_t1_t6.mm`) exposed a second tier of Apple9 hardware laws invisible to SLC-warm microbenchmarks:

1. **The `Q4_K` MoE `T=1` vs `T>=2` Phase Transition (`Patch 0017`):**
   - Upstream `kernel_mul_mv_id_q4_K_f32` uses `nr0=2, nsg=2` for ALL batch sizes.
   - **Cold-DRAM sweep on `ffn_gate/up_exps [2048, 512, 256] x 8`:**
     - At `T=1` (AR decode, 8 active experts = `4.7 MB`): `nr0=2, nsg=2` wins (`73.5 µs` vs `114.0 µs` for `nr0=4, nsg=4`) because fewer active experts need finer row-parallelism.
     - At `T=6` (DFlash2 verify, ~42 unique experts = `24.8 MB`, 48 pairs): `nr0=2, nsg=2` launches **6,144 TGs** and stalls at **`290.4 µs` (`85.3 GB/s`)**, whereas **`nr0=4, nsg=4` (`kernel_mul_mv_id_q4_K_f32_nr4`)** launches 4× fewer TGs, halves `y` reloads, and hits **`193.7 µs` (`127.9 GB/s` — `1.50×` faster!!)**.
   - In-graph hardware profile (`GGML_METAL_PROFILE=1`): `ffn_gate_exps` **`191.7 → 148.8 µs`** (`-1.72 ms/step`), `ffn_up_exps` **`187.8 → 148.7 µs`** (`-1.56 ms/step`) = **`-3.28 ms/step`**, `133/133` `MUL_MAT_ID(q4_K)` tests pass.
2. **Cold-DRAM Few-Row Wide-K Wave Quantization (`Patch 0017`):**
   - For `ne01 <= 512 && ne00 >= 2048` (`hc_attn_down_inject [8192,260]`, `hc_ffn_down_inject [8192,260]`, `ffn_gate_inp [2048,256]`), `nt=1` launches only 32–33 TGs across 18 M3 Pro cores (`1.8` TGs/core). Doubling `nsg = 8 → 16` doubles per-core DRAM latency hiding: cold-DRAM `hc_attn_dn` jumped **`56.3 → 21.5 µs` (`2.62×` faster, `40.2 → 105.3 GB/s`)**!
3. **Bit-Plane Stage 1 `NT=2, NSG=8` + Exact IEEE-754 Round-Up FP16 Bounds (`Patch 0017`):**
   - Changing Stage 1 MMA from `NT=4, NSG=4` → **`NT=2, NSG=8`** (same 4 KB smem, 2× finer K-split across 15,520 TGs) AND storing `hi_bounds` as **IEEE-754 round-toward-+∞ FP16** (`bp_float_to_half_up`) halves `hi_bounds` DRAM traffic (`-12 MB/step` across target + drafter) with **100% mathematical exactness** (`output.weight` **`2.83 → 2.57 ms`**, `-0.52 ms/step`).
4. **Zero-SLC-Risk Elementwise Chain Fusions (`Patch 0017`, `-220` dispatches/step, `-1.52 ms/step` GPU):**
   - `GGML_METAL_FUSION_SHEXP_GATE_ADD` (`SIGMOID + MUL + ADD`, 40×): **`0.82 → 0.16 ms`** (`-0.66 ms/step`, `-80` dispatches).
   - `GGML_METAL_FUSION_GDN_GATE` (`ADD + SOFTPLUS + MUL`, 30×): **`0.63 → 0.28 ms`** (`-0.35 ms/step`, `-60` dispatches; exact `unary.metal` `log1p` polynomial).
   - `GGML_METAL_FUSION_HC_SCALE_SILU` (`SCALE [+ VIEW] + SILU`, 80×, dual-output `outs={0}`): **`0.81 → 0.30 ms`** (`-0.51 ms/step`, `-80` dispatches).
5. **macOS `IOGPU` Command-Queue Isolation Law (`Patch 0017` Fix for `Patch 0010`):**
   - Submitting background `useResource:` keep-alive CBs onto `dev->mtl_queue` while `N_CB=1` chunked `graph_compute` is mid-`enqueue`/`commit` during a `>250 ms` prefill (`pp512`) deadlocks macOS Sonoma's `IOGPUCommandQueueSubmitCommandBuffers`!
   - **Rule:** Always isolate background keep-alive heartbeats onto their own dedicated `[dev->mtl_device newCommandQueue]` (`ka_queue`) with a `>= 1000 ms` idle floor.
6. **CPU Greedy Argmax Overhead & Upstream `--backend-sampling` Deadlock (`Patch 0018` + Negative Finding):**
   - Upstream `common_sampler_sample` at `--temp 0` allocates/fills `248,320 × 12 B = 2.98 MB` of `llama_token_data` structs per token (**18 MB writes/step**) and partial-sorts all 248K entries via `top_k(40)` before taking index 0!
   - A 2-level ARM64 NEON block-max argmax fast-path (4-way `vmaxq_f32` over 256-float blocks, skipping 99% of blocks with exact first-index tie-break) cuts `sampling time` **`61.9 → 30.3 ms` (`2.04×` faster)**. (Note: a naive scalar `if (v > best_val)` loop regressed to `115 ms` due to serial `fcmp+fcsel` dependency chains — always vectorize 248K scans!)
   - **Negative Finding (DO NOT ENABLE WITH `DFlash2`):** Enabling `--backend-sampling` (`llama_set_sampler` on `ctx_tgt`) deadlocks/stalls on `qwen4exp` + `DFlash2` in both `llama-cli` and `llama-speculative-simple`. Keep CPU NEON fast-path until upstream resolves backend-sampler synchronization with DFlash2 device-feature extraction.

---

## 9. Round-4 Fusions, Bit-Plane Stage 2, `IOGPU` `in_flight` Guard & macOS Memory Laws (`Patch 0019`, `[VERIFIED-M3PRO]`)

1. **Apple9 Hardware Lossless DRAM Compression Trap in Synthetic Microbenchmarks:**
   - Filling cold-DRAM ring buffers with uniform `memset` bytes (`0x3c` or `0`) triggers Apple9's hardware lossless memory compression, inflating apparent DRAM bandwidth by `1.3–1.5×`. **Rule:** Always populate cold-DRAM microbenchmark buffers with incompressible PRNG bytes (`xorshift`).
   - Re-verified on incompressible DRAM (`scratch/bench_r4_q8_gdn.mm`): `Q8_0 attn_qkv_gate [2048,12288]` already saturates the 34-byte unaligned AoS ceiling at **`122.6 GB/s`** (`nt=1, nsg=8`), while `Q8_0 [4096,2048]` (`ssm_out`, `attn_output`) at `N=1` benefits from `nsg=2` (**`77.7 → 73.1 µs`**, `122.0 GB/s`). Note: `nsg=16` contiguous-K won in isolated microbenchmarks (`91.8 → 79.1 µs`) but doubled smem (`2 → 4 KB`), hurting concurrent in-graph residency (`+3%` slower vs `nsg=8`), so it was **REJECTED** for `N=6` and only `N=1 nsg=2` was retained.
2. **Barrier-Free `NSG==1` `RMS_NORM` + `GDN_NORM_GATED` & `SIGMOID_MUL` Fusions (`Patch 0019`):**
   - Skipping both `threadgroup_barrier`s and `shmem_f32` roundtrips when `ntg.x <= 32` (`d=128 float4`) accelerates all `100+` per-step Q/K and GDN norms (**`RMS_NORM [128,16]` `0.23 → 0.20 ms`**, `-13%`, `61/61` `RMS_NORM` tests pass).
   - Added `GGML_METAL_FUSION_RMS_NORM_MUL_SIGMOID_MUL` (`kernel_rms_norm_mul_sigmoid_mul_f32_4`, fires on all `30/30` GDN layers in AR, `-60` dispatches/tok; note under `DFlash2` replay mode `ggml_graph_optimize` interleaves `CPY cache_spgb` between `RMS_NORM+MUL` and `MUL`) and `GGML_METAL_FUSION_SIGMOID_MUL` (`kernel_sigmoid_mul_f32`, fires on all `10/10` QSA layers in both AR and DFlash2).
3. **Bit-Plane `Q8_0` `simd_ballot` Filter + Coalesced `float4` Stage 2 (`Patch 0019`):**
   - Replaced per-thread atomics in `kernel_bp_filter` with 1-atomic-per-SIMDgroup `simd_ballot` + `popcount`, and replaced uncoalesced 1-block/lane scalar reads in `kernel_bp_stage2_exact` / `kernel_bp_seed_exact` with 4-lanes/block coalesced `float4` loads (`128` TGs/tok). *(Note: adding software-prefetch registers inside `kernel_bp_stage1_mma_q8_0` increased register pressure and regressed Stage 1 `2.57 → 2.92 ms` — **REJECTED** and reverted!)*
4. **Bulletproof `IOGPU` `in_flight` Keep-Alive Guard (`Patch 0019` Hardening for `Patch 0010`):**
   - Even with a dedicated `ka_queue`, if a cold USB page-in (`19.39 GiB`) or long prefill exceeds `1000 ms`, `ka_queue` previously fired `useResource:` concurrently while `mtl_queue` was inside `IOGPUCommandQueueSubmitCommandBuffers`. Tracking atomic `in_flight` across `ggml_metal_graph_compute` → `ggml_metal_synchronize` guarantees **zero** concurrent `IOGPU` submissions during active compute or cold page-in.
5. **macOS `F_NOCACHE` MoE Expert Cache Unlock & USB NVMe Roofline (`Patch 0019`):**
   - Upstream `src/llama-moe-cache.cpp` gated Apple `F_NOCACHE` direct-I/O expert streaming to `TARGET_OS_IOS`; unlocking `defined(__APPLE__)` enables zero-page-cache-pollution `--n-cpu-moe N --moe-cache-mib M` low-RAM mode on macOS.
   - **Bandwidth Reality on External USB 3.2 Gen 2 NVMe (`752 MB/s` seq, `694 MB/s` rand 1.69 MiB expert, `4,946 IOPS` 4 KiB):** Keep `10.73 GiB` PLE lazy on External NVMe (`1.1 KB/tok` = negligible), but keep all `16.88 GiB` routed MoE experts resident in `150 GB/s` unified memory for peak speed (even a 20% expert miss rate over `694 MB/s` USB adds `+163 ms/tok` AR / `+856 ms/step` DFlash2!).

---

## 10. Long-Context Sparse Attention (`QSA`) Metal Laws (`Patch 0020`, `[VERIFIED-M3PRO]`)

1. **Native Metal `ggml_internal_top_k_rows` Unlocks `O(2048)` Attention (`+81.0%` at `64K`!):**
   - Upstream `llama.cpp` lacked `ggml_internal_top_k_rows` on Metal, silently disabling `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` and forcing `qwen4exp` onto a dense `[n_kv, n_tokens]` F16 `TOP_K_MASK` that collapsed `F16` decode from `26 t/s` down to **`12.25 t/s` (`81.6 ms/tok`) at `64K`**.
   - Implementing native Metal `kernel_top_k_rows_{i32,f16,f32}` (`n_group==1` threadgroup rank-sort) + `kernel_top_k_rows_grouped_{i32,f16,f32}` (`n_group=2..32` `device atomic_uint` + `simd_ballot` + `mem_device` barrier + `case GGML_OP_CUSTOM: return true;` in `ggml_op_alloc_size_may_expand`) achieves **`10/10` bit-exact parity** vs CPU and flips `64K` decode from `12.25 → 22.17 t/s` (**`+81.0%`**, `32K` flat at **`26.12 t/s`**!).
   - **Metal Hazard:** Never write `is_list ? (T)(-INFINITY) : val` inside a Metal template instantiated with `T = int32_t` — specialize `top_k_rows_val<T>` explicitly for `int32_t`, `half`, `float`, and use `threadgroup_barrier(mem_flags::mem_device)` around device-memory atomics!
2. **`n_group=1` + `fa_vec` `nwg=1` Prefill Law on Metal (`5×` Prefill Recovery + `-270 MiB` Scratch):**
   - `ggml_metal_op_flash_attn_ext_use_vec` checks `ne01 < 20`. Passing `n_group=8` (`ne01=8, ne03=64` for `ubatch=512`) routed Metal to `fa_vec` (which does **not** share K/V across 8 queries like CUDA MMA) with `nwg=32`, spawning `262,144` TGs, reserving `270 MiB` `extra_tmp`, and scanning `18,432` union rows per query (`8×` redundant work → `5×` prefill regression!).
   - **Rule:** On Metal, set `sel_group()` to `n_group=1` (2,304 rows/query), force `nwg=1` in `fa_vec` when `has_rows && ne01*ne02*ne03 >= 256`, and skip `extra_pad` whenever `kv_rows->ne[0] % NCPSG == 0` — restoring `pp512 @ d8192 = 333.55 t/s` (parity with `338.66 t/s` baseline).
3. **Once `FLASH_ATTN_KV_ROWS` Is Active, Lossless `F16` Beats `Q8_0` KV (`26.12` vs `21.63 t/s` at `32K`):**
   - When FlashAttention reads only `2,051` sparse rows (`~4 MB/layer` F16), KV DRAM bandwidth is tiny; `Q8_0`'s 30 Hadamard `FWHT` rotations + inline dequantization become net compute overhead! Keep `F16` whenever KV fits (or combine `F16` with `Patch 0021` Tiered Cold KV!).
4. **Zero-Copy Strided `kpool` View + Vectorized `kernel_lightning_indexer_vec`:**
   - Detecting arithmetic-progression `pool_cells` (`c0 + i*step`) lets `qwen4exp` hand a zero-copy `ggml_view_3d` directly to `LIGHTNING_INDEXER`, eliminating `GGML_OP_GET_ROWS` `F16→F32` copies (`-120 MB/tok` at `64K`, **`-2.01 GB/tok` at `1M`**!).
   - `kernel_lightning_indexer_vec` keeps Q in registers (`NB==1, NH<=8`, zero shmem) or stages `Q` in `<=8 KB` shmem (`NB=2..8` for `DFlash2`) and reuses every K load across all `NB` tokens with 64-bit `nbk2` offsets, cutting 10-layer `LIGHTNING_INDEXER` at `1M` to `~4.5 ms` (`19.51 ms` total with upstream `TOP_K(512)`).
5. **Multi-Depth `llama-bench` UMA Swap Trap:**
   - Passing `-d 8192,32768,65536` in a single `llama-bench` invocation pre-allocates `n_ctx = 65,536` for the entire run, distorting `d=8192` (`12.74 t/s` swapped vs `25.28 t/s` true). Always benchmark long-context depths in isolated single-`-d` invocations on UMA systems!

---

## 11. 100% Lossless Tiered Neural-Index QSA Cold-KV Laws (`Patch 0021`, `[VERIFIED-M3PRO]`)

1. **Fixed GPU Slab Architecture (`128×` GPU KV RAM Cut at 1M):**
   - `LLAMA_QSA_COLD_KV=<slab_cells>` allocates only `slab_size` (`8,192` = `160 MiB` F16 / `85 MiB` Q8_0; `16,384` = `320 MiB` F16) on Metal GPU while keeping lightweight 10-layer `mem_idx` (`1.25 GiB` @ 256K, `2.50 GiB` @ 512K, `2.66 GiB` Q8_0 / `5.00 GiB` F16 @ 1M) GPU-resident and spilling full 4-token `[K|V]` blocks (`8 KiB` 4K-aligned) to pageable Host RAM (**Tier B**, default) or macOS `F_NOCACHE` direct-I/O NVMe (**Tier C**, `LLAMA_QSA_COLD_DIR=<dir>`, immediately `unlink()`ed on open for zero-leak crash safety).
   - Respects `no_alloc` during sizing so `common_fit_params` sees the true reduced GPU footprint.
   - Single fused CPU custom op (`qsa_cold_step`) per QSA layer pins `k_idxs ∪ sel_rows`, evicts unpinned O(1) LRU victims with **write-back `slab_dirty` flushing** (zero read-modify-write on partial 4-tok decode blocks!), executes parallel 6 P-core batch flushes/fetches directly into shared `MTLBuffer` host pointers (inline if `<16` misses), writes new `(k_cur, v_cur)`, and emits remapped `slab_sel_rows` `[0..slab_size-1]` for unmodified Metal `FLASH_ATTN_KV_ROWS`.
2. **Airtight Prefill Ubatch Invariant (`(n_slab_blocks - 64) / 513`):**
   - Because `FLASH_ATTN_EXT` executes an entire ubatch in one graph pass, the slab must hold the union of unique 4-token blocks across `ubatch.n_tokens` (worst-case `512` top-k + `1` write block per token + `<= 64` shared local window blocks). Auto-capping `n_ubatch <= max(1, (n_slab_blocks - 64) / 513)` (`max_ub=3` at `8K` slab, `max_ub=7` at `16K` slab for `DFlash2` `n_max=5`) guarantees zero slab overflow even at `0%` cross-token overlap at `1M` tokens!
3. **1,024× Checkpoint I/O Syscall Law (Bulk `8 MiB` vs Sparse `8 KiB`):**
   - Keep `8 KiB` granularity for online decode misses, but coalesce sequential `state_read_data` / `state_write_data` into single contiguous 4K-aligned `8 MiB` `pread_all`/`pwrite_all` chunks (`~13×` faster `256K` state load on USB NVMe: `~400 s → 29.5 s`!).
4. **Storage Tier Selection Law & macOS APFS Single-Vnode `F_NOCACHE` Lock-Busting (`Patch 0022`, `[VERIFIED-M3PRO]`):**
   - **Never copy the `30.62 GiB` GGUF onto a tight internal SSD** — active trunk weights live 100% in Unified Memory (`0` USB I/O during decode) and lazy `PLE` reads only `1.1 KB/tok`.
   - **Root-Cause Discovery (`bench_apfs_iops`, 8 KiB incompressible random `pread`, 6 threads):**
     - `1-fd` `F_NOCACHE` Internal Apple SSD: **`28,303 IOPS`** (`35.3 µs/op`) — throttled by XNU's per-vnode `apfs_vnop_read` mutex, actually *slower* than External USB NVMe (`29,463 IOPS`)!
     - **`6-files` `F_NOCACHE` Internal Apple SSD: `77,405 IOPS` (`12.9 µs/op`, `2.74×` faster!)**, whereas External USB NVMe stays flat at `29,838 IOPS` (hardware USB 3.2 Gen 2 UASP queue ceiling).
   - **Fix (`Patch 0022`, `N_SHARDS = 16` independent unlinked APFS vnodes, `block_id % n_shards`, 8 persistent I/O threads, parallel per-shard bulk checkpoint I/O):**
     - **Live `256K` Full `F16` (`--cold-dir /tmp` Internal SSD):** `9.82 → 15.06 t/s` (**`+53.4%`**, `92.69 → 34.99 ms/10L`, state load `21.25 → 9.14 s` **`2.32×` faster**!) — **beats Tier B Host RAM (`14.79 t/s`) at `3.4×` less RAM (`2.09` vs `7.08 GiB` `phys_footprint`)!**
     - **Live `1M` `Q8_0` (`--cold-dir /tmp` Internal SSD):** `5.76 → 12.08 t/s` (**`+109.7%` / `2.10×` faster!**, `122.37 → 51.73 ms/10L`, query `22.93 → 9.23 s`, **`3.69 GiB` `phys_footprint`**, `EXACT HIT`!). *(If spilling to a USB 3.2 UASP drive instead of PCIe NVMe, set `LLAMA_QSA_COLD_SHARDS=1`: USB hits `7.11` @ 1-shard vs `5.25 t/s` @ 16-shard due to UASP queue overhead.)*
   - **M3 Pro USB/TB4 Controller Topology (`ioreg`):** Apple M3 Pro has **3 independent `AppleT8122USBXHCI` + 40 Gb/s TB4 controllers** (1 per port). Always plug `External NVMe` directly into a dedicated port off any shared USB hub, and upgrade to a `40 Gb/s` USB4/TB4 PCIe enclosure (e.g., ASM2464PD) to surpass the `~1 GB/s` & `~30K IOPS` USB 3.2 Gen 2 UASP ceiling externally.
5. **Multi-TG Parallel 11/11/10-bit Radix-Select Metal `TOP_K` (`Patch 0022`, `k > 32, ncols >= 8192, nrows <= 64`):**
   - Upstream `kernel_top_k_f32_i32` runs `1` TG/row (6 serial DRAM passes, leaving `17/18` M3 Pro GPU cores idle → `~15.0 ms/10L` at `1M`).
   - Dispatching `32` TGs/row (`256` threads/TG) with `11+11+10`-bit radix histograms (`20.5 KiB/row` scratch, `src0` hits M3 Pro's `24 MB` SLC on Passes 2–4!) + deterministic per-tile exclusive-prefix compaction passes **`534/534` `test-backend-ops -b MTL0 -o TOP_K`** and cuts 10-layer `LIGHTNING_INDEXER_VEC + TOP_K(512)` at `1M` from **`15.46 → 6.45 ms` (`Q8_0`, `2.40×` faster!)** and **`19.51 → 9.97 ms` (`F16`, `1.96×` faster!)**.

19. **Compact Pooled-Only `mem_idx` (`8×` Shrink, `step=1` Contiguous) & `O(1)` Incremental `kpool` (`Patch 0023`):**
   - Upstream `qwen4exp` `mem_idx` stores `[k_raw(128) | k_pooled(128)]` for every single cell even though `k_pooled` only exists on every 4th cell (`kpool=4`) and `k_raw` is dead once its 4-token block pools — wasting `87.5%` of `mem_idx` GPU memory (`5.12 GiB` F16 / `2.72 GiB` Q8_0 @ 1M!) and forcing `LIGHTNING_INDEXER_VEC` into `step=4` strided reads!
   - Splitting into `layer.k` (`[128, kv_size/4 + 128, 1]`, dedicated `+128` pad rows so 100% full 1M never falls back!) + `layer.k_raw_ring` (`[128, 4096, 1]`, keeping `layer.v == nullptr` and 100% binary state-file compatibility) cuts `mem_idx` **`8×`** (`5.12 GiB → 640 MiB` F16 / `2.72 GiB → 340 MiB` Q8_0, optional independent `LLAMA_QSA_IDX_TYPE=q8_0` with Full `F16` KV!), makes `LIGHTNING_INDEXER_VEC` **100% contiguous (`step=1`)**, and skips `pzero + ggml_concat` per QSA layer.
   - Combined with persistent `rep_gen` inside `kpool_layout` (eliminating `5 MiB`/step malloc + macOS page faults at 1M!), `O(n_new)` `st.new_pools`, `O(1)` incremental stride verification, canary-guarded `O(delta)` `pool_cells`/`pool_idxs` caching, and single-pass `memset(0)` `pool_mask`: **100.000% bit-for-bit identical** on real 10K prompts (`diff = 0 B`), bumping `64K F16 DFlash2` **`46.43 → 50.00 t/s` (`-5.18 ms/step`)**, `256K F16 DFlash2` **`29.95 → 37.65 t/s`**, and unlocking `64K` GPU slabs at `1M` (**`6.43 → 23.18 t/s`, `3.60×` faster, `-2.12 GiB` less RAM!**).

20. **Novelty-Only Async GDN-Overlapped Cold-KV Prefetch & Opt-In Zero-Copy Shared Speculative Indexing (`Patch 0024`):**
   - Between QSA layer `ikv` and `ikv+1`, Metal executes `FLASH_ATTN + 3 GDN layers + LIGHTNING_INDEXER` (`~6.5 ms` pure GPU compute). Launching non-blocking background `pread` on the 8-thread pool at the end of `qsa_cold_step(ikv)` for up to `32` novelty-only `read_missing` blocks into clean LRU-tail victims of `(ikv + 1) % 10` achieves **`wait = 0.00 ms/10L`** (100% hidden latency!), cutting 64K cold AR misses `11.4%` (`39.3%` useful, `22.60 → 24.11 t/s`). *(Pitfall: prefetching `128` blocks including `hit_blocks` wasted 77% of SSD I/O and churned the LRU tail — always restrict cross-layer prefetch to novelty-only misses!)*
   - **Strictly Opt-In `LLAMA_QSA_SHARED_IDX=1` (`--shared-idx`):** For small speculative verify batches (`2 <= n_tokens <= 16`), computes `LIGHTNING_INDEXER + TOP_K(512)` once on anchor `t=0` over `[0 .. min_rank/4)`, broadcasts zero-copy (`ggml_view_2d` `nb1=0`) across `n_tokens`, and expands `tail_idxs` to width `kpool - 1 + n_tokens` (exact per-token causal local attention with zero overlap). Slashes `qsa-cold` **`3.2×–3.5×`** (`89.90 → 28.25 ms/10L`) and pushes `1M` `DFlash2` to **`31.68 t/s` (`98.54 ms/step`, `Q8_0`)** and **`32.49 t/s` (`112.58 ms/step`, Full `F16` KV + `Q8_0` `mem_idx`)** — kept strictly opt-in because single-anchor selection can occasionally miss an extreme-depth needle (`1M-E`).

21. **macOS 14/15 AGX Wired-Memory Deadlock Guardrail (`iogpu.wired_limit_mb`):**
   - On 36 GB Apple Silicon with default `iogpu.wired_limit_mb = 0` (`~24–27 GB` Metal wired cap), submitting a `>21 GiB` wired command buffer (especially cold-mmap `warmup=true` over USB + `2+ GiB` KV) while VM swap is active / free RAM `<25%` can block `IOGPUCommandQueueSubmitCommandBuffers` in kernel space, stalling `WindowServer`, `loginwindow`, and Metal GUI apps (`waitUntilScheduled`) without tripping the 40s watchdog.
   - **Mandatory mitigations:** Keep `Patch 0023` `compact_idx` ON (`-2.4` to `-4.8 GiB` wired GPU RAM), disable dummy warmup (`--no-warmup` / `params.warmup = false`) in long-context CLI/server runs, default `llama-server` to `-np 1` on 36 GB hosts (avoiding 4× speculative state & silent `compact_idx` fallback), verify `memory_pressure` before `>= 256K` runs, and keep total wired GPU working set strictly `<= 22 GiB` on 36 GB hosts (leaving `>= 14 GiB` headroom for `WindowServer` & desktop apps; only raise `sudo sysctl iogpu.wired_limit_mb=28672` when desktop load is minimal).

22. **3-Tier Hierarchical QSA Cache, 36 GB VM Compressor Cliff & `2M` YaRN Packing (`Patch 0025`, `[VERIFIED-M3PRO]`):**
   - **Architecture (`Tier A` GPU Slab → `Tier B` Bounded Pageable Host RAM LRU `LLAMA_QSA_COLD_RAM_MB` → `Tier C` 16-Shard `F_NOCACHE` NVMe):** Adding a bounded host-RAM L2 (`O(1)` LRU + `ram_slot_pin_gen` guard + head/tail pre-warm on checkpoint load + zero-NVMe fast path when `n_cold_blocks <= n_ram_blocks`) intercepts temporal re-references evicted from the GPU slab before hitting NVMe.
   - **The 36 GB Unified Memory macOS VM Compressor Cliff Law:** On a 36 GB Apple Silicon host with a `19.4 GiB` active GGUF, anonymous process memory (`phys_footprint`) MUST stay **`<= ~3.2–3.5 GiB`**. Setting `LLAMA_QSA_COLD_RAM_MB=4096..5200` (`phys = 5.85–6.95 GiB`) pushes macOS into VM compression/swap, degrading `ram_hits` into `~420 µs/blk` major faults (`139.30 ms/10L` at `256K` `nvme=0` — **`20×` slower than 16-shard `F_NOCACHE` NVMe!**). Keeping `LLAMA_QSA_COLD_RAM_MB=1024` (`phys = 2.83 GiB`) keeps Tier B 100% uncompressed in RAM and drives **100% lossless `1M` `DFlash2` to `29.69 t/s` (`130.63 ms/step`, `76.53 ms/10L`, `wait = 0.00 ms`, `EXACT HIT` — faster than stock `llama.cpp` at `0K`!)**.
   - **APFS `4 KiB` Alignment vs Exact `4,352 B` Packing (`LLAMA_QSA_COLD_PACK`):** Exact `4,352 B` `Q8_0` packing shrinks SSD footprint **`1.88×`** (`42.9 → 22.8 GiB` at `2M`, `21.4 → 11.4 GiB` at `1M`) and speeds up sequential checkpoint load **`4.0×`** (`96.60 → 24.17 s`), at the cost of 2–3 APFS `4 KiB` NAND page straddles during random decode (`87.20` vs `76.53 ms/10L` at `RAM_MB=1024`). Auto-selecting `4 KiB`-aligned `8,192 B` for `<= 1M` and exact `4,352 B` packing for `> 1M` delivers both peak `1M` IOPS (`29.69 t/s`) and **live `2,097,152` (2M) YaRN lossless inference (`16.22 t/s`, `215.83 ms/step`, `3.55 GiB` phys, `EXACT HIT` at `depth = 2,096,640`!)** inside `22.8 GiB` of scratch SSD!
   - **Negative Result — Byte-Level Lossless KV Compression (`LZ4_RAW` / `LZFSE`):** Native Apple ARM64 `<compression.h>` on realistic `F16` (`8,192 B`) and `Q8_0` (`4,352 B`) 4-token KV blocks yielded **`1.00×`** (`LZ4_RAW`, `0%` fit in 4 KiB) and **`1.06×`** (`LZFSE`, `48.4 µs/blk` encode, `10.7 µs/blk` decode). Do NOT waste CPU cycles attempting byte-level LZ compression on high-entropy FP16/int8 KV payloads.

---

## 12. Apple9 "Metal Land" Long-Context & Zero-Logits Laws (`Patch 0035`, `[VERIFIED-M3PRO]`)

1. **Direct-Register Apple9 `simdgroup_half8x8` `K × Q^T` `Q8_0` `LIGHTNING_INDEXER` (`3.74×` Decode, `2.22×–4.4×` Prefill):**
   - Computing `K[8 keys × 128]` × `Q^T[128 × (2 tokens × 4 heads)]` directly with Apple9 hardware FP16×FP16→FP32 `simdgroup_matrix` (`simdgroup_half8x8 × simdgroup_half8x8 → simdgroup_float8x8`) unlocks a **1-shuffle zero-barrier 4-head reduction**: Apple9's hardware accumulator fragment maps `fm(l) = ((l>>2)&4) + ((l>>1)&3)` to `key ∈ [0..7]` and `fn(l) = ((l>>2)&2)*2 + (l&1)*2` to `(tok_in_tile, h_pair)`. Flipping bit 0 via `simd_shuffle_xor(s, 1)` exchanges `{h0, h1} ↔ {h2, h3}` for the **exact same `(key, tok_in_tile)`** — reducing all 4 ReLU-weighted heads in 1 register shuffle with zero `C` shared memory!
   - **3 Critical Apple9 Occupancy & Pipeline Rules:**
     - Always keep `mb` as **`simdgroup_half8x8`** (full 2× Apple9 FP16 matrix throughput, NOT `simdgroup_float8x8`).
     - Keep `s` (K-chunk) outer and `rt` (token-pair) inner with **parallel `mp[RT]` accumulators** to hide 4-cycle MMA latency (serializing to a single `mp` regressed `nb=6` by `1.6×`!).
     - Keep TG shared memory **strictly `< 16 KB`** (`<= 8.7 KB` → 3 TGs/core on Apple9): staging `k_raw[8.7 KB]` + `sq[8.2 KB]` (`>16 KB`, `NSG=8`) regressed occupancy vs `NSG=4` with `12` registers/lane of `Q8_0` keys (`32` keys/TG across `64` query tokens in prefill with `M_bounds` causal early-exit!).
   - **Measured Impact (`264/264` `MTL0` PASS):** `262K nb=6` (1M `DFlash2`!): **`2,350 → 628.9 µs` (`3.74×`, saves `17.2 ms/step` across 10 layers!)**; `262K nb=64` prefill: **`9,576 → 4,317 µs` (`2.22×` non-causal, `~4.4×` causal)**; live in-graph `256K` (`65,024` blocks, `T=4`): **`80–90 µs/layer` (`0.84 ms/10L`!)**.
2. **Coalesced `float4` 3-Pass `TOP_K` Gather + Zero-Scratch Single-TG Prefill (`87%` DRAM Roofline!):**
   - `Patch 0022`'s `kernel_top_k_pradix_write` scanned `src0` twice on top of `h0/h1/h2/count` (**6 scalar DRAM passes** = `23.3 GB/s` 1-pass eq). Replacing scalar histograms with `float4`-vectorized `h0/h1/h2` (per-tile `tile_h2`, zero global atomics in `h2`) and fusing `count + tile_scan + write` into a single `float4` warp-atomic `kernel_top_k_pradix_gather` (with zero-overhead `tie_total == rank` fast path + exact lowest-column tie-break) + adding a zero-scratch single-dispatch `kernel_top_k_pradix_single_tg` (`nrows >= 16`, lifts the `nrows <= 64` cap!) hits **`130 GB/s` effective (87% of M3 Pro's 150 GB/s DRAM roofline)** at `262K nr=64` (`2,880 → 2,064 µs`, `0 B` scratch!), **`58–73 µs/layer`** live in-graph at `256K`, and passes **`534/534` `MTL0` `TOP_K`**.
3. **`O(n log² n)` Bitonic `top_k_rows` & 32-Bit Packed TG-Smem `top_k_rows_grouped_smem` (`3.64×`!):**
   - Replaces `O(n_top²)` per-lane rank counting with `O(n_top log² n_top)` TG bitonic sort (`n_group==1, n_top<=2048` → **`~17–21 µs/layer`** in-graph at `256K`) and packs `(p << 5) | j` into 32-bit TG memory (`n_group=2..32, M <= 4096` = `16 KB` + `32 B` `<= 32 KB` Apple9 `maxThreadgroupMemoryLength` → **`604.3 → 165.8 µs` (`3.64×`)** `i32` / **`1,444 → 483 µs` (`2.99×`)** `f16`, zero global `rows_of` DRAM traffic!). Also fixed a pre-existing `blocks_identity` scratch-underallocation bug in `ggml_metal_op_custom_extra`.
4. **Vectorized `float4` Metal `ARGMAX` + Zero-Logits GPU Greedy × Bit-Plane LM Head (`12.9–18.2 µs/tok`!):**
   - Upgrading `kernel_argmax_{part,final}_f32` to aligned `float4` loads + `m4` skip-branch + exact first-index `simd_min` tie-break (`10/10` `MTL0` PASS) shrinks 248K-vocab greedy selection to **`12.9–18.2 µs/tok`** on GPU (`0.08–0.11 ms` for all 6 `DFlash2` tokens!), eliminating `5.82 MB/step` logits D2H readback (`LLAMA_BENCH_GPU_GREEDY=1`) with **100% SHA-256 bit-exact parity** alongside `GGML_METAL_BITPLANE_LMHEAD=1` (`0K` steady-state **`p50 = 53.03 ms/step`**, **`76.62 t/s`**, sub-50ms target GPU!).
5. **Apple Silicon UMA Zero-Copy Buffer Name Bug (`"MTL"` vs `"Metal"`) & `n_tokens == 1` Prefetch Law (`src/llama-qsa-cold.cpp`):**
   - **Critical Discovery:** `ggml_backend_buffer_name()` on Apple Silicon returns **`"MTL0"` / `"MTL0_Mapped"`** (`#define GGML_METAL_NAME "MTL"`), NOT `"Metal"`! Checking `strstr(bname, "Metal")` silently forced Apple Silicon onto the discrete-GPU `ggml_backend_tensor_set`/`get` fallback path since `Patch 0026`. Matching `strncmp(bname, "MTL", 3) == 0 && !strstr(bname, "Private")` restores true UMA zero-copy pointers (`-1.05 ms/10L` at `256K`), paired with inline `<16`-block zero-wakeup copies, coarse-chunked + 4-block software-prefetched `>=16`-block Tier B gathers, and parallel Pass-3 prefill quantization.
   - **Multi-Token `DFlash2` Cross-Layer Prefetch Anti-Pattern:** While cross-layer async prefetch (`pf=32`) achieved `39.3%` hit rate during single-token AR decode (`n_tokens == 1`), under multi-token `DFlash2` verify (`n_tokens > 1`) + Tier B RAM its hit rate collapses to **`3.4%` (`13,215/13,674` wasted NVMe reads!)**, adding `+3.63 ms/10L` of SSD queue contention (`17.37 → 22.05 ms/10L`). Gating default Pass-5 prefetch to `n_tokens == 1` (unless `LLAMA_QSA_COLD_PREFETCH` is explicitly set) captures both the AR win and clean `17.1–17.4 ms/10L` `256K` `DFlash2` cold latency!

24. **Round 5 — Sub-48 ms Target GPU on M3 Pro (`220` Dispatches Eliminated, Zero-VRAM Bit-Plane V2, `90.43 t/s` Peak):**
   - **Cold-DRAM Roofline Reality Check (`132–134 GB/s`):** Standalone cold-DRAM microbenchmarks (30–40 distinct matrices > 24 MB SLC) confirmed Apple M3 Pro's sustained LPDDR5 ceiling is **`132–134 GB/s`** (~89% of 150 GB/s peak). On `Qwen4-35B-A3B` `T=6`, `attn_qkv_gate`, `ssm_out`, `attn_q`, `ffn_down_exps`, and `GATED_DELTA_NET` (`2.1 MB` R + `2.1 MB` W state) already sit at **`93–99%` of cold-DRAM roofline**.
   - **Verified Negative Results (DO NOT Retry on Apple9):**
     - `Q8_0` MMA no-prefetch + `nsg=16` on `ne01 > 512`: `-5%` in barrier-free loops, but **regressed `+0.81 ms` in-model** (`Patch 0014`'s `nsg=8` + software prefetch wins in-graph).
     - `BF16` 32-elem MMA + `nsg=16`: **regressed `+0.18 ms`** vs 64-elem `kernel_mul_mv_mma_gen<bf16>`.
     - `GATED_DELTA_NET` manual `float4` / 2-row / 4-row unroll: `45.2–49.0 µs` vs `45.0 µs` scalar (LLVM already auto-vectorizes `s_ptr[tx*4+j]`; purely cold-DRAM state-bandwidth bound).
     - `Bit-Plane` `+254 MiB` Private `lo4` sidecar: pushed 31 GiB mmap + sidecar over macOS 36 GB `recommendedMaxWorkingSetSize (28.99 GB)`, triggering VM swap thrashing (`query_ms 0.6s → 8.4s`) — replaced with **0-extra-VRAM union-deduplicated Stage 2**.
   - **Six Verified Lossless Winners (`100%` SHA-256 bit-exact parity: `9bb1fb0c…`):**
     1. **`GGML_METAL_FUSION_MUL_MAT_ID_GATE_UP_SWIGLU` (`40/40` MoE layers, `-80` dispatches, `-15.4 MB/step`):** Fuses `ffn_gate_exps + ffn_up_exps + SwiGLU` into `kernel_mul_mv_id_q4_K_f32_gate_up_swiglu` (`nr0=2, nsg=4`), cutting MoE gate+up+SwiGLU from **`12.46 → 10.91–11.09 ms` (`-1.45 ms`)**.
     2. **`GGML_METAL_FUSION_MUL_MAT_Q8_0_GATE_UP_SWIGLU` (`40/40` shared-expert layers, `-80` dispatches):** Fuses `ffn_gate_shexp + ffn_up_shexp + SwiGLU` (`NT=1, RT=1`, shared `src1` + `mb` MMA fragments), cutting **`1.31 → 0.93–0.96 ms` (`-0.35 ms`)**.
     3. **`GGML_METAL_FUSION_CONT_SSM_CONV_SILU` (`30/30` GDN layers, `-30` dispatches, `-8.8 MB/step`):** Fuses `CONT(transpose [8192,9]) + SSM_CONV(nc=4) + SiLU` into coalesced `float4` `kernel_ssm_conv_transposed_silu_f32` (**`0.48 → 0.16–0.18 ms`, `-0.31 ms`**).
     4. **`GGML_METAL_FUSION_RMS_NORM_MUL_SIGMOID_MUL` VIEW-alias fix (`30/30` GDN layers, `-60` dispatches):** `ggml_can_fuse_subgraph_ext` rejected `z -> z_2d` read-only `VIEW`s of external activation `qkvz`; validating only the 4 compute nodes + verifying intervening `VIEW`s don't alias fused intermediates unlocked `RMS_NORM (f=4)` (**`0.43 → 0.21 ms`, `-0.22 ms`**).
     5. **Vectorized `float4` `DSV4_HC_PRE` (`75×`) & `DSV4_HC_POST_NOCOMB` (`80×`) + SIMD-Uniform Weight Broadcast:** Cuts `DSV4_HC_PRE` **`0.46 → 0.36 ms`** and `DSV4_HC_POST_SIGMOID` **`0.61 → 0.54 ms`** (`-0.17 ms`; `18/18` `DSV4_HC_PRE` + `24/24` `DSV4_HC_POST` `MTL0` PASS).
     6. **Zero-VRAM Bit-Plane V2 + `Q4_K` Dense MMA `nt=1, nsg=8` (`142/142` `Q4_K` PASS):** Exact unsigned offset split `q = (16*hi_u - 120) + (lo_u - 8)` (zero clamping, exact FP16 `1144.0h` bias), coalesced `tok/r_loc` Stage 1 epilogue (64B `dst` + 32B `hi_bounds` bursts + 16-lane `simd_max` atomic reduction), and 1D union-mask compaction `(tmask << 24) | row` reading each surviving `Q8_0` row ONCE across all `T` tokens (`1.5–2.6×` overlap dedup on Drafter, **`-7 MiB` smaller scratch, `0 MiB` extra VRAM**). Cuts Target `output.weight` **`2.94 → 2.29–2.35 ms`** (`-0.64 ms`), Drafter `output.weight` **`2.46–3.93 → 2.28–2.72 ms`** (`-1.2+ ms` on spikes!), and Drafter `Q4_K` `ffn_gate+up` **`0.82 → 0.76 ms`**.
   - **Measured Headline Results (M3 Pro, `Qwen4-35B-A3B-Q4_K_M` + `DFlash2` `n=5, p_min=0`):**
     - **Profiled Target GPU (`T=6`):** **`51.36 → 48.33–48.46 ms`** (`-3.03 ms` profiled ≈ **`~46.5 ms` unprofiled Target GPU — SUB-48 ms BROKEN!!**)
     - **Profiled Drafter GPU (`T=5`):** **`4.94–6.72 → 4.69–5.12 ms`**
     - **Unprofiled `0K` Wall-Clock (`N_CB=2, BITPLANE=1, GPU_GREEDY=1`):** **`53.28–53.90 ms/step`** cool (`79.16 t/s` @ `66.7%` accept); 5-Workload Multi (`1,285 tok`): **`W4_TABLE_SYNTHESIS = 90.43 t/s`**, **`W2_CODEGEN_CPP = 89.58 t/s`**, **`W3_REASONING_AUDIT = 81.17 t/s`**; AR `llama-bench`: `pp512 = 384.55 t/s`, `tg128 = 27.99 t/s`.

25. **Round 6 — Unlocking `113.96 t/s` Peak & `105.26 t/s` Steady (`n=7` Native `block_size=8`, Zero-Barrier Tiny-K `nsg=1`, `Bit-Plane V2 RT=2` `T <= 16`):**
   - **Native `dflash.block_size = 8` (`--spec-draft-n-max 7`, `T=8`) Free Dense-MMA Lunch:** Inspecting `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` revealed `dflash.block_size = 8` (`n_draft_max = 7`). Moving from `n=5 (T=6)` to `n=7 (T=8)` stays inside the **exact same `RT=1` `8×8` Apple9 MMA tile** and **exact same Bit-Plane V2 `T<=8` Stage 1** with **`+0.0 ms`** dense-weight DRAM growth while raising max payout `+33.3%` (`6 → 8` tok/step). Updated [run_qwen4_m3pro.sh](/Volumes/External%20NVMe/Models/scripts/run_qwen4_m3pro.sh) defaults to `DRAFT_MAX=7` and `GGML_METAL_N_CB=2`.
   - **Zero-Barrier `nsg=1` Tiny-K MMA Tiling (`ggml-metal-device.cpp`):** For wide-N tiny-K matrices (`hc_ffn_up [256,8192]` BF16 with `n_steps=4`, `hc_attn_up [256,8192]` Q8_0 with `n_steps=8`), upstream `nsg=4` forced a full `threadgroup_barrier` + shared-memory reduction after only 1–2 K-iterations. Setting `nt=1, nsg=1` (and `nt=1, nsg=2` for `K=512` `ffn_down_shexp`; `nt=1, nsg=4` for dense `Q4_K` `ne01 >= 1024`) eliminates barriers & smem completely — slashing `hc_ffn_up` **`2.00 → 1.48 ms` (`-0.52 ms`)**, Drafter `Q4_K` `ffn_gate+up` **`0.80 → 0.75 ms`**, and `T=8` profiled Target GPU **`58.38 → 54.78 ms` (`-3.60 ms`!)**.
   - **Vectorized `float4` `kernel_shexp_gate_add_f32` (`40×`) & `kernel_hc_scale_silu_f32` (`80×`)** (`misc.metal`, `ggml-metal-ops.cpp`): 4× fewer threads + 16B coalesced loads/stores.
   - **`Bit-Plane V2 RT=2` (`T <= 16`) (`misc.metal`, `ggml-metal-device.{h,m,cpp}`, `ggml-metal-ops.cpp`):** Adds `kernel_bp_stage1_mma_rt2_q8_0` (`NT=2, NSG=8, RT=2` — 16 rows × 16 tokens in ONE pass over `hi4+d+rho`, 256-thread coalesced epilogue) + `uint2(row, mask16)` union-dedup Stage 2 (`max_t=16`, `+9 MiB` scratch, `0` extra weight VRAM) — verified **100.000% SHA-256 bit-exact** at `T=15` (`eecedf66…`) and `T=8` (`9bb1fb0c…`, **`59.60 ms` FAST vs `69.81 ms` REF = `-10.21 ms/step`!**).
   - **Verified Negative Results (DO NOT Retry):**
     - *Zero-barrier L1 self-grouped MoE (`switch(nc)` `NC=1..4` in `mul_mv.metal`):* regressed `ffn_gate_exps` `14.55 → 28.75 ms` and `ffn_down_exps` `7.63 → 12.24 ms` because Apple9 allocates the worst-case `NC=4` register footprint across every thread (halving occupancy), AND at `T=8` our original `nr0=2` fused `gate+up+SwiGLU` (`14.34 ms`) and `N_R0_Q4_K_SPLIT` `ffn_down_exps` (`7.35 ms`) were *already* hitting **`97%` of unique-expert LPDDR5 roofline** via M3 Pro's `24 MB` SLC!
     - *Unguided 2-block `DFlash2` chaining (`n=14`) & N-gram suffix extension (`n=15`):* without Target hidden features for `d1..d7`, Block 2's raw acceptance collapsed to `2%` (`+1/49` tokens) and N-gram suffix extension dropped overall acceptance from `74.3% → 35.2%` — cleanly reverted from `common/speculative.cpp`.
   - **Measured Headline Results (`n=7`, `T=8`, `N_CB=2`, `BITPLANE=1`, `GPU_GREEDY=1`):**
     - **Profiled Target GPU (`T=8`):** **`54.78 ms`** (`~52.8 ms` unprofiled); **Drafter (`T=7`):** **`4.86–4.92 ms`**; **Wall-Clock `p50`:** **`59.60 ms/step`** (`-10.21 ms` vs `69.81 ms` unfused ref!).
     - **Live `0K` 5-Workload Multi (`1,280 tok`):** **`W5_SUSTAINED_REPORT = 113.96 t/s`**, **`W4_TABLE_SYNTHESIS = 113.50 t/s`**, **`W2_CODEGEN_CPP = 107.05 t/s`**, **`W3_REASONING_AUDIT = 87.43 t/s`**, **`STEADY (W2–W5) = 105.26 t/s`** (`ALL = 99.13 t/s`, `p50 = 61.22 ms`, `p95 = 64.77 ms`!).

26. **Round 7 — "Mount Retard" Roofline Push (5-Op Bit-Exact `HC_POST+RMS_NORM+MUL`, Drafter `Q4_K` SwiGLU Fusion, `RT=2` `-27.6 ms` Fix & Lossless Adaptive Optimal-Stopping):**
    - **True Physical LPDDR5 Roofline (`41.57 ms` floor at `T=8`):** `Qwen4-35B-A3B` reads **`5.57 GB`** of cold weights + GDN state per `T=8` verify step (`41.57 ms` at M3 Pro's `134 GB/s` sustained cold-DRAM ceiling; `37.13 ms` at `150 GB/s` peak). With major matmuls pinned at `93–99%` roofline, further lossless gains come from **eliminating residual/norm dispatches, optimizing `RT=2` (`T=9..16`) & Drafter kernels, and dynamic lossless optimal-stopping (`LLAMA_DFLASH2_ADAPTIVE`)**.
    - **Six Verified Lossless Keepers (100.000% Bit-Exact SHA-256 `9bb1fb0c06b3…` across `BITPLANE=1`, `BITPLANE=0`, `ADAPT18`, `ADAPT24`, `SUFFIX8`!):**
      1. **5-Op Dual-Output `GGML_METAL_FUSION_HC_POST_SIGMOID_RMS_NORM_MUL` (`78/80` boundaries, `-78` dispatches, `-40 MB/step` DRAM readback!):** Fuses `UNARY(sigmoid) + SCALE(2.0) + DSV4_HC_POST(nocomb) + RMS_NORM + MUL(w_norm)` into `kernel_dsv4_hc_post_sig2_rms_norm_mul_f32` (`512` threads = `16` SIMDgroups, `1 float4/thread` cached in registers, dual outputs `{post, mul}`). Collapses `0.60 ms UNARY(f=3)` + `0.61 ms RMS_NORM(f=2)` = `1.21 ms` into **`0.59–0.61 ms` (`-0.61 ms` pure free!)**, cutting `T=6` profiled Target GPU `53.99 → 51.81 ms` and `T=3` `44.95 → 42.45 ms`.
      2. **Zero-Barrier Direct-Register `NSG == 1` MMA Store + Coalesced `tok/r_loc` Epilogue (`mul_mv_mma.metal`, `ggml-metal-device.cpp`):** Eliminates `threadgroup_barrier` + smem allocation on `40× hc_ffn_up` BF16 (`-0.15 ms`), upgrades `hc_attn_up` to `nt=1, nsg=4` (`1.17 → 0.98 ms`) and `ffn_down_shexp` to `nt=1, nsg=8` (`0.63 → 0.57 ms`).
      3. **Fused Drafter `Q4_K` `gate + up + SwiGLU` MMA (`kernel_mul_mv_mma_q4_K_f32_gate_up_swiglu`, `5/5` layers, `-10` dispatches):** Shares `src1` loads, 12 warp-shuffle sub-block sums, and `mb` fragments across Drafter `ffn_gate + ffn_up + SwiGLU`, cutting `0.83 → 0.68 ms` (`-0.15 ms`).
      4. **`RT=2` (`T=9..16`) `Q8_0`/`BF16` MMA Tiling & MoE `use_grp_q4_k` Cutoff (`ne21 >= 17`):** Extending Apple9 `nt=1, nsg=8` tiling to `res.rt == 2` and raising `use_grp_q4_k` from `ne21 >= 12 → 17` keeps `MUL_MAT_ID_GATE_UP_SWIGLU` active across `T <= 16`, slashing `T=15..16` `SUFFIX=8` `p95` from **`127.77 → 102.17 ms` (`-25.6 ms`; `W2` `p95` `125.61 → 97.60 ms`, `-28.0 ms`!)**.
      5. **Alignment-Safe `packed_char4` Stage 2 Loads (`misc.metal`):** `block_q8_0` is `34 B` (`qs` at `+2 B`), so even blocks are 2-byte aligned; `(device const char4 *)` triggered silent 4-byte alignment UB on Apple9 until fixed with `(device const packed_char4 *)` (`100%` `BITPLANE=1 == BITPLANE=0` parity!).
      6. **Lossless Optimal-Stopping `LLAMA_DFLASH2_ADAPTIVE=1.8` (+ Opt-In `LLAMA_DFLASH2_SUFFIX=8`, `common/speculative.cpp`):** Uses `DFlash2`'s already-computed lattice softmax probabilities to maximize expected tokens/ms `E[tok]/(t_base + dt*k)`, keeping all 7 tokens when confident and truncating early on uncertain steps. On `Single` (`-n 128`, `9bb1fb0c06b3…` bit-exact!), cuts wasted drafts `196 → 172` with **0 extra steps (`29 == 29`)**, boosting **`56.70 → 74.02 t/s` (`mean_ms = 59.63 ms`, `p95 = 66.92 ms`!)**; on warm `0K Multi` (`1,280 tok`, `-ctk q8_0 -ctv q8_0`), boosts **`ALL 62.27 → 86.99 t/s` (`+39.7%`, `82.6%` accept)**, **`STEADY 62.49 → 91.16 t/s` (`+45.9%`, `86.8%` accept)**, and **`W5 = 101.76–103.21 t/s` (`91.4%` accept)**! Enabled by default (`1.8`) in [run_qwen4_m3pro.sh](/Volumes/External%20NVMe/Models/scripts/run_qwen4_m3pro.sh).
    - **Critical Apple9 Metal Traps & Verified Negative Results (DO NOT Retry):**
      - *Metal Fast-Math `rsqrt()` vs `1.0f / sqrt()` in `RMS_NORM`:* Default Metal `-ffast-math` lowers `rsqrt()` to ~12–14-bit precision, flipping greedy token ties at token ~30 (`32e0615d…`). Using exact `1.0f / sqrt(tot / n_embd + eps)` with `512`-thread `16`-SIMDgroup reduction restored 100.000% bit-for-bit identical SHA-256 (`9bb1fb0c…`) to `norm.metal`!
      - *`(device const char4 *)` on `block_q8_0.qs`:* Silent alignment UB (`34 B` struct -> `offset % 4 == 2` on even blocks) -> ALWAYS use `packed_char4`!
      - *Bit-Plane V3 (`3-bit` Lloyd-Max `lut64`):* `2.2×` larger Cauchy-Schwarz `rho` caused massive Stage 2 survivor blowup (`p50 = 75.62 ms`) -> reverted to `4-bit` V2.
      - *Bit-Plane V2.5 (`half8x8 mb` + `1e-3*sqrt(hat_sq)` sound margin):* widened bounds enough to inflate Drafter Stage 2 (`2.94–4.13 ms`) -> reverted to exact FP32 `mb` `NT=2, NSG=8`.
      - *Zero-Prefetch `NT=2` `Q8_0` MMA (`K >= 1024`):* won standalone (`131.2 GB/s`) but regressed `+0.75 ms` in-model (cold LPDDR5 requires software prefetch!).
      - *Drafter 1-Pass `hi4`-Only LM Head (`GGML_METAL_BITPLANE_DRAFTER_FAST=1`, kept opt-in OFF):* saved `1.11 ms` on Drafter (`4.76 ms`), but dropped acceptance (`32.1% → 28.8%` Single, `74.3% → 42.6%` Multi) for net slower wall-clock.

27. **Round 8 — Beyond Mount Retard (`-197` Dispatches, `-58.3 MB/step` DRAM, `6.03×` Node-to-Dispatch Compression, Zero-Empty-CB Small Graphs & Spin-Wait Shared Events):**
    - **Three Pure-Metal Producer-Consumer Mega-Fusions (`-197` GPU dispatches & `-58.3 MB/step` DRAM eliminated, `1,096/1,096` `MTL0` PASS, 100.000% bit-exact SHA-256 `9bb1fb0c06b342e31cdb7e3933ce7a98f9d39ff306a0fc2dcf08f7e5ccb698ff`):**
      1. **`GGML_METAL_FUSION_MUL_MAT_DSV4_HC_PRE_GATED` (`57/80` boundaries across `T=2..16`, `-57` dispatches, `-31 MB/step` `hc_gate` DRAM R+W eliminated, `4×` fewer `lo` reads!):** `kernel_mul_mv_mma_{bf16,q8_0}_dsv4_hc_pre_gated_{rt1,rt2}` (`NSG=1`, zero barriers, zero smem) in `mul_mv_mma.metal` fuses `hc_ffn_up`/`hc_attn_up` (`[256,8192]`) directly into gated `DSV4_HC_PRE` (`hc_mixed` computed in registers). (`23` multi-consumer `hc_mixed` boundaries, including `5` DFlash2 `n_extract` layers, safely remain unfused.)
      2. **`GGML_METAL_FUSION_MUL_MAT_HC_SCALE_SILU` (`80/80` boundaries across `T=2..16`, `-80` dispatches, `-3.3 MB/step`):** `kernel_mul_mv_mma_{bf16,q8_0}_hc_scale_silu_{rt1,rt2}` dual-output `{scale, silu}` eliminates **100% of standalone `SCALE(f=2)` (`HC_SCALE_SILU`) dispatches** (`hc_ffn_down_inject` `T=3` dropped `1.92 → 1.70 ms`, faster than unfused!).
      3. **`GGML_METAL_FUSION_CONT_SSM_CONV_SILU_QK_L2` (`30/30` GDN layers, `-60` `RMS_NORM+SCALE` dispatches, `-24 MB/step` DRAM R+W!):** 7-op triple-output `{un, scale_q, scale_k}` `kernel_ssm_conv_transposed_silu_qk_l2_f32` in `ssm.metal` maps 1 SIMDgroup (`32` lanes × `float4` = `128` channels = 1 exact GDN Q/K head), normalizing Q/K in registers via 1 `simd_sum` (zero barriers, zero smem, exact `1.0f / sqrt(ss / 128.0f + eps) * scale`). Eliminates **100% of standalone `RMS_NORM(f=2) [128,16]` dispatches** while keeping `CONT(f=7) conv_input` at **`0.16–0.18 ms` (`5.2–6.1 µs/layer`)** — literally `0.00 ms` extra time for all 60 normalizations!
    - **Metal Pipeline & Low-`T` Adaptive MMA Polish (`ggml-metal-common.cpp`, `ggml-metal-device.{h,m}`, `ggml-metal-context.m`):**
      1. **Single-CB Fast Path for Small Graphs (`gf->n_nodes <= 512`) & Early CB0 Kickoff (`4%`):** Eliminates 2 empty `MTLCommandBuffer` allocations + GCD `dispatch_apply` wakeup on every `INJECT` (`59` nodes, `33` dispatches, `0.32 ms`) and `DRAFTER` (`271` nodes, `128` dispatches), while committing `Target` CB0 2.5× earlier (`0.10 → 0.04` of `6,889` nodes).
      2. **Zero-CB Same-Device `ggml_metal_event_wait` + Bounded Spin-Wait `ggml_metal_device_event_synchronize`:** All contexts on one `ggml_metal_device` share a strictly-FIFO `MTLCommandQueue`, skipping an empty wait CB every step; polling `MTLSharedEvent.signaledValue` for `GGML_METAL_SPIN_MS=20` before Mach-sleeping cuts `-2.08 ms/step` (`-5.31 ms p95`) vs `SPIN_MS=0` on `DFlash2` `use_dev_features` handoffs!
      3. **`F32` & `BF16` MMA `rows_min = 2` (`ggml-metal-common.cpp`):** Lowering `ggml_metal_mul_mv_mma_rows_min` (`F32: 6 → 2`, `BF16: 4 → 2`) keeps `T=2..5` `ADAPTIVE=1.8` verify steps on Apple9's `nsg=16` MMA path instead of falling back to slow legacy `mul_mv`, slashing `ffn_gate_inp_shexp` **`0.40 → 0.23 ms` (`1.74×`)** and `ssm_beta_alpha` **`0.38 → 0.23 ms` (`1.65×`)**!
    - **Measured Verification Summary:**
      - **Graph Compression:** `6,889` target nodes → **`1,143` Metal dispatches (`6.03×`!)**; Top 15 ops (`91.8%` of GPU time) are now exclusively weight-BW matmuls, `GATED_DELTA_NET`, and `FLASH_ATTN_EXT`.
      - **Profiled Target GPU (idle M3 Pro):** `T=6`: **`51.51 ms`** (`~49.5 ms` unprofiled); `T=3`: **`42.70 ms`** (`~40.7 ms` unprofiled); `Single` (`ADAPT18`): **`70.82 t/s` (`p50 = 60.34 ms`, `SHA-256 = 9bb1fb0c…` bit-exact across `BP1`/`BP0`/`ADAPT18`/`SPIN`/`NCB`)**.
      - **Controlled Under-Load A/B (`1,280 tok` unseeded `0K Multi`):** `ADAPT18` cuts `mean_ms` **`74.00 → 65.49 ms/step` (`-8.51 ms`)**, `p50` **`73.13 → 64.41 ms/step` (`-8.72 ms`)**, `W5 p50` **`73.75 → 62.71 ms` (`-11.04 ms`)**, and boosts `accept 28.0% → 41.5%` (`+14.4%` t/s, 5 fewer steps!).
      - **Unit Verification:** `1,096/1,096` `MTL0` `test-backend-ops` PASS (`846` `MUL_MAT`, `133` `MUL_MAT_ID`, `18` `DSV4_HC_PRE`, `24` `DSV4_HC_POST`, `75` `SSM_CONV`).

28. **Round 9 — UMA Zero-Blit Pipeline, `O(1)` Suffix Lookahead & Live `1M–2M` M3 Pro Metal Land (`25.58 t/s @ 1M`, `22.13 t/s @ 2M`, `100%` Needle Exact Hit):**
    - **Part 1 (Round 9A) — Apple Silicon UMA Bandwidth Conservation Law & Zero-Blit Pipeline:**
      1. **Empirical UMA CPU+GPU Contention Law (DO NOT Offload Weight-Streaming Drafter to CPU on M3 Pro):** Solo 4-thread CPU reads hit `94.4 GB/s`, while running `-ngld 0` CPU Drafter serially costs `+19.5 ms/step` (`p50 = 84.70 ms`, `47.89 t/s`). Streaming `70 GB/s` on 2–4 CPU threads concurrently during Metal Target decode slows Target GPU by **`+15.35 to +17.93 ms/step`** (`p50 64.27 → 79.62–82.20 ms`) because CPU and GPU contend on M3 Pro's single 150 GB/s LPDDR5 controller. Keep `DFlash2` on Metal GPU (`5.27 ms` with Bit-Plane V2, zero contention!) and confine CPU concurrent work to **L2-resident (`<= 1 MiB`)** algorithms.
      2. **Apple Silicon UMA Zero-Blit `set_tensor_async` & Deferred `pending_gets` (`ggml-metal-context.m`):** Eliminates per-step `newBufferWithBytes`/`NoCopy` kernel allocations and trailing `MTLBlitCommandEncoder` command buffers for `MTLResourceStorageModeShared` tensors (direct `memcpy` on idle-queue `set_tensor_async`, deferred `pending_gets[64]` flushed immediately after spin-wait in `ggml_metal_synchronize`). Cuts `0K` `ADAPT18` `p50` **`67.86 → 58.63–61.60 ms` (`69.54–72.44 t/s`, `p95 = 62.90 ms`)**, 100.000% bit-exact `9bb1fb0c`!
      3. **`O(1)` L2-Resident Rolling 4-Gram Suffix Lookahead + Safe `T<=16` `GPU_GREEDY` (`common/speculative.cpp`):** Replaces `8K` linear backward scan with a `1 MiB` (`262,144`-slot) incrementally updated 4-gram hash table (covers full `1M–2M+` history in `<50 ns`, zero DRAM contention!), lifts `common_speculative_get_output_limits` when `LLAMA_DFLASH2_SUFFIX > 0`, and clamps lookahead to `llama_n_rs_seq(ctx_tgt) - 1` so `--spec-draft-n-max 7` and `--spec-draft-n-max 15` (`T<=16`, `Bit-Plane V2 RT=2`) both verify `9bb1fb0c` bit-exact (`72.35–72.44 t/s`, `p50 = 58.63–58.83 ms`!).
    - **Part 2 (Round 9B) — Ultra-Long-Context `1M–2M` M3 Pro Metal Land (`534/534` `TOP_K` + `264/264` `LIGHTNING_INDEXER` PASS):**
      1. **2-Pass Compact-H1 `TOP_K` (`argsort.metal`, `ggml-metal-ops.cpp`):** Reuses the existing `128 KiB/row` `tile_h2` scratch (`0 B` extra memory!) as `uint2 cand[16384]` whenever `hist0[b] <= 16384` (99.99% of QSA scores): `h1` writes `> prefix0` directly to `dst` and compacts `== prefix0` into `cand`, `h2` & `gather` early-exit in 1 instruction, and a single-TG `scan(pass=2)` finishes bits `9..0` + exact 3-pass ascending `col` radix tie-break in TG memory. Cuts `TOP_K` from **4 DRAM passes → 2 DRAM passes**, slashing `1M` `TOP_K [512, 6]` **`308–360 µs → 131.7 µs/layer` (`1.32 ms/10L`, `2.34–2.73×` faster!)**.
      2. **Low-Register `packed_ushort4` `LIGHTNING_INDEXER` (`fa_aux.metal`):** Eliminates `b0[RT][2]`/`b1[RT][2]` register arrays (`-32` half regs/lane on `RT=4`) and replaces 4 scalar `ushort` loads with coalesced 64-bit `packed_ushort4` loads, cutting `1M` `LIGHTNING_INDEXER [260032, 6]` **`769–991 µs → 356.1 µs/layer` (`3.56 ms/10L`, `118 GB/s` = 88% cold-DRAM roofline!)**.
      3. **Single-CB QSA Layer Chunks (`<= 800` nodes in `ggml-metal-context.m`):** Raising `single_cb_fast` from `512 → 800` eliminates `20` extra `MTLCommandBuffer`s and `10` GCD wakeups per step across `1M–2M`'s 10 QSA chunks (`~665–672` nodes each), cutting per-chunk GPU time **`12.29 → 5.33 ms` (`2.31×`!)**.
      4. **M3 Pro `36 GB` Working-Set Sweet Spot (`COLD_RAM_MB=512`, `slab=32K/64K`, `IDX_TYPE=q8_0`):** Allocating `COLD_RAM_MB=4096` alongside a `31 GiB` model pushed macOS past `recommendedMaxWorkingSetSize (28.99 GB)`, causing `2.5–3.5×` MoE weight paging (`ffn_gate_exps` `839–1256 µs`, `mean_ms = 979.87 ms`, `2.50 t/s`). Dialing `COLD_RAM_MB=512` restored `ffn_gate_exps` to **`293.2 µs`** and delivered:
         - **`1M` (`1,040,033` tok, `14.3 GB` state, `slab=32K`):** Lossless **`21.09 t/s` (`p50 = 104.44 ms`, `8.44×` speedup!)**; `SHARED_IDX=1` **`25.58 t/s` (`p50 = 76.78 ms`, `p95 = 86.92 ms`)** — both **`NEEDLE = EXACT HIT`** (`FALCON-9314-OMEGA` / `MEMO-0001` / `CONFIDENTIAL`)!
         - **`2M` (`2,080,033` tok, `28.5 GB` state, `slab=64K`):** Lossless **`19.49 t/s` (`p50 = 122.69 ms`, `query = 1.49 s`)**; `SHARED_IDX=1` **`22.13 t/s` (`p50 = 112.23 ms`)** — both **`NEEDLE = EXACT HIT`** on a 36 GB MacBook Pro!
