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
- **`--draft-max 7`:** Mandatory for `DFlash2` (`block_size = 8`; default `3` throws away half the block!).
- **Lazy PLE:** Leave `per_layer_token_embd.weight` (`10.73 GiB IQ4_NL`) on lazy CPU mmap (`LLAMA_LAZY_MODE_AUTO`, only `1,152 B/tok` touched) so GPU working set stays at **19.9 GiB** (cleanly under macOS's `28.3 GiB` `recommendedMaxWorkingSetSize`).
- **Bit-Plane Margin:** Use `GGML_METAL_BITPLANE_MARGIN=0.0` for provably 100% exact greedy decoding, and `6.0`–`8.0` for stochastic sampling / server workloads (exact logits for every token down to $e^{-6} = 0.25\%$ relative probability, still 1.7× faster!).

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
