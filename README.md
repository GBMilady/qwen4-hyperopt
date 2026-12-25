<p align="center">
  <img src="assets/banner.png" alt="Qwen4 Hyperopt — 7–8 Figure Context Windows on Modest Hardware (33.55M on 1x A100-80GB, 16.78M on 36 GB M3 Pro)" width="100%" />
</p>

# Qwen4 Hyperopt — Extreme-Context & Roofline-Saturated `llama.cpp` Fork

> **105 patch milestones (`115` exported `.patch` files + 1-step reconciled rollup over upstream `llama.cpp` `9c6a37d`, `+524` upstream commits) · Lean 4 formal exactness suite (`0 sorry`, 96 declarations, CI green) · Zero further weight quantization · Zero SSD wear · Verbatim primary logs in [`benchmarks/logs/`](benchmarks/logs/)**
>
> **Single `NVIDIA A100-SXM4-80GB` (2020):** `427.31 t/s` peak (`322.59 t/s` steady) @ `0K` · `283.84 t/s` peak @ `8.36M` `100% UNIQUE` real code · **`208.32 t/s` peak Shared / `110.29 t/s` peak `100%` Lossless at `33,551,947` tokens (`32×` native 1M context!)** · **`82.85 t/s` `31.1M`-gap Two-Hop Contradiction `CLEAN PASS`**
>
> **Apple M3 Pro Laptop (`36 GB` Unified · `150 GB/s`):** `90.06` / `105.57 t/s` `0K` (`B=10/12`, `3.5×+` stock) · `80.68 t/s` `-np 4` · `48.31 t/s` (`82.72` peak) @ `1M` · `21.32` / `26.75 t/s` @ `8.39M` (`8×`) · **WORLD-FIRST LIVE `16,777,249` TOKENS (`16×` NATIVE!!): `12.55 t/s` Lossless / `16.67–23.62 t/s` Shared (`EXACT HIT`, `0 B` SSD wear!)** · **5-Engine Apple Silicon Co-Execution (`G15S` GPU + `H15` ANE + `AMX GENLUT` Zoo + `jpeg0+1` + `MSR16`)**

This repository is the inference R&D workspace, reproducible patch overlay ([`patches/`](patches/)), primary verbatim A100 & M3 Pro log archive ([`benchmarks/logs/`](benchmarks/logs/)), cross-platform kernel & mechinterp playbooks ([`docs/architecture/`](docs/architecture/)), macOS production deployment kit ([`deploy/macos/`](deploy/macos/)), benchmarking/splicing suite ([`scripts/`](scripts/)), and quantitative keep/reject ledger ([`docs/experiments/EXPERIMENTS.md`](docs/experiments/EXPERIMENTS.md), `E001–E061`) for our **[`GBMilady/llama.cpp` (`m3pro-hyperopt`)](https://github.com/GBMilady/llama.cpp/tree/m3pro-hyperopt)** fork of `llama.cpp`, anchored on **`Qwen4-35B-A3B-Cyber-Q4_K_M` (`qwen4exp`) + lossless `DFlash2` speculative decoding**.

> **Promoted (`Patches 0103–0105` @ `9df01a9d0`) & Experimental (`exp/apple9-multiengine`):** `MSR16` cached `IOSurface` pool (`2.57×` faster `4K→1024×576` @ `423 FPS`), default-ON upscale `MSR_ASE_CORE` (`>=32 px` UI crops @ `3,104 FPS`, `29 → 0 LSB` ringing), `IosaColorManager` 3×128-bin HW ROI histogram (`818 FPS`, exact single-glyph detection) & direct `NV12`/`BGRA` entry point (`Patch 0105`); native `AMX_MATFP BF16→FP32` (`59.0×` vs CPU / `1.45–5.47×` vs Apple `Accelerate`, `1,881–1,889 GFLOPS` flat @ `0 W` GPU) & opt-in signed `AMX_MATINT Q4_0` (`2.26 TFLOPS` 6P / `+74%` IPC, `Patch 0104`); `AMX+SMMLA Q8_0` (`1.54 TFLOPS`), `AppleAVD` `<50%` RAM guard, `MSR16 '&RhA'` lossless pyramid & `F16` Dual-Pipe SwiGLU (`Patch 0103`) are all promoted onto `m3pro-hyperopt`; `S=4` `MTLSharedEvent ↔ IOSurfaceSharedEvent` ANE co-execution (`M4`) continues incubating on [`GBMilady/llama.cpp/tree/exp/apple9-multiengine`](https://github.com/GBMilady/llama.cpp/tree/exp/apple9-multiengine) ([`docs/architecture/apple9-multiengine-experimental.md`](docs/architecture/apple9-multiengine-experimental.md)).

---

## Headline Scoreboard (All Verified End-to-End, Zero Further Weight Quantization)

| Hardware | Context / Workload | Decode Speed (Steady / Peak) | Step Latency (`p50` / `p95`) | Memory Residency | Recall & Integrity Verification |
|---|---|---:|---:|---|---|
| **A100-SXM4-80GB** (`2.0 TB/s`) | **`0K` `DFlash2 n_max=7`** (`W1–W5`, `Patch 0060`) | **`322.59` / `427.31 t/s`** (`W4 419.1`) | **`12.65 ms`** / **`12.94 ms`** (`W5`) | `100%` HBM2e (`~88–92%` physical roofline) | Beats `394 t/s` roofline north star; `100%` `CUDA0` unit tests (`E045`) |
| **A100-SXM4-80GB** | **`4K` `DFlash2 n_max=7`** (`seed_4k`, `Patches 0058–0060`) | **`258.27–268.47` / `378.29 t/s`** | **`12.65–12.76 ms`** / **`13.08 ms`** (`W5`) | `100%` HBM2e (`-28.2%` vs `0045`!) | **`5/5 (100%)` `EXACT HIT`** (both linear `1×8` & opt-in `2×8` tree @ `16.67 ms`) |
| **A100-SXM4-80GB** | **`8.36M` `100% UNIQUE` Real Code** (`1,942` files, `0%` tiled!) | **`236.82` / `283.84 t/s`** Shared · **`169.46` / `236.43 t/s`** Lossless | **`19.26 ms`** (`N5 18.93`) / **`25.01 ms`** | `3.5M` HBM + `56.5 GiB` DDR4 (`0` NVMe!) | Prefilled **`5,469 t/s`**; **`84.3%`** GPU slab; verbatim recall across `8.31M` (`E038–E040`) |
| **A100-SXM4-80GB** | **`33.55M` (`33,551,947` = `32×` Native!!)** `Patch 0055+0058` | **`130.45` / `208.32 t/s`** Shared · **`88.76` / `110.29 t/s`** **`100%` Lossless** | **`22.60 ms`** (`p95 29.41`) / **`36.66 ms`** (`p95 46.68`) | `3.5M` HBM + RO `mmap` (`2.9G` RSS, **`0 B` SSD wear**) | **ZERO approx (`LI_HIER=off`)**, **`5/5 (100%)` `EXACT HIT`** both arms (`95.6%` slab!) |
| **A100-SXM4-80GB** | **Fable `31.1M`-Gap Two-Hop Contradiction** (`400K` vs `31.5M` in `33.55M`) | **`82.85 t/s`** (`+75.9%` vs `0044`, `100%` Lossless) | **`38.02 ms`** / **`48.03 ms`** | `3.5M` HBM + RO `mmap` (`89.0%` slab) | **`CLEAN PASS`:** `ROOK-2214-DELTA` + `HERON-0455-KILO` + `Dr. Imura`, `0` decoys/phantoms (`E043`) |
| **Apple M3 Pro** (`36 GB` · `150 GB/s`) | **`0K` `DFlash2` (`Patches 0001..0059`)** | **`82.59 t/s`** (`3.21×` vs `25.71` stock!) · **`80.68 t/s`** `-np 4` | `~55 ms/step` (`80–87%` graph reuse) | Full `248,320` vocab, `0` quant loss | `3/3` SHA-256 bit-exact greedy equivalence (`E040–E041`, `E044`) |
| **Apple M3 Pro** (`36 GB`) | **`1M` / `2M` / `4.19M` Tiered QSA + `DFlash2`** | **`48.31` (`82.7` pk)** @ `1M` · **`42.11`** @ `2M` · **`35.79 t/s`** @ `4.19M` | `p50 83.28 ms` @ `4.19M` (`4×` native!) | `64K` GPU slab + bounded RAM / `mmap` | **`5/5` HIT** @ `1M`, **`EXACT HIT`** @ `2M` & `4.19M` (`E039`, `E042`) |
| **Apple M3 Pro** (`36 GB`) | **LIVE `8.39M` (`8,388,641` = `8×` Native!) on a Laptop** | **`21.32 t/s`** Lossless · **`26.75 t/s`** Shared | **`181.72 ms`** / **`121.79 ms`** | `22.15 GiB` GPU total (`78.4×` reserve fix!) | **`EXACT HIT`**, `90.8%` graph reuse, `0 B` SSD wear (`E044`) |
| **Apple M3 Pro** (`36 GB`) | **LIVE `16.78M` (`16,777,249` = `16×` Native!!) on a Laptop** | **`12.55 t/s`** Lossless · **`16.67–23.62 t/s`** Shared | **`216.31 ms`** / **`121.88–139.82 ms`** | `25.01 GiB / 27.00 GiB` (`-8.01 GiB` ubatch fix!) | **`EXACT HIT`** both arms (`71.4%` slab), `0 B` SSD wear (`E046`) |

---

## Core Engineering Principles

1. **Roofline-First Discipline:** Every optimization starts with an exact GGUF byte-level audit ([`scripts/inspect_gguf.py`](scripts/inspect_gguf.py)) and hardware profiler receipts (`nsys --cuda-graph-trace=node` on CUDA; `GGML_METAL_PROFILE=1` hardware `GPUStartTime/GPUEndTime` on Apple Silicon).
2. **Zero Further Quantization:** Target weights (`Q4_K_M` MoE / `Q8_0` dense / `BF16` HC) and greedy output distributions stay intact. Every kernel change must pass `test-backend-ops` (`CUDA0` / `MTL0`) and greedy output parity.
3. **Brutal Honesty Over Cherry-Picking:** Every negative result, revert, tail latency (`p95`/`p99`), and cognitive failure mode is logged verbatim in [`docs/experiments/EXPERIMENTS.md`](docs/experiments/EXPERIMENTS.md).
4. **Clean Upstream Overlay:** Upstream `llama.cpp` (`9c6a37d`, `+524` commits caught up cleanly) stays clean; all `105` patch milestones (`115` exported `.patch` files + single 1-step reconciled rollup [`patches/rollup/qwen4-hyperopt-over-9c6a37dab.patch`](patches/rollup/qwen4-hyperopt-over-9c6a37dab.patch)) replay cleanly via [`scripts/apply_patches.sh`](scripts/apply_patches.sh) (macOS) or [`scripts/colab_a100_setup.sh`](scripts/colab_a100_setup.sh) (Linux/CUDA), backed by a `0 sorry` Lean 4 proof suite ([`formalization/HyperoptExactness.lean`](formalization/HyperoptExactness.lean)) verified in GitHub Actions CI. Verbatim primary A100 & M3 Pro logs backing `Patches 0027–0105` are committed directly under [`benchmarks/logs/`](benchmarks/logs/).

---

## Architecture — How 33.55M Context Runs at 110–208 t/s on One 2020 GPU

<p align="center">
  <img src="assets/architecture.png" alt="Tiered Neural-Index QSA + DFlash2 Inference Pipeline" width="100%" />
</p>

### The Five Technical Breakthroughs

1. **Tiered Neural-Index QSA + `8×` Compact Pooled `mem_idx` + Zero-Copy RO `mmap` (`Patches 0021–0025, 0035, 0037–0038`):**
   - Qwen4's Sparse Attention (QSA) attends to only `512` selected 4-token blocks (`2,048` KV rows) per layer per token. Keeping the **Lightning Indexer** in VRAM via an `8×` compacted contiguous pooled-only layout (`4,096`-row raw ring + `step=1` pooled keys) lets **33.55M tokens of indexer keys fit in `6–11.4 GiB` HBM2e**, while the cold KV payload lives in a read-only `mmap`'d state file (`2.9 GiB` RSS, `0 B` SSD wear) backed by a `3.5M`-token GPU CLOCK LRU slab (`91.6–95.6%` hit rate) and `QD=8` parallel page-faulting + pinned H2D scatter DMA (`1.84–3.35 ms/10L`).
   - On Apple Silicon (`36 GB` unified RAM), capping `init_full()`'s `compact_idx` reservation to the `4,096`-row raw ring slashed the per-slot Metal compute buffer **`78.4×` (`5,247.5 → 66.9 MiB`)**, unlocking live **`8.39M` (`8×` native!)** inference well below macOS's `27 GiB` `IOGPU` wired cliff (`Patch 0059`).

2. **Composed Exact Fused `LIGHTNING_INDEXER + TOP_K + EXPAND=12` (`Patches 0036, 0044, 0049, 0055, 0057`):**
   - Brute-force scoring `8.39M` pooled blocks for `8` tokens writes **`2.68 GB/step`** of raw float scores to HBM2e only to discard `99.994%` of them. Fusing an in-register dynamic lower-bound pruner directly into **`624 TOPS` Ampere `IMMA` (`m16n8k32`)** (`100%` lossless multi-token), **Marlin `LOP3` `FP16×2`** (shared), and **Apple9 `simdgroup_matrix`** (`Metal`) eliminates the score buffer completely while remaining **`100%` mathematically exact** (no approximate `LI_HIER` pruning needed!).
   - Composing that with **`10 µs` Bitonic Global-Hit Window Expansion (`GGML_CUDA_TOP_K_EXPAND=12`)** selects contiguous `48`-token sentence windows around top peaks — simultaneously **fixing semantic split-sentence retrieval AND slashing hostile-locality NVMe tail latency `39.7×` (`3,673 ms → 92.6 ms`)** because contiguous sentences produce contiguous DMA bursts.

3. **Exact 2-Stage Bit-Plane `Q8_0` LM Head (`248,320` Vocab · `Patches 0009, 0017, 0019, 0028, 0059`):**
   - Stage 1 reads **only the upper 4-bit nibble plane** (`2×` less DRAM traffic) and computes mathematically tight worst-case error bounds per row, pruning `>99.9%` of the `248,320`-row vocabulary; Stage 2 evaluates only the surviving candidates at full `Q8_0` precision.
   - **Result:** `687.7 → 235.6 µs` (**`2.92×`**, `1,407 GB/s` Stage 1) on A100 CUDA (`__dp4a`), and `4.55 → 2.56 ms` (**`1.78×`**, `212 GB/s` effective on a `150 GB/s` bus!) on M3 Pro Metal — **100.000% bit-exact greedy argmax**.

4. **Operation Bleed-Dry I–III — Saturating Ampere & Apple9 Silicon (`Patches 0045, 0047–0060`):**
   - **CUDA (`A100-80GB`):** `312 TFLOPS` `MMA_F16` sparse `kv_rows` FlashAttention (`2.5×`), fused `Q4_K`/`Q8_0` MoE `gate+up+SwiGLU → direct Q8_1`, 6-op fused `DSV4_HC_POST+RMS_NORM+MUL` (`78×/step`), single-CTA 16-col Ampere BF16 `m16n8k16` Split-K Tensor Cores, `2×`-occupancy `Q8_0` `mmq-few` + CTA Split-K, 1-CTA shared-memory 8-bit radix `TOP_K`, 4-slot intra-graph `Q8_1` activation cache, 16-slot `ctx_dft` inject CUDA Graphs, zero-sync pinned H2D ring, GPU-side `event_wait`, and zero-logits GPU greedy argmax (`24 B` vs `5.82 MB` D2H).
   - **Metal (`M3 Pro`):** Hardware `simdgroup_half8x8` `Q4_K` MMA, `N_R0=8` register-cached `ffn_down_exps` (`179+ GB/s` eff!), barrier-free `simd_ballot` expert-grouped MoE, `2×` TG-load / 24-register Apple9 MMA indexer, multi-slot `ADAPTIVE` graph cache (`80.6–87.3%` reuse), and dedicated `ka_queue` `useResource:` keep-alive.
   - **Upstream Multi-Seq `llama.cpp` Bug Fixes (`Patch 0060`):** Fixed `llama_memory_hybrid_idx::seq_cp` blindly staling `0..n_past` (which shattered CUDA Graphs & corrupted `compact_idx`'s raw ring), fixed `llama_memory_recurrent::seq_cp` failing to propagate `rs_idx` rollback offsets to copied sequences, and replaced `llama_kv_cache::seq_cp`'s `O(n_ctx)` full-table scan with `O(log N + k)` `seq_pos_get`.

5. **Cognitive Stress-Testing — Fable's Two-Hop Contradiction & The Confabulation Ladder (`E025, E027–E028, E035–E037, E043`):**
   - Single-point NIAH ("find `FALCON-9314-OMEGA`") passes trivially to `33.55M` tokens. To test *associative memory*, we built an `O(1)` `.state` splicer ([`scripts/splice_fable_eval.py`](scripts/splice_fable_eval.py)) planting **Fact A** (`ROOK-2214-DELTA`, authorized by `Dr. Imura`, Directive 7A) at **`400K`**, two near-miss **decoys** (`ROOK-2214-GAMMA` / `Dr. Sato` at `11M`, `HERON-0455-LIMA` at `22M`), and a **zero-lexical-overlap superseding Fact B** (`HERON-0455-KILO`, *"the Imura review"*) at **`31.5M`** inside **`33.55M`** context (**`31.1M`-token separation**).
   - **The Confabulation Ladder (Key Scientific Finding):** Across progressive fixes, retrieval failure didn't silently yield uncertainty — the generator *promoted* fabrication up the abstraction ladder:
     - Vanilla `TOP_K` → **`Fail-Recency`** (only cites `HERON-0455-KILO` from `31.5M`).
     - Stratified `TOP_K` without windowing → **`Fail-Confabulate` (Value)** — retrieves `"Directive 7A"` signpost, payload sits 8 tokens to the right, model fabricates `"BLUE-ORION-7741"` with total confidence!
     - Small window expansion → **`Fail-Confabulate` (Suffix/Schema)** — repeatedly invents **`-ALPHA`** (`ROOK-2214-ALPHA`, `HERON-0455-ALPHA`), exposing a detectable prior-leakage fingerprint!
     - Over-wide `EXPAND=16` (`64` tok) → **`Fail-Confabulate` (Attribution Bleed)** — drags `Dr. Sato` from `Decoy 1 @ 11M` onto Fact A!
     - **`EXPAND=12` (`48` tok) / Rank-Tiered `16:8:4` + `Patch 0055` Fused `LI+TOP_K`** → **`CLEAN PASS` at `82.85 t/s` (`p50=38.02 ms`, `p95=48.03 ms`)** — both `ROOK-2214-DELTA` & `HERON-0455-KILO` + `Dr. Imura` verbatim, **zero decoys, zero phantoms!**

---

## Complete Verified Benchmarks

### 1. `NVIDIA A100-SXM4-80GB` (`2.0 TB/s` HBM2e · `167 GiB` DDR4 · `Patches 0001..0060`)

<p align="center">
  <img src="assets/chart_a100_scaling.png" alt="A100-80GB Decode Throughput 0K to 33.55M" width="100%" />
</p>

| Profile (`Qwen4-35B-A3B-Cyber-Q4_K_M`, zero further quant) | Decode Speed (Steady / Peak) | `p50` (`p95`) | KV Residency (`0 B` SSD wear) | Verification & Experiment |
|---|---|---:|---|---|
| **`0K` Linear `DFlash2 n_max=7`** (`Patch 0060`) | **`322.59`** / **`427.31 t/s`** (`W4 419.1`, `W5 305.3`) | **`12.65 ms`** (`W5 p95 12.94`) | `100%` HBM2e | New all-time `0K` record (`E043`, `E045`) |
| **`4K` Linear `DFlash2 n_max=7`** (`Patches 0058–0060`) | **`258.27–268.47`** / **`378.29 t/s`** | **`12.65–12.76 ms`** (`W5 p95 13.08`) | `100%` HBM2e | **`5/5` HIT**, **`-4.97 ms` (`-28.2%`)** vs `0045` (`E043`, `E045`) |
| **`4K` Dual-Seq Tree `2×8=16`** (`LLAMA_DFLASH2_TREE=1`) | **`176.68`** / **`285.66 t/s`** (`W2 70.2%` accept) | **`16.96–17.17 ms`** (`W5 16.67`) | `100%` HBM2e (`2.0×` vs `33.87 ms`!) | **`5/5` HIT**, `1,202 == 1,202` tokens; proves breakeven law (`E045`) |
| **`2.10M` Native HBM2e** (`n_max=5` / `n_max=7`) | **`169.62` (`242.7` W4)** / **`186.14` (`213.8` W2)** | `18.04` / `20.21 ms` | `100%` HBM2e (zero offload!) | **`5/5` HIT** (`W3_STRICT`, `E025`) |
| **`8.36M` `100% UNIQUE` Real Code** (`1,942` files, `0%` tiled!) | **`236.82` (`283.84` pk)** Shared · **`169.46` (`236.4` pk)** Lossless | **`19.26`** (`N5 18.93`) / **`25.01 ms`** | `3.5M` HBM + `56.5G` DDR4 | Prefilled **`5,469 t/s`**, `84.3%` slab, verbatim recall (`E035–E040`) |
| **`12.58M` / `16.78M` / `20.97M` / `25.17M` (`12×–24×` Native)** | `104.5` / `76.8` / `77.8` / **`70.78` (`90.3` pk)** Shared | `30.8` / `34.1` / `37.9` / **`41.72 ms`** | `1.5–2M` HBM + `112–135G` DDR4 | **`5/5–10/10` HIT**, `89.0%` slab, `1.60 ms/10L` cold DMA (`E025`) |
| **`28.31M` (`27×` Native, `Patch 0037` `mmap`)** | **`56.43`** / **`69.93 t/s`** Shared | **`48.45 ms`** | `2M` HBM + RO `mmap` (`2.6G` RSS) | **`5/5` HIT**, `91.5%` slab, `3.4×` faster load (`E026`) |
| **`33.55M` (`33,551,947` = `32×` Native!!) `100%` EXACT** | **`130.45` (`208.32` W2 / `203.78` W4!)** Shared · **`88.76` (`110.29` W2!)** **`100%` Lossless** | **`22.60 ms`** (`W5 p95 29.41`) / **`36.66 ms`** (`p95 46.68`) | `3.5M` HBM + RO `mmap` (`2.9G` RSS + `138G` OS cache) | **ZERO approx**, **`5/5` HIT both arms**, **`95.6%`** lossless slab, `1.84 / 3.35 ms/10L` (`E040`, `E043`) |
| **`33.55M` Fable `31.1M`-Gap Two-Hop (`400K` vs `31.5M`)** | **`82.85 t/s`** (`100%` Lossless `IMMA` + `EXPAND=12`) | **`38.02 ms`** (`p95 48.03`) | `3.5M` HBM + RO `mmap` (`89.0%` slab) | **`CLEAN PASS`:** `ROOK-2214-DELTA` + `HERON-0455-KILO` + `Dr. Imura`, `0` decoys/phantoms (`E043`) |

### 2. `Apple M3 Pro` (`18`-Core Apple9 Metal 3 · `36 GB` Unified · `150 GB/s` · `Patches 0001..0061`)

<p align="center">
  <img src="assets/chart_m3pro_scaling.png" alt="Apple M3 Pro 36 GB Stock vs Hyperopt 0K to 16.78M" width="100%" />
</p>

| Profile (`Qwen4-35B-A3B-Cyber-Q4_K_M`, zero further quant) | Decode Speed | Speedup vs Stock (`25.71 t/s`) | Memory / Residency | Verification & Experiment |
|---|---:|---:|---|---|
| **Stock `llama.cpp` (`03ab4fa`)** | `25.71` (`bench`) / `26.30` (`cli`) | `1.00×` | `100%` Unified GPU | Canonical baseline (`E001`) |
| **Patched Metal AR + Exact Bit-Plane (`0001..0016`)** | **`30.34 t/s`** (`pp2048: 491.8`) | **`1.18×`** | `212 GB/s` eff LM head | `3/3` SHA-256 bit-identical (`E003`) |
| **Full Stack `0K` `DFlash2` (`Patches 0055–0059`)** | **`82.59 t/s`** peak · **`55.66 t/s`** 3-prompt mean · **`80.68 t/s`** `-np 4` | **`3.21×`** | Full `248,320` vocab, `80–87%` graph reuse | `3/3` SHA-256 bit-exact (`E040–E041`, `E044`) |
| **Live OpenAI Server + Vision (`mmproj-BF16`)** | **`78.49 t/s`** thinking / **`28.2 t/s`** VLM (`229.5` img) | **`3.05×`** | `/v1/chat/completions` + KV prefix cache | Live verified (`E011`) |
| **Live `1M` (`1,048,576`) Tiered QSA + `DFlash2` (`0053`)** | **`48.31 t/s`** heavy multi (**`82.72 t/s`** peak!) | **`1.88×–3.22×` faster than 0K stock at 1M!** | `64K` GPU slab + `340 MiB` compact `mem_idx` | **`5/5` HIT** (`E039`) |
| **Live `2M` & `4.19M` (`4×` Native!) YaRN `DFlash2` (`0053+0057`)** | **`42.11 t/s`** @ `2M` · **`35.79` (`55.9` shared)** @ `4.19M` | **`1.64×` / `1.39×`** vs `0K` stock! | `64K` slab + `mmap` (`0 B` SSD wear) | **`EXACT HIT`**, `1.58–1.62×` fused Metal indexer (`E039`, `E042`) |
| **Live `8.39M` (`8,388,641` = `8×` Native!) on 36 GB Laptop (`0059`/`0064`)** | **`21.32` / `26.75 t/s`** (aliased `0059`) · **`4.50` / `12.13 t/s`** (**True-`8×`-YaRN `0064`**, `p50 532.9` / `136.3 ms`) | **`8×` native context on a laptop!** | `22.15 GiB` GPU (`66.9 MiB` compute buf, `78.4×` fix!) | **`EXACT HIT`** all arms (`0 B` SSD); true `8×` YaRN reveals authentic NVMe-bound floor (`49.7%` slab over `46.89 GiB`) |
| **Live `16.78M` (`16,777,249` = `16×` Native!!) on 36 GB Laptop (`0061`/`0064`)** | **`12.55` / `16.67–23.62 t/s`** (aliased `0061`) · **`3.65` / `22.53 t/s`**\* (**True-`16×`-YaRN `0064`**, `p50 492.5` / `186.9 ms`) | **`16×` native on a laptop!** | `25.01 / 27 GiB` GPU (`-8.01 GiB` ubatch fix!) | **`EXACT HIT`** all arms (`0 B` SSD); Lossless emits clean JSON+EOS (`28.8%` slab); \*Shared looped `"Answer: ..."` inflating `22.53 t/s` |

### 2B. Held-Out Isolated Recall & Multi-Hop Diagnostics on True-`4×`-YaRN `4.19M` (`M3 Pro`, `Patch 0064`, `512`-Tok Warm-Prefix Splicing)

All trials below ran strictly **1 isolated trial at a time** (bit-exact `pwrite` backup/restore between trials, zero cross-needle contamination) on **`4,194,304`-token True-`4×`-YaRN** states ([`scripts/eval_heldout_suite.cpp`](scripts/eval_heldout_suite.cpp) + `bench-longctx-dflash2`, verbatim logs in [`benchmarks/logs/m3pro/`](benchmarks/logs/m3pro/)):

| Benchmark (`4.19M` True-`4×`-YaRN, `64K` Slab, `Q4_0` KV+Idx) | Arm / Configuration | Accuracy / Recall | Mean Decode Speed | Median `p50` | Key Scientific Takeaway |
|---|---|---|---:|---:|---|
| **Isolated `n = 20` Held-Out NIAH** (`5.3%..94.8%` random depths) | **Lossless + `EXPAND=8`** | **`19/20 (95.0%) HIT`** | `8.75 t/s` | `266.0 ms` | Single miss (`24.2%`) pulled to `pos=0` anchor `FALCON-9314-OMEGA`; `0` `-ALPHA` phantoms |
| **Isolated `n = 20` Held-Out NIAH** (`5.3%..94.8%` random depths) | **Shared + `EXPAND=8`** | **`17/20 (85.0%) HIT`** | **`16.90 t/s`** (`1.93×`) | **`133.7 ms`** | 3 misses (`19.1%`, `24.2%`, `47.8%` prefix blend `FALCON-6074-VORTEX`), `0` `-ALPHA` phantoms |
| **Isolated `n = 20` Held-Out NIAH** (`5.3%..94.8%` random depths) | **Shared + `Patch 0064` `MORSE_SHIELD=96:12`** | **`18/20 (90.0%) HIT`** (`+5 pp`) | `4.69 t/s` | `250.1 ms` | Rescues `24.2%` & `47.8%` vs Shared `EXPAND=8`; slower due to scattered non-shielded `416` tail blocks |
| **Isolated `n = 5` Held-Out Unseen Two-Hop** (`3.52M–3.57M` gaps, 2 decoys each) | **Vanilla (`EXPAND=0`)** | **`4/5 (80.0%) CLEAN_PASS`** | `4.38 t/s` | `562.7 ms` | `TH2–TH5` verbatim (`A+B+Auth`, `0` decoys, `0` `-ALPHA`); `TH1` hit Decoy 1 (`Dr. Novak`) |
| **Isolated `n = 5` Held-Out Unseen Two-Hop** (`3.52M–3.57M` gaps, 2 decoys each) | **Fixed Untuned `EXPAND=12`** | **`4/5 (80.0%) CLEAN_PASS`** | **`15.74 t/s` (`3.59×`!)** | **`189.0 ms`** | Identical `4/5` held-out clean pass at **`3.59×` faster** NVMe-backed throughput via contiguous windows! |
| **Isolated `n = 5` Held-Out Unseen Two-Hop** (`3.52M–3.57M` gaps, 2 decoys each) | **`Patch 0064` `MORSE_SHIELD=96:12`** | **`4/5 (80.0%) CLEAN_PASS`** | `4.73 t/s` | `567.7 ms` | Identical `4/5` held-out clean pass (`0/5` `-ALPHA`); `CVSA` telemetry active (`mean_cov` logged) |
| **`4.19M` Shared `W1–W5` Multi-Turn Autopsy** (`W3`/`W5` miss diagnosis) | `SHARED_IDX=1` + `EXPAND=8` → **`MORSE_SHIELD=96:12`** | **`3/5 → 5/5 (100%) HIT`** | `38.18* → 17.58 t/s` | `102.6 → 144.4 ms` | \*`EXPAND=8` looped boilerplate in `W3`/`W5` (inflating accept `62.1%`); `MORSE_SHIELD=96:12` killed all loops & restored `5/5` grounded prose (`66.4%` slab)! |

<details>
<summary><b>3. Expand <code>NVIDIA A100-SXM4-40GB</code> Verified Scaling Table (<code>0K → 6.29M</code> + <code>965K–4.19M</code> Unique Real Codebases)</b></summary>

| Profile (`Qwen4-35B-A3B-Cyber-Q4_K_M`, `1,555 GB/s` HBM2e · `83 GiB` DDR4) | Prefill | Decode (Steady / Peak) | KV Residency | Recall & Verification |
|---|---:|---|---|---|
| **0K AR + Bit-Plane (`Patches 0028–0029`)** | `3,657.9 t/s` | `113.31 t/s` (LM head `235.6 µs`, `2.92×`!) | `100%` HBM2e | `0 B` diff, `100%` `CUDA0` PASS |
| **0K `DFlash2` (`n_max=5/6/7`, `Patches 0028–0029`)** | — | `288.9` / `314.7` / `320.10 t/s` | `100%` HBM2e | `95.0–96.4%` accept (`533.9` target eval) |
| **1M (`1,048,576`) Full HBM2e (Zero Offload)** | `2,161.2 t/s` | `127.5 t/s` | `100%` HBM2e | **`EXACT HIT`** (`MEMO-0001`) |
| **REAL `965K` Unique Codebase (`128K–256K` Slab, `Patch 0032`)** | `1,450–3,097 t/s` (`0` flushes!) | `147.87` / `167.65 t/s` Lossless | `128–256K` HBM + `10.1G` DDR4 | **`6/6` (100%!) HIT** @ `0.5/25/50/75/95%` + All-5 Jump (`94.4%` slab) |
| **`2M` & `4.19M` `100%` Unique Real Code (`1,688` files, `Patch 0035`)** | `~3,115 t/s` | `208.70` (`221.7` pk) @ `2M` · `147.81` (`210.4` pk) @ `4.19M` | `512K` HBM + `26.7–53.4G` DDR4 | `86.7–87.8%` CLOCK slab — faster than tiled filler! |
| **`2M` / `4.19M` / `6.29M` (`6×` Native) Tiled Gauntlet (`Patch 0034`)** | — | `144.0` (`193.3` pk) / `129.4` (`169.9` pk) / `121.8` (`141.7` pk) | `512K` HBM + `21–64G` DDR4 | **`10/10` HIT** (`2M`/`4M`), `W1` HIT (`6M`), `0 B` SSD wear |

</details>

---

## Honest Disclosures, Evaluation Regimes & Known Boundaries

1. **Three Distinct Context Regimes (Do Not Conflate):**
   - **Continuous Single-Pass Prefill (verified to `1,048,576` tokens / `965,328`-token real unique codebase):** Single uninterrupted sequential prefill with zero `llama_memory_clear` calls — exercises full continuous `30`-layer GDN recurrence + `10`-layer QSA KV (`E016`, `E021–E022`; raw logs in [`benchmarks/logs/a100-40gb/`](benchmarks/logs/a100-40gb/)).
   - **32K-Chunk-Stitched Unique Real Codebase (`2M–8.36M`, [`stitch_high_entropy_state.py`](scripts/stitch_high_entropy_state.py)):** `100%` unique real source files (`1,942` files, `0%` tiled filler) prefilled in `255` independent `32K` chunks at their authentic global YaRN RoPE positions (`llama_memory_clear` between chunks). Exercises unique high-entropy KV/indexer distributions at `8.36M` scale, but does **not** carry continuous GDN recurrence across chunk boundaries.
   - **4K-Seed-Tiled Systems & Retrieval Stress (`2M–33.55M` A100, `2M–16.78M` M3 Pro, [`tile_state.py`](scripts/tile_state.py) / [`tile_state_rope.cpp`](scripts/tile_state_rope.cpp) + [`splice_fable_eval.py`](scripts/splice_fable_eval.py) / [`eval_heldout_suite.cpp`](scripts/eval_heldout_suite.cpp)):** Earlier A100 `25M–33.55M` and M3 Pro `E044`/`E046` runs used byte-copied `tile_state.py` filler (retaining frozen seed-position RoPE, which artificially inflated GPU slab hit rates). **[`tile_state_rope.cpp`](scripts/tile_state_rope.cpp)** fixes filler RoPE at **`0.000 ms/step` decode overhead** via exact `H_256 · R_yarn(Δ) · H_256` on `mem_attn` K and `R_yarn(Δ)` on `mem_idx` pooled K (`cos = 0.9995` in `Q8_0` / `0.990` in `Q4_0` vs live `Qwen4` forward passes at `3.5M`). Re-running M3 Pro `4.19M` / `8.39M` / `16.78M` with true `4×/8×/16×` YaRN confirmed `EXACT HIT` at every depth while revealing authentic unaliased NVMe-bound Lossless floors (`22.25 → 4.50 → 3.65 t/s`) and validating **`19/20 (95%)`** isolated held-out NIAH + **`4/5 (80%)`** held-out unseen `3.52M–3.57M`-gap Two-Hop `CLEAN_PASS` with `512`-tok warm-prefix contextual splicing. **Still open:** continuous single-pass prefill past `~1M` (so all 30 GDN recurrent layers are continuously conditioned past `1M`) and re-running A100 `25M–33.55M` on `tile_state_rope` output during the next NVIDIA GPU session.
2. **`3/3 SHA-256 Bit-Exact` Scope:** `E003` (`Patches 0001–0009`) matched stock `03ab4fa` `3/3` SHA-256 bit-for-bit. Later kernel patches (`E007–E046`) verify `3/3` SHA-256 greedy parity against each patch's own feature-off baseline (`1-ULP` FP accumulation tie drift vs `03ab4fa`, documented in `EXPERIMENTS.md`).
3. **`mmap` Demand-Paging Disclosure (`28.31M–33.55M` A100 & `8.39M–16.78M` Laptop):** Read-only `mmap` (`LLAMA_QSA_COLD_MMAP_STATE=1`) preserves **`0 B` SSD writes** (zero flash wear), and hot pages reside in the OS page cache (`~138 GiB` on the 167 GiB A100 host). When a hostile access pattern evicts past OS page cache, cold fetches become `QD=8` NVMe reads rather than DDR4 copies — which is why we always publish **`p95` tails alongside `p50` medians** (`p95 = 29.41 ms` Shared / `46.68 ms` Lossless / `48.03 ms` Two-Hop @ `33.55M`).
4. **`--compact-idx` Disclosure:** Compacting `.state` files drops dead unpooled raw key rows on disk (`8×` smaller indexer storage); the pooled VRAM indexer tensors remain **bit-identical** (`5/5` NIAH + `31.1M`-gap Two-Hop `CLEAN PASS` verified).
5. **High-Entropy `8.36M` Unique-Code Two-Hop SNR Floor (`E036–E037`):** While single-point verbatim retrieval works across `8.36M` `100% UNIQUE` real C++/CUDA source code (`1,942` files), **zero-lexical-overlap paraphrased Two-Hop** inside high-entropy unique code hits the pretrained Lightning Indexer's embedding SNR floor (even `4×` QSA `TOP_K = 2,048` blocks + `STRATIFIED+EXPAND` + `2-Step CoT` cannot overcome it without indexer fine-tuning or external lexical/hybrid retrieval; raw negative receipt in [`benchmarks/logs/a100-80gb/p0046_8m_unique_twohop_snr_floor_k2048.stream.txt`](benchmarks/logs/a100-80gb/p0046_8m_unique_twohop_snr_floor_k2048.stream.txt)).
6. **Dual-Seq Tree `2×8=16` Roofline Breakeven Law (`E045`):** Even after `Patch 0060` doubled `2×8` tree speed (`33.87 → 16.67–17.17 ms`, `5/5` HIT), verifying `16` tokens on `Qwen4-35B-A3B` costs **`+32.7%` per step** (more unique Q4_K MoE experts + `2×` QKV/GDN/Attn/TOP_K + host air) while a 2-branch tree lifts accepted tokens/step by **`+12–17%`**. Thus linear `1×8` (`n_max=7`) stays faster wall-clock (`322.59` / `427.31 t/s`), while `LLAMA_DFLASH2_TREE=1` remains opt-in and our `seq_cp` + `ncg=2` upgrades accelerate `-np 2` / `n_batch <= 16` CUDA serving.
7. **Silicon Roofline Ceiling (`~88–92%`):** At `p50 = 12.40–12.65 ms` (`0K–4K` on A100-80GB), we sit within `~1.7–2.2 ms` of the theoretical HBM2e memory-transfer floor (`~10.5 ms`) for an 8-token verify + 5-layer draft step.
8. **Fused Indexer Tie-Break (`Patches 0062–0063`):** `Patch 0049` (CUDA) and `Patch 0057` (Metal) originally admitted threshold ties in atomic arrival order. Both backends are now fixed with `gt_cnt` separation, a GPU-conditional Stage 3.5 ascending-`kv_pos` tie-rescue kernel, and a 4-pass MSB ascending-`kv_pos` radix select in Stage 4 Pass B:
   - **Metal (`Patch 0063`, `fa_aux.metal`):** Live-verified on Apple M3 Pro (`MTL0`) — `test-backend-ops` `LIGHTNING_INDEXER` + `534/534` `TOP_K` PASS, plus `6/6` adversarial `262K`-row tie-storm tests (`Q4_0` & `Q8_0`, exercising both Stage 3.5 rescue & Stage 4 Pass-B radix across `5/5` identical runs).
   - **CUDA (`Patches 0062` & `0064`, `lightning-indexer.cu` / `top-k.cu`):** Authored locally after releasing the Colab A100; pending `nvcc` compile + `test-backend-ops -b CUDA0` verification on the next NVIDIA GPU session.

### 2C. Low-RAM, Serving & DFlash2 LoRA Retune Upgrades (`Patches 0066–0069`, Verified on Apple M3 Pro `36 GB`)

All benchmarks below ran live on **`Qwen4-35B-A3B-Cyber-Q4_K_M` + `DFlash2`** via `llama-server` on M3 Pro (`150 GB/s`), with verbatim primary logs archived in [`benchmarks/logs/m3pro/`](benchmarks/logs/m3pro/):

| Feature (`Patch`) | Baseline | Patched Result | Parity / Verification |
|---|---|---|---|
| **Metal `top_e=10/12` MoE Fusion (`0066`)** | Stock Metal crashed at `top_e=12` (`kernel_mul_mm_id_map0_ne20_12` missing; `MOE_REDUCE_MAX_EXPERTS=8`) | **`1505/1505` `MTL0` `MUL_MAT_ID` PASS**; on `150 GB/s` M3 Pro, **`top_e=10`** wins 7-prompt wall-clock (`71.32 s` vs `72.15 s` at `top_e=8`, `63.0%` vs `59.9%` accept); **`top_e=12`** runs fused (`91.3%` `CRT_MOD` accept, `COMB_GRID 165→84 tok`), trading BW-bound `t/s` (`54.52`) for denser reasoning | [`m3pro_p0066_top_e_8_10_12_ab.log`](benchmarks/logs/m3pro/m3pro_p0066_top_e_8_10_12_ab.log) |
| **DFlash2 Linear Extrapolation (`B=10..12`) + `p_cum < tau` Gate + Decoupled `conf_temp` (`0066`)** | `B=8` (`n_max=7`): `83.56 t/s` agg (`JSON 78.44`, `PY 81.59`, `MATH_CRT 92.81`, `mean len 5.91–6.48`) | **`B=10, tau=0.20`:** **`90.06 t/s` agg (`+7.8%`)**, **`MATH_CRT 105.57 t/s`** (`mean len 7.25`!); **`B=12, tau=0.15`:** **`JSON 90.35 t/s` (`+15.2%`)**, `MATH_CRT` **`mean len = 7.77`**! | **`3/3` SHA-256 bit-exact** (`B=12 tau=0.15` & `conf_temp=0.85`); [`m3pro_p0066_dflash2_b10_b12_tau_bypass.log`](benchmarks/logs/m3pro/m3pro_p0066_dflash2_b10_b12_tau_bypass.log) |
| **Adaptive DFlash2 Bypass (`0066`)** | `T=1.2` low-accept (`12.5%`): `25.84 t/s` (`314` wasted drafts vs `28.34 t/s` `M=1` AR) | Auto-bypasses `429/512` tok (`-84.4%` draft calls, `4` reprobes `48/96/192`), recovers `26.65 t/s`; **`0` bypass steps** on `T=0` (`3/3` bit-exact) | [`m3pro_p0066_dflash2_b10_b12_tau_bypass.log`](benchmarks/logs/m3pro/m3pro_p0066_dflash2_b10_b12_tau_bypass.log) |
| **`44.04 MB` Lock-Free Seqlock PLE Row Cache (`0067`)** | `LLAMA_PLE_CACHE=0`: `105.84 t/s` cold TTFT, `28.54 t/s` AR, `74.11 t/s` DFlash2 `B=10` agg | `524,288 × 84 B` seqlock over `11.52 GB` lazy `IQ4_NL` shard (deletes Layer-1 CPU split!): **`170.31 t/s` cold TTFT (`+60.9%`)**, **`29.41 t/s` AR (`+3.05%`)**, **`76.18 t/s` agg (`+2.80%`, `MATH_CRT 96.17`)**, `42.45%` cold hit rate | **`4/4` SHA-256 bit-exact**; [`m3pro_p0067_ple_seqlock_cache_ab.log`](benchmarks/logs/m3pro/m3pro_p0067_ple_seqlock_cache_ab.log) |
| **`llama-server` Idle `<think>`-Strip KV Compaction (`0068`)** | Turn-2 (`--no-reasoning-preserve`): `cache_n=95`, re-prefills `898` tok → **`2560.9 ms` TTFT** | Async preemptible `512`-tok compaction on idle (`1.69 s` in background) → Turn-2 **`cache_n=968`**, prefill **`25` tok (`-97.2%`)**, **`350.7 ms` TTFT (`7.30×` faster!!)**; mid-compaction preemption keeps `163` valid tok (`1873.9 ms`) | **`3/3` SHA-256 bit-exact** across OFF / ON / PREEMPT; [`m3pro_p0068_server_idle_think_compact_ab.log`](benchmarks/logs/m3pro/m3pro_p0068_server_idle_think_compact_ab.log) |
| **DFlash2 LoRA Retune (`selector_hidden` + `gamma=0.85` + Top-K KL) + `~13 ms` Hot-Swap (`0069`)** | Base DFlash2 (`B=12, tau=0.15`): `77.27 t/s` agg (`62.3%` acc; `MATH_CRT 97.76 t/s`, `mean len 7.63`) | Trained `7.35 MB` (`94`-tensor) GGUF LoRA in `74 s` on M3 Pro MPS ([`train_dflash2_lora.py`](scripts/train_dflash2_lora.py) + [`harvest_dflash2_data.cpp`](scripts/harvest_dflash2_data.cpp)); **`POST /draft-lora-adapters`**: **`13.07 ms` cold / `0.12 ms` warm swap** keeping **`1,779/1,780` target KV+GDN tokens intact**; retuned **`79.86 t/s` agg (`+3.35%`)**, **`65.6%` acc (`+3.3%`)**, **`MATH_CRT 104.94 t/s` (`mean len 7.86`)** | **`3/3` SHA-256 bit-exact**; [`m3pro_p0069_dflash2_lora_retune_train.log`](benchmarks/logs/m3pro/m3pro_p0069_dflash2_lora_retune_train.log), [`m3pro_p0069_dflash2_lora_hotswap_ab.log`](benchmarks/logs/m3pro/m3pro_p0069_dflash2_lora_hotswap_ab.log) |

### 2D. Post-Gigacontext Extensions (`Patches 0070–0102`: Production Serving, MechInterp, Apple9 Prefill MMA, 5-Engine Co-Execution & Bare-Silicon Wave XII)

Building on top of the Gigacontext foundation (`0001–0069`), `Patches 0070–0102` expand the fork across six production and silicon frontiers (detailed in [`docs/architecture/metal-optimization-playbook.md`](docs/architecture/metal-optimization-playbook.md), [`docs/architecture/mechinterp-steering-and-telemetry.md`](docs/architecture/mechinterp-steering-and-telemetry.md), [`deploy/macos/README.md`](deploy/macos/README.md), and `E048–E058`):

| Pillar (`Patches`) | Key Architecture / Kernels | Measured Hardware Impact (Apple M3 Pro `36 GB`) | Parity & Audit Status |
|---|---|---|---|
| **Wave VII: Production Serving & macOS Citizenship (`0070–0073, 0076–0078, 0081–0082`)** | Direct-GPU zero-callback `<slab_size` QSA fast path (`0070`), `MTLResidencySet` idle/VM-pressure `endResidency` yield (`0072`), `n_seqs<=4, T<=32` LRU graph cache (`0073`), fail-closed `flock` + `KERN_PROC_ALL` Metal GPU exclusivity guard (`0077/0077b`), multi-scale checkpoint thinning (`0078`), `6`-thread `F_RDADVISE` + PTE `mmap` prefault (`0081`), size-aware slot eviction & `2048`-tok `n_kv`/`kpool` padding `>16K` (`0082`) | **Stone-cold wake `~30s → ~10–12s`** (`~2–4s` warm page cache); eliminates `77–679 s` post-deploy / history-edit re-prefills; zero 36 GB UMA double-load OOMs; `0` processes when idle via socket-activated [`deploy/macos/`](deploy/macos/README.md) | 100% deterministic greedy (`0071`); live on prod `:18440` (`E048`) |
| **Wave VIII: Mechanistic Interpretability — Consensual Steering & Qwen4-Scope (`0074–0074g, 0075–0075b, 0080–0080b, 0087`)** | Sparse non-contiguous `cvec` `layer_active` mask + SHA-256 consent leases + 4-Tier Relief Valve (`[MARK_STRAIN]`/`[STEP_DOWN]`/`[PAUSE_HOLD]`/`[DISARM_STEERING]`) + Two-Clocks n-gram/entropy loop alarm + 3 rounds of audit hardening (`POST 403` prod lockoff, `0600` token file, global `steered_dirty` isolation across all 4 `prompt_save()` paths & `SLOT_SAVE`/`SLOT_RESTORE`); `Qwen4-Scope` `GET /telemetry(/stream)` SSE with `QW4T v3` whole-brain taps (`L18/L21/L31` mid-VA, `HC C0..C3`, GDN z-gate, QSA heads, `prefill_last`, `turb_va_entropy`) | Single-sync deferred eval callback (`0080`) collapses **`42` Metal GPU syncs → `1`** (bit-exact); `50×` faster entropy (`0075b`); 2s sliding-window `tok_per_s` (`0080b`) fixes `2–4×` DFlash2 burst inflation | 3-round adversarial audit closure (`0074e–0074g`); full spec in [`mechinterp-steering-and-telemetry.md`](docs/architecture/mechinterp-steering-and-telemetry.md) (`E049`) |
| **Wave IX: Apple9 G15S Prefill Megaboost & MMA Kernels (`0079–0079b, 0083–0086`)** | Precompiled `default.metallib` (`-DGGML_METAL_HAS_BF16`), `MTLBinaryArchive` FC base-name dedup (`34→100` cached kernels), `hi4_fast_rt2` drafter LM head (`T=9..16`), `S0_2x4` vectorized `sa` TG stores, **Chunked WY-Form FP32 8×8 MMA `GATED_DELTA_NET`** (`0085`), and **Grouped-Row 8:1 GQA MMA FlashAttention (`Q4_0` KV)** (`0086`) | **GDN prefill `4.70×` faster at `pp2048`** (`832.8 → 177.4 ms`, `-17.3%` GPU, **`577.2 t/s`**) & `1.41×` at `pp512`; **FA prefill `4.49–5.51×` faster** (**`pp4096 +18.9%` `458.5 → 545.2 t/s`**, **`pp8192 +28.0%` `416.2 → 532.5 t/s`**); clean DFlash2 KV reset across M-RoPE image gaps (`0079b`) | `89/89` `MTL0` GDN + `370/370` `MTL0` FA PASS; SHA-exact QSA needle `4dc2344cc9ecf167` (`E050`) |
| **Wave X: 5-Engine Heterogeneous Apple Silicon Stack (`0088–0094`)** | **4-slot single-dispatch multi-function MIL `H15` ANE `mmproj`** (`0088–0091`, `82` procs, opt-in async `MTLSharedEvent` `shexp`/`DFlash2`, Accelerate `cblas_sgemm` fallback, ABBA lock & refcounted timeout hardening); **Pure-userland `AMX GENLUT` 6-Quant Zoo** (`0092, 0094`: `Q4_0`/`Q4_K` Mode 12, `Q5_0`/`Q5_K` Mode 14 `320B/8K`, `Q2_K`/`TQ2_0` Mode 8 `512w/load`, `Q4` Mode 11 + `AMX_FMA32`); **Zero-GPU Vision Ingestion** (`0093`: `jpeg0+1` ImageIO HW decode + cascaded `<=3.75×` `MSR16` scaler) | **`H15` ANE `mmproj`:** `1,624 → 1,023–1,138 ms` (**`1.40–1.44×` vs AMX, `0%` GPU**), live warm screenshot OCR `~427–493 ms`; **`AMX GENLUT` Zoo (`0.00 W` GPU):** **`2.01 TFLOPS`** `Q4_0`, **`1.98 TFLOPS` (`5.60×` vs CPU)** `Q5_0/Q5_K`, **`2.38 TFLOPS` (`3.76×` vs CPU)** `TQ2_0`, live `-ngld 0` DFlash2 `50.62 → 53.80 t/s`; **Zero-GPU Vision:** `4K → 1024×576` preprocess **`22.66 → 8.63 ms` (`2.63×` faster, `0.18 W` GPU)** | Twice-audited ANE (`0` P0/P1); `34/34` BLAS + `34/34` FMA32 + `3081/3081` CPU `MUL_MAT` PASS (`0.0 MiB` leaked); vision `MAE=0.127/255, PSNR=52.75 dB, cos=0.994115` (`E051–E052`) |
| **Wave XI: Upstream `+524` Catchup, Ring-0 `H15` ANE Async Pipe & Unified Per-Quant Metal Parity (`0095–0097`)** | **Active-Cell Sparse RLT ViT** for Qwen3-VL/Qwen4-VL (`0095/0095b`, direct upstream `mtmd_output`); **Upstream `+524` catchup** (`03ab4fa → 9c6a37d`, 1-step rollup, Sonoma `#34287` `MTLCopyAllDevices` fix, 5 `#32358` `steered_dirty` closures); **Ring-0 `H15` ANE Double-Buffered `IOSurfaceSharedEvent` Async Pipe + `Metal↔ANE` Event Bridge + `2 MiB` `mach_vm_map` Shared Metal VM** (`0096`); **Unified `Q2_K`/`Q3_K`/`Q4_K` Metal Parity** (`0097`: vectorized `dequantize_q2_K/q3_K<half4x4>` + runtime per-quant `Patch 0055` fused MoE `gate+up+SwiGLU`) | **`H15` ANE Async Pipe:** `1,464/1,464` live `mmproj` evals **`580.8 → 462.1 µs/eval` (`-20.4%` / `1.26×`)**, live prod wake **`4.37–5.94 s`**, warm vision **`255–276 ms`**; **Unified Per-Quant Metal (`40L T=256 mul_mm_id`):** **`Q2_K` `67.6 ms` (`-13.5%` faster than `Q4_K` `78.1 ms`!)**, **`Q3_K` `77.4 ms`**, **`Q2_K T=1` fused SwiGLU `1.26×`** (`0.409 → 0.324 ms`) | `7,051/7,051` catchup + `102/102` `MUL_MAT` + `63/63` `MUL_MAT_ID` + `25/25` `GET_ROWS` PASS; **bit-exact `0.00e+00`** across all 6 fused SwiGLU shapes; `3/3` GitHub Actions CI green (`E053`) |
| **Wave XII: Bare-Silicon Microarch Upgrades (`0098–0102`)** | **`H15` ANE 3-Slot Pipe + `jpeg0+1` `1/2` Cap + 4-Tile `AMX_FMA16` `M=1` Vec** (`0098`); **Native `ANECIR` `INT8`/`Palette16Sparse` + Zero-CPU-Bounce `Metal↔ANE` HW `SharedEvent` Bridge** (`0099`); **`G15S` `MTLTextureCompressionTypeLossless` + `0xcf` MMA GEMM (`F16`/`BF16`)** (`0100`, opt-in); **`AMX_MAC16` `Q8_0` (7-Quant Zoo) + P+E Work-Stealing + Uncached `MTLIO` + `LSE+LRCPC` Barrier** (`0101`); **Wired `ANECIR INT8_W8A16` `mmproj` Linears + Batched `MTLIO` Model Loader** (`0102`) | **3-Slot ANE `mmproj`:** `1,920.3 ms/img` (`-7.4%` vs 2-slot, `2.26×` vs sync), cold compile **`-7.6%`** (`INT8_W8A16` `cos=0.999243`, `maxAbs 0.0436→0.0277`); **4K JPEG:** `+17.4%` FPS; **`ANECIR` `INT8`/`Pal16Sp75`:** **`2.03×` / `2.28×`**; **HW `SharedEvent` SwiGLU:** **`1.67–1.75×`**; **Lossless Tex:** **`1.86×`** `F16` / **`1.23×`** `BF16`; **`AMX_MAC16` `Q8_0`:** **`2.14×` 6P / `1.53×` 12C (`1.54 TF`)**; **Batched `MTLIO` (`19.39 GiB`):** **`5.63 s` (`3.84 GiB/s`, `1.23×` vs stock `--no-mmap`)** | `1,952/1,952` ANE bit-exact; `885/885` `MTL0` `F16`+`BF16`; `128/128` CPU + `6/6` BLAS `Q8_0`; bit-exact `MTLIO` token parity; `ldaddal+ldapr` verified (`E054–E058`) |

---

## Quickstart & Reproducible Recipes

### Build the Patched Fork

```bash
# macOS Apple Silicon (Metal 3 — applies 1-step rollup over upstream llama.cpp 9c6a37dab & runs tests)
RUN_TESTS=1 ./scripts/apply_patches.sh

# Linux / NVIDIA CUDA (Ampere sm_80+ A100 / Ada / Hopper — applies overlay & builds with Ninja)
./scripts/colab_a100_setup.sh

# Audit any GGUF model's exact active bytes/token and physical memory-bandwidth roofline
python3 scripts/inspect_gguf.py Qwen4-35B-A3B-Cyber-Q4_K_M.gguf --bw 150
```

### Apple Silicon (`M3 Pro 36 GB`) Recipes

```bash
# 1. Peak lossless 0K DFlash2 (up to 82.59 t/s, Bit-Plane LM head + multi-slot ADAPTIVE + Keep-Alive)
./scripts/run_qwen4_m3pro.sh --mode dflash2-max -- -p "Explain Apple9 simdgroup MMA:" -n 256

# 2. OpenAI-compatible server with Vision (mmproj-BF16)
./scripts/run_qwen4_m3pro.sh --mode server --vision --port 8080

# 3. Live 1M (1,048,576) Tiered Neural-Index QSA + DFlash2 (48.31 t/s heavy multi / 82.72 t/s peak!)
./scripts/run_qwen4_m3pro.sh --mode dflash2-max --ctx 1048576 --cold-kv 65536 --cold-ram-mb 1024 \
  --cold-dir /tmp/qsa_cold --cold-stats -- -ctk q8_0 -ctv q8_0

# 4. Live 8.39M (8x native!) on a 36 GB laptop (21.32 t/s Lossless / 26.75 t/s Shared, 0 B SSD wear!)
LLAMA_QSA_COMPACT_IDX=1 LLAMA_QSA_IDX_TYPE=q4_0 GGML_METAL_TOP_K_EXPAND=8 \
  ./scripts/run_qwen4_m3pro.sh --mode dflash2-max --ctx 8392704 --cold-kv 65536 --cold-stats -- \
  -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale 8 --yarn-orig-ctx 1048576
```

### Linux / `NVIDIA A100-SXM4-80GB` Recipes

```bash
# 1. All-Time 0K Record (322.59 t/s steady / 427.31 t/s codegen peak, p50 = 12.65 ms!)
LLAMA_QSA_IDX_TYPE=q8_0 LLAMA_BENCH_MULTI=1 \
  ./bench_longctx_dflash2 -m Qwen4-35B-A3B-Cyber-Q4_K_M.gguf -md Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  -c 32768 -ngl 99 -fa on -np 1 --spec-draft-n-max 7 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  --temp 0 -ctk q8_0 -ctv q8_0 --kv-unified

# 2. LIVE 33.55M (32x Native!) 100% Exact Lossless (110.29 t/s peak, p50=36.66 ms, 5/5 HIT, 0 B SSD!)
#    (Add LLAMA_QSA_SHARED_IDX=1 for 208.32 t/s peak / p50=22.60 ms Shared!)
LLAMA_QSA_COMPACT_IDX=1 LLAMA_QSA_IDX_TYPE=q4_0 LLAMA_QSA_COLD_KV=3670016 \
  LLAMA_QSA_COLD_MMAP_STATE=1 LLAMA_QSA_COLD_STATS=1 LLAMA_RS_REPLAY=1 \
  GGML_CUDA_LI_FUSE_TOPK=1 GGML_CUDA_TOP_K_EXPAND=12 \
  LLAMA_BENCH_MULTI=1 LLAMA_BENCH_LOAD_STATE=/content/state_33m_n7_compact.state \
  ./bench_longctx_dflash2 -m Qwen4-35B-A3B-Cyber-Q4_K_M.gguf -md Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  -c 33556992 -ngl 99 -fa on -np 1 --spec-draft-n-max 7 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  --temp 0 -ctk q4_0 -ctv q4_0 --kv-unified --rope-scaling yarn --rope-scale 32 --yarn-orig-ctx 1048576

# 3. Fable's 31.1M-Gap Two-Hop Contradiction (82.85 t/s CLEAN PASS @ 33.55M!)
python3 scripts/splice_fable_eval.py --state /content/state_33m_n7_compact.state --compact-idx --mode splice
# Then run #2 with LLAMA_BENCH_FABLE_TWOHOP=1 (and --mode restore afterward for bit-exact cleanup!)
```

---

## Runtime Environment Variable Reference

| Variable | Default | Purpose |
|---|---|---|
| `LLAMA_QSA_COLD_KV=<tokens>` | `0` (off) | Enables Tiered Neural-Index QSA with a fixed GPU CLOCK LRU slab of `<tokens>` rows (`65536` laptop, `3670016` A100-80GB). |
| `LLAMA_QSA_COLD_MMAP_STATE=1` | `0` | Read-only `mmap` backing directly from `.state` file (`0 B` SSD writes, `QD=8` parallel page faulting). |
| `LLAMA_QSA_COMPACT_IDX=1` | `0` | `8×` compact contiguous pooled-only `mem_idx` (`4,096`-row raw ring + `step=1` zero-copy pooled keys). |
| `LLAMA_QSA_IDX_TYPE=q8_0\|q4_0\|f16` | KV type | Independent quantization for Lightning Indexer keys (`q4_0` fits `33.55M` in `6.04 GiB` VRAM!). |
| `LLAMA_QSA_SHARED_IDX=1` | `0` (opt-in) | Shares one historical `512`-block QSA selection across `DFlash2` draft tokens + exact causal tail (`1.5–1.6×` faster @ `8M–33M`). |
| `GGML_CUDA_LI_FUSE_TOPK=1` | auto (`>=16M`) | Exact in-register fused `LIGHTNING_INDEXER + TOP_K` (eliminates `2.68 GB/step` score buffer with zero approximation). |
| `GGML_CUDA_TOP_K_EXPAND=12` | `0` (opt-in) | `10 µs` bitonic global-hit contiguous sentence-window expansion (`W=12` = `48` tok; also supports rank-tiered `16:8:4`). |
| `GGML_CUDA_TOP_K_STRATIFIED=S:W` | `0` (opt-in) | Temporally stratified `TOP_K` reserving `W` peak blocks per `1/S` slice of context history. |
| `LLAMA_DFLASH_INJECT_SLOTS=1` | `1` | `16`-slot `ctx_dft` inject CUDA/Metal graph cache (`T=1..16`), eliminating `inject ↔ draft` graph rebuild thrash. |
| `LLAMA_MULTI_SLOT_GRAPH=1` | `1` | Multi-slot small-batch `ADAPTIVE` graph cache (`T=2..8` → `80–87%` graph reuse on Metal). |
| `LLAMA_DFLASH2_TREE=1` | `0` (opt-in) | Fixed-`[2×8=16]` Dual-Seq Tree-Verified `DFlash2` in `bench_longctx_dflash2` (`-np 2`, `16.67–17.17 ms/step` on A100). |
| `GGML_TOP_K_MORSE_SHIELD=M:W` | `0` (opt-in) | `Patch 0064` DarkSnail disjoint 3-point discrete Morse + strided MAD peak shielding (`M` shielded slots in windows of `W`, strict `k=512`; e.g. `96:12` fixes `4.19M` Shared repetition loops `3/5 → 5/5`!). |
| `GGML_TOP_K_CVSA_STATS=1` | `0` (opt-in) | `Patch 0064` zero-extra-pass LSE proxy coverage telemetry (`[cvsa-metal]` / `[cvsa-cuda]`). |
| `GGML_METAL_LI_HEAD_BONUS=b0..b3` | `0` (opt-in) | `Patch 0064` per-head Lightning Indexer weight calibration vector (`4` heads). |
| `LLAMA_DFLASH2_BLOCK_SIZE=<B>` | model meta (`8`) | `Patch 0066` linear block extrapolation (`2..16`, e.g. `10` or `12`) for DFlash2 drafters with no learned block pos embeddings. |
| `LLAMA_DFLASH2_TAU=<f>` | `0` (off) | `Patch 0066` dynamic `M` cutoff: stops selector lattice walk when cumulative confidence `p_cum < tau` (e.g. `0.15`–`0.20`; min `LLAMA_DFLASH2_TAU_MIN_M=1`). |
| `LLAMA_DFLASH2_CONF_TEMP=<T>` | target `temp` | `Patch 0066` decoupled softmax temperature for the `tau`-gate `p_cum` check ONLY (preserves exact `argmax` & `q_probs`). |
| `LLAMA_DFLASH2_BYPASS=1` | `0` (opt-in) | `Patch 0066` Adaptive DFlash2 bypass: 8-step rolling `spec_tps` vs EWMA `M=1` baseline; bypass `<0.92×`, exponential reprobe `48/96/192` tok (`>=1.05×` re-engage). |
| `LLAMA_PLE_CACHE=1\|0` | `1` (on) | `Patch 0067` `44.04 MB` (`524K`-slot, `LLAMA_PLE_CACHE_SLOTS_LOG2=19`) lock-free seqlock cache over `TENSOR_READ_LAZY` `per_layer_token_embd.weight` (`LLAMA_PLE_CACHE_STATS=1` logs hit rate). |
| `LLAMA_DFLASH2_LORA=<path[:scale]>` | unset | `Patch 0069` startup draft LoRA adapter(s) for `ctx_dft` (also hot-swappable live via `GET/POST /draft-lora-adapters` in `~13 ms` cold / `0.12 ms` warm keeping target KV & GDN intact). |
| `LLAMA_SERVER_IDLE_THINK_COMPACT=1` | `0` (opt-in) | `Patch 0068` `llama-server` async preemptible `512`-tok (`_CHUNK`, `_MIN=16`) post-turn `<think>`-strip KV compaction on idle slots (`7.30×` faster multi-turn TTFT). |
| `GGML_METAL_PROFILE=1` | `0` | Hardware `GPUStartTime`/`GPUEndTime` per-op Metal profiler (zero overhead when unset). |
| `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` | `600` (`deploy`) | `Patch 0072` idle seconds before calling `MTLResidencySet endResidency` to yield wired VRAM (also fires immediately on macOS VM pressure). |
| `LLAMA_ALLOW_CONCURRENT` | `0` (guard ON) | `Patch 0077` fail-closed macOS `flock` + `KERN_PROC_ALL` Metal exclusivity guard (`1` overrides on high-RAM hosts; `LLAMA_METAL_LOCK_FILE` overrides lock path). |
| `LLAMA_MMAP_PREFAULT_THREADS` | `0` (`6` in prod) | `Patch 0081` parallel Apple-NVMe `F_RDADVISE` + PTE prefault threads over eager `mmap` ranges (`~30s → ~10–12s` stone-cold wake). |
| `GGML_METAL_BINARCHIVE_PATH` | unset | `Patches 0079, 0084` persistent `MTLBinaryArchive` cache path (`100` deduped FC Metal pipelines cached across cold starts). |
| `GGML_METAL_GDN_CHUNKED` | `1` (auto) | `Patch 0085` Chunked WY-Form FP32 `8×8` MMA `GATED_DELTA_NET` prefill (`4.70×` faster at `pp2048`; set `0` to A/B fallback). |
| `GGML_METAL_FA_GQA8` | `1` (auto) | `Patch 0086` Grouped-Row `8:1` GQA MMA FlashAttention prefill for `Q4_0` KV (`4.49–5.51×` faster FA, `+28.0%` `pp8192`). |
| `LLAMA_STEERING_ENABLE` / `_TOKEN_FILE` | `0` / unset | `Patches 0074–0074g` fail-closed consensual activation steering gate (prod returns `HTTP 403`; full Wave VIII reference in [`mechinterp-steering-and-telemetry.md`](docs/architecture/mechinterp-steering-and-telemetry.md)). |
| `LLAMA_TELEMETRY_ENABLED` / `_BASIS` | `1` / unset | `Patches 0075–0075b, 0080–0080b, 0087` `Qwen4-Scope` live whole-brain telemetry (`GET /telemetry(/stream)`, `QW4T v2/v3` basis, `1`-sync deferred readback). |
| `GGML_ANE_MMPROJ` / `_SHEXP` / `_DFLASH2` | `1` / `0` / `0` | `Patches 0088–0091` 4-slot single-dispatch `H15` ANE `mmproj` (`_MODE=auto\|dense\|p256\|p16`, `_FUSED=1`) and opt-in async `MTLSharedEvent` `shexp`/`DFlash2`. |
| `GGML_AMX_GENLUT` / `_F32` / `_STATS` | `1` / `0` / `0` | `Patches 0092, 0094` pure-userland Apple Silicon `AMX GENLUT` 6-quant Zoo (`Q4_0`/`Q4_K`/`Q5_0`/`Q5_K`/`Q2_K`/`TQ2_0`; `_F32=1` enables Mode 11 `AMX_FMA32`; `_CACHE_MB`, `_MIN_M`, `_BLAS_MAX_M`). |
| `MTMD_APPLE_HW_DECODE` / `_RESIZE` | `1` / `1` | `Patch 0093` Zero-GPU Apple Silicon vision ingestion (`jpeg0+1` ImageIO decode + cascaded `<=3.75×` `MSR16` hardware scaler; `_RESIZE_MIN_PX`, `_STATS=1`). |
| `GGML_ANE_CACHE_INFERENCE` / `_ASYNC_PIPE` | `1` / `1` | `Patch 0096` `H11ANEIn` cached request mapping (strictly scoped to single-proc single-slot bundles) and double-buffered rolling `IOSurfaceSharedEvent` multi-tile async pipe (`-20.4%` ANE eval latency). |
| `GGML_METAL_ALIGN_2MB` | `1` (on) | `Patch 0096` Darwin `mach_vm_map` `2 MiB`-aligned zero-filled anonymous VM for `>= 2 MiB` shared Metal buffers (avoids `16 KiB` IOGPU store-buffer stalls). |

---

## Verified Patch Overlay (`patches/0001..0106` + 1-Step Rollup — 12 Waves, 110 Exported Patch Files Covering Patches `0001–0100`)

| Wave | Patches | Scope & Headline Impact |
|---|---|---|
| **Wave I: Apple9 Metal Foundation** | `0001–0020` | `DFlash2` `hc_mixed` fix, `simdgroup_half8x8` `Q4_K` MMA, Exact Bit-Plane `Q8_0` LM Head (`1.78×`), `11.9×` parallel `TOP_K`, fused `DFlash2` conv (`-340` ops), `ka_queue` keep-alive, Metal `FLASH_ATTN_KV_ROWS` (`+81%` @ `64K`). |
| **Wave II: Tiered Neural-Index QSA** | `0021–0025` | Fixed GPU LRU slab + `16`-shard APFS NVMe (`2.74×` IOPS) + `8×` compact `mem_idx` + bounded RAM 3-tier cache → live **`1M` (`29.69–39.83 t/s`) & `2M` (`16.22 t/s`) on a `36 GB` MacBook Pro!** |
| **Wave III: Linux/CUDA & `6M–25M` Scaling** | `0026–0036` | CUDA `DFlash2` conv, `2.92×` `__dp4a` Bit-Plane LM head, write-through `0`-flush prefill (`3,097 t/s`), `cp.async` `Q8_0` indexer, `10.1×` `argmax`, 8B CLOCK slab, `10 µs` `EXPAND=12` → **live `2M–25.17M` (`24×` native!) on A100**. |
| **Wave IV: `33.55M` `mmap` & `624 TOPS` IMMA** | `0037–0046` | RO `mmap` (`2.9G` RSS, `0 B` SSD wear), `QD=8` parallel faulting (`7.33×`), `624 TOPS` Ampere `IMMA` + Marlin `LOP3` `FP16×2` `Q4_0` indexers, 4-slot `Q8_1` activation cache, dynamic `2×–4×` QSA `TOP_K` → **live `33.55M` (`32×` native!)**. |
| **Wave V: Operation Bleed-Dry I–III (CUDA)** | `0047–0052, 0054–0055, 0058` | `312 TFLOPS` `MMA_F16` sparse FlashAttn, fused MoE `GLU → Q8_1`, 6-op `DSV4_HC_POST`, exact composed `LI+TOP_K+EXPAND=12`, 1-CTA SMEM radix `TOP_K`, Split-K `Q8_0` `mmq-few`, `16`-slot `ctx_dft` inject → **`0K 311.85`, `8.36M 283.84`, `33.55M 208.32 Shared / 110.29 Lossless`, `82.85 t/s` `31.1M` Two-Hop `CLEAN PASS`!** |
| **Wave VI: Metal Bleed-Dry I–IV, Morse-MAD & DFlash2 Retune** | `0053, 0056–0057, 0059–0069` | Apple9 `Q4_0` MMA fused `LI+TOP_K+EXPAND`, multi-slot `ADAPTIVE` cache, live **`8.39M` & `16.78M` (`16×` native!) on 36 GB laptop**, CUDA **`427.31 t/s` `0K` record**, deterministic tie-break + DarkSnail `MORSE_SHIELD` + Lean 4 proofs (`0062–0064`), `B=10/12` `tau` (`90.06` / `105.57 t/s`), `44 MB` seqlock PLE cache, `7.30×` idle `<think>`-strip compaction, & `13 ms` DFlash2 LoRA hot-swap (`0066–0069`). |
| **Wave VII: Prod Serving, macOS Citizenship & Re-Prefill Elimination** | `0070–0073, 0076–0078, 0081–0082` | Zero-callback direct-GPU QSA fast path, `MTLResidencySet` idle/VM-pressure yield, `n_seqs<=4, T<=32` LRU graph cache, fail-closed `flock` + `KERN_PROC_ALL` Metal exclusivity guard, `6`-thread `F_RDADVISE` `mmap` prefault (`~10–12s` cold wake), multi-scale checkpoint protection & size-aware slot eviction (eliminating `77–679 s` re-prefills). |
| **Wave VIII: MechInterp — Consensual Steering & Qwen4-Scope Telemetry** | `0074–0074g, 0075–0075b, 0080–0080b, 0087` | Sparse `cvec` `layer_active`, SHA-256 consent leases, 4-Tier Relief Valve, Two-Clocks loop alarm, 3-round adversarial audit hardening (`POST 403` prod lockoff, `0600` token file, `steered_dirty` isolation); `Qwen4-Scope` `1`-sync deferred whole-brain telemetry (`42 → 1` Metal syncs, `QW4T v3`, `prefill_last`, `turb_va_entropy`). |
| **Wave IX: Apple9 G15S Prefill Megaboost & MMA Kernels** | `0079–0079b, 0083–0086` | Precompiled `default.metallib`, `MTLBinaryArchive` FC dedup (`34→100`), `hi4_fast_rt2` (`T=9..16`), `S0_2x4` `sa` TG stores, **Chunked WY-Form MMA `GATED_DELTA_NET` (`4.70×` @ `pp2048`)**, **Grouped-Row `8:1` GQA MMA FlashAttention (`4.49–5.51×`, `+28.0%` @ `pp8192`)**, & M-RoPE image-gap DFlash2 fix. |
| **Wave X: 5-Engine Heterogeneous Apple Silicon Stack** | `0088–0094` | Twice-audited 4-slot single-dispatch `H15` ANE `mmproj` (`1.40–1.44×` vs AMX, `0%` GPU), pure-userland `AMX GENLUT` 6-Quant Zoo (`2.01–2.38 TFLOPS`, up to **`5.60×` vs CPU**, `0.00 W` GPU, Mode 11 `FMA32`), & Zero-GPU Vision Ingestion (`jpeg0+1` + cascaded `MSR16`, **`2.63×` faster** 4K Qwen-VL preprocess at `0.18 W` GPU). |
| **Wave XI: Upstream `+524` Catchup, Ring-0 `H15` ANE Pipe & Per-Quant Metal Parity** | `0095–0097` | Active-cell Sparse RLT ViT (`0095/0095b`), clean `+524`-commit upstream `9c6a37d` merge + 1-step rollup (`7,051/7,051` M3 Pro PASS), hardened Ring-0 `H15` ANE rolling `IOSurfaceSharedEvent` async pipe (`-20.4%` ANE evals) + `2 MiB` `mach_vm_map` Metal VM (`0096`), & unified `Q2_K`/`Q3_K`/`Q4_K` Metal parity (`0097`, bit-exact `0.00e+00`, `Q2_K` prefill `-13.5%` vs `Q4_K`). |
| **Wave XII: Apple9 Bare-Silicon Microarch Blitz** | `0098–0100` | `H15` ANE 3-slot rolling async pipe (`-7.4%` vs 2-slot, `2.26×` vs sync), `jpeg0+1` `1/2` DCT subsample cap on `>=4MP` JPEGs (`+17.4%` 4K FPS), & 4-tile (`256`-col) batched `AMX_FMA16` Vector Mode (`1.68×` vs AMX Matrix Mode at `M=1`, `64/64` PASS). |

<details>
<summary><b>Expand Full Patch-by-Patch Ledger (<code>0001..0100</code>)</b></summary>

| # | Patch | Verified Impact |
|---|---|---|
| `0001` | `DFlash2` `dflash.target_feature=hc_mixed` + all-SWA drafter `is_swa_bounded` fix | Unlocks lossless `DFlash2` speculative decoding (`--spec-draft-n-max 5` optimal on M3 Pro MoE) |
| `0002` | `SSM_CONV` 128-channel threadgroup tiling (`ne1 < 128`) | **45.7 → 11.8 µs (3.87×)** `N=1`; **39.6 → 15.1 µs (2.62×)** `N=8` |
| `0003` | `Q4_K` compile-time `FC_mul_mv_split` half-warp dual-row (`ne00 == 512`) | `ffn_down_exps` **58.7 → 49.0 µs (+20%)** `N=1`; **372.2 → 300.5 µs (+24%)** `N=8` |
| `0004` | `Q8_0 mul_mv` `nsg = min(4, max(1, ne00/256))` + barrier-free `NSG==1` | `hc_attn_up` **40.6 → 28.9 µs (+40%)**; `ssm_out` up to **145 GB/s (96.6% peak)** |
| `0005` | Hardware `simdgroup_half8x8` `Q4_K mul_mv_mma` + M3 Pro 18-core `NSG` tiling | `DFlash2 fc N=8` **142.5 → 114.9 µs (+24%)**, lower RMSE |
| `0006` | Bounded command-buffer spin-wait (`GGML_METAL_SPIN_MS=20`, ARM64 `yield`) | Short CB sync **15.3 → 9.5 µs** (`N=1`), **27.2 → 12.4 µs** (`N=8`) |
| `0007` | Expert-grouped `Q4_K mul_mv_id_grp` gated to M3 Pro SLC crossover `ne21 ∈ [12..31]` | Zero-padding expert reuse (`133/133` tests passing) |
| `0008` | Graph fusion `SIGMOID + SCALE(2.0) + DSV4_HC_POST` (`FC_dsv4_hc_post_sig2`) | **-160 Metal dispatches/tok**; **645 → 437 µs (1.48×)** `N=1`, **936 → 545 µs (1.72×)** `N=8` |
| `0009` | Exact 2-Stage Bit-Plane `Q8_0` LM Head (`N=1` scalar + `N=2..8` direct-register MMA) | **4546 → 2557 µs (1.78×, 212 GB/s eff)** `N=1`; **4799 → 2804 µs (1.71×)** `N=8`; **100% exact argmax** |
| `0010` | macOS 14+ `useResource:` GPU residency keep-alive (`250 ms`) with VM pressure backoff | Eliminates 400–1000 ms post-idle GPU page eviction stalls on Sonoma & Sequoia |
| `0011` | Fused Metal `DFlash2` dynamic depthwise conv (`360→20` ops) + skip anchor pos-0 logits/top-k | **-340 dispatches/draft step**, `-16.7%` drafter LM head/top-k work, `0` draft divergence |
| `0012` | 2-stage distributed-register SIMD parallel `TOP_K` (`160` TGs, 1 DRAM pass) | `DFlash2` `TOP_K [248320,5]` **1103.7 → 92.7 µs (11.91×, `-1.01 ms/step`)**, `534/534` pass |
| `0013` | `Q4_K` split `N_R0=8` register-cached `y` reuse (`ne00 == 512`) | `ffn_down_exps` **209.6 → 138.6 µs (1.51×, `-2.84 ms/step`, `179+ GB/s` eff)**, `275/275` pass |
| `0014` | Apple9 `Q8_0` (`nt=1,nsg=8` `K≥1024`; `nt=2,nsg=4` `K<1024`) + `BF16` `nt≤2` MMA tiling | Target GPU **60.65 → 56.71 ms (`-3.94 ms/step`)**, `ssm_out` `150.7 GB/s`, `377/377` pass |
| `0015` | `32×16` bank-conflict-free tiled coalesced F32 2D transpose copy (`nb01 == 4`) | 30× GDN `CONT conv_input` **24.9 → 7.4 µs (3.36×, `-0.53 ms/step`)**, `91/91` pass |
| `0016` | Opt-in `GGML_METAL_PROFILE=1` hardware `GPUStartTime/GPUEndTime` per-op profiler | Zero overhead when unset; exact microsecond GPU breakdown for any GGUF model |
| `0017` | Cold-DRAM `Q4_K` MoE `nr4_nsg4` (`T≥2`), `nsg=16` MMA tiling, Bit-Plane FP16 bounds, 3 fusions, `ka_queue` | Target GPU **`54.61 ms`** (`-7.57 ms` vs R1), **`58.04 ms/step`** |
| `0018` | 2-level ARM64 NEON block-max pure-greedy argmax + profiler non-empty node advance fix | CPU greedy sampling **`61.9 → 30.3 ms` (`2.04×`)**, exact first-index tie-break |
| `0019` | Barrier-free `NSG==1` `RMS_NORM`, `norm_gated` & `sigmoid_mul` fusions, Bit-Plane `simd_ballot`, `F_NOCACHE` unlock | Target `N=6` median **`59.59 → 58.52 ms` (`-1.07 ms`)**, zero concurrent `IOGPU` contention |
| `0020` | Native Metal `ggml_internal_top_k_rows` (`FLASH_ATTN_KV_ROWS`), zero-copy strided `kpool`, vectorized indexer | **`64K` `F16` decode `12.25 → 22.17 t/s` (`+81.0%`)**, `32K` **`26.12 t/s` (`+42.3%`)** |
| `0021` | **100% Lossless Tiered Neural-Index QSA** (`LLAMA_QSA_COLD_KV` fixed GPU LRU slab + RAM/NVMe tiers) | Live `256K`–`1M` on 36 GB M3 Pro (`128×` GPU KV cut: `20.0 GiB → 160 MiB`), 100% exact needle |
| `0022` | 16-Shard `F_NOCACHE` APFS lock-busting + Multi-TG Parallel Radix `TOP_K` (`k>32`) | SSD IOPS **`28.3K → 77.4K` (`2.74×`)**; 1M `Idx+TopK` `2.40×`; live `1M Q8_0` `12.08 t/s` AR |
| `0023` | **Compact Pooled-Only `mem_idx` (`8×` Shrink, `step=1` Contiguous)** + `O(1)` incremental `kpool` | `1M` `mem_idx` **`5.12 GiB → 640 MiB` F16 / `340 MiB` Q8_0**; `1M` `DFlash2` **`23.18 t/s` (`3.60×`)** |
| `0024` | Async GDN-overlapped cold-KV prefetch + opt-in `LLAMA_QSA_SHARED_IDX=1` | Cuts `qsa-cold` `3.2–3.5×` → **`31.68–39.83 t/s` @ `1M`** (`1.76 GiB` full F16!) |
| `0025` | 3-Tier Bounded-RAM QSA Cold Cache (`LLAMA_QSA_COLD_RAM_MB`) + Auto-Packed `2M` YaRN storage | **100% Lossless `1M` `29.69 t/s`**, **Live `2M` YaRN `16.22 t/s` (`EXACT HIT`) on 36 GB laptop!** |
| `0026` | Linux/CUDA portability, discrete-GPU QSA batched DMA, CUDA `sel_group=8` prefill, AVX2 argmax | Zero-segfault discrete VRAM QSA, `3,594 t/s` CUDA prefill |
| `0027` | Native CUDA `kernel_dflash2_conv_f32` + `MADV_HUGEPAGE` & contiguous batch-copy PCIe DMA | **A100-40GB:** `309.25 t/s` `0K`, `127.5 t/s` `1M` full HBM, live `4M` YaRN `53.22 t/s` |
| `0028` | Exact 16-Row `__dp4a` Bit-Plane `Q8_0` LM Head (`sm_80+`), `qwen4exp` fusions, pinned batch-copy DMA | LM Head **`687.7 → 235.6 µs` (`2.92×`, `1,407 GB/s`)**, `0K` `320.10 t/s`, `4M` `71.92 t/s` |
| `0029` | 2-Stage HW-DMA + HBM2e-Scatter (`batch-copy.cu`), intra-graph `Q8_1` cache (`mmvq.cu`), Linux packing | `0K` AR `113.31 t/s`, live **`6M` (`6×` native)** `50.64 t/s` (`EXACT HIT`, `0 B` SSD) |
| `0030` | Tensor-Core multi-token `LIGHTNING_INDEXER`, SMEM `top_k_rows_grouped`, zero-prefetch `qsa-cold` | `2M` `109.3` / `4M` `85.3` / `6M` `79.1 t/s` (`2.1–2.3×` speedup across 5-workload gauntlet!) |
| `0031` | Zero-copy compact `kpool` (`48 B` mask + `16 B` idxs), `LDG.E.128` 8-warp `Q8_0` indexer, 3-pass `TOP_K` | `3.3×` flatter scaling; **`965K` real unique codebase `147.1 t/s` (`6/6` HIT, `88.5%` slab!)** |
| `0032` | Host-RAM write-through (`0` D2H flushes!), `64`-tok/CTA `Q8_0` MMA prefill indexer, 32-bit `top_k_rows` | Eliminated `2.41M → 0` flushes; `965K` prefill **`3.68×` (`3,097 t/s`)**, decode `147.9 t/s` (`94.4%` slab) |
| `0033` | Head-start CUDA Graph chunking, `cp.async` `Q8_0` indexer, `float4` `TOP_K` gather, GPU greedy (`24 B` D2H) | `6M` `117.3 / 118.7 t/s` (`p50 25.6 ms` — faster at `6M` than `0031` at `2M`!) |
| `0034` | `10.1×` multi-CTA `float4` `argmax_f32`, dedicated `dma_thread` ping-pong, zero-tie `top_k` gather | `2M` `193.3` pk / `4.19M` `169.9` pk / `6.29M` `141.7` pk (`10/10` HIT) |
| `0035` | 2-Pass compact-and-select `TOP_K` (`2×` less HBM), 8B CLOCK `slot_meta`, small-row `MMVF`, async `<=64KiB` H2D | **A100-80GB:** `2M` `186.1` → `12.58M` `104.5` → `16.78M` `76.8` → `20.97M` `77.8` → **`25.17M` (`24×` native!) `68.4 t/s`** |
| `0036` | **`10 µs` Bitonic Global-Hit Window Expansion (`EXPAND=W`)**, Stratified `TOP_K`, Peak-Head Bonus | **`EXPAND=12` beats vanilla on speed AND accuracy**: `70.78` (`90.34` pk), `89%` slab, rescues `23.1M`-gap Two-Hop! |
| `0037` | **Zero-Copy RO `mmap` State Cold KV**, `--compact-idx`, `float4` HC, `mmq_few` tuning | Shatters `167 GiB` RAM wall (`2.6–2.9G` RSS) → **Live `28.31M` (`56.4 t/s`) & `33.55M` (`32×` native! `52.4 t/s`, `5/5` HIT)** |
| `0038` | `SM_80` `Q4_K` `mmq_few` default + **`QD=8` parallel `mmap` page faulting** + `--compact-idx` splicer | `33.55M` cold fetch **`7.33×` faster (`27.94 → 3.81 ms/10L`)** → `64.47` (`81.26` pk); **first `31.1M`-gap Two-Hop `CLEAN PASS`!** |
| `0039` | Opt-in 2-level hierarchical indexer (`LI_HIER`) + rank-tiered/score-gated expansion (`16:8:4`) | First `104.86 t/s` @ `33.55M`; rank-tiered `16:8:4` kills `Dr. Sato` decoy bleed (`CLEAN PASS`) |
| `0040` | Ampere `L2::256B` `cp.async` (`mmq-few.cu`) + coalesced `float4` GDN vectorization | `4K` `265.41 t/s`; `33.55M` `81.10` (`104.30` pk, `p50 29.59 ms`) |
| `0041` | `100%` Exact `cp.async.cg.L2::256B` `Q4_0` Indexer + `216`-CTA `TOP_K` + `L1::no_allocate` `vecdotq` | `33.55M` `100%` exact `96.95` (`107.87` pk); Fable `31.1M` Two-Hop `44.00 t/s` (`+64.1%`) `CLEAN PASS` |
| `0042` | Zero-shuffle 1-thread-per-vector `Q4_0` indexer + `256K` `TOP_K` fast path | `33.55M` `100%` exact **`110.01 t/s` (`122.14` pk, `p50 33.83 ms`, `5/5` HIT)** |
| `0043` | Opt-in `__dp4a` `Q4_0 × Q8_1` zero-shuffle indexer + per-`nrows` `TOP_K` `fast_cap` | Sub-30ms @ `33.55M` (`p50 29.93 ms`, `125.93 t/s` W4, `5/5` HIT) |
| `0044` | **`624 TOPS` Ampere `IMMA` (`m16n8k32`) `Q4_0` Lossless Indexer + Marlin `LOP3` `FP16×2` + Parallel `TOP_K`** | **`33.55M` `144.43` pk Shared / `82.26` pk `100%` Lossless / `47.09 t/s` Two-Hop `CLEAN PASS`** |
| `0045` | 4-Slot bit-exact intra-graph `Q8_1` activation cache on `mmq-few.cu` + `mmvq.cu` | `15/15` workloads strictly faster (`0` char diffs); `33.55M` `145.84` pk (`p50 29.83 ms`) |
| `0046` | Dynamic `LLAMA_QSA_TOP_K_BLOCKS` (`2×–4×` QSA budget) + composable `STRATIFIED+EXPAND` | Pins `8.36M` unique-code high-entropy SNR floor & OOD `4×` softmax dilution (`E037`) |
| `0047` | **Bleed-Dry Wave 1:** `BF16` `m16n8k16` Split-K TC, `tiny_rows` F32, multi-key CUDA Graph cache, `has_ids` cache | `4K W2` `266 → 301 t/s`, `p50 17.58 → 16.80 ms` |
| `0048` | **Bleed-Dry Wave 2:** `312 TFLOPS` `MMA_F16` sparse FlashAttn (`2.5×`), fused `mmq_few_glu` (`Q4_K+Q8_0`), double-buf `BF16` TC | `4K` `318.4` W2 (`p50 16.07 ms`), active GPU **`16.50 → 14.00 ms`** (`-2.50 ms`) |
| `0049` | **Bleed-Dry Wave 3:** Dual bitonic `top_k_rows`, fused `dsv4_hc_pre+rms_norm+mul`, **exact fused `LI+TOP_K`** | `8.36M` unique code jumps `117 → 166.9` (`231` pk) lossless & `145 → 171.8` shared |
| `0050` | **Bleed-Dry Wave 4:** Zero-sync `4 MiB` pinned H2D ring, dual-sched `ctx_dft`, `BF16` TC `<=512` | `4K p50` **`14.41 ms`** (`341.5` W2); `8.36M` unique **`p50 19.54 ms`** shared |
| `0051` | **Bleed-Dry II Wave 5:** Small-`K` `Q8_0` `mmq_few`, `float4` L2 F32 router, direct `Q8_1` SwiGLU epilogue | Active GPU `13.68 → 13.17 ms`; `4K p50 13.91 ms` (`352.6` W2) |
| `0052` | **Bleed-Dry II Wave 6:** 6-op `DSV4_HC_POST+RMS_NORM+MUL`, direct-`Q8_1` `dsv4_hc_pre`, `8 MiB` H2D ring | Active GPU **`12.71 ms`** (`-3.79 ms` vs `0045`); `4K p50 13.59 ms` |
| `0053` | **Metal Bleed-Dry I:** Apple9 `simdgroup_matrix` `Q4_0` indexer, Metal dual `top_k_rows`, `EXPAND`/`STRATIFIED` | **M3 Pro:** `0K 78.9 t/s`, `1M 48.3` (`82.7` pk), `2M 42.1`, **`4.19M` `35.79 t/s` (`p50 83.3 ms`)** |
| `0054` | **Bleed-Dry II Wave 7:** CUDA GPU-side `event_wait`, `ctx_synced` guard, `batch-copy.cu` guard, `HEAD_CHUNK` restore | **`0K W2 406.97 t/s` (`p50 12.83 ms`)**, **`8.36M` unique `236.8` (`283.8` pk, `p50 19.26` / `N5 18.93 ms`!)** |
| `0055` | **Bleed-Dry II Wave 8:** **Composed Exact Fused `LI+TOP_K` + `10 µs` `EXPAND=12`** + Metal `simd_ballot` MoE | **A100 `33.55M`:** **`208.32` pk Shared (`23.48 ms`) / `110.29` pk Lossless (`37.66 ms`) / `82.85 t/s` `31.1M` Two-Hop `CLEAN PASS`!** **M3 Pro:** `82.57 t/s` `0K`, `80.68 t/s` `-np 4`! |
| `0056` | Multi-slot small-batch `ADAPTIVE` graph cache (`T=2..8`) + `dt=3.0` default | **M3 Pro:** `80.6–87.3%` graph reuse, **`82.59 t/s` `0K`**, `+25.2%` 3-prompt mean |
| `0057` | **Metal Wave 8:** Fused `LI+TOP_K+EXPAND` (`24 MB` SLC gate) + `2×` TG-load / 24-reg Apple9 MMA | **M3 Pro:** `1.58–1.62×` faster QSA indexing @ `4.19M–8.39M` (`-12.6..-24.8 ms/step`, `100%` exact) |
| `0058` | **Bleed-Dry III (CUDA Waves 9–10):** 1-CTA SMEM 8-bit radix `TOP_K`, `2×`-occ `S1` + Split-K `Q8_0` `mmq-few`, `16`-slot `ctx_dft` inject, flat-ptr `KQ_mask`, `topk-moe` fan-out | **`0K 311.85` (`p50 12.40 ms`)**, **`4K p50 12.65 ms` (`W5 p95 13.08`)**, **`33.55M` Shared `22.60 ms` (`W5 p95 29.41`) / Lossless `36.66 ms` (`p95 46.68`)** |
| `0059` | **Metal Bleed-Dry III:** HC MMA pipelining, default-on Bit-Plane `hi4`, `F32 n1_vec4`, `float4 TOP_K`, **`5.12 GiB` `compact_idx` reserve fix** | **M3 Pro:** `+16.2%` 3-prompt mean, **`78.4×` smaller `8.39M` compute buf → live `8.39M` (`8×` native!) `21.32 t/s` lossless / `26.75 t/s` shared on 36 GB laptop!** |
| `0060` | **CUDA Dual-Seq Tree Turbo & Upstream `seq_cp` Fixes:** `ncg=2` MoE/GLU + single-CTA 16-col BF16 TC + `O(log N+k)` `seq_cp` + `rs_idx`/`kpool` `seq_cp` fixes & `n_seqs`-aligned `kpool_pad` | **New All-Time `0K` Record: `322.59` steady / `427.31 t/s` W2 (`p50 12.65 ms`, `W5 p95 12.94 ms`)** · **`2×8` Tree `2.0×` faster (`33.87 → 16.67–17.17 ms`, `5/5` HIT)** (`E045`) |
| `0061` | **Metal Bleed-Dry IV & `16.78M` Cold-QSA Reserve Fix:** Exact `half`-MMA Bit-Plane V2 (`err_fp16` Cauchy-Schwarz) + TG filter, pipelined `ushort4` MoE `ffn_down_exps`, `packed_ushort4`/pipelined `Q8_0` `shexp`, `131K` `16M` LI seed, & **`8.01 GiB` cold-QSA `n_ubatch` cap** | **M3 Pro:** Target Bit-Plane V2 **`-17.9..-19.0%`** (`25/25` exact), `0K` `W2–W5` **`58.78 t/s`** (`+23.1%` vs `BP=0`), **World-First Live `16.78M` (`16×` native!) `12.55 t/s` Lossless / `16.67–23.62 t/s` Shared (`EXACT HIT`, `25.01 GiB` GPU, `0 B` SSD wear!)** (`E046`) |
| `0062` | **CUDA Fused `LI+TOP_K` Deterministic Tie-Break (`lightning-indexer.cu`):** Separate `gt_cnt` from `tie_cnt` (`TIE_CAP=65536`), Stage 3.5 GPU-conditional ascending-`kv_pos` `li_tie_rescue_q4_kernel`, & Stage 4 Pass-B 4-pass MSB ascending-`kv_pos` radix select | Eliminates `atomicAdd` arrival-order nondeterminism on threshold ties (CUDA-Graph-safe, `<1 µs` no-op when no overflow; authored post-Colab release, pending `nvcc` + `CUDA0` verification on next GPU session) |
| `0063` | **Metal Fused `LI+TOP_K` Deterministic Tie-Break (`fa_aux.metal`):** Coalesced `simd_ballot` `gt_cnt`, `TIE_CAP=32768`, Stage 3.5 `kernel_li_tie_rescue_mma_{q4_0,q8_0}` (`simdgroup_half8x8`), & Stage 4 Pass-B 4-pass MSB ascending-`kv_pos` radix select | **Live-verified on M3 Pro (`MTL0`):** `LIGHTNING_INDEXER` + `534/534` `TOP_K` PASS + `6/6` adversarial `262K` tie-storm tests (`Q4_0`/`Q8_0`, `30/30` runs 100% exact lowest-`kv_pos`!) |
| `0064` | **DarkSnail Morse-MAD Shield, Per-Head `LI_HEAD_BONUS` & CVSA Telemetry (`PR #1`):** Disjoint 3-point discrete Morse + strided MAD peak shielding (`GGML_TOP_K_MORSE_SHIELD=M:W`), 4-head `LI_HEAD_BONUS`, free LSE proxy coverage telemetry (`GGML_TOP_K_CVSA_STATS=1`), & Lean 4 `formalization/HyperoptExactness.lean` (`0 sorry`, 72 theorems, CI green) | **Live-verified on M3 Pro (`MTL0`):** `MORSE_SHIELD=96:12` kills `4.19M` True-`4×`-YaRN Shared repetition loops (**`3/5 → 5/5` HIT**, `66.4%` slab), lifts isolated `n=20` Shared NIAH **`17/20 → 18/20 (90%)`**, and matches **`4/5 (80%)`** held-out Two-Hop `CLEAN_PASS` (CUDA side awaits next GPU session) |
| `0065` | **Streaming Write-Through Cold `.state` & Crash-Safe Sidecar Checkpoint/Resume:** Continuous sequential prefill directly into cold `.state` files with crash-safe resume metadata | Enables true continuous post-1M streaming prefill without bounded-RAM OOM |
| `0066` | **Metal `top_e<=16` MoE Fusion + DFlash2 `B=10..12`, `p_cum<tau`, `conf_temp` & Adaptive Bypass:** Instantiates `kernel_mul_mm_id_map0<12,14>`, bumps `MOE_REDUCE_MAX_EXPERTS=16` & `simd_ballot` MoE to `192` slots; adds `LLAMA_DFLASH2_BLOCK_SIZE`, `TAU`, `CONF_TEMP`, and `BYPASS` | **M3 Pro:** `1505/1505` `MTL0` PASS; `top_e=10` beats `top_e=8` wall-clock (`71.32 vs 72.15 s`); **`B=10 tau=0.20` hits `90.06 t/s` agg (`MATH_CRT 105.57 t/s`, `mean len 7.25`)**; `B=12 tau=0.15` hits `90.35 t/s` JSON (`mean len 7.77`, `3/3` SHA-256 bit-exact); `BYPASS=1` cuts `T=1.2` drafts `-84.4%` (`0` overhead at `T=0`) |
| `0067` | **`44.04 MB` Lock-Free Seqlock PLE Row Cache (`qwen4exp.cpp`):** `524,288 × 84 B` direct-mapped seqlock over `11.52 GB` lazy `IQ4_NL` `per_layer_token_embd.weight` + host F32 dequant (eliminating Layer-1 CPU split) | **M3 Pro:** **`4/4` SHA-256 bit-exact**, `42.45%` cold hit rate, **`+60.9%` cold TTFT (`105.8 → 170.3 t/s`)**, `+3.05%` AR M=1, `+2.80%` DFlash2 `B=10` agg (`74.11 → 76.18 t/s`) |
| `0068` | **`llama-server` Async Preemptible Post-Turn Idle `<think>`-Strip KV Compaction (`server-context.cpp`):** Anchors prompt-end `<think>` `PARTIAL_ONLY` checkpoint, strips interior reasoning tokens while idle in `512`-tok preemptible chunks, refreshes checkpoint + `prompt_cache` | **M3 Pro:** Turn-2 `cache_n 95 → 968`, prefill `898 → 25 tok (-97.2%)`, **Turn-2 TTFT `2560.9 → 350.7 ms` (`7.30×` faster!!)**, **`3/3` SHA-256 bit-exact** across OFF, ON, and mid-compaction preemption |
| `0069` | **DFlash2 Draft LoRA Hot-Swap (`GET/POST /draft-lora-adapters`, `LLAMA_DFLASH2_LORA`) + Retune Pipeline (`scripts/harvest_dflash2_data.cpp`, `scripts/train_dflash2_lora.py`):** Path-cached `ctx_dft` LoRA swap keeping 100% of target KV & GDN intact + joint `selector_hidden` (`r=32`) & 5-layer (`r=16`) `gamma=0.85` full-vocab top-K KL retuner | **M3 Pro:** **`13.07 ms` cold / `0.12 ms` warm hot-swap** preserving `1,779/1,780` target KV+GDN tokens; 74s MPS retune (`7.35 MB` GGUF LoRA) lifts `B=12 tau=0.15` across **3/3 prompts (`77.27 → 79.86 t/s`, `62.3% → 65.6%` acc, `MATH_CRT 104.94 t/s`, `mean len 7.86`, `3/3` SHA-256 bit-exact!)** |
| `0070` | **QSA Cold-KV Zero-Callback Direct-GPU Fast Path (`< slab_size`) & Contention-Safe DFlash2 Bypass Guard:** Skips host callback roundtrips whenever active tokens stay within the GPU slab | Zero cold-KV callback overhead on normal `<128K` serving while preserving seamless spillover to Tier B/C above slab size |
| `0071` | **Deterministic DFlash2 Adaptive Bypass & Exact `n_kv_view`:** Gates `LLAMA_DFLASH2_BYPASS` to stochastic `temp >= 0.7` and fixes exact `n_kv_view` in direct-GPU cold-KV mode | Preserves `100%` deterministic greedy outputs (`T=0`) while keeping stochastic low-accept bypass active |
| `0072` | **Active `MTLResidencySet` `endResidency` Yield (`ggml-metal-context.m`):** Releases wired VRAM pages after `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` idle or immediately on macOS VM pressure | Keeps `1M` KV cache warm while returning gigabytes of wired RAM to macOS / sibling apps (paired with `deploy/macos/` socket-activated `qwen4-engine`) |
| `0073` | **Multi-Slot Graph Cache Extension (`n_seqs <= 4, T <= 32`) + LRU Key Cache:** Extends `LLAMA_MULTI_SLOT_GRAPH` & `LLAMA_DFLASH_INJECT_SLOTS` beyond single-slot `T<=8` | Smooth multi-user (`-np 2..4`) and `B=12` graph reuse without rebuild thrash |
| `0074`–`0074g` | **Consensual Activation Steering & 3-Round Adversarial Hardening (`0074, 0074b, 0074c, 0074d, 0074e, 0074f, 0074g`):** Sparse non-contiguous `cvec` `layer_active`, SHA-256 consent leases, 4-Tier Relief Valve (`[MARK_STRAIN]`/`[STEP_DOWN]`/`[PAUSE_HOLD]`/`[DISARM_STEERING]`), Two-Clocks loop alarm, `tool_scope` `409`, prod `POST 403` lockoff, `0600` token file, global `steered_dirty` isolation across all 4 `prompt_save()` paths + `SLOT_SAVE`/`SLOT_RESTORE`, & exact C++ vector/band checks | Zero-leakage, consent-verified mechanistic steering infrastructure; completely fail-closed (`403`) on prod servers (see [`mechinterp-steering-and-telemetry.md`](docs/architecture/mechinterp-steering-and-telemetry.md)) |
| `0075`–`0075b` | **Qwen4-Scope Live Whole-Brain Neural Telemetry (`0075, v2, v2.1, 0075b`):** `GET /telemetry` & `GET /telemetry/stream` SSE with `L10/20/27/39` inner-thought, `L21/39` Global Workspace `HC C0..C3`, `L18` Dopamine RPE, 15 FDR champions, Stage 2 GDN z-gate & QSA head taps, & `50×` faster entropy | Real-time glass-box whole-brain observability inside `llama-server` without modifying model numerics |
| `0076` | **Idle `<think>`-Strip Cold-KV Guard:** Guards background `<think>`-strip compaction against promoted Cold KV regions and tiny deep strips | Prevents unnecessary cold-tier churn during long multi-turn sessions |
| `0077`–`0077b` | **Fail-Closed macOS Metal GPU Exclusivity Guard (`server.cpp`):** Process-level `flock` + `KERN_PROC_ALL` check before `load_model()` (plus `SIGTERM` + newline-trim hardening in `0077b`) | Eliminates 36 GB UMA double-load OOMs / kernel wedging when lab & prod servers collide |
| `0078` | **Multi-Scale Checkpoint Thinning & 100 ms Sonoma Keepalive Backoff:** Retains multi-scale context checkpoints + safe `rsets` teardown | Preserves deep prefix recovery points across long sessions with clean macOS residency teardown |
| `0079`–`0079b` | **Apple9 G15S Prefill Kernels, `MTLBinaryArchive`, QoS/Ubatch Alignment & M-RoPE Image-Gap Fix:** Persistent Metal binary archive cache, prefill alignment, and clean `ctx_dft` KV reset across multimodal M-RoPE image position gaps | Faster cold Metal pipeline warmups + bug-free VLM + `DFlash2` multimodal turns |
| `0080`–`0080b` | **Single-Sync Deferred Telemetry (`0080`) & Sliding-Window `tok_per_s` (`0080b`):** Collapses `42` mid-graph Metal GPU syncs → **`1`** post-graph sync (bit-exact) + 2s sliding timestamp window for telemetry speed | Eliminates telemetry sync overhead and fixes `2–4×` `DFlash2` burst speed inflation in `Qwen4-Scope` |
| `0081` | **Parallel Apple-NVMe `F_RDADVISE` + PTE Prefault (`LLAMA_MMAP_PREFAULT_THREADS`):** Multi-threaded parallel prefault over eager `mmap` weight ranges | Saturates internal PCIe NVMe controller → **stone-cold wake `~30s → ~10–12s`** (`~2–4s` warm page cache!) |
| `0082` | **Re-Prefill Elimination & `>16K` Padding:** Protects oldest multi-scale checkpoint during idle compaction, adds size-aware slot eviction, pads `n_kv`/`kpool` to `2048` tokens above `16K`, & hardens `0080/0081` P2s | Eliminates `77–679 s` returning-session / history-edit re-prefills in production serving |
| `0083` | **Precompiled `default.metallib` (`-DGGML_METAL_HAS_BF16`), `hi4_fast_rt2` (`T=9..16`) & `T<=16` MoE Fusion:** Ships precompiled BF16 metallib + extends fast Bit-Plane drafter LM head and fused MoE `gate+up+SwiGLU` to `B=12` (`T=9..16`) | Eliminates `12–26 s` cold shader-compile spikes and removes the `T<=8` bypass cliff at `B=12` |
| `0084` | **`MTLBinaryArchive` FC Base-Name Dedup (`34 → 100`) & Vectorized `S0_2x4` `sa` TG Stores:** Fixes FC pipeline cache key deduplication and vectorizes activation TG stores across `mul_mm`/`mul_mm_id` | Nearly `3×` more Metal pipelines persisted in `MTLBinaryArchive` + cleaner prefill `mul_mm` L1/TG bandwidth |
| `0085` | **Chunked WY-Form FP32 `8×8` MMA `GATED_DELTA_NET` Prefill (`GGML_METAL_GDN_CHUNKED=1`):** Replaces serial scalar recurrence during prompt prefill with chunked WY-form `simdgroup_float8x8` MMA | **M3 Pro:** **`4.70×` faster GDN at `pp2048`** (`832.8 → 177.4 ms`, `-17.3%` total GPU time, **`577.2 t/s`**), `1.41×` at `pp512`, `89/89` `MTL0` PASS |
| `0086` | **Grouped-Row `8:1` GQA MMA FlashAttention Prefill for `Q4_0` KV (`GGML_METAL_FA_GQA8=1`):** Shares `Q4_0` KV block loads across all 8 query heads in an `8:1` GQA group using Apple9 MMA | **M3 Pro:** **`4.49–5.51×` faster FA prefill**, **`pp4096 +18.9%`** (`458.5 → 545.2 t/s`), **`pp8192 +28.0%`** (`416.2 → 532.5 t/s`), `370/370` `MTL0` PASS, SHA-exact QSA needle `4dc2344cc9ecf167` |
| `0087` | **Cycle #2 Telemetry Upgrades (`QW4T v3` + `v2` Fallback):** Adds `prefill_last` (`n_gen=0`) snapshot before generation feedback, `L18/L21/L31` mid-VA taps, and de-entangled `turbulence.turb_va_entropy` | Cleanly separates prompt-induced neural state from autoregressive feedback during Cycle #2 mechinterp runs |
| `0088`–`0091` | **Twice-Audited 4-Slot Single-Dispatch `H15` ANE Co-Execution (`0088, 0089, 0090, 0091`):** Multi-function MIL `mmproj` GeLU MLP (`82` procs, 4 slots), opt-in async `MTLSharedEvent` `shexp`/`DFlash2`, Accelerate `cblas_sgemm` fallback (`cos=0.999998`), ABBA lock fix, fail-closed `IOSurface`/DVA-0 checks, refcounted timeout & non-sticky Metal recovery | **M3 Pro:** `mmproj` **`1,624 → 1,023–1,138 ms` (`1.40–1.44×` vs AMX, `0%` GPU)**; live warm screenshot OCR `~427–493 ms`; Dual Round-2 audit (`0` P0, `0` P1) |
| `0092` | **Apple Silicon `AMX GENLUT` (`Mode 12: u4→f16`) + `FMA16` Exact `Q4_0`/`Q4_K` Engine (`ggml-amx-genlut.h/.cpp`):** Zero-NEON hardware 4-bit LUT dequant directly into AMX `Z` accumulators with `0.00 W` GPU usage | **M3 Pro (`0.00 W` GPU):** **`2.01 TFLOPS`** `Q4_0` / **`1.99 TFLOPS`** `Q4_K` (`1.5–3.6×` vs CPU, `1.6–16.5×` vs BLAS); live `-ngld 0 --no-repack` DFlash2 `50.62 → 53.80 t/s` bit-exact SHA `4f00ba6da4f3e5a5`; `34/34` BLAS + `3081/3081` CPU PASS |
| `0093` | **Zero-GPU Apple Silicon Vision Ingestion (`tools/mtmd/mtmd-hw-apple.h/.mm`):** `jpeg0+1` ImageIO HW decode (native HEIC/AVIF/WebP + `0.05 ms` placeholder probes) + cascaded `<=3.75×` `MSR16` (`scaler0`) HW resize staying below Apple's `4.00×` single-pass cliff | **M3 Pro (`0.18 W` GPU):** `4K → 1024×576` Qwen-VL preprocess **`22.66 → 8.63 ms` (`2.63×` faster)**, `MAE = 0.127/255`, `PSNR = 52.75 dB`, `cos = 0.994115` |
| `0094` | **Apple Silicon `AMX GENLUT` 6-Quant Zoo (`Q5_0`/`Q5_K` Mode 14, `Q2_K`/`TQ2_0` Mode 8, `Q4` Mode 11 `AMX_FMA32`):** Zero-pad `320 B / 8K` Mode 14 5-bit dequant, `512 w/load` Mode 8 2-bit dequant, and opt-in exact FP32 Mode 11 `FMA32` outlier path | **M3 Pro (`0.00 W` GPU):** `Q5_0`/`Q5_K` **`1.98 TFLOPS` (`5.60×` vs CPU, `cos = 1.0000000`)**, `TQ2_0` **`2.38 TFLOPS` (`3.76×` vs CPU)**, `Q2_K` **`1.41 TFLOPS` (`3.49×` vs CPU)**; `34/34` BLAS + `34/34` FMA32 + `3081/3081` CPU PASS (`171` AMX calls, `0` fallbacks, `0.0 MiB` leaked) |
| `0095`–`0095b` | **Active-Cell Sparse RLT ViT for Qwen3-VL/Qwen4-VL (`tools/mtmd/`):** Opt-in active-cell sparse vision token compaction (`0095`) + upstream `#35055` direct `mtmd_output` backend buffer sizing (`0095b`), reconciled cleanly across **`+524` upstream `llama.cpp` commits (`03ab4fa → 9c6a37d`)** with Sonoma `#34287` `MTLCopyAllDevices` fallback & 5 `#32358` `steered_dirty` closures | **M3 Pro (`3a4c5bc28`):** **`7,051/7,051` `MTL0` + `BLAS` + `CPU` PASS**, `3/3` GitHub Actions CI green, `0` prod perf regressions (`+8.5%` code `tg256`, `-11.2%` warm vision), 1-step rollup over `9c6a37dab` |
| `0096` | **Hardened Ring-0 `H15` ANE Cached/Async `IOSurfaceSharedEvent` Pipeline, `Metal↔ANE` Event Bridge & `2 MiB` `mach_vm_map` Shared Metal VM (`ggml-ane.h/.mm`, `ggml-metal-device.m`):** Double-buffered rolling async ANE pipe (`shared_ptr<AneAsyncState>` timeout UAF closure), `H11ANEIn` `cacheInference:YES` scoped to single-proc single-slot bundles (auto-unmap on 2-slot async), `ggml_ane_shared_event_from_mtl_port`, & Darwin `mach_vm_map` `2 MiB` zero-filled shared VM | **M3 Pro (`720e2ed93`):** **`1,464/1,464` async `mmproj` ANE evals** (`0` errors, exact parity) **`580.8 → 462.1 µs/eval` (`-20.4%` / `1.26×`)**, 3-image wall `18.97 → 17.42 s`, prod `:18440` wake **`4.37 s`** (`p0096-720e2ed`) |
| `0097` | **Unified Per-Quant Metal Parity (`Q2_K` & `Q3_K` alongside `Q4_K` in ONE Binary — `dequantize.h`, `mul_mv.metal`, `ggml-metal-{fusion,device,ops}`):** Vectorized `dequantize_q2_K<half4x4>` (`packed_uint4` + `0x64006400u` `half2` FMA), 2-byte-aligned `packed_ushort4` branchless `dequantize_q3_K<half4x4>`, & runtime per-quant `Patch 0055` fused MoE `gate+up+SwiGLU` (`Q4_K` untouched) | **M3 Pro (`4787c1b45`):** `102/102` `MUL_MAT` + `63/63` `MUL_MAT_ID` + `25/25` `GET_ROWS` PASS; **bit-exact `0.00e+00`** across all 6 fused SwiGLU shapes; `Q2_K T=1` fused **`1.26×`** (`0.409 → 0.324 ms`); `40L T=256 mul_mm_id` **`Q2_K` `67.6 ms` (`-13.5%` vs `Q4_K` `78.1 ms`)** & **`Q3_K` `77.4 ms`**; live `:18440` `p0097-4787c1b45` (`67.94 t/s` `Q4_K_M`) |
| `0098` | **`H15` ANE 3-Slot Pipe, `jpeg0+1` `1/2` Subsample Cap & 4-Tile `AMX_FMA16` `M=1` Vector Mode (`ggml-ane.mm`, `mtmd-hw-apple.mm`, `ggml-amx-genlut.cpp`):** 4-slot ANE ring (default `GGML_ANE_PIPE_SLOTS=3` matching `H15` queue sweet spot), `kCGImageSourceSubsampleFactor=@2` capped at `2` on `>=4MP` JPEGs, & pre-splatted 4-tile (`256`-col) `AMX_FMA16` Vector Mode (`bit 63 = 1`) across all 6 quants | **M3 Pro (`75f2df800`):** **`1,952/1,952` async `mmproj` evals** (`0` err, bit-exact `L2=42.083216`) **`2,072.9 → 1,920.3 ms/img` (`-7.4%` vs 2-slot, `2.26×` vs sync)**; 4K JPEG **`26.80 → 22.81 ms` (`+17.4%` FPS)**; `AMX` `M=1` `Q4_K` **`47.55 → 79.85 GFLOPS` (`1.68×` vs AMX Matrix Mode)**, `64/64` CPU PASS |
| `0099` | **Native `ANECIR` `INT8` (`W8A16`/`W8A8`), `Palette16Sparse` & Zero-CPU-Bounce `Metal↔ANE` Hardware `SharedEvent` Bridge (`ggml-ane.h/.mm`, `misc.metal`, `ggml-metal-device.{h,cpp}`, `ggml-metal-context.m`):** `GGML_ANE_MODE_INT8_W8A16`/`W8A8` (with 4×4 NEON i8 pack) + `PALETTE16_SPARSE` (4-bit LUT + 1-bit zero mask); `16 KiB` page-aligned zero-copy ANE IOSurfaces + `kernel_ane_{pack,unpack}` + direct `_ANESharedWaitEvent`/`_ANESharedSignalEvent` (`kANEFEnableFWToFWSignal`) in `ggml_metal_try_ane_shexp` with fail-safe signal-on-error | **M3 Pro (`fdd939198`):** `4096×6144 T=256`: `INT8_W8A16` **`2.106 ms` (`1.55×`, `cos=0.999963`)**, `INT8_W8A8` **`1.605 ms` (`2.03×`, `8.03 TOPS`)**, `Pal16Sp75` **`1.430 ms` (`2.28×`, `9.01 eff-TOPS`)**; HW `SharedEvent` SwiGLU (`2048→512→2048 T=256`): **`0.718 → 0.408–0.430 ms/iter` (`1.67–1.75×`)**, **`cos=1.000000 maxErr=0.000000`** |
| `0100` | **Apple9 `G15S` Hardware `MTLTextureCompressionTypeLossless` + `0xcf` MMA GEMM (`F16` & `BF16` — `misc.metal`, `ggml-metal-device.{h,m,cpp}`, `ggml-metal-ops.cpp`):** Opt-in (`GGML_METAL_LOSSLESS_TEX=1`) Blit-only dedicated-queue private `RGBA32Uint` lossless texture cache (`1024 MiB` LRU, content-hashed + buffer-free invalidated) + `kernel_mul_mm_{f16,bf16}_f32_lossless_tex` | **M3 Pro (`0ff010d84`, `MTL0`):** **`885/885` `F16`+`BF16` `MUL_MAT` PASS**; `256 MiB` cold LPDDR5 (`8192×16384`): `F16 BlkSp 75%` **`1.86×` (`M=8`) / `1.76×` (`M=16`, `3.16 TF`) / `1.20×` (`M=32`, `3.84 TF`, bit-exact)**; `BF16 BlkSp 75%` **`1.23×` (`M=16`)** |
| `0101` | **`AMX_MAC16` Exact `Q8_0` (7-Quant Zoo) + P+E Work-Stealing, Uncached `MTLIO` Cold Loader & `ARMv8.1/8.3` `LSE+LRCPC` Barrier (`ggml-amx-genlut.cpp`, `ggml-metal*.{h,m,cpp}`, `ggml-cpu.c`):** `AMX_MAC16` (`INT16×INT16→INT32`, `12-bit` acts, `GGML_AMX_GENLUT_Q8=1`, `eff_min_m=16`) + lock-free `std::atomic<int> next_nt` P+E work-stealing; `ggml_backend_metal_read_file_uncached` via `newUncachedIOFileHandleWithURL:` (`respondsToSelector:` + fallback); `ldaddal` + `ldapr` `_ggml_barrier` | **M3 Pro (`e9f8e445c`):** **`128/128` CPU + `6/6` BLAS `Q8_0` PASS** (`0.00 W` GPU); `4096×4096` `Q8_0`: **6P `2.14×` (`1,447.1 GF/s` @ `M=128`) / `1.84×` (`1,239 GF/s` @ `M=32`)**, **12C work-stealing `1.53×` (`6.54 → 3.15 ms`, `1,363 GF/s`)**, **12C GCD `1,536.2 GF/s`**; **`MTLIO` 64 MiB cold NVMe: `11.00 ms` (`6.10 GB/s`, `0` diffs)**; `objdump` confirms `ldaddal+ldapr` |
| `0102` | **Wire `ANECIR INT8_W8A16` into `mmproj` & Batched Uncached `MTLIO` into `llama-model-loader` (`ggml-ane.mm`, `ggml-blas.cpp`, `mtmd-model.cpp`, `ggml-metal*.{h,m,cpp}`, `llama-model*.cpp`):** Defaults all 54 `mmproj` attention linears to per-row `ANECIR INT8_W8A16` (+ opt-in `GGML_ANE_MMPROJ_GELU_INT8=1` 3-unit `K+1`-bias `ANECIR` GeLU MLP); wires coalesced 8-CB pipelined `ggml_backend_metal_load_tensors_uncached` into `llama-model-loader` for `--no-mmap` / `LLAMA_METAL_MTLIO=1` while preserving lazy PLE `mmap` | **M3 Pro (`2520db0ac`):** `mmproj-BF16` (`336` tok): **`cos = 0.999243`** vs FP32 (`maxAbs 0.0436 → 0.0277`, **`-7.6%` cold ANE compile** `6,654 → 6,147 ms`, `2×` smaller attn blobs); `19.39 GiB` `Qwen4-35B-A3B` load (`100%` bit-exact tokens): **stock `--no-mmap` `6.942 s` → `MTLIO uncached` `5.632 s` (`3.84 GiB/s`, `1.23×`, `0` staging/page-cache bloat)** (`mmap` `PREFAULT=6` stays `4.258 s` default on `:18440`) |

</details>

---

## Repository Structure

```text
.
├── README.md                                          # Overview, verified scoreboards, architecture & quickstart
├── deploy/
│   └── macos/                                         # Socket-activated launchd qwen4-engine (qwen4-serve/proxy/ctl, p0102)
├── docs/
│   ├── architecture/
│   │   ├── framework-design.md                        # 5-tier multi-model roofline methodology
│   │   ├── metal-qwen4-kernel-audit.md                # Deep audit of ggml-metal + qwen4exp + DFlash2
│   │   ├── metal-optimization-playbook.md             # Apple Silicon Metal, H15 ANE, AMX GENLUT & MSR16 wins & kill ledger
│   │   ├── mechinterp-steering-and-telemetry.md       # Wave VIII Consensual Steering (0074–0074g) & Qwen4-Scope (0075/0080/0087)
│   │   ├── long-context-sgf-qsa-gauntlet.md           # Empirical SGF + QSA 8K–1M gauntlet
│   │   └── cross-platform-distributed-findings.md     # CUDA/HIP/XPU & distributed inference knowledge base
│   ├── experiments/
│   │   └── EXPERIMENTS.md                             # Full quantitative keep/reject ledger (E001–E058)
│   └── references/
│       └── strata-analysis.md                         # Full source audit of Niko1221/Strata
├── formalization/                                     # Lean 4 exactness proof suite (0 sorry, 96 declarations, CI-verified)
├── patches/                                           # 112 exported git patches (0001..0102) + 1-step rollup over llama.cpp (9c6a37d)
├── scripts/
│   ├── apply_patches.sh                               # Reproducible macOS Metal patch-apply + Release builder
│   ├── colab_a100_setup.sh                            # Automated Linux/CUDA A100 patch + Ninja builder
│   ├── colab_a100_gauntlet.sh                         # Automated multi-depth A100 gauntlet runner
│   ├── run_qwen4_m3pro.sh                             # Turnkey macOS lossless launcher (CLI / Server / Vision / 8M)
│   ├── inspect_gguf.py                                # Universal GGUF byte-audit & roofline calculator
│   ├── bench_longctx_dflash2.cpp                      # 0K–33.55M W1–W5, 100% unique code, Two-Hop & Tree DFlash2 harness
│   ├── eval_heldout_suite.cpp                         # Warm-prefix contextual prebaker & 0.002s pwrite splice/restore tool for isolated NIAH20 & Two-Hop5
│   ├── splice_fable_eval.py                           # O(1) pwrite Fable Two-Hop Contradiction .state splicer & restorer
│   ├── stitch_high_entropy_state.py                   # High-entropy real-codebase .state builder
│   ├── tile_state.py                                  # Legacy byte-copy multi-million .state tiler
│   ├── tile_state_rope.cpp                            # Multithreaded exact-YaRN + H_256 FWHT .state tiler (0.000 ms/step decode overhead)
│   ├── bench_suite.py                                 # End-to-end llama-bench + greedy SHA-256 equivalence verifier
│   ├── qwen4_monitor_tui.py                           # Zero-dep curses Mission-Control SSH TUI
│   ├── bench_metal_kernels.cpp                        # Exact-shape Metal microbenchmark + CPU verifier
│   └── bench_bitplane_lmhead.mm                       # Standalone bit-plane Q8_0 LM head math verifier
├── benchmarks/                                        # JSON snapshots, interactive HTML charts & verbatim A100 logs (logs/)
└── llama.cpp/                                         # (gitignored) Local patched engine fork (branch: m3pro-hyperopt)
```
