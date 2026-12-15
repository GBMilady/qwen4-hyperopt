# Local Hyperoptimization Inference Framework

Production-grade multi-model local LLM hyperoptimization engine, patch overlay, cross-platform engineering knowledge base, and benchmarking framework.

Currently anchored on **Apple Silicon (M3 Pro · 18-core Apple9 Metal 3 GPU · 36 GB Unified Memory · 150 GB/s · macOS 14.6.1)** with flagship target **`Qwen4-35B-A3B-Cyber-Q4_K_M` (`qwen4exp`) + lossless `DFlash2` speculative decoding**, designed to generalize across dense, MoE, hybrid SSM/attention, VLM, and distributed non-Mac inference deployments **without further weight quantization**.

---

## Core Design Principles

1. **Roofline-First Engineering:** Every model begins with an exact GGUF byte-level audit ([`scripts/inspect_gguf.py`](scripts/inspect_gguf.py)) computing active bytes/token, sparse CPU-offloadable tables, GPU-wired working set, and physical memory-bandwidth ceiling.
2. **Zero Further Quantization:** All optimizations preserve exact weight precision and target output distribution. Any change that alters greedy outputs or degrades KL/perplexity beyond floating-point accumulation noise is rejected and logged.
3. **Hypothesis → Diff → Measure → Verify:** Every kernel tweak, runtime flag, memory-placement rule, and speculative drafter is recorded in [`docs/experiments/EXPERIMENTS.md`](docs/experiments/EXPERIMENTS.md) with reproducible commands, achieved GB/s (% of roofline), negative results, and lossless verification hashes.
4. **Clean Upstream Overlay:** Upstream `llama.cpp` (`03ab4fa`) stays clean; all 36 verified Metal/CUDA/architecture optimizations are exported as reproducible git patches under [`patches/`](patches/) and rebuilt via [`scripts/apply_patches.sh`](scripts/apply_patches.sh) (macOS) or [`scripts/colab_a100_setup.sh`](scripts/colab_a100_setup.sh) (Linux/CUDA).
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
| **Full Stack Live OpenAI Server (`--mode server`, Tachibana live)** | **`78.49 t/s`** thinking (`80.0%` accept) / **`66.10 t/s`** low (`81.3%`) | **`3.05×`** vs stock! | **`171.0%`** | Live `/v1/chat/completions` + KV prefix cache |
| **Multimodal Vision (`mmproj-BF16` + Bit-Plane AR)** | **`28.2 t/s`** gen (`229.5 t/s` img) | `1.10×` | `61.4%` | Accurately read benchmark chart PNG |
| **Long-Context 32K–64K `F16` (`Patch 0020` Metal `FLASH_ATTN_KV_ROWS`)** | **`26.12 t/s`** @ 32K / **`22.17 t/s`** @ 64K | **`1.42×`** @ 32K / **`1.81×`** @ 64K | **`56.9%`** / **`48.3%`** | `10/10` bit-exact `top_k_rows`, `100%` `LIGHTNING_INDEXER` pass |
| **Lossless 256K–1M Tiered QSA AR (`Patches 0021–0022`, `85–160 MiB` GPU Slab)** | **`15.06 t/s`** @ 256K F16 (`2.09 GiB`!) / **`8.21 t/s`** @ 512K / **`12.08 t/s`** @ **1M** `Q8_0` (`3.69 GiB`!) | **`32×–128×` GPU KV RAM cut**, **`2.10×` vs `0021` @ 1M** | Live 1M AR @ **12.1 t/s** on 36 GB! | **100% exact `FALCON-9314-OMEGA` needle @ pos ~80 up to `1,048,064` toks** |
| **Long-Context `DFlash2` 64K–1M (`Patches 0023–0025`, 100% Lossless)** | **`50.00 t/s`** @ 64K F16 / **`37.65 t/s`** @ 256K F16 / **`29.69 t/s`** @ **1M `Q8_0`** (`2.83 GiB`, Tier B `1 GiB`!) / **`20.61 t/s`** @ **1M Full `F16` KV** (`1.78 GiB`!) | **`4.62×` vs `0022` @ 1M** (**faster than stock `0K` `25.71 t/s`!**) | **`109%`** @ 64K / **`82%`** @ 256K / **`64.7%`** @ **1M**! | **100% bit-exact on real 10K prompt; `5/5` `EXACT HIT` up to 1M!** |
| **LIVE `2,097,152` (2M!) YaRN `DFlash2` (`Patch 0025`, 100% Lossless)** | **`16.22 t/s`** (`215.83 ms/step`, `51.1%` accept) @ **`2,096,640` toks** (`3.55 GiB` phys, `22.8 GiB` auto-packed SSD!) | **`2×` native `1M` training ctx** on a 36 GB laptop! | **`35.3%` of 1-tok roofline at 2 MILLION context!** | **`EXACT HIT` (`FALCON-9314-OMEGA` / `MEMO-0001` / `CONFIDENTIAL`)** |
| **Long-Context `DFlash2` 1M + Opt-In `--shared-idx` (`Patches 0024–0025`)** | **`31.68–39.83 t/s`** (`98.5–101.2 ms/step`) @ **1M `Q8_0`** / **`32.49 t/s`** (`112.58 ms/step`) @ **1M Full `F16` KV** (`1.76 GiB`!) | **`4.93×–6.19×` vs `0022` @ 1M** (`3.2×–3.5×` less cold I/O!) | **`86.8%` of 1-tok roofline at 1,048,576 context!** | Strictly opt-in (`EXACT HIT` on `1M-B`/`1M-D`; rare anchor misses on `1M-E`/packed) |

### Live Linux/CUDA Verified Results (`NVIDIA A100-SXM4-40GB` · `1,555 GB/s` HBM2e · `83 GiB` DDR4, `Patches 0001..0034`)

| Profile (`Qwen4-35B-A3B-Cyber-Q4_K_M`, zero further quant) | Prefill Speed | Decode Speed (Steady / Peak) | KV Residency | Lossless / Needle Verification |
|---|---|---|---|---|
| **0K AR (`llama-bench` + `Patches 0028–0029` Fusions+`Q8_1` Cache)** | **`3,657.9 t/s`** (`pp2048`) | **`113.31 t/s`** (`110.25` pre-0028) | 100% HBM2e | `0 B` diff; `-16.4%` `quantize_q8_1`; `100%` `CUDA0` tests PASS |
| **0K AR + Exact `__dp4a` Bit-Plane LM Head (`Patch 0028`)** | — | **`235.6 µs`** LM Head (**`2.92×`** vs `687.7 µs`!) | 100% HBM2e | `211.9 µs` Stage 1 (`1,407 GB/s`!), `7.5 µs` Stage 2, **`+5.2%`** `llama-cli` |
| **0K `DFlash2` (`n_max=5 / 6 / 7`, `Patches 0028–0029`)** | — | **`288.9 / 314.7 / 320.10 t/s`** | 100% HBM2e | `95.0–96.4%` accept (target eval **`533.87 t/s`**!), `100%` BP parity |
| **64K / 256K Full HBM2e (`DFlash2 n_max=5`)** | **`3,475.6`** / **`3,141.1 t/s`** | **`162.3 t/s`** / **`134.5 t/s`** | 100% HBM2e | **`EXACT HIT`** (`FALCON-9314-OMEGA`) |
| **1M (`1,048,576`) Full HBM2e (ZERO offload!)** | **`2,161.2 t/s`** (real 1M prompt!) | **`127.5 t/s`** | **100% HBM2e** (`Patch 0023`!) | **`EXACT HIT`** (`MEMO-0001` / `CONFIDENTIAL`) |
| **REAL 1M Codebase (`965,328` Unique Tok · `128K–256K` Slab)** | **`1,450.6 t/s`** (`128K`) / **`2,308–3,097 t/s`** (`ub1024+`, `0` flushes!) | **`147.87` / `167.65 t/s`** (`100%` lossless!) | `128K–256K` HBM + `10.1G` DDR4 | **`6/6` (100%!) EXACT HIT** @ `0.5/25/50/75/95%` + All-5 Jump · **`94.4%` slab!** |
| **2M (`2,096,673`) YaRN `DFlash2` (`Patch 0034` 5-Workload)** | — | **`139.32` / `181.66 t/s`** lossless · **`144.00` / `187.12 t/s`** shared (**`193.33` peak `n7`!**) | `512K` HBM + `21.4G` DDR4 | **`p50 22.38 / 21.60 ms`**, **`10/10` (100%!) HIT**, `86.0%` slab, `0 B` SSD! |
| **4M (`4,193,825`) YaRN `DFlash2` (`Patch 0034` 5-Workload)** | — | **`129.40` / `169.88 t/s`** lossless · **`119.45` / `157.04 t/s`** shared | `512K` HBM + `42.9G` DDR4 | **`p50 24.86 / 23.51 ms`**, **`10/10` (100%!) EXACT HIT**, `0 B` SSD! |
| **LIVE 6M (`6,290,977`!) YaRN `DFlash2` (`Patch 0034` 5-Workload)** | — | **`119.13` / `137.36 t/s`** lossless · **`121.81` / `141.65 t/s`** shared | `512K` HBM + `63.8G` DDR4 | **`p50 28.31 / 25.14 ms`** (`W5: 27.93 / 25.01 ms`!), **`W1 EXACT HIT`** both, `0 B` SSD! |
| **LIVE 8M (`8,388,126`!) YaRN 3-Tier Boundary (`8×` native!)** | — | `0.99 t/s` (cloud PD-Std IOPS wall) | `256K` HBM + `52G` DDR4 + `85G` NVMe | Zero crash/OOM (`114.6 GB` loaded); pins `6M` as 40GB/83GB RAM ceiling! |
| **2M–4.19M 100% Unique High-Entropy (`Patch 0035`, 1,688 real files)** | **`~3,115 t/s`** (chunked) | **`192.25` / `208.70 t/s`** (`221.7` peak!) @ `2M` · **`147.81` / `140.72 t/s`** (`210.4` peak!) @ `4.19M` | `512K` HBM + `26.7–53.4G` DDR4 | **`86.7%–87.8%` CLOCK slab hit** — faster than tiled filler, `0 B` SSD! |

### Live Linux/CUDA Verified Results (`NVIDIA A100-SXM4-80GB` · `2.0 TB/s` HBM2e · `167 GiB` DDR4, `Patches 0001..0046`, `0 B` SSD Wear)

| Profile (`Qwen4-35B-A3B-Cyber-Q4_K_M`, zero further quant) | Decode Speed (Steady / Peak) | `p50 ms/step` | KV Residency (`0 B` SSD!) | Recall & Honest Audit Verification |
|---|---|---:|---|---|
| **2.10M 100% Native HBM2e (`n_max=5` / `n_max=7` `W5=768`)** | **`169.62` (`242.69` W4!)** `n5` · **`186.14 t/s` (`+21.2%`, `213.8` W2 / `180.4` W5!)** `n7` | `18.04` / `20.21 ms` | **100% HBM2e** (zero splits!) | **`5/5` (100%!) HIT** (`W3_STRICT`), full `block_size=8` win! |
| **6.29M (`6,290,977`, `6×` native)** | **`116.06` (`146.2` W4)** lossless · **`120.64` (`166.1` W2)** shared | `26.47` / `24.14 ms` | `2M` HBM + `63.8G` DDR4 | **`10/10` (100%!) HIT**, `3.79 / 2.65 ms/10L` cold DMA |
| **8.39M (`8,388,129`, `8×` native)** | **`113.95` (`152.6` W4)** lossless · **`109.54` (`147.0` W4)** shared | `28.87` / `26.01 ms` | `2M` HBM + `85.1G` DDR4 | **`W1 EXACT HIT`**, `4.21 / 2.83 ms/10L` cold DMA |
| **8.36M `100% UNIQUE` Real Codebase (`1,942` files, `0%` tiled! · `Patches 0045–0046`)** | **`117.15` (`134.61` peak)** `100%` lossless `IMMA` · **`145.56` (`186.69` peak!!)** shared `FP16×2` · **`83.96–92.51 t/s`** @ `2×` `k=1024` (`4,096` KV rows!) | **`27.73`** / **`22.14 ms`** (`p95 37.8 / 33.3`) | `3.5M` HBM + `56.5G` DDR4 (**`0` NVMe!**) | Prefilled **`5,469 t/s`**; **`84.3%` GPU slab** on unique code; verbatim `8.31M` (`ORION`), `4.18M` (`VALKYRIE`), `501K` (`HERON`) recall; Stage 10B+10C (`6`-arm sweep to `k=2048` / `S=32` / `CoT`) pins high-entropy indexer-SNR & softmax-dilution wall (`E035–E037`). |
| **12.58M (`12,582,433`, `12×` native)** | **`89.22` (`107.9` W4)** lossless · **`104.50` (`138.4` W2)** shared | `35.81` / `30.83 ms` | `1.5M` HBM + `127.5G` DDR4 | **`W1 EXACT HIT`**, `4.59 / 3.49 ms/10L` cold DMA |
| **16.78M (`16,776,737`, `16×` native · `Q8_0 K / Q4_0 V`)** | **`72.39` (`94.7` W2)** lossless · **`76.79` (`111.84` W2!!)** shared | `41.13` / `34.13 ms` | `2M` HBM + `130G` DDR4 | **`10/10` (100%!) HIT** (`Q4_0/Q4_0` ablation also `5/5` HIT!) |
| **20.97M (`20,971,041`, `20×` native · `Q4_0 K / Q4_0 V`)** | **`51.28` (`70.0` W2)** lossless · **`77.75` (`92.27` W4!!)** shared | `52.91` / **`37.93 ms`** | `2M` HBM + `112.5G` DDR4 (`47.9G` VRAM!) | **`5/5` (100%!) HIT** Shared, **`2.27 ms/10L`** cold DMA, `84.3%` slab! |
| **LIVE 25.17M (`25,165,345`, `24×` native!! · `Q4_0 K/V`)** | **`44.74` (`59.4` W2)** lossless · **`70.78` (`90.34` W2!! `Patch 0036v3b` `EXPAND=12`!)** shared | `60.32` / **`41.72–42.65 ms`** | `2M` HBM + `135G` DDR4 (`0 B` SSD!) | **`5/5` (100%!) HIT**, **`89.0%` slab**, **`1.60 ms/10L`** cold DMA! Two-hop `23.1M` gap reached **`Partial`** (both `ROOK-2214-DELTA` + `HERON-0455-KILO` verbatim, `-1.14 ms/step` faster than `0035`; `E025`). |
| **LIVE 28.31M (`28,312,642`, `27×` native!! · `Patch 0037` `mmap`)** | **`56.43` (`69.93` W4!! `60.49` W2)** shared (`n_max=7`, `EXPAND=12`) | **`48.45 ms`** | `2M` HBM + RO `mmap` (`2.6G` RSS, **`0 B` SSD!**) | **`5/5` (100%!) EXACT HIT**, **`91.5%` slab**, `192.7 s` load (`3.4×` faster, shatters `167 GiB` OOM wall; `E026`). |
| **LIVE 33.55M (`33,551,934`, `32×` NATIVE!! · `Patches 0042–0045` `624 TOPS IMMA` + Marlin `FP16×2` + `Q8_1` Cache!!)** | **`110.01`** steady exact FP32 · **`145.84 t/s` W4 PEAK (`29.83 ms` `p50`!!)** Marlin `FP16×2` · **`65.58` (`82.66` W2!! `76.39` W4!!)** `100% LOSSLESS` `IMMA`! | **`29.83`** (`p95 37.72`!) · **`51.79 ms`** (`W2 p95 57.48`!) `100%` lossless | `3.5M` HBM + RO `mmap` (`2.9G` RSS + `138G` OS cache, **`0 B` SSD!**) | **ZERO `LI_HIER` APPROX — `5/5` EXACT HIT**, **`1.77–2.16 ms/10L`** cold KV (**`90.3%` / `95.4%` slab!!**); **Fable `31.1M`-gap Two-Hop: `624 TOPS IMMA` + Rank-Tiered `16:8:4` hits ZERO-DECOY, ZERO-PHANTOM `CLEAN PASS` at `47.09 t/s` (`p50=53.46 ms`, `p95=55.43 ms`!!)** (`E030–E034`). |
| **LIVE 33.55M (`33,551,934`, `32×` NATIVE!! · `Patches 0039+0040` `LI_HIER` Coarse-to-Fine)** | **`81.10` (`104.30` W4!! `97.38` W2!)** `W1–W5` (`16:2048`) · **`104.86 t/s`** (`8:4096:0.15` Two-Hop!) | **`31.09` (`29.59` W5!!)** (`p95 59.41 / 49.14`) | `3.5M` HBM + `70 MiB/L` coarse + RO `mmap` (**`0 B` SSD!**) | **`5/5` (100%!) EXACT HIT** (`16:2048`), indexer `~2.0 ms/step`; `Patch 0041` exact `Q4_0` now beats `LI_HIER` in end-to-end `t/s` (`96.95` vs `81.10`) with zero approximation (`E028–E030`). |

---

## Verified Patch Overlay (`patches/0001..0046`)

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
| `0020` | Native Metal `ggml_internal_top_k_rows` (`FLASH_ATTN_KV_ROWS`), `fa_vec` `n_group=1`/`nwg=1` prefill fix, zero-copy strided `kpool` view, vectorized `kernel_lightning_indexer_vec` | **`64K` `F16` decode `12.25 → 22.17 t/s` (`+81.0%`!)**, `32K` flat at **`26.12 t/s` (`+42.3%`)**, `-2.01 GB/tok` `kpool` copy @ 1M, `10/10` bit-exact `top_k_rows` |
| `0021` | **100% Lossless Tiered Neural-Index QSA** (`LLAMA_QSA_COLD_KV` fixed GPU LRU slab + pageable Host RAM Tier B / `F_NOCACHE` NVMe Tier C, `8 MiB` bulk checkpoint I/O, airtight ubatch cap) | **Live `256K`, `512K`, and `1,048,576` (1M) context on 36 GB M3 Pro!** **`128×` GPU KV cut (`20.0 GiB → 160 MiB`)**, `<1%` overhead on Tier B RAM, **100% exact needle recall at 1M!** |
| `0022` | **16-Shard `F_NOCACHE` APFS Lock-Busting + Multi-TG Parallel Radix `TOP_K` (`k>32`)** (`block_id % 16` unlinked vnodes + `32`-TG `11/11/10`-bit radix select) | Internal SSD IOPS **`28.3K → 77.4K` (`2.74×`)**; **1M `Idx+TopK` `15.46 → 6.45 ms` (`2.40×`)**; **Live `256K F16` `9.82 → 15.06 t/s` (`2.09 GiB`)** & **Live `1M Q8_0` `5.76 → 12.08 t/s` (`2.10×`, `3.69 GiB`)**! `534/534` `TOP_K` pass |
| `0023` | **Compact Pooled-Only `mem_idx` (`8×` Shrink, `step=1` Contiguous) + `O(1)` Incremental `kpool`** (4096-row `k_raw_ring`, independent `LLAMA_QSA_IDX_TYPE`, persistent `rep_gen`, canary `O(delta)` `pcell`/`pidx`, `memset` `pool_mask`) | `1M` `mem_idx` **`5.12 GiB → 640 MiB` F16 / `2.72 GiB → 340 MiB` Q8_0**; **`64K` `DFlash2` `50.00 t/s`** (`-5.18 ms/step`); **`256K` `37.65 t/s`**; **`1M` `Q8_0` `6.43 → 23.18 t/s` (`3.60×`)**; **`1M` Full `F16` KV `20.61 t/s`**; 100% bit-exact on real 10K prompt |
| `0024` | **Async GDN-Overlapped Cold-KV Prefetch (`pf_max=32`, novelty-only) + Strictly Opt-In `LLAMA_QSA_SHARED_IDX=1`** (clean LRU-tail victims, `wait=0.00 ms/10L`, zero-copy `nb1=0` anchor broadcast + exact causal `tail_idxs`) | 64K cold AR misses `-11.4%` (`39.3%` useful, `0.00 ms` wait); opt-in `--shared-idx` cuts `qsa-cold` **`3.2×–3.5×`** → **`31.68 t/s` (`98.54 ms/step`) @ 1M `Q8_0`** & **`32.49 t/s` (`112.58 ms/step`) @ 1M Full `F16` KV** (`1.76 GiB` phys!) |
| `0025` | **3-Tier Bounded-RAM QSA Cold Cache (`LLAMA_QSA_COLD_RAM_MB`) + Auto-Packed `2M` YaRN Storage (`LLAMA_QSA_COLD_PACK`)** (`Tier A` GPU → `Tier B` bounded host RAM LRU → `Tier C` 16-shard NVMe; auto `4K` `<= 1M` / exact `4352 B` `> 1M`) | **100% Lossless `1M` `DFlash2` `29.69 t/s` (`130.63 ms/step`, `76.53 ms/10L`, `2.83 GiB`, `EXACT HIT` — beats 0K stock!)**; **LIVE `2,097,152` (2M!) YaRN `16.22 t/s` (`215.83 ms/step`, `3.55 GiB`, `22.8 GiB` SSD, `EXACT HIT`)**; `4.0×` faster checkpoint load (`24.2 s`) |
| `0026` | **Linux/CUDA Portability, Discrete-GPU QSA Batched DMA, CUDA `sel_group=8` Prefill, AVX2 Greedy Argmax & Cold-Slab Fit Fix** | Zero-segfault discrete VRAM QSA (`try_host_accessible_ptr` + `tensor_set_n`/`get_n`), CUDA Tensor-Core `3,594 t/s` prefill, x86_64 AVX2 248K argmax, `-fit on` cold-slab fix |
| `0027` | **Native CUDA `kernel_dflash2_conv_f32` + `MADV_HUGEPAGE` & Contiguous Batch-Copy PCIe DMA (`ggml_cuda_batch_copy_kernel`)** | **A100-40GB:** **`309.25 t/s`** `0K` `DFlash2` (`n_max=7`), `64K` `143.6 → 162.3 t/s`, **`127.5 t/s` @ `1M` Full HBM2e (`2,161 t/s` pp)**, **`50.93 t/s` @ `2M` YaRN (`+36.5%`)**, **LIVE `4M` YaRN `33.36 t/s` lossless / `53.22 t/s` shared (`EXACT HIT`)**! |
| `0028` | **Exact 16-Row `__dp4a` Bit-Plane `Q8_0` LM Head (`sm_80+`), `qwen4exp` CUDA Elementwise Fusions (`SHEXP_GATE_ADD`, `HC_SCALE_SILU`) & Zero-Alloc Permanently Pinned Batch-Copy PCIe DMA** | **A100-40GB:** LM Head **`687.7 → 235.6 µs` (`2.92×`, `1,407 GB/s` Stage 1, `7.5 µs` Stage 2!)**, `-160` kernels/tok (`0K` AR **`112.64 t/s`**, `0K` `DFlash2 n_max=7` **`320.10 t/s`**, target **`533.9 t/s`**), `qsa-cold` **`1.67×–1.95×`** faster (`2M`: `9.93 / 6.32 ms/10L`; **LIVE `4M` YaRN `12.28 / 8.25 ms/10L` → `71.92 t/s` `EXACT HIT`**, `2.0×` faster load)! |
| `0029` | **2-Stage Hardware-DMA + HBM2e-Scatter (`batch-copy.cu`), Bit-Exact Intra-Graph `Q8_1` Activation Cache (`mmvq.cu`) & Linux Tier-C Exact Packing (`llama-qsa-cold.cpp`)** | **A100-40GB:** `-16.4%` `quantize_q8_1` (`0 B` diff, **`3,657.9 t/s`** `pp2048`, **`113.31 t/s`** `tg128`, **`314.7 t/s`** `n_max=6`); `qsa-cold` **`8.41 / 5.77 ms/10L`** @ 2M (`3.74×` vs `0026`), **`11.96 / 7.89 ms/10L`** @ 4M; **LIVE `6M` (`6,290,974` = `6×` native!) `32.03 t/s` lossless / `50.64 t/s` shared (`EXACT HIT`, `0 B` SSD!)**; live **`8M`** 3-tier execution pins **`6M`** YaRN recall ceiling! |
| `0030` | **Tensor-Core Multi-Token `LIGHTNING_INDEXER` (`mma_tok`), `O(M log²M)` Shared-Mem `top_k_rows_grouped`, Interleaved Zero-Prefetch Discrete `qsa-cold`, `pool_cells` Stub & `bitplane-q8` `max_tok=2`** | **A100-40GB (5-Workload Gauntlet, `-lm none -lzm off`, `0 B` SSD):** **`2M`** **`91.45` (`122.4` peak) lossless / `109.26` (`144.3` peak) shared** (`p50 30.71/28.15 ms`, **`2.31×`**!); **`4M`** **`76.03` (`104.0` peak) lossless / `85.27` (`138.6` peak) shared** (`39.93/35.29 ms`, **`2.19×`**!); **`6M`** **`63.07` (`82.7` peak, `5/5` HIT!) lossless / `79.10` (`95.5` peak) shared** (`48.95/43.17 ms`, **`2.11×`**!); `264/264` `LIGHTNING_INDEXER` + `38/38` `TOP_K_MASK` PASS! |
| `0031` | **Zero-Copy Compact `kpool` (`48 B` `pool_mask` + `16 B` `pool_idxs`), Coalesced `LDG.E.128` 8-Warp `Q8_0` Indexer, 3-Pass Coalesced `11/11/10`-Bit `TOP_K`, Bitonic `top_k_rows` & `GGML_CUDA_GRAPH_CHUNK_SIZE=0`** | **A100-40GB (`3.3×` flatter scaling: `+2.74 ms/2M`!):** **`2M`** **`121.26` (`162.7` peak, `5/5` HIT!)** lossless (`28.99 ms`); **`4M`** **`100.67`** lossless / **`130.23` (`149.9` peak)** shared (`31.82/30.09 ms`); **`6M`** **`92.10` (`121.0` peak, `5/5` HIT!)** lossless / **`98.33`** shared (`34.56/30.98 ms`); **REAL `965K` Unique Codebase (`128K` slab `7.5×` evict): `147.12 t/s` (`167.7` peak), `6/6` (100%!) HIT, `88.5%` slab!** |
| `0032` | **Nuclear Prefill: Host-RAM Write-Through (`0` D2H Flushes!), `64`-Tok/CTA `Q8_0` MMA Prefill Indexer, Single-CTA 3-Pass `TOP_K`, 32-Bit Packed `8192`-Pick `top_k_rows_grouped` & `avail/128u` Slab Cap** | **A100-40GB (`965K` Real Unique Codebase):** Eliminated **`2,408,614 → 0`** D2H flushes; **`128K`-slab prefill `841 → 1,450.6 t/s` (`1.72×`, `-8.0 min`)**; **`2,308–3,097 t/s` (`3.68×`!)** at `ub=1024–2048`; **`256K`-slab decode `147.87 t/s` (`p50=28.83 ms`, `94.4%` slab, `6/6` HIT!)**; `264/264` + `534/534` + `38/38` `CUDA0` PASS! |
| `0033` | **7-Win Decode Turbo: Head-Start CUDA Graph Chunking (`HEAD=32` + `cudaGraphUpload`), `cp.async` Warp-Shuffle `K_CHUNKS=4` `Q8_0` Indexer, `float4` Warp-Atomic `TOP_K` Gather (`max_bpr=16`), Compact 8B/16B QSA Meta + Prefetch, Batched Async Split D2H & Zero-Logits GPU Greedy (`24 B` vs `5.82 MB`)** | **A100-40GB (`2M–6M` 5-Workload Gauntlet, `0 B` SSD, `-84 MiB` host RAM @ 6M):** **`2M`** **`137.10` (`169.4` peak) lossless / `139.94` (`177.4` peak) shared** (`p50 22.61/22.00 ms`, **`10/10` HIT**); **`4M`** **`111.65` (`154.5` peak) lossless / `130.68` (`167.6` peak) shared** (`25.18/23.73 ms`); **`6M`** **`117.30` (`136.1` peak, `+27.4%`!) lossless / `118.72` (`131.6` peak) shared** (`28.76/25.61 ms` — faster/step @ 6M than `0031` @ 2M!!); `264/264` + `534/534` + `38/38` + `10/10` `CUDA0` PASS! |
| `0034` | **5-Win Full-Stack Turbo: Multi-CTA `float4` 2-Stage `argmax_f32` (`10.1×`), Dedicated `dma_thread` Ping-Pong Gather↔DMA + Overlapped Pass 4 (`llama-qsa-cold`), Zero-Tie Fast `top_k_radix_gather_wide` (`-32%`) + Odd-`ncols` Fix, `float2` Indexer Stores & Baked `HEAD_CHUNK=16/CHUNK_SIZE=1024`** | **A100-40GB (`--load-mode none -lzm off`, `0 B` SSD):** `argmax` **`467→46.4 µs`** (`10.1×`); `6M` cold DMA **`-11%` / `-15.1%`**; **`2M`** **`139.32` (`181.7` peak) lossless / `144.00` (`187.1` peak; `193.33` peak `n7`!) shared** (`22.38/21.60 ms`, `10/10` HIT); **exact `4.19M` (`4,193,825`)** **`129.40` (`169.9` peak, `+15.9%`!) lossless / `119.45` shared** (`24.86/23.51 ms`, **`10/10` 100% HIT!**); **`6.29M`** **`119.13` (`137.4` peak, `W5 27.93 ms`!) lossless / `121.81` (`141.7` peak, `25.01 ms`) shared**; `846/846` `CUDA0` PASS! |
| `0035` | **2-Pass Exact Compact-and-Select `TOP_K` (`2×` less HBM reads), 8-Byte CLOCK `slot_meta` (`llama-qsa-cold`), Small-Row `MMVF` (`F32<=512`, `F16/BF16<=256`) & Zero-Sync `<=64 KiB` Pageable H2D** | **A100-40GB:** **`2M` High-Entropy `192.25 / 208.70 t/s` (`221.7` peak!)**, **`4.19M` Tiled `147.45 t/s` (`+23.4%`)**, **`4.19M` High-Entropy `147.81 t/s` (`210.4` peak!, `87.8%` slab)**; **A100-80GB (`0 B` SSD):** **`2M` Native `186.14 t/s` (`n_max=7`, `+21.2%`!, `242.7` W4 `n5`)** → **`12.58M` `104.50 t/s`** → **`16.78M` `76.79` (`111.8` peak, `10/10` HIT!)** → **`20.97M` `77.75` (`92.3` peak, `5/5` HIT!)** → **`25.17M` (`24×` native!) `68.41` (`84.5` peak, `5/5` HIT, `2.28 ms/10L`!)**; `851/851` `CUDA0` + `274/274` `MTL0` PASS! |
| `0036` | **Opt-In `10 µs` Bitonic Global-Hit Window Expansion (`GGML_CUDA_TOP_K_EXPAND=W`), Windowed Stratified `TOP_K` (`GGML_CUDA_TOP_K_STRATIFIED=S:W`) & Lightning Indexer Peak-Head Bonus (`GGML_CUDA_LI_HEAD_BONUS`)** | **A100-80GB (`25.17M`, `0 B` SSD):** `0%` overhead when unset (`534/534` `TOP_K` + `264/264` `LIGHTNING_INDEXER` PASS); **`EXPAND=12` (`48`-tok sentence windows)** **BEATS vanilla `0035` on EVERY metric**: **`70.78 t/s` steady (`90.34` W2 peak!!)**, **`5/5` HIT**, **`89.0%` slab hit (`2.6×` fewer misses!)**, **`1.60 ms/10L` cold DMA (`-30%`!)**, AND hauled **BOTH `ROOK-2214-DELTA` (`400K`) + `HERON-0455-KILO` (`23.5M`) verbatim** (`Partial`, **`-1.14 ms/step` faster** than vanilla `0035`!) (`E025`). |
| `0037` | **Zero-Copy Read-Only `mmap` State Cold KV (`LLAMA_QSA_COLD_MMAP_STATE=1`), `8×` Compact Pooled-Idx State (`--compact-idx`), Vectorized `float4` Hyper-Connections (`dsv4-hc.cu` + `unary.cu`) & MoE `rpb=4` / `mmq_few` Tuning (`mmvq.cu` + `mmq-few.cu`)** | **A100-80GB (`0 B` SSD):** `4K n_max=7` **`219.44 → 225.14 t/s`** (`p95 -3.80 ms`); shatters `167 GiB` DDR4 wall with **`2.6–2.9 GiB` RSS** (`+134 GiB` OS `buff/cache`) → **LIVE `28.31M` (`27×` native!) `56.43` (`69.93` peak, `91.5%` slab, `5/5` HIT!)** & **LIVE `33.55M` (`32×` NATIVE!!) `52.39` (`65.53` peak, `83.15 s` load `7.9×` faster, `5/5` HIT!!)** (`E026`). |
| `0038` | **`SM_80` A100 `Q4_K` `mmq_few` (`has_ids` min `6`) Default + `QD=8` Parallel `mmap` Cold-KV Page Faulting (`nb >= 2`) & `--compact-idx` `O(1)` Splicer** | **A100-80GB (`0 B` SSD writes):** zero-env-var `224.72 t/s` (`p50=17.55 ms`, `p95=18.85 ms`); **`33.55M` (`32×` NATIVE!!) `52.39 → 64.47 t/s` (`+23.1%`!), `81.26 t/s` W4 peak, `79.91` W2, cold fetch `27.94 → 3.81 ms/10L` (`7.33×`!), `5/5` HIT!**; **Fable `31.1M`-gap Two-Hop @ `33.55M`: Arm B `EXPAND=12` SOLE CLEAN `PASS` (`29.86 t/s`, `p95=98.4 ms`, `37.3×` smaller tail!); Arm C `EXPAND=16` (`30.87 t/s`) downgraded post-audit to `Fail-Confabulate` (`Dr. Sato` decoy-attribution bleed from `Decoy 1 @ 11M`!)** (`E027`). |
| `0039` | **Opt-In 2-Level Hierarchical Coarse-to-Fine Lightning Indexer (`GGML_CUDA_LI_HIER=S:K[:A]`) + Rank-Tiered & Score-Gated Sentence Expansion (`GGML_CUDA_TOP_K_EXPAND=W1:W2:W3` + `RATIO`)** | **A100-80GB (`33.55M`):** `534/534` `CUDA0` PASS; **`77.06` steady (`83.61` W3) `5/5` HIT**; **Rank-Tiered `16:8:4` (`F3`) killed `Dr. Sato` decoy bleed (`CLEAN PASS` at `26.82 t/s`)**; `LI_HIER=8:4096:0.15` hit first **`104.86 t/s`** (`p50=29.84 ms`) run @ `33.55M` (`E028`). |
| `0040` | **`qwengine`-Inspired Ampere `L2::256B` `cp.async` (`mmq-few.cu`) + Coalesced `float4` GDN State/QK Vectorization (`gated_delta_net.cu`)** | **A100-80GB (`1,518/1,518` `CUDA0` PASS):** `4K` `265.41 t/s` (`p50=17.55 ms`, `p95=18.78 ms`); `3.5M` slab + `LI_HIER=16:2048` hit **`81.10` steady (`104.30` W4 peak!! `29.59 ms` W5 `p50`) `5/5` HIT** (`E029`). |
| `0041` | **100% EXACT `cp.async.cg.L2::256B` `Q4_0` Lightning Indexer (`b1` + `n_batch=2..8` MMA) + `216`-CTA `TOP_K` + Ampere `L1::no_allocate.L2::256B` `vecdotq`** | **A100-80GB (`1,518/1,518` `CUDA0` PASS, ZERO Approximation!):** **`33.55M` `100% EXACT` `96.95` steady (`107.87` W4!! `p50=38.30 ms`, `p95=46.26 ms`, `5/5` HIT)**; **`100% LOSSLESS` `52.26` (`69.08` W4, `p50=56.16 ms`)**; **Fable `31.1M` Two-Hop `E2` ZERO-DECOY `CLEAN PASS` at `44.00 t/s` (`+64.1%`!!)** (`E030`). |
| `0042` | **Zero-Shuffle 1-Thread-Per-Vector `cp.async.cg.L2::256B` `Q4_0` Indexer (`lightning-indexer.cu`) + `256K` `TOP_K` Fast Path (`top-k.cu`)** | **A100-80GB (`534/534` `CUDA0` PASS, ZERO Approximation!):** **`33.55M` `100% EXACT` SHATTERS `110 t/s` → `110.01 t/s` steady (`+13.5%` vs `0041`, `+70.6%` vs `0038`, `2.10×` vs `0037`!!), `122.14` W4 peak, `114.07` W2, `106.48` W3, `103.02` W5, `p50=33.83 ms`, `p95=41.43 ms`, `1.98 ms/10L` cold KV, `5/5` HIT!!** Fable `31.1M` Two-Hop `CLEAN PASS` verified bit-identical (`42.36 t/s`, `0` decoys, `0` phantoms) (`E031`). |
| `0043` | **Opt-In `__dp4a` `Q4_0 × Q8_1` Zero-Shuffle Indexer (`GGML_CUDA_LI_DP4A=1`) + Per-`nrows` `TOP_K` `fast_cap` (`256K` `b1` / `16K` `b>1`)** | **A100-80GB (`534/534` `CUDA0` PASS):** Sub-30ms at `33.55M` (`p50=29.93 ms`, `W2=28.88 ms`, `p95=37.19 ms`, **`W4=125.93 t/s`**, `1.81 ms/10L` `90.1%` slab, `5/5` HIT); `100% LOSSLESS` `59.62` steady (`74.38` W4) & Fable `31.1M` Two-Hop `CLEAN PASS` (`0` decoys/phantoms) (`E032`). |
| `0044` | **`624 TOPS` Ampere `IMMA` (`m16n8k32`) `Q4_0` `100% LOSSLESS` Indexer + Marlin `LOP3` `FP16×2` (`78 TFLOPS`) `b1` Indexer + Parallel `TOP_K` (`int4` `512`-th `select_wide` + 32-lane warp `window_expand`)** | **A100-80GB (`534/534` `CUDA0` PASS, ZERO `LI_HIER`!):** **`33.55M` PEAK `W4 = 144.43 t/s` (`p50=30.03 ms`, `90.3%` slab, `5/5` HIT!!)**; **`100% LOSSLESS` `65.44 t/s` (`W2 = 82.26`!! `p50=51.87 ms`, `95.4%` slab, `5/5` HIT!!)**; **Fable `31.1M` Two-Hop `CLEAN PASS` RECORD `47.09 t/s` (`p50=53.46 ms`, `p95=55.43 ms`!! `0` decoys, `0` phantoms!)** (`E033`). |
| `0045` | **4-Slot Bit-Exact Intra-Graph `Q8_1` Activation Cache on `mmq-few.cu` + `mmvq.cu` (`1,518/1,518` `CUDA0` PASS, CUDA-Graph Safe)** | **A100-80GB (`15/15` workloads strictly faster, `100%` bit-exact!):** **`4K W2 = 266.08 t/s`** (`p50 17.63→17.51 ms`, `0` char diffs across `1,586` tok); **`33.55M` ALL-TIME PEAK `W4 = 145.84 t/s` & `p50 = 29.83 ms` (`W2=29.36 ms`, `p95=37.72 ms`)**; **`100% LOSSLESS` `33.55M` RECORD `65.58 t/s` steady (`W2 = 82.66 t/s`!! `p50=51.79 ms`, `5/5` HIT)** (`E034`). |
| `0046` | **Opt-In Dynamic `LLAMA_QSA_TOP_K_BLOCKS` (`2×–4×` QSA Budget, Zero State Layout Change) + Composable `STRATIFIED+EXPAND` `TOP_K` (`qwen4exp.cpp` + `top-k.cu`)** | **A100-80GB (`534/534` `CUDA0 TOP_K` PASS):** Runs `2×` QSA budget (`k=1024` = `4,096` KV rows) at **`83.96–92.51 t/s`** (`p50=35 ms`) & `4×` (`8,192` KV rows) at **`48.37 t/s`** on `8.36M` unique code; falsifies pure slot-count crowding in high-entropy unique code, discovering OOD softmax dilution at `4×` `k` & domain-shifted `admin / SecurePass123!` confabulation fingerprint (`E037`). |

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
│   │   ├── long-context-sgf-qsa-gauntlet.md           # Empirical SGF (2612.17084) + QSA 8K-1M gauntlet
│   │   └── cross-platform-distributed-findings.md     # CUDA/HIP/XPU & distributed inference knowledge base
│   ├── experiments/
│   │   └── EXPERIMENTS.md                             # Quantitative experiment log (keep/reject ledger)
│   └── references/
│       └── strata-analysis.md                         # Full source audit of Niko1221/Strata (0.2.29)
├── patches/                                           # 34 versioned git patches over llama.cpp (03ab4fa)
├── scripts/
│   ├── apply_patches.sh                               # Reproducible patch-apply + native Release builder
│   ├── colab_a100_setup.sh                            # Automated Linux/CUDA A100 patch + Ninja build script
│   ├── run_qwen4_m3pro.sh                             # Turnkey lossless launcher (CLI / Server / Vision)
│   ├── inspect_gguf.py                                # Universal GGUF byte-audit & roofline calculator
│   ├── bench_suite.py                                 # End-to-end llama-bench + greedy SHA-256 verifier
│   ├── bench_longctx_dflash2.cpp                      # 2M-6M 5-workload + real 1M multi-needle DFlash2 harness
│   ├── tile_state.py                                  # Zero-prefill RoPE-positioned 2M/4M/6M .state tiler
│   ├── qwen4_monitor_tui.py                           # Zero-dep curses Mission-Control V4.2 bidirectional SSH TUI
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

# 5. Launch lossless 256K-1M-2M Tiered Neural-Index QSA + DFlash2 (Patches 0021-0025: 3-tier GPU+RAM+NVMe + 8x compact mem_idx)
./scripts/run_qwen4_m3pro.sh --mode dflash2-max --ctx 262144 --cold-kv 65536 --cold-dir /tmp/qsa_cold --cold-stats
# Peak 100% Lossless 1M (29.69 t/s, 2.83 GiB phys — faster than stock 0K!)
./scripts/run_qwen4_m3pro.sh --mode dflash2-max --ctx 1048576 --cold-kv 65536 --cold-ram-mb 1024 --cold-dir /tmp/qsa_cold --cold-stats -- -ctk q8_0 -ctv q8_0
# LIVE 2,097,152 (2M!) YaRN Context (16.22 t/s, 3.55 GiB phys, auto-packed 22.8 GiB SSD, 100% lossless!)
./scripts/run_qwen4_m3pro.sh --mode dflash2-max --ctx 2097152 --cold-kv 65536 --cold-ram-mb 1024 --cold-dir /tmp/qsa_cold --cold-stats -- -ctk q8_0 -ctv q8_0 --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 1048576
# 1M Full Unquantized F16 KV + Q8_0 Compact mem_idx (340 MiB) + optional --shared-idx turbo mode (32.49 t/s @ 1M!)
./scripts/run_qwen4_m3pro.sh --mode dflash2-max --ctx 1048576 --cold-kv 32768 --cold-dir /tmp/qsa_cold --idx-type q8_0 --cold-stats [--shared-idx]

# 6. Run reproducible end-to-end A/B benchmark + greedy SHA-256 equivalence check
python3 scripts/bench_suite.py --tag patched --model Qwen4-35B-A3B-Cyber-Q4_K_M.gguf
```
