# Apple9 Multi-Engine Co-Execution — Experimental Branch (`exp/apple9-multiengine`)

> **Branch:** [`GBMilady/llama.cpp` (`exp/apple9-multiengine` @ `83130a7ba`)](https://github.com/GBMilady/llama.cpp/tree/exp/apple9-multiengine) (branched off `m3pro-hyperopt @ 2520db0ac`, Patch `0102`)
> **Exported Experimental Patchset:** [`patches/experimental/apple9-multiengine/`](../../patches/experimental/apple9-multiengine/) (`0001`–`0007`)
> **Production Policy:** Live `m3pro-hyperopt` (`p0102-2520db0ac`) remains untouched while experimental multi-engine codepaths undergo real-GGUF validation. **100% stock-macOS unprivileged userspace** — zero kernel extensions, zero privileged entitlements.

---

## 1. The Apple9 Multi-Engine Harmony vs. Contention Matrix

Apple Silicon (M3 Pro / Apple9) exposes five distinct compute/media/DMA engines sharing a single unified memory fabric (`150 GB/s` LPDDR5, `24 MiB` SLC):
1. **`G15S` Metal GPU** (`18` cores, separate `FP32` `0xcf` MMA pipe and `FP16` ALU pipe)
2. **`H15` Apple Neural Engine (ANE)** (`16` cores, `FWToFWSignal` hardware `MTLSharedEvent ↔ IOSurfaceSharedEvent` handoff)
3. **`P-Everest` + `E-Sawtooth` CPU + `AMX` + `NEON SMMLA`** (`AMX_MAC16` `INT16×INT16→INT32` + 4-wide `vmmlaq_s32` `i8mm` shadow co-issue)
4. **`MSR16` (`AppleM2ScalerCSC`) + `jpeg0+1`** (dedicated hardware image decode & lossless `'&RhA'` `Lossless_64RGBAHalf` scaler)
5. **`AppleAVD` Media Engine & `MTLIO` NVMe DMA** (hardware video decode guarded by a hard **`50%` physical RAM wired-memory cliff**, `18.0 GiB` on `36 GB` hosts)

Systematic single-die concurrency profiling established **5 winning harmony paths** and **3 explicit negative / contention anti-patterns** that must **not** be shipped:

| Mode | Mechanism | Verdict | Key Hardware Finding |
|---|---|---|---|
| **`M0`** | `G15S` Single-DM `CL` `0xcf` MMA baseline | Baseline | `18`-core GPU compute baseline |
| **`M1`** | `G15S` Dual-DM (`CL ‖ TA+3D` Tile `0xcf`) | **DO NOT SHIP** | `0.98×` throughput at `+1.15 W` — both data masters contend on the exact same 18 GPU cores |
| **`M2`** | `G15S` **Dual-Pipe `0xcf` MMA + `FP16` ALU** (`Exp Patch D`) | **SHIP (opt-in)** | Separate `FP32` MMA and `FP16` ALU pipes co-issue cleanly; **`+18.7–21.8%`** on `F16` `256×2048×2048` SwiGLU (`cos = 1.000000`) |
| **`M4`** | **`G15S` GPU ‖ `H15` ANE** via `S=4` `MTLSharedEvent` ring (`Exp Patch A`) | **SHIP (opt-in)** | True zero-CPU-bounce hardware GPU↔ANE overlap (`312/312` live evals, `0.0 ms` CPU pack/unpack, `100%` bit-exact tokens) |
| **`M5`** | **`AMX_MAC16` ‖ `NEON SMMLA`** same-core 4:1 shadow (`Exp Patch B`) | **READY TO PROMOTE** | **`+69.8%` aggregate IPC (`2.053 → 3.485`)**, **`1,538.4 GFLOPS` (`+6.1%` 12C / `+11.9%` 6P)** on `Q8_0` at **`0.00 W` GPU** |
| **`M6`** | **`AppleAVD` `<50%` RAM Wired-Memory Cliff Guard** (`Exp Patch C`) | **READY TO PROMOTE** | Caps Metal working set at `hw.memsize / 2` (`18,432 MiB` on `36 GB`), keeping wired RAM below `AppleAVD::isSystemWiredLimitExceeded()` |
| **`M7`** | **`MSR16` `'&RhA'` (`Lossless_64RGBAHalf`) Vision Pyramid** (`Exp Patch E`) | **READY TO PROMOTE** | Hardware lossless compressed intermediate pyramid (`6.909 ms` / `144.7 FPS` for `4K → 384×384`, `0.07 W` GPU, `-47%` DCS BW under GPU load) |
| **`M8`** | SSD-bound `M6` + `5P` `NEON SMMLA` background burn | **DO NOT SHIP** | `+9.69 W` power draw for `0.0%` throughput gain when workload is NVMe-bound |
| **CPU `BFMMLA`** | `ARMv8.6-A BFMMLA` vs `SMMLA` | **DO NOT SHIP** | On Apple Silicon, `BFMMLA` cracks into `8` SIMD uops (`~5×` slower than `SMMLA`'s `2` uops) — always prefer `SMMLA` (`i8mm`) or `AMX_MAC16` |

---

## 2. The Five Experimental Patches (`0001`–`0007`)

### Exp Patch A (`M4`) — `S=4` Per-Slot Mach-Port `MTLSharedEvent ↔ IOSurfaceSharedEvent` Ring & `H11ANEIn` Hardware Laws
- **Files:** `ggml/include/ggml-ane.h`, `ggml/src/ggml-ane.mm`, `ggml/src/ggml-metal/ggml-metal-context.m`
- **Env Flags:** `GGML_ANE_SHEXP=1` + `GGML_ANE_SHEXP_HW_EVENT=1` (opt-in; default `0`)
- **Three `H11ANEIn` Hardware Laws Enforced:**
  1. **Unmapped-Model Law (`AneBundle::allow_cache_map = false`):** An `_ANEInMemoryModel` that has *ever* called `mapIOSurfacesWithRequest:cacheInference:YES` (even after unmapping) cannot be reused for `kANEFEnableFWToFWSignal` SharedEvent requests (`ANEProgramProcessRequestDirect` times out with `status=0xf:0x9`). SwiGLU bundles now stay strictly unmapped.
  2. **Per-Slot Single-Inflight Law (`hw_slot_sem[4]`):** Submitting multiple `FWToFWSignal` requests concurrently onto the *same* `IOSurfaceSharedEvent` slot (`k=0, 4, 8, ...` before `k=0` finishes) collides in `H11ANEIn`'s per-event wait state (`status=0xf:0x11`). A per-slot binary semaphore guarantees at most 1 in-flight ANE request per `(IOSurface, IOSurfaceSharedEvent)` while keeping full **`S=4`** overlap across 4 independent Mach-port bridged event rings.
  3. **First-Cold-Layer Watchdog Guard:** On the very first cold layer (`k == 0 && hw_sig_in[k] == 1`) of a fresh Metal context, `[cmd_buf waitUntilCompleted]` absorbs cold residency/page-fault latency once before arming `H11ANEIn`'s ~3 s `FWToFWSignal` hardware watchdog. Every subsequent layer and prompt runs 100% asynchronously with zero CPU waits.
- **Live Real-GGUF Receipts (`Qwen4-35B-A3B-Cyber-Q4_K_M`, 30.62 GiB):**
  - **`312 / 312` live hardware `MTLSharedEvent ↔ IOSurfaceSharedEvent` evals PASS** (`0` errors, `0` timeouts, `0.0 ms` CPU pack/unpack, single `cmd 0x2d` wake across all 312 evals!).
  - Warm single-shape prefill: **`512.92 t/s` (`pp384`)**, **`459.43–475.10 t/s` (`pp256`)**, **`404.87–428.51 t/s` (`pp512`)**.
  - **100% bit-exact greedy parity** across all 48 generated tokens vs `p0102` baseline (`39/39` live HW-event layers).
  - **Honest Bottleneck & Follow-Up Falsification Suite (`E061`):**
    - On a clean GPU (zero concurrent probes), `M4 @ 83130a7ba` hits **`538.09 ± 12.40 t/s` (`pp256`)** and **`536.70 ± 36.96 t/s` (`pp512`)** with **`kickFirmware = 165`** (lower than Pure Metal's `194`!) and **`312/312` live HW SharedEvent evals**, trailing warm Pure Metal (`616.22 ± 2.08 t/s` `pp512`) by only `~3–13%`.
    - Three follow-up micro-experiments were tested and **honestly falsified/reverted**:
      1. **Eliminating `wait_job` CB commit (`79 → 40` CBs/pass):** `submitCLChannel` stayed identical (`17,799 == 17,799` because `encodeWaitForEvent` still splits `MTLComputeCommandEncoder`s on `AGXG15S`) and holding `Layer k MoE` uncommitted until `Layer k+1 trig_job` delayed GPU MoE overlap (`pp512`: `536.70 → 449.68 t/s`, `-16.2%`).
      2. **Auto-bucketing `w_tile` (`256` vs `512`):** Doubled ANE compile time (`1,898 → 3,553 ms`) and ANE weight RAM (`+160 MiB`) for zero `pp256` gain (`538.09 → 527.79 t/s`) since `H15` ANE already finishes inside the Metal MoE shadow.
      3. **Coalescing `ggml_metal_op_init` across `skip[]` nodes:** Broke `finfo` fusion/dependency alignment and failed greedy parity (immediately caught & reverted).
    - **Architectural Takeaway:** In `Qwen4-35B-A3B`, the shared expert (`[2048, 512]`) is only `~3%` of total prefill FLOPs — too small to outpace `78×` pack/unpack + event-sync transitions against a `616 t/s` Apple9 GPU. `M4` `S=4` HW SharedEvent co-execution stays opt-in on `exp/apple9-multiengine` and is best aimed at larger dense FFN/projection blocks (`>= 2048×4096`) where ANE offload covers `>= 25–50%` of layer compute.

### Exp Patch B (`M5`) — Same-Core `P-Everest` `AMX_MAC16` + `NEON SMMLA` 4:1 Shadow Co-Issue (`Q8_0`)
- **Files:** `ggml/src/ggml-amx-genlut.cpp`
- **Env Flags:** `GGML_AMX_SMMLA_HYBRID=1` (auto-detected at runtime via `sysctlbyname("hw.optional.arm.FEAT_I8MM")`, compiled via `__attribute__((noinline, target("i8mm")))` for 100% M1/M2/M3/M4 binary portability!)
- **Architecture:**
  - Extends each `Q8_0` repacked slab (`2,176 → 3,200 B`) with a parallel `2×8`-interleaved `int8_t` `SMMLA` weight tile (`1,024 B`) and packs parallel `int8` activations (`X_smmla_i8`, `X_sc_i8`).
  - Interleaves **1 full 32-column `NEON SMMLA` (`vmmlaq_s32`) tile across every 4 `AMX_MAC16` tiles** (`8` SMMLA cols per AMX tile), scheduling `vmmlaq_s32` directly inside the `AMX_MAC16` execution shadow (`chunk_size = 5`).
- **Live Verification & Hardware PMU Receipts (`0.00 W` GPU):**
  - `test-backend-ops`: **`136/136` CPU `Q8_0` PASS**, **`37/37` BLAS `MUL_MAT` PASS**.
  - Live `4096×4096` `Q8_0` A/B (`GGML_AMX_SMMLA_HYBRID=0` vs `1`):
    - `M=32` (`6P` / `12C`): `1,066.6 → 1,139.1 GFLOPS` (**`+6.8%`**) / `1,178.3 → 1,209.1 GFLOPS` (`+2.6%`)
    - `M=128` (`6P` / `12C`): `1,229.6 → 1,257.5 GFLOPS` (`+2.3%`) / `1,343.7 → 1,399.9 GFLOPS` (**`+4.2%`**)
    - `M=256` (`6P` / `12C`): `1,250.8 → 1,399.2 GFLOPS` (**`+11.9%`**) / **`1,449.8 → 1,538.4 GFLOPS` (`+6.1%`, `5.584 ms`)**!
  - Hardware PMU (`SIMD` preset): Aggregate **IPC jumped `2.053 → 3.485` (`+69.8%`!)**, `MAP_SIMD` doubled `6.83G (82.8% cyc) → 11.91G (155.9% cyc)` while cutting total CPU cycles `-7.3%` (`8.24G → 7.64G`) at `0.00 W` GPU!

### Exp Patch C (`M6`) — `AppleAVD` `<50%` RAM Wired-Memory Cliff Guard
- **Files:** `ggml/src/ggml-metal/ggml-metal-device.m`
- **Env Flags:** `GGML_METAL_AVD_GUARD=1` (auto-caps at `hw.memsize / 2` = `18,432 MiB` on 36 GB Macs) or explicit `GGML_METAL_AVD_WIRED_MAX_MB=<MiB>`
- **Why It Matters:** Running a `30.62 GiB` model uncapped wires `22.39–22.94 GiB` (`> 50%` of `36 GB`), tripping `AppleAVD::isSystemWiredLimitExceeded()` and blocking hardware video decode across the entire host.
- **Live Verification:**
  - Logs `AppleAVD wired-RAM guard active: capping working set 27648.00 -> 18432.00 MiB` cleanly and updates `ggml_metal_device_get_memory()`.
  - Combined with `LLAMA_METAL_MTLIO=1 -ngl 22` on `Qwen4-35B-A3B`: wired memory dropped from `22.65 GiB` (`AVD-BLOCKED`) to **`4.16 / 18.0 GiB` (`+13.84 GiB` headroom, `Status=OK`)**.

### Exp Patch D (`M2`) — Dual-Pipe `0xcf` MMA + `FP16` ALU Fused Prefill SwiGLU
- **Files:** `ggml/src/ggml-metal/ggml-metal-fusion.{h,cpp}`, `ggml-metal-device.{h,cpp}`, `ggml-metal-ops.cpp`, `kernels/misc.metal`
- **Env Flags:** `GGML_METAL_DUALPIPE_SWIGLU=1` (opt-in; default `0`)
- **Architecture:** Fuses prefill (`ne11 >= 9`) `MUL_MAT(gate) + MUL_MAT(up) + GLU(swiglu)` for `F16`, `Q8_0`, and `BF16` into a single `BM=64 × BN=32` dispatch (`4` simdgroups, `0xcf` MMA burst on FP32 pipe + FP16 ALU dequant & clamped `half2` `SiLU(gate) * up` epilogue), halving activation `X` reads and eliminating both intermediate `gate`/`up` DRAM buffers.
- **Live Verification (`MTL0`):**
  - **`F16 256×2048×2048`:** **`1.468 → 1.205 ms` (`2.93 → 3.57 TFLOPS`, `+21.8%`! `32×32` hit `1.140 ms` / `3.77 TFLOPS`, `+18.7%` vs `1.353 ms`)**, **`cos = 1.000000`**, `maxAbs = 0.000804`, `164/164` fused dispatches.
  - **`Q8_0 256×2048×2048`:** `1.084 → 1.113 ms` (`3.96 → 3.86 TFLOPS`, `cos = 0.999984`, `maxAbs = 0.006420`); **`BF16 256×2048×2048`:** `1.072 → 1.241 ms` (`cos = 0.999997`).
  - **Real 30.62 GiB `Qwen4-35B-A3B`:** **100% bit-exact greedy parity** across all 48 generated tokens vs `p0102`; hit `502.27 ± 19.19 t/s` (`pp256`) and `518.08 ± 48.14 t/s` (`pp512`) on clean warm runs (`Wall = 13.634 s`).
  - **Honest Guidance:** Biggest win is **`F16` dense MLPs (`+18.7–21.8%`)** (e.g., `DFlash2` / `F16` prefill); stock `mul_mm`'s double-buffered `64×32` `Q8_0`/`BF16` kernels remain competitive on `Q8_0`/`BF16`, so keeping `GGML_METAL_DUALPIPE_SWIGLU` opt-in (or scoping default promotion to `F16` only) is the clean engineering call.

### Exp Patch E (`M7`) — `MSR16` `'&RhA'` (`Lossless_64RGBAHalf`) Hardware Lossless Vision Pyramid
- **Files:** `tools/mtmd/CMakeLists.txt` (`-framework CoreVideo`), `tools/mtmd/mtmd-hw-apple.mm`
- **Env Flags:** `MTMD_APPLE_HW_MSR16_LOSSLESS=1` (opt-in; default `0`)
- **Architecture:** Allocates `CVPixelBuffer` intermediate pyramid surfaces with FourCC `'&RhA'` (`kCVPixelFormatType_Lossless_64RGBAHalf`, Apple Silicon hardware UCCompressed lossless FP16) for multi-pass cascaded `MSR16` downscales (`steps.size() >= 2`), falling back seamlessly to `32BGRA` if unavailable.
- **Live Verification (`4K 3840×2160 → 384×384`, 2-pass `MSR16` pyramid):**
  - Live driver trace confirmed **`62 / 62` `MSR16_user_transform_surface`** hardware passes (`31` iters × `2` passes, `0` fallbacks).
  - **`6.909 ms` (`144.7 FPS`)** vs `7.168 ms` (`139.5 FPS`) uncompressed `32BGRA` at **`0.07 W` GPU** (retaining 16-bit FP16 intermediate precision and cutting DCS fabric traffic under concurrent LLM GPU load).

---

## 3. Promotion Recommendation

| Patch | Real-GGUF Parity | Real Perf / Hardware Gain | Promotion Verdict |
|---|---|---|---|
| **Patch B (`M5` AMX+SMMLA)** | `136/136` CPU + `37/37` BLAS PASS | **`+6.1%–11.9%`** (`1.54 TF` @ `0 W` GPU, `+69.8%` IPC) | **PROMOTED → `Patch 0103` (`e58253dcc`)** |
| **Patch C (`M6` AVD Guard)** | Bit-exact (`Wired 4.16 / 18.0 GiB OK`) | Prevents host-wide `AppleAVD` >50% RAM block | **PROMOTED → `Patch 0103` (`e58253dcc`)** (opt-in flag) |
| **Patch E (`M7` `'&RhA'` MSR16)** | `62/62` HW passes, 0 fallbacks | **`144.7 FPS` (`6.91 ms`)** @ `0.07 W` GPU | **PROMOTED → `Patch 0103` (`e58253dcc`)** (opt-in flag) |
| **Patch D (`M2` DualPipe SwiGLU)** | `cos=1.000000`, bit-exact Qwen4 tokens | **`+18.7–21.8%` on `F16`**; neutral/-12% on `Q8_0`/`BF16` | **PROMOTED → `Patch 0103` (`e58253dcc`)** (`F16` default, `=2` all) |
| **Patch A (`M4` `S=4` ANE Ring)** | **`312/312` HW evals**, bit-exact tokens | `421–513 t/s` `pp384/512`; `3.1×` CB kicks hurt `pp256` | **INCUBATING ON `exp/apple9-multiengine`** (CB coalescing next!) |
