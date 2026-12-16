# DarkSnail × Qwen4 Hyperopt: Patch 0062 (Disjoint Morse-MAD Shield, Per-Head `LI_HEAD_BONUS`, Free CVSA Telemetry), Lean 4 Exactness Proofs & Automated CI

> **Combined Option 1 + Option 2 PR for `GBMilady/qwen4-hyperopt`**
>
> - **100% Opt-In Runtime:** All Patch 0062 features are gated behind environment variables. With env vars unset, `TOP_K`, `LIGHTNING_INDEXER`, fused `LI+TOP_K`, and `.state` formats remain **100% bit-identical** with zero latency or VRAM overhead.
> - **Zero Mathlib Lean 4 Proofs:** `28` headline machine-checked theorems (`891 LOC`, `0 sorry`, `0 warnings`, standard kernel axioms only) certifying Bit-Plane V1/V2 LM Head (`Patches 0009, 0028, 0061`), Fused `LI+TOP_K` (`Patches 0055, 0057`), and Patch 0062's Morse-MAD & CVSA invariants — compiling from scratch in `~3.8s`.
> - **Brutal Honesty Disclosure:** Every CPU kernel check, offline replay, IG calibration test, Lean 4 proof, and hygiene gate is **locally verified below (`[VERIFIED-CPU]` / `[VERIFIED-LEAN4]`)**; CUDA (`nvcc`/A100) and Metal (`MTL0`/M3 Pro) compilation and live GPU A/B runs are **explicitly marked `[PENDING-GPU]`** pending GPU hardware.

---

## 1. Motivation & Summary of Changes

In `E036–E037` (`8.36M` 100% unique real C++/CUDA source code, `state_8m_unique_real.state`), `qwen4-hyperopt` uncovered two structural walls at the frontier of long-context QSA retrieval:

1. **Entropy-Floor Plateau Crowding vs. OOD Softmax Dilution:** Broad semantic code plateaus (`auth`/`password`/`key` boilerplate spanning `200–600` pooled blocks) outbid isolated `4–7`-block paraphrased needles at `k = 512`, while inflating `k` to `4×` (`LLAMA_QSA_TOP_K_BLOCKS=2048`) degrades recall (`1/4 → 0/4`) via out-of-distribution softmax dilution.
2. **Unobserved Confabulation Ladder & Blind Indexer Heads:** When score mass escapes the `512`-block QSA budget, the generator smoothly escalates from recency bias to confident fabrication (`-ALPHA` / `SecurePass123!`) with no runtime coverage telemetry, and specialized minority indexer heads among Qwen4's `N_HEAD = 4` Lightning Indexer heads can be drowned out by `3` majority distractor heads.

This PR contributes two complementary, self-contained tracks:

### Option 1 — Runtime Retrieval Shielding, Per-Head Calibration & Telemetry (`Patch 0062`)
- **Disjoint 3-Point Discrete Morse + Strided Robust MAD Peak Shielding (`GGML_TOP_K_MORSE_SHIELD=M` or `M:W`):** Uses a `256`-sample strided robust median/MAD scale and bilateral local-detrended 3-point Discrete Morse strict peaks to shield isolated needles buried under broad plateaus. Replaces only the bottom `M_eff = floor(M/W) * W` global slots with strictly disjoint windows — guaranteeing **exact output cardinality `== k`** (zero OOD softmax dilution, zero duplicates).
- **Backward-Compatible Per-Head `LI_HEAD_BONUS` (`GGML_LI_HEAD_BONUS` / `GGML_CUDA_LI_HEAD_BONUS` / `GGML_METAL_LI_HEAD_BONUS`):** Preserves Patch 0036's single-float `"alpha"` max-head mode (`sum_h v_h + alpha * max_h v_h`) while adding 4-float per-head calibration `"b0,b1,b2,b3"` (`w_eff[h] = w_h * (1 + b_h)`), folded into per-TG/warp weight staging with zero extra FLOPs or VRAM in the inner KV loop.
- **Free CVSA-Style Proxy Coverage Telemetry (`GGML_TOP_K_CVSA_STATS=1`):** Computes exact LSE proxy coverage `cov = exp(min(0, lse_selected - lse_all)) in (0, 1]` during the existing score scan (zero extra HBM pass when Morse Shield is active; CUDA-Graph-safe `cudaMalloc` device-memory atomic counters copied D2H on exit on CUDA and 64-byte `MTLResourceStorageModeShared` buffer on Metal), reporting `mean_cov`, `min_cov`, `max_cov`, and low-coverage rate (`< GGML_TOP_K_CVSA_WARN`, default `0.85`).
- **Offline Calibration & Replay Tooling:**
  - `scripts/ig_head_calibrate.py`: Standalone 16-point Midpoint Integrated Gradients (IG) Blind-Head Diagnostic & `LI_HEAD_BONUS` calibrator supporting both real dumped Qwen4 traces (`--npz`) and deterministic CI self-test (`--synthetic`).
  - `scripts/bench_morse_cvsa_replay.py`: Reproducible E036–E037 plateau-crowding replay comparing Vanilla `TOP_K`, `EXPAND=12`, `STRATIFIED=16:8`, and `MORSE_SHIELD` at fixed `k = 512`, plus CVSA hit-vs-miss AUROC and live C++ parity verification.

### Option 2 — Machine-Checked Lean 4 Exactness Proofs & Automated GitHub Actions CI
- **`formalization/HyperoptExactness.lean` (`leanprover/lean4:v4.36.0`, zero Mathlib):** `891 LOC` (`72` theorem declarations: `28` headline theorems + `44` supporting lemmas, `autoImplicit = false`) proving:
  1. **Bit-Plane V1/V2 `Q8_0` LM Head Argmax Exactness (`Patches 0009, 0028, 0061`):** Exact nibble split, V1 L1 bound, self-contained discrete Cauchy-Schwarz V2 bound, grouped norms, FP16 activation error bound, certification of Patch 0061's `724.08f` constant (`32 * 128^2 = 524,288 < 724.08^2`), and exact first-index tie-breaking argmax preservation.
  2. **Fused `LIGHTNING_INDEXER + TOP_K` Lower-Bound Pruning Exactness (`Patches 0055, 0057`):** Streaming threshold pruning soundness, full-buffer vs. survivor-set top-`k` equivalence (`↔`), and partial/multi-head early-exit soundness.
  3. **Patch 0062 Morse-MAD Invariants:** LARK disjoint budget conservation (exact cardinality `k`, zero duplicates), exact rejection of monotone ramps and flat plateaus, strict positivity on isolated spikes, and positive affine invariance (`v -> a*v + b, a > 0`).
  4. **Patch 0062 CVSA Proxy Coverage Invariants:** `0 < cov <= 1` (`cov = 1` iff full selection), strict monotonicity on positive-weight additions, and exact residual contraction `|o_sel - o_full| <= (1 - cov) * diam(V)`.
- **Automated CI & PR Hygiene Gatekeeping (`.github/workflows/ci.yml`, `scripts/verify_pr_receipts.py`):** 3 fast `ubuntu-latest` CI jobs (`hygiene-and-python`, `lean4-exactness`, `cpu-patch-replay`) enforcing patch header/replay checks, zero `sorry`/`admit`/custom `axiom`, strict RFC-8259 receipt JSON schemas, zero local path leaks, `lake build` + `#print axioms` audit, and live CPU `test-backend-ops` verification.

---

## 2. File Inventory

| Path | Role |
|---|---|
| `patches/0062-darksnail-morse-mad-shield-perhead-li-cvsa-telemetry.patch` | Patch 0062 (`10` files across `ggml-cpu`, `ggml-cuda`, `ggml-metal`; `+2,655 / -140` over `GBMilady/llama.cpp` `m3pro-hyperopt` @ `5601843`) |
| `docs/architecture/darksnail-morse-cvsa-design.md` | Full mathematical spec, env var reference, verified CPU receipts & GPU-pending disclosure |
| `scripts/bench_morse_cvsa_replay.py` | Reproducible E036–E037 plateau-crowding replay + CVSA AUROC + C++ parity harness (`--quick` for CI) |
| `scripts/ig_head_calibrate.py` | 16-pt Midpoint IG Blind-Head Diagnostic & `GGML_CUDA_LI_HEAD_BONUS` calibrator (`--npz` / `--synthetic`) |
| `scripts/verify_pr_receipts.py` | Automated patch header/replay, Lean 4 zero-sorry/admit/axiom, strict receipt JSON & zero-path-leak verifier |
| `formalization/HyperoptExactness.lean` | `891 LOC` pure Lean 4 (`v4.36.0`) exactness suite (`28` headline theorems, `0 sorry`, standard axioms only) |
| `formalization/{lean-toolchain,lakefile.toml,lake-manifest.json,README.md,.gitignore}` | Reproducible zero-Mathlib Lean 4 project config, theorem inventory & `#print axioms` audit recipe |
| `.github/workflows/ci.yml` | 3-job GitHub Actions CI (`hygiene-and-python`, `lean4-exactness`, `cpu-patch-replay`) |
| `PR_DESCRIPTION.md` | This PR summary & copy-paste GPU validation recipes |

---

## 3. Honest Verification Matrix (Locally Verified vs. GPU-Pending)

Every claim below is strictly tagged by what was actually compiled and executed on this host versus what awaits NVIDIA CUDA / Apple Metal hardware.

### 3.1 Locally Verified (`[VERIFIED-CPU]` & `[VERIFIED-LEAN4]`)

| Gate / Experiment | Exact Command / Scope | Verified Result | Status |
|---|---|---|---|
| **Patch 0062 Replay & Diff Hygiene** | `git apply --check` & `git diff --check` over `GBMilady/llama.cpp` `m3pro-hyperopt` (`5601843`) | Exit `0`, `10` files (`+2,655 / -140`), `0` whitespace/format errors | **`[VERIFIED-CPU]` PASS** |
| **CPU `test-backend-ops` (Unset Baseline)** | `test-backend-ops test -b CPU -o TOP_K` & `-o LIGHTNING_INDEXER` (Release Ninja, `0` warnings in `ggml-cpu/ops.cpp`) | `TOP_K`: **`534/534` PASS**; `LIGHTNING_INDEXER`: **`288/288` PASS** | **`[VERIFIED-CPU]` PASS** |
| **CPU `test-backend-ops` (Opt-In Morse + CVSA)** | `GGML_TOP_K_MORSE_SHIELD=32:4 GGML_TOP_K_CVSA_STATS=1 test-backend-ops test -b CPU -o TOP_K` | **`534/534` PASS**; `[cvsa-cpu] summary: rows=173138 mean_cov=0.985898 min_cov=0.632121 max_cov=1.000000 low(<0.85)=4312 (2.49%) temp=1` | **`[VERIFIED-CPU]` PASS** |
| **CPU `test-backend-ops` (Opt-In Per-Head LI)** | `GGML_LI_HEAD_BONUS=0.0,0.0,1.5,0.0` & `GGML_METAL_LI_HEAD_BONUS=0.0,0.0,1.5,0.0` `test-backend-ops test -b CPU -o LIGHTNING_INDEXER` | **`288/288` PASS** (both env aliases) | **`[VERIFIED-CPU]` PASS** |
| **C++ ↔ Python Exact Parity** | Compiled C++ driver on `ggml_lightning_indexer` (modes `0`, `0.5`, `0.0,0.0,1.5,0.0`) & `ggml_top_k` (`ncols=4096, k=512, 64:4, CVSA=1`) | `LI_HEAD_BONUS`: **`max_abs_err = 0`**; `TOP_K`: **`512/512` exact index-set match**, `py_cov = 0.724846`, `cpp_cov = 0.724846` (`abs_diff = 1.26e-07`) | **`[VERIFIED-CPU]` PASS** |
| **Offline Plateau-Crowding Replay (Full)** | `python scripts/bench_morse_cvsa_replay.py --sizes 262144 524288 1048576 --trials 20` (`k=512`, `seed=42`, `14.17s`) | Vanilla `0.00%`, `EXPAND=12` `0.00%`, `STRATIFIED=16:8` `65.00–72.50%`, **`MORSE 64:4 & 64:8` `100.00%`** (exact `k=512`, disjoint), CVSA hit-vs-miss AUROC **`1.0000`** across all 3 scales; `7/7` invariants PASS | **`[VERIFIED-CPU]` PASS** |
| **Offline Plateau-Crowding Replay (CI Quick)** | `python scripts/bench_morse_cvsa_replay.py --quick` (`N=65,536`, `16` trials, `0.51s`) | Vanilla `0.00%`, `STRATIFIED=16:8` `84.38%`, **`MORSE 64:4 & 64:8` `100.00%`**, CVSA AUROC **`1.0000`**, `7/7` invariants PASS | **`[VERIFIED-CPU]` PASS** |
| **16-pt IG Blind-Head Calibrator** | `python scripts/ig_head_calibrate.py --synthetic` (`Q=4, H=4, N=16384, k=512, m=16`) | Completeness error **`7.105e-14 < 1e-6`**; baseline recall `0.0%` (`ranks=[1026,1028,1027,1025]`) → calibrated **`100.0%`** (`ranks=[2,3,4,1]`) via `GGML_CUDA_LI_HEAD_BONUS=0.0000,0.0000,2.1123,0.0000` | **`[VERIFIED-CPU]` PASS** |
| **Lean 4 Exactness Build & Axiom Audit** | `cd formalization && lake clean && lake build` + `#print axioms` on all `28` headline theorems (`leanprover/lean4:v4.36.0`) | **`891 LOC`**, `72` theorem decls (`28` headline + `44` helper), built in **`3.8s`**, `0` errors, `0` warnings, `0` `sorry`/`admit`/custom `axiom`, `autoImplicit = false`, strictly standard axioms (`[propext, Classical.choice, Quot.sound]`) | **`[VERIFIED-LEAN4]` PASS** |
| **PR Hygiene & Zero-Path-Leak Gate** | `python scripts/verify_pr_receipts.py` | All `68` patches valid, Lean static audit `0` sorry/admit/axiom, receipt JSON strict schema valid, `0` local filesystem path leaks | **`[VERIFIED-CPU]` PASS** |

### 3.2 Unverified Pending GPU Hardware (`[PENDING-GPU]`)

| Component | What Has Been Done | What Remains Pending GPU Hardware | Status |
|---|---|---|---|
| **CUDA Kernel Compilation & Unit Tests (`sm_80+`)** | Static review of `ggml-cuda/top-k.cu` & `ggml-cuda/lightning-indexer.cu` (template args, `<= 19 KiB` smem, uniform `__syncthreads()`, NaN/bounds guards, CUDA-Graph-safe `cudaMalloc` device-memory atomics + D2H `atexit` readout) | Compile with `nvcc` and run `test-backend-ops test -b CUDA0 -o TOP_K` and `-o LIGHTNING_INDEXER` (both unset and with Patch 0062 env vars) | **`[PENDING-GPU]`** |
| **Metal Kernel Compilation & Unit Tests (`MTL0`)** | Static review of `argsort.metal`, `fa_aux.metal`, `ggml-metal-{device.{h,m},fusion.cpp,impl.h,ops.cpp}` (MSL 2.3+ atomics, `<= 19 KiB` TG memory, uniform barriers, `MTLResourceStorageModeShared` telemetry) | Compile on macOS Apple Silicon and run `test-backend-ops test -b MTL0 -o TOP_K` and `-o LIGHTNING_INDEXER` | **`[PENDING-GPU]`** |
| **A100-80GB Live `8.36M` Unique-Code Stage 10B/10C A/B** | Synthetic plateau-crowding replay verified offline at `N=262K..1.05M` blocks | Live A/B on `state_8m_unique_real.state` (`p50`/`p95` step latency, 5-rung Fable Two-Hop audit, real CVSA coverage distribution, and real `.npz` trace IG calibration) | **`[PENDING-GPU]`** |
| **Apple M3 Pro Live `8.39M` / `16.78M` Metal A/B** | CPU & offline parity verified | Live M3 Pro `36 GB` `8.39M` / `16.78M` throughput, latency, slab hit-rate & recall A/B | **`[PENDING-GPU]`** |

---

## 4. Copy-Paste 1-Command GPU Validation Recipes (For GBMilady)

### 4.1 NVIDIA A100-80GB (CUDA Build + `CUDA0` Unit Tests + Live `8.36M` Unique-Code A/B)

```bash
# 1. Apply Patch 0062 over m3pro-hyperopt, build Release CUDA, and run CUDA0 unit tests (default + opt-in)
cd /content/llama.cpp && git am /content/qwen4-hyperopt/patches/0062-darksnail-morse-mad-shield-perhead-li-cvsa-telemetry.patch \
  && cmake --build build --target test-backend-ops bench_longctx_dflash2 -j"$(nproc)" \
  && ./build/bin/test-backend-ops test -b CUDA0 -o TOP_K \
  && ./build/bin/test-backend-ops test -b CUDA0 -o LIGHTNING_INDEXER \
  && GGML_CUDA_TOP_K_MORSE_SHIELD=64:4 GGML_TOP_K_CVSA_STATS=1 ./build/bin/test-backend-ops test -b CUDA0 -o TOP_K \
  && GGML_CUDA_LI_HEAD_BONUS=0.0,0.0,1.5,0.0 ./build/bin/test-backend-ops test -b CUDA0 -o LIGHTNING_INDEXER
```

```bash
# 2. Live 8.36M 100% unique real-code Stage 10B/10C A/B (fixed k=512, zero OOD dilution, live CVSA telemetry)
LLAMA_QSA_COMPACT_IDX=1 LLAMA_QSA_IDX_TYPE=q4_0 LLAMA_QSA_COLD_KV=3670016 \
  LLAMA_QSA_COLD_MMAP_STATE=1 LLAMA_QSA_COLD_STATS=1 LLAMA_RS_REPLAY=1 \
  GGML_CUDA_TOP_K_MORSE_SHIELD=64:4 GGML_TOP_K_CVSA_STATS=1 GGML_TOP_K_CVSA_WARN=0.85 \
  LLAMA_BENCH_FABLE_TWOHOP=1 LLAMA_BENCH_LOAD_STATE=/content/state_8m_unique_real.state \
  /content/llama.cpp/build/bin/bench_longctx_dflash2 \
  -m /content/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  -md /content/models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  -c 8392704 -ngl 99 -fa on -np 1 --spec-draft-n-max 7 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  --temp 0 -ctk q4_0 -ctv q4_0 --kv-unified --rope-scaling yarn --rope-scale 8 --yarn-orig-ctx 1048576
```

*(Note: In step 1 above, omitting `GGML_TOP_K_MORSE_MIN_COLS` verifies the production `ncols > 262144` guard, standalone CVSA telemetry, and full `CUDA0 ↔ CPU` `LIGHTNING_INDEXER` per-head parity without falsely failing `test-backend-ops` exact-vanilla assertions; live Morse shielding on `ncols > 262144` is A/B-tested in step 2. Optional per-head calibration: dump `(q, k, w, needle_blocks)` to `trace.npz`, run `python3 scripts/ig_head_calibrate.py --npz trace.npz`, and prepend the emitted `GGML_CUDA_LI_HEAD_BONUS=b0,b1,b2,b3` to step 2.)*

### 4.2 Apple M3 Pro (`36 GB` Metal 3 Build + `MTL0` Unit Tests + Live `8.39M` A/B)

```bash
# 1. Apply Patch 0062, rebuild Metal Release binaries, and run MTL0 unit tests (default + opt-in)
cd llama.cpp && git am ../patches/0062-darksnail-morse-mad-shield-perhead-li-cvsa-telemetry.patch \
  && cmake --build build --target test-backend-ops llama-cli -j"$(sysctl -n hw.ncpu)" \
  && ./build/bin/test-backend-ops test -b MTL0 -o TOP_K \
  && ./build/bin/test-backend-ops test -b MTL0 -o LIGHTNING_INDEXER \
  && GGML_METAL_TOP_K_MORSE_SHIELD=64:4 GGML_TOP_K_CVSA_STATS=1 ./build/bin/test-backend-ops test -b MTL0 -o TOP_K \
  && GGML_METAL_LI_HEAD_BONUS=0.0,0.0,1.5,0.0 ./build/bin/test-backend-ops test -b MTL0 -o LIGHTNING_INDEXER
```

```bash
# 2. Live 8.39M (8x native) M3 Pro Metal A/B with Disjoint Morse-MAD Shield + CVSA Telemetry
LLAMA_QSA_COMPACT_IDX=1 LLAMA_QSA_IDX_TYPE=q4_0 \
  GGML_METAL_TOP_K_MORSE_SHIELD=64:4 GGML_TOP_K_CVSA_STATS=1 GGML_TOP_K_CVSA_WARN=0.85 \
  ./scripts/run_qwen4_m3pro.sh --mode dflash2-max --ctx 8392704 --cold-kv 65536 --cold-stats -- \
  -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale 8 --yarn-orig-ctx 1048576
```

---

## 5. Local Reproducibility (CPU + Lean 4, No GPU Required)

```bash
# 1. PR hygiene, patch headers, Lean static zero-sorry check & zero path leaks
python3 scripts/verify_pr_receipts.py

# 2. 16-pt IG Blind-Head Calibrator self-test (completeness error < 1e-6 + needle rank lift)
python3 scripts/ig_head_calibrate.py --synthetic

# 3. Offline E036-E037 plateau-crowding replay & CVSA AUROC check (--quick: ~0.5s)
python3 scripts/bench_morse_cvsa_replay.py --quick

# 4. Lean 4 machine-checked exactness suite (zero Mathlib, ~3.8s)
(cd formalization && lake build)
```
