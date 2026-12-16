# Patch 0064 Architecture — DarkSnail Disjoint Morse-MAD Peak Shielding, Per-Head `LI_HEAD_BONUS`, & Free CVSA Proxy Coverage Telemetry

**Origin / Attribution:** Contributed by `@sneed-and-feed` in [PR #1](https://github.com/GBMilady/qwen4-hyperopt/pull/1) (DarkSnail × Qwen4 Hyperopt), rebased onto Patch 0063 (`d591257`) and live-verified on Apple9 M3 Pro (`MTL0`) + CPU.  
**Patch File:** [`patches/0064-darksnail-morse-mad-shield-perhead-li-cvsa-telemetry.patch`](../../patches/0064-darksnail-morse-mad-shield-perhead-li-cvsa-telemetry.patch)  
**Replay Suite:** [`scripts/bench_morse_cvsa_replay.py`](../../scripts/bench_morse_cvsa_replay.py)  
**Target Base:** `GBMilady/llama.cpp` (`m3pro-hyperopt` @ `d591257`, immediately after Patch 0063)  
**Design Invariants:** 100% opt-in via environment variables · zero behavioral or performance change when unset · zero `.state` format changes · strict `TOP_K` cardinality `== k` (zero OOD softmax dilution).

---

## 1. Motivation: The E036–E037 Plateau-Crowding SNR Floor & Confabulation Ladder

In `E036–E037` (`8.36M` 100% unique real C++/CUDA code, `1,942` files), Qwen4-35B-A3B's 4-head Lightning Indexer (`sum_h w_h * ReLU(q_h . k)`) exhibits two coupled retrieval failure modes:

1. **Broad Semantic Plateau Crowding at Fixed `k = 512`:** High-entropy code domains (authentication boilerplate, logging, serialization) form broad contiguous score plateaus (`200–600` pooled blocks wide) whose absolute score sits above an isolated `4–7`-block paraphrased needle.
   - **Vanilla `TOP_K`** fills all `512` slots with the broad plateaus and misses the needle completely.
   - **`EXPAND=W` (Patch 0036v3b / 0055)** expands global winners into contiguous sentence windows, which fixes split-sentence truncation once a signpost enters top-`k`, but cannot rescue a needle buried below the global top-`k` cutoff.
   - **`STRATIFIED=S:W` (Patch 0036v2)** rescues needles in quieter strata, but still loses needles that share a temporal stratum with a taller plateau.
   - **Raising `k` to `2x–4x` (`LLAMA_QSA_TOP_K_BLOCKS=2048`, Patch 0046)** increases FlashAttention softmax entropy beyond the pretrained `k = 512` distribution (OOD softmax dilution) without eliminating plateau dominance.
2. **Unobserved Retrieval Collapse ("The Confabulation Ladder"):** When a query's score mass escapes the `k = 512` budget (low attention-mass coverage), Qwen4 does not naturally abstain — it escalates from recency bias to confident value/suffix/attribution confabulation with no runtime diagnostic signal.

Patch 0062 ports three lightweight, zero-retraining primitives from DarkSnail directly into `ggml-cpu`, `ggml-cuda`, and `ggml-metal`:

1. **Disjoint 3-Point Discrete Morse + Strided Robust MAD Peak Shielding** (`GGML_TOP_K_MORSE_SHIELD`)
2. **Per-Head `LI_HEAD_BONUS` Vector** (`GGML_LI_HEAD_BONUS` / `GGML_CUDA_LI_HEAD_BONUS` / `GGML_METAL_LI_HEAD_BONUS`)
3. **Free CVSA-Style Proxy Coverage Telemetry** (`GGML_TOP_K_CVSA_STATS`)

---

## 2. Mathematical Specification

### 2.1 Disjoint 3-Point Discrete Morse + Strided Robust MAD Peak Shielding

Given a contiguous score row $s \in \mathbb{R}^{N}$ (`N = ncols`), fixed selection budget $k$, shield slot budget $M$, and window width $W \in [1, 16]$, define:

```math
n_{\text{peaks}} = \lfloor M / W \rfloor, \qquad M_{\text{eff}} = n_{\text{peaks}} \cdot W < k, \qquad k_{\text{global}} = k - M_{\text{eff}}.
```

#### 1. 256-Sample Strided Robust Median and MAD (`SparseRouteArena` Convention)

Sample $S = 256$ strided indices $j_r = \lfloor r \cdot N / 256 \rfloor$ for $r = 0, \dots, 255$, or $r \bmod N$ when $N < 256$, retaining only finite unmasked scores with $|s[j]| < \infty$ and $s[j] > -10^{30}$.

Let $n_s$ be the valid sample count, and sort the valid samples in non-decreasing order:

```math
\begin{aligned}
u_{(0)} &\le \dots \le u_{(n_s - 1)}, \qquad \mathrm{med} = u_{(\lfloor n_s / 2 \rfloor)}, \qquad d_r = |u_r - \mathrm{med}|, \qquad \mathrm{mad} = d_{(\lfloor n_s / 2 \rfloor)}, \\
\mathrm{scale} &= \begin{cases} 1.4826 \cdot \mathrm{mad}, & \text{if } \mathrm{mad} > 10^{-6}, \\ \max\!\left(\dfrac{1}{n_s} \sum_{r=0}^{n_s - 1} d_r,\; 10^{-6}\right), & \text{otherwise.} \end{cases}
\end{aligned}
```

#### 2. Bilateral Local-Detrended 3-Point Discrete Morse Strict Peaks

For each interior column $i \in \{1, \dots, N-2\}$ with finite unmasked neighbors $s[i-1], s[i], s[i+1]$:

- **Strict 3-Point Discrete Morse Maximum:** $(s[i] > s[i-1]) \land (s[i] > s[i+1]) \land (s[i] > \mathrm{med})$.
- **Bilateral Shoulder Baseline:** With detrend radius $r = \min(\max(1, \lfloor N / 4 \rfloor), \max(4, W))$, define the left and right shoulder baselines $s_L, s_R$ by taking $s[i - r]$ and $s[i + r]$ when valid, falling back to $s[i-1]$ and $s[i+1]$ respectively.
- **Bilateral Prominence and Robust MAD Z-Score:** A candidate peak is kept if and only if $\mathrm{prom}(i) > 0$, where:

```math
\mathrm{prom}(i) = s[i] - \max(s_L, s_R), \qquad z_{\text{morse}}(i) = \frac{\mathrm{prom}(i)}{\mathrm{scale}}.
```

**Key Algebraic Properties** (machine-checked in `formalization/HyperoptExactness.lean` and tested numerically in `bench_morse_cvsa_replay.py`):

- **Exact zero on flat plateaus and monotone ramps:** Both the strict peak gate and $\mathrm{prom}(i) > 0$ vanish identically on any constant plateau, linear ramp, or step-function plateau edge.
- **Exact positive affine invariance:** Under $s' = a \cdot s + b$ with $a > 0$, we have $\mathrm{med}' = a\,\mathrm{med} + b$, $\mathrm{scale}' = a\,\mathrm{scale}$, and $\mathrm{prom}' = a\,\mathrm{prom}$, so $z_{\text{morse}}(i)$ and peak rankings are strictly invariant.

#### 3. LARK Disjointness and Exact Budget Pigeonhole Conservation

- Partition the global top $k$ winners into kept global winners $G$ and bottom fallback slots $F$ satisfying $|G| = k_{\text{global}},\; |F| = M_{\text{eff}},\; G \cap F = \emptyset$.
- Each Morse peak $p$ expands to a clamped contiguous window $[w_s, w_s + W)$ with lead $\lfloor (W - 1) / 2 \rfloor$.
- Only windows strictly disjoint from $G$ and from all previously accepted shield windows are admitted into the shield set $S$, so $|S| = n_{\text{sel}} \cdot W \le M_{\text{eff}}$ and $S \cap G = \emptyset$.
- If $|S| < M_{\text{eff}}$ (for example, on flat or monotone inputs), remaining slots are filled with the first elements of $F \setminus S$.

Because $|F| = M_{\text{eff}}$ and $|S \cap F| \le |S|$, the pigeonhole bound guarantees exact cardinality preservation:

```math
|F \setminus S| = |F| - |S \cap F| \ge M_{\text{eff}} - |S| \implies |\mathrm{out}| = |G| + |S| + (M_{\text{eff}} - |S|) = k,
```

with 100% pairwise distinct indices in $[0, N)$.

### 2.2 Per-Head `LI_HEAD_BONUS` Vector (Backward-Compatible Patch 0036 Extension)

Qwen4's Lightning Indexer has `N_HEAD = 4` heads:

```math
s(q, k) = \sum_{h=0}^{3} w_h \cdot \mathrm{ReLU}(q_h \cdot k).
```

Patch 0062 extends Patch 0036's single-float `GGML_CUDA_LI_HEAD_BONUS` across CPU, CUDA, and Metal:

- **Unset / empty:** exact baseline $s(q, k) = \sum_{h=0}^{3} w_h \mathrm{ReLU}(q_h \cdot k)$ with zero overhead.

**Single float `"alpha"` (legacy Patch 0036):**

```math
s(q, k) = \sum_{h=0}^{3} v_h + \alpha \cdot \max_{h \in \{0..3\}} v_h, \qquad v_h = w_h \mathrm{ReLU}(q_h \cdot k).
```

**4 comma-separated floats `"b0,b1,b2,b3"` (Patch 0062 per-head calibration):**

```math
w_{\text{eff}}[h] = w_h \cdot (1 + b_h), \qquad s(q, k) = \sum_{h=0}^{3} w_{\text{eff}}[h] \cdot \mathrm{ReLU}(q_h \cdot k).
```

Because every CUDA and Metal Lightning Indexer kernel already stages $w_h$ once per threadgroup/warp before the inner KV scan loop, per-head scaling incurs **zero extra FLOPs and zero extra VRAM** in the hot KV loop. Values can be calibrated offline via `scripts/ig_head_calibrate.py`.

### 2.3 Free CVSA-Style Proxy Coverage Telemetry

For temperature $T > 0$ with default $T = 1.0$, and valid unmasked index set $V = \{j \in [0, N) : \mathrm{isfinite}(s[j]) \land s[j] > -10^{30}\}$, define the full-row and selected-set log-sum-exp terms $\ell_{\text{all}}, \ell_{\text{sel}}$:

```math
\begin{aligned}
\ell_{\text{all}} &= \log \sum_{j \in V} \exp(s[j] / T), \qquad \ell_{\text{sel}} = \log \sum_{j \in I \cap V} \exp(s[j] / T), \\
\mathrm{cov}(I) &= \exp\!\left(\min(0,\; \ell_{\text{sel}} - \ell_{\text{all}})\right) \in (0, 1].
\end{aligned}
```

- **Zero extra memory pass:**
  - **CPU (`ggml-cpu/ops.cpp`):** accumulates online `(m_all, sum_all)` inside the existing index-initialization pass over `src_data`.
  - **CUDA (`ggml-cuda/top-k.cu`) & Metal (`kernels/argsort.metal`):** when Morse Shield is active, `top_k_morse_peak_scan` accumulates chunk `(m, sum)` inside the same scan pass and reduces into a tiny atomic summary struct (`cudaMalloc` device buffer copied back once at `atexit` on CUDA — 100% CUDA-Graph safe with HBM-speed device atomics and zero decode-time syncs; 64-byte `MTLResourceStorageModeShared` on Metal). When `GGML_TOP_K_CVSA_STATS=1` is enabled without Morse Shield, a lightweight 1-pass standalone kernel records the same summary.
- When `GGML_TOP_K_MORSE_SHIELD` or `GGML_TOP_K_CVSA_STATS` is enabled on CUDA or Metal, fused `LIGHTNING_INDEXER + TOP_K` automatically falls back to the unfused path so the full score row is available; when unset, fused `LI+TOP_K` runs untouched.

---

## 3. Runtime Environment Variable Reference

| Variable | Default | Backend(s) | Effect |
|---|---|---|---|
| `GGML_TOP_K_MORSE_SHIELD=<M \| M:W>` | unset (off) | CPU, CUDA, Metal | Enables Disjoint Morse-MAD Peak Shielding (`M <= 512` shield slots, window width `W in 1..16`, `n_peaks = M / W`). |
| `GGML_CUDA_TOP_K_MORSE_SHIELD=<M \| M:W>` | unset | CUDA (Metal fallback) | CUDA-specific alias (overrides `GGML_TOP_K_MORSE_SHIELD`). |
| `GGML_METAL_TOP_K_MORSE_SHIELD=<M \| M:W>` | unset | Metal | Metal-specific alias (overrides CUDA/generic aliases). |
| `GGML_TOP_K_MORSE_MIN_COLS=<int>` | `1025` CPU / `262145` GPU | CPU, CUDA, Metal | Optional `ncols` guard override for deterministic unit testing (`k >= 4` allowed when explicitly set). |
| `GGML_LI_HEAD_BONUS=<a \| b0,b1,b2,b3>` | unset (`0`) | CPU (CUDA/Metal fallback) | Single float = legacy Patch 0036 max-head bonus; 4 floats = per-head multiplicative weight bonus `w_eff[h] = w[h] * (1 + b_h)`. |
| `GGML_CUDA_LI_HEAD_BONUS=<a \| b0,b1,b2,b3>` | unset | CUDA (CPU/Metal fallback) | CUDA-specific alias (backward-compatible with Patch 0036). |
| `GGML_METAL_LI_HEAD_BONUS=<a \| b0,b1,b2,b3>` | unset | Metal | Metal-specific alias. |
| `GGML_TOP_K_CVSA_STATS=1` | `0` (off) | CPU, CUDA, Metal | Enables LSE proxy coverage telemetry (`mean_cov`, `min_cov`, `max_cov`, low-coverage count printed on exit). |
| `GGML_TOP_K_CVSA_TEMP=<float>` | `1.0` | CPU, CUDA, Metal | Temperature `T` for CVSA proxy coverage (`>= 1e-6`). |
| `GGML_TOP_K_CVSA_WARN=<float>` | `0.85` | CPU, CUDA, Metal | Low-coverage warning threshold in `[0, 1]`. |
| `GGML_TOP_K_CVSA_INTERVAL=<int>` | `1024` | CPU | Periodic stderr report interval in rows (`<= 0` prints exit summary only). |

---

## 4. Verification Receipts (Brutal Honesty: Verified vs. GPU-Pending)

### 4.1 Locally Verified on CPU (`[VERIFIED-CPU]`, GCC 16.2.0 / Ninja Release)

| Check | Configuration | Exact Result |
|---|---|---|
| Patch Replay (`git apply --check`) | On `GBMilady/llama.cpp` `m3pro-hyperopt` (`5601843`) | **PASS** (exit `0`, 10 files, `+2655 / -140`, `git diff --check` clean) |
| CPU Build (`test-backend-ops`) | `-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_METAL=OFF` | **PASS** (`0` warnings in `ggml-cpu/ops.cpp`) |
| `test-backend-ops test -b CPU -o TOP_K` | Default (all env vars unset) | **`534/534` PASS** (`Backend CPU: OK`) |
| `test-backend-ops test -b CPU -o LIGHTNING_INDEXER` | Default (all env vars unset) | **`288/288` PASS** (`Backend CPU: OK`) |
| `test-backend-ops test -b CPU -o TOP_K` | `GGML_TOP_K_MORSE_SHIELD=32:4 GGML_TOP_K_CVSA_STATS=1` | **`534/534` PASS** (`rows=173138 mean_cov=0.985901 min_cov=0.632121 max_cov=1.000000 low(<0.85)=4310 (2.49%)`) |
| `test-backend-ops test -b CPU -o LIGHTNING_INDEXER` | `GGML_LI_HEAD_BONUS=0.0,0.0,1.5,0.0` | **`288/288` PASS** (`Backend CPU: OK`) |
| C++ Analytical `LI_HEAD_BONUS` Parity | Modes `0` (unset), `1` (`0.5`), `2` (`0.0,0.0,1.5,0.0`) on `ggml_lightning_indexer` | **`max_abs_err = 0`** across all 3 modes |
| C++ ↔ Python `ggml_top_k` Parity | `ncols=4096, k=512, MORSE_SHIELD=64:4, CVSA_STATS=1` | **`512/512` exact index-set match**, `cov_abs_diff = 1.26e-07` (`py=0.724846`, `cpp=0.724846`) |

### 4.2 Offline E036–E037 Plateau-Crowding Replay (`scripts/bench_morse_cvsa_replay.py`, Fixed `k = 512`, `seed = 42`, `20` trials/scale)

| Block Scale `N` (`kpool=4` tokens) | Vanilla `TOP_K` | `EXPAND=12` | `STRATIFIED=16:8` | **`MORSE_SHIELD=64:4`** | **`MORSE_SHIELD=64:8`** | CVSA Hit-vs-Miss AUROC |
|---:|---:|---:|---:|---:|---:|---:|
| `262,144` (`1.05M` tok) | `0.00%` | `0.00%` | `70.00%` | **`100.00%`** (`k=512`, disjoint) | **`100.00%`** (`k=512`, disjoint) | **`1.0000`** (`0.9901` vs `0.1981`) |
| `524,288` (`2.10M` tok) | `0.00%` | `0.00%` | `72.50%` | **`100.00%`** (`k=512`, disjoint) | **`100.00%`** (`k=512`, disjoint) | **`1.0000`** (`0.9833` vs `0.1998`) |
| `1,048,576` (`4.19M` tok) | `0.00%` | `0.00%` | `65.00%` | **`100.00%`** (`k=512`, disjoint) | **`100.00%`** (`k=512`, disjoint) | **`1.0000`** (`0.9694` vs `0.1898`) |

All 7 mathematical invariant checks pass (`cardinality_exact_k`, `disjoint_zero_dups`, `valid_index_bounds`, `affine_invariance_exact`, `flat_plateau_safe_fallback`, `monotone_ramp_exact_fallback`, `cvsa_bounds_and_monotonicity`).

### 4.2b Locally Verified on Apple M3 Pro (`[VERIFIED-METAL]`, Apple9 Metal 3 / Apple Clang Release)

| Check | Configuration | Exact Result |
|---|---|---|
| Metal Build (`test-backend-ops`, all 39 embedded Metal libraries) | Rebased on `d591257` (`Patch 0063`) | **PASS** (`0` Apple Clang warnings, `0` MSL errors) |
| `test-backend-ops test -b MTL0 -o TOP_K` & `LIGHTNING_INDEXER` | Default (all env vars unset) | **`3/3 backends passed` (`Backend MTL0: OK`)** |
| `test-backend-ops test -b MTL0 -o LIGHTNING_INDEXER` | `GGML_METAL_LI_HEAD_BONUS=0.5` | **`3/3 backends passed` (`Backend MTL0: OK`)** *(fixed missing `max(0.0f, ...)` floor in 6 Metal MMA & 7 CUDA kernels)* |
| `test-backend-ops test -b MTL0 -o LIGHTNING_INDEXER` | `GGML_METAL_LI_HEAD_BONUS=0.0,0.0,1.5,0.0` | **`3/3 backends passed` (`Backend MTL0: OK`)** |
| `test-backend-ops test -b MTL0 -o TOP_K` | `GGML_TOP_K_CVSA_STATS=1` | **`3/3 backends passed`** (`[cvsa-metal] mean_cov=1.000000`, `18,616` rows, 64-bit carry-chained counters) |
| Live 3-Kernel `MTL0` vs `CPU` Morse-MAD Parity | `ncols=4096` & `524288`, `k=512`, `MORSE_SHIELD=64:4`, `CVSA_STATS=1` | **ALL 3 kernels live (`th_max=1024`)**, `unique_mtl=512/512` (`0` dups), **`3/3` plateau-buried needles rescued**, `[cvsa-metal]` matches `[cvsa-cpu]` to 6 decimals (`min=0.395599`, `max=0.726146`) |

### 4.3 Unverified / GPU-Hardware Pending (`[PENDING-CUDA]`)

- **CUDA (`nvcc` / A100-80GB):** CUDA hunks in `ggml-cuda/top-k.cu` and `ggml-cuda/lightning-indexer.cu` were statically reviewed (and hardened with `cudaStreamIsCapturing()` graph-capture protection on CVSA lazy init plus the `fmaxf(0.0f, ...)` head-bonus floor fix), **but have NOT been compiled with `nvcc` or benchmarked on live `state_8m_unique_real.state` yet.**

---

## 5. One-Command GPU A/B Validation Recipes

### 5.1 NVIDIA A100-80GB (CUDA Unit Tests + `8.36M` Unique-Code E036/E037 A/B)

```bash
# 1. Apply Patch 0064 & run CUDA backend unit tests (default unset + standalone CVSA + Per-Head LI parity)
#    (Note: test-backend-ops -o TOP_K includes ncols=262155 & 524288 > 262144, so keep MORSE_SHIELD unset
#     during vanilla CPU-parity unit tests and A/B test MORSE_SHIELD on live long-context runs in step 2.)
git am patches/0064-darksnail-morse-mad-shield-perhead-li-cvsa-telemetry.patch
cmake --build build --target test-backend-ops bench_longctx_dflash2 -j
./build/bin/test-backend-ops test -b CUDA0 -o TOP_K
./build/bin/test-backend-ops test -b CUDA0 -o LIGHTNING_INDEXER
GGML_TOP_K_CVSA_STATS=1 \
  ./build/bin/test-backend-ops test -b CUDA0 -o TOP_K
GGML_CUDA_LI_HEAD_BONUS=0.0,0.0,1.5,0.0 \
  ./build/bin/test-backend-ops test -b CUDA0 -o LIGHTNING_INDEXER

# 2. A/B on 8.36M 100% unique real code (fixed k=512, zero OOD dilution, live CVSA telemetry)
LLAMA_QSA_COMPACT_IDX=1 LLAMA_QSA_IDX_TYPE=q4_0 LLAMA_QSA_COLD_KV=3670016 \
  LLAMA_QSA_COLD_MMAP_STATE=1 LLAMA_QSA_COLD_STATS=1 LLAMA_RS_REPLAY=1 \
  GGML_CUDA_TOP_K_MORSE_SHIELD=64:4 GGML_TOP_K_CVSA_STATS=1 GGML_TOP_K_CVSA_WARN=0.85 \
  LLAMA_BENCH_MULTI=1 LLAMA_BENCH_LOAD_STATE=/content/state_8m_unique_real.state \
  ./build/bin/bench_longctx_dflash2 -m Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  -md Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf -c 8392704 -ngl 99 -fa on -np 1 \
  --spec-draft-n-max 7 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  --temp 0 -ctk q4_0 -ctv q4_0 --kv-unified --rope-scaling yarn --rope-scale 8 --yarn-orig-ctx 1048576
```

### 5.2 Apple M3 Pro (Metal 3 Unit Tests + Live `8.39M` A/B)

```bash
# 1. Apply Patch 0064 & run Metal backend unit tests (default unset + standalone CVSA + Per-Head LI parity)
git am patches/0064-darksnail-morse-mad-shield-perhead-li-cvsa-telemetry.patch
cmake --build build --target test-backend-ops -j
./build/bin/test-backend-ops test -b MTL0 -o TOP_K
./build/bin/test-backend-ops test -b MTL0 -o LIGHTNING_INDEXER
GGML_TOP_K_CVSA_STATS=1 \
  ./build/bin/test-backend-ops test -b MTL0 -o TOP_K
GGML_METAL_LI_HEAD_BONUS=0.0,0.0,1.5,0.0 \
  ./build/bin/test-backend-ops test -b MTL0 -o LIGHTNING_INDEXER

# 2. Live 8.39M M3 Pro A/B with Morse-MAD Shield + CVSA Telemetry (optional per-head LI vector)
LLAMA_QSA_COMPACT_IDX=1 LLAMA_QSA_IDX_TYPE=q4_0 \
  GGML_METAL_TOP_K_MORSE_SHIELD=64:4 GGML_TOP_K_CVSA_STATS=1 \
  GGML_METAL_LI_HEAD_BONUS=0.0,0.0,1.5,0.0 \
  ./scripts/run_qwen4_m3pro.sh --mode dflash2-max --ctx 8392704 --cold-kv 65536 --cold-stats -- \
  -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale 8 --yarn-orig-ctx 1048576
```
