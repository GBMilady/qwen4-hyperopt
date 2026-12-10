# Metal & DFlash2 Kernel Engineering Audit: `qwen4exp` (Qwen4-35B-A3B) on Apple M3 Pro

- **Date:** 2026-12-10
- **Target Hardware:** Apple M3 Pro (Apple9 GPU, 18 cores, Metal 3, 36 GB Unified Memory, 150 GB/s memory bandwidth, `has_simdgroup_mm = true`, `has_bfloat = true`, `has_tensor = false`)
- **Repository Audited:** `/Volumes/External NVMe/Models/llama.cpp` (HEAD `03ab4fa`, read-only audit; zero modifications)
- **Target Models Audited:**
  - Target: `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`qwen4exp`, 30.62 GiB on disk, 19.89 GiB GPU-resident with lazy PLE)
  - Draft: `/Volumes/External NVMe/Models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`dflash` / `VARIANT_DFLASH2`, 0.22 GiB)
- **Constraint:** Strictly lossless / bit-equivalent or FP32-accumulation-equivalent optimizations only — **no further weight quantization**.

---

## Executive Summary & Roofline Baseline

`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` streams **3.267 GB of active weights per single-token decode** (excluding KV/SSM state), giving a hard theoretical bandwidth ceiling of **45.91 tok/s** on M3 Pro's 150 GB/s unified memory bus. Crucially, unlike classic MoE models dominated by 4-bit expert weights, **68.4% (2.235 GB/tok)** of single-token weight traffic is **`Q8_0` dense projections** (Linear/GDN SSM + LM Head + Full Attention + Hyper-Connections + Shared Expert), **17.3% (566 MB/tok)** is **`Q4_K` MoE experts** (8 of 256 active), and **11.4% (372 MB/tok)** is **`BF16` dense weights** (`hc_ffn_*`, QSA indexer, `ssm_beta_alpha`).

With DFlash2 block speculative decoding (`block_size = 8`, verifying `K = 8` tokens per target forward pass), dense `Q8_0`/`BF16`/`F32` weights are amortized 8× across the verify batch (effective dense cost drops from 2.70 GB/tok to **0.338 GB/tok**), shifting the bottleneck from dense bandwidth to:
1. **Correct DFlash2 integration** — currently **broken silently** because `dflash.target_feature = "hc_mixed"` is ignored and `qwen4exp.cpp` exports raw un-normalized `hc_stream_mean` instead of `attn_mix.cur`.
2. **Unbatched `Q4_K` MoE verification (`ne21 = 8`)** — `ggml_metal_op_mul_mat_id_use_mm` requires `ne21 >= 32`, forcing 64 independent `mul_mv_id` dispatches per layer with duplicate expert reads, **and** `mul_mv_id_q4_K` wastes **50% of every SIMDgroup** on `ffn_down_exps` (`ne00 = 512`, only 2 Q4_K blocks vs stride 4).
3. **Dense `Q8_0` `mul_mv` scalar byte inner loop & M3 Ultra-tuned `mul_mv_mma` occupancy** (`nsg = 16` = 512 threads/TG on an 18-core GPU).
4. **High-frequency micro-kernel launch & SIMD-underutilization overhead** (`GGML_OP_SSM_CONV` dispatches **1 thread/threadgroup** at `N=1` and 8 threads/TG at `N=8`; 80× unfused `sigmoid(inject)*2 + dsv4_hc_post`; 160× unfused ops/draft in `build_dflash2_conv`; missing `ggml_internal_top_k_rows` on Metal forcing dense QSA masks).

---

## 1. DFlash2 + `qwen4exp` Integration Gap

### 1.1 Exact GGUF Metadata & Tensor Audit

#### Draft Model: `/Volumes/External NVMe/Models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`
- **Size / Structure:** 240,356,608 bytes (0.22 GiB), GGUF v3, 37 KVs, 81 tensors.
- **Key Metadata:**
  | Key | Value | Status in `llama.cpp` |
  |---|---|---|
  | `general.architecture` | `"dflash"` | Handled (`LLM_ARCH_DFLASH`) |
  | `dflash.block_count` | `5` | Handled |
  | `dflash.context_length` | `1048576` | Handled |
  | `dflash.embedding_length` | `2048` | Matches target `qwen4exp.embedding_length` |
  | `dflash.feed_forward_length` | `6144` | Handled |
  | `dflash.attention.head_count` / `head_count_kv` | `16` / `2` | Handled |
  | `dflash.attention.key_length` / `value_length` | `128` / `128` | Handled |
  | `dflash.attention.layer_norm_rms_epsilon` | `1e-6` | Handled |
  | `dflash.rope.dimension_count` / `freq_base` | `128` / `10000000.0` | Handled (`LLAMA_ROPE_TYPE_NEOX`, no M-RoPE sections) |
  | `dflash.attention.causal` | `True` | Handled (`common/speculative.cpp:1065-1067, 1154`) |
  | `dflash.block_size` | `8` | Handled (`common/speculative.cpp:1058`) |
  | `dflash.conv_kernel_size` / `conv_group_size` | `2` / `16` | Handled (`src/models/dflash.cpp:54-56`) |
  | `dflash.selector_rank` / `selector_top_k` | `256` / `16` | Handled (`src/models/dflash.cpp:57-59`) |
  | `dflash.target_layers` | `[20, 24, 28, 32, 36]` | Handled (strictly ascending, 0-indexed into 40 layers) |
  | **`dflash.target_feature`** | **`"hc_mixed"`** | **UNHANDLED — SILENT NUMERICAL CORRUPTION** |
  | `dflash.attention.sliding_window` | `2048` | Partial: KV cache uses SWA, but **bounded replay skipped** |
  | `dflash.attention.sliding_window_pattern` | `[True, True, True, True, True]` | All 5 layers SWA |
  | `tokenizer.ggml.mask_token_id` | `248077` | Handled (`llama-vocab.cpp:2968`, `< vocab 248320`) |
  | `tokenizer.ggml.eos_token_id` / `padding_token_id` | `248046` / `248044` | Handled |

- **Tensor Inventory (81 tensors):**
  - **Global (6):** `enc.output_norm.weight` `[2048] F32`, `fc.weight` `[10240, 2048] Q4_K` (`5 × 2048 = 10240`), `output_norm.weight` `[2048] F32`, `selector_hidden.weight` `[2048, 256] Q4_K`, `selector_predecessor.weight` `[256, 248320] Q4_K` (35.8 MB), `selector_successor.weight` `[256, 248320] Q4_K` (35.8 MB).
  - **Shared with target via `ctx_other`:** No `token_embd.weight` and no `output.weight` in GGUF (`src/models/dflash.cpp:279-300` borrows target's).
  - **Per-layer `blk.0..4` (15 tensors/layer = 75):** `attn_conv_base` `[2048, 2, 2] F32`, `attn_conv_proj.weight` `[2048, 512] Q4_K`, `attn_k.weight` `[2048, 256] Q4_K`, `attn_k_norm.weight` `[128] F32`, `attn_norm.weight` `[2048] F32`, `attn_output.weight` `[2048, 2048] Q4_K`, `attn_q.weight` `[2048, 2048] Q4_K`, `attn_q_norm.weight` `[128] F32`, `attn_v.weight` `[2048, 256] Q4_K` (`Q6_K` on `blk.2, blk.4`), `ffn_conv_base` `[2048, 2, 2] F32`, `ffn_conv_proj.weight` `[2048, 512] Q4_K`, `ffn_down.weight` `[6144, 2048] Q4_K` (`Q6_K` on `blk.2, blk.4`), `ffn_gate.weight` `[2048, 6144] Q4_K`, `ffn_norm.weight` `[2048] F32`, `ffn_up.weight` `[2048, 6144] Q4_K`.

#### Target Model: `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`
- **Size / Structure:** 32.88 GB (30.62 GiB) on disk, 882 tensors, `qwen4exp`.
- **Architecture Hyperparameters:** `block_count = 40` (30 GDN recurrent + 10 full QSA attention at `il % 4 == 3`: layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39), `embedding_length = 2048`, `hyper_connection.count = 4`, `hyper_connection.low_rank = 256`, `expert_count = 256`, `expert_used_count = 8`, `expert_feed_forward_length = 512`, `expert_shared_feed_forward_length = 512`, `ssm.conv_kernel = 4`, `ssm.state_size = 128`, `ssm.group_count = 16`, `ssm.time_step_rank = 32`, `ssm.inner_size = 4096`, `attention.head_count = 16`, `head_count_kv = 2`, `key_length = value_length = 256`, `rope.dimension_count = 64` (`[11, 11, 10, 0]`), `attention.indexer.head_count = 4`, `indexer.key_length = 128`, `indexer.top_k = 2048`, `compress_ratios = 4` on full-attn layers, `ple.layers = [1]`, `ple.ngram_size = 3`, `ple.heads_per_ngram = 8` (16 hash heads total), `embedding_length_per_layer_input = 128`.

---

### 1.2 Primary Blocker: `dflash.target_feature = "hc_mixed"` Silently Ignored

#### Root Cause Trace
In `src/models/qwen4exp.cpp:506-529`:
```cpp
for (int il = 0; il < n_layer; ++il) {
    ...
    // Lines 509-513: UNCONDITIONALLY exports raw hc_stream_mean BEFORE build_ple and build_hc_mix!
    if (res->t_layer_inp.size() > (size_t) il && cparams.embeddings_layer_inp[il]) {
        res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
        cb(res->t_layer_inp[il], "layer_inp", il);
    }

    if (ple_embd && ple_layers.count(il)) {
        res_hc = build_ple(res_hc, ple_embd, il);
    }

    // Lines 519-526: computes the grouped-RMSNorm + low-rank SiLU MLP sigmoid-gated HC mix
    const hc_mix_result attn_mix = build_hc_mix(
        res_hc,
        model.layers[il].hc_attn_norm,
        model.layers[il].hc_attn_down_inject,
        model.layers[il].hc_attn_up,
        il);
```

Inside `build_hc_mix` (`src/models/qwen4exp.cpp:365-425`), `attn_mix.cur` is computed by:
1. Grouped RMSNorm across `[n_embd, n_hc]` (`hc_attn_norm`),
2. Low-rank projection `hc_attn_down_inject` → `scale(1/n_hc)` → `SiLU` → `hc_attn_up` (producing per-stream weights),
3. `ggml_dsv4_hc_pre_gated(res_hc, pre, 1.0f / n_hc)` (i.e., `mean_s(sigmoid(pre_s) * res_hc_s)`), labeled `"hc_mixed"` at `src/models/qwen4exp.cpp:421`.

By contrast, `hc_stream_mean(ctx0, res_hc)` (`src/models/qwen4exp.cpp:354-362`) is the unweighted arithmetic average `0.25 * (h_0 + h_1 + h_2 + h_3)` without the learned `sigmoid(pre)` stream gating. Because `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` was trained with `dflash.target_feature = "hc_mixed"`, feeding `hc_stream_mean` into `fc.weight` `[10240, 2048]` causes **silent distribution mismatch** (zero errors logged, severely degraded draft acceptance rate).

Note also a subtle bonus: tapping `attn_mix.cur` directly **eliminates** `hc_stream_mean()` (3 adds + 1 scale per tapped layer × 5 layers = 20 redundant ops/forward pass) and already produces a contiguous `F32 [n_embd, n_tokens]` tensor directly compatible with `build_layer_inp_dev()` (`src/llama-graph.cpp:4713-4741`) and host extraction (`src/llama-context.cpp:2836-2866`). Note that for `target_layers = [20, 24, 28, 32, 36]`, `ple.layers = [1]` is already applied at layer 1, so tapping `attn_mix.cur` after `build_hc_mix` is also ordered cleanly after `build_ple` if a future model ever taps layer 1.

#### Exact Patch Plan for `dflash.target_feature = "hc_mixed"`

| # | File | Exact Lines | Required Change |
|---|---|---|---|
| 1 | `include/llama.h` | After L1210 (`llama_set_embeddings_layer_inp_dev`) | Add `enum llama_layer_inp_feature { LLAMA_LAYER_INP_FEATURE_DEFAULT = 0, LLAMA_LAYER_INP_FEATURE_HC_MIXED = 1 };` and `LLAMA_API void llama_set_embeddings_layer_inp_feature(struct llama_context * ctx, enum llama_layer_inp_feature feature);`. |
| 2 | `src/llama-arch.h` & `src/llama-arch.cpp` | `llama-arch.h` near `LLM_KV_DFLASH_*`; `llama-arch.cpp` ~L453-464 | Register `LLM_KV_DFLASH_TARGET_FEATURE` → `"%s.target_feature"` so GGUF loading and logging recognize the key cleanly. |
| 3 | `src/llama-cparams.h` | Near L64 (`bool embeddings_layer_inp_dev = false;`) | Add `enum llama_layer_inp_feature embeddings_layer_inp_feature = LLAMA_LAYER_INP_FEATURE_DEFAULT;`. |
| 4 | `src/llama-context.h` & `src/llama-context.cpp` | `llama-context.h` near `set_embeddings_layer_inp_dev`; `llama-context.cpp` L220 (init), ~L1473 (method), ~L4821 (C API wrapper) | Implement `llama_context::set_embeddings_layer_inp_feature(enum llama_layer_inp_feature feature)` updating `cparams.embeddings_layer_inp_feature` and setting `sched_need_reserve = true` when changed; expose via C API wrapper `llama_set_embeddings_layer_inp_feature`. |
| 5 | `src/models/qwen4exp.cpp` | L509-529 (and check L578 if `il == n_layer` ever needed) | Gate L509-513 on `cparams.embeddings_layer_inp_feature != LLAMA_LAYER_INP_FEATURE_HC_MIXED`. Immediately after `build_hc_mix(...)` at L526, add: `if (res->t_layer_inp.size() > (size_t) il && cparams.embeddings_layer_inp[il] && cparams.embeddings_layer_inp_feature == LLAMA_LAYER_INP_FEATURE_HC_MIXED) { res->t_layer_inp[il] = attn_mix.cur; cb(res->t_layer_inp[il], "layer_inp", il); }`. |
| 6 | `common/speculative.cpp` | L1060-1075 (meta read) & L1131-1140 (target ctx setup) | Read `"dflash.target_feature"` via `llama_model_meta_val_str(model_dft, "dflash.target_feature", buf, sizeof(buf))`. If non-empty: accept `"hc_mixed"` → `LLAMA_LAYER_INP_FEATURE_HC_MIXED`, `"hc_mean"` / `""` → `LLAMA_LAYER_INP_FEATURE_DEFAULT`, and fail fast with an error log for any unknown feature name (never silently ignore!). Call `llama_set_embeddings_layer_inp_feature(ctx_tgt, feature)` right beside `llama_set_embeddings_layer_inp(...)` at L1131-1135. |
| 7 | `src/models/dflash.cpp` (optional diagnostics) | L40-65 (`load_arch_hparams`) | Optionally read `LLM_KV_DFLASH_TARGET_FEATURE` into `hparams` (or log it in `llama-model.cpp` info dump) for observability. |

---

### 1.3 Secondary Gap: All-SWA Bounded Replay Disabled on `Qwen4-35B-A3B-DFlash2`

In `common/speculative.cpp:1084-1092`:
```cpp
const uint32_t n_swa_dft = llama_model_n_swa(model_dft);
const bool is_swa_bounded = n_swa_dft > 1 &&
        llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0;
```
`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` has `dflash.attention.sliding_window = 2048` and `dflash.attention.sliding_window_pattern = [True, True, True, True, True]` (all 5 layers are SWA), **without** `dflash.hyper_connection.count` (because the draft model itself has standard residual connections, not hyper-connections). Consequently `is_swa_bounded` evaluates to `false` (`swa_bound = 0`), forcing `common_speculative_state_dflash::process()` (`common/speculative.cpp:1244-1290`) to run `fc` + 5-layer K/V injection on **every prompt token** even when `n_prompt >> 2048`, wasting prefill compute on KV entries that are immediately evicted by the 2048-token sliding window.

**Fix (`common/speculative.cpp:1085-1087`):** Replace the `dflash.hyper_connection.count` heuristic with an explicit check that all draft layers are SWA (e.g., expose `llama_model_n_layer_swa(model_dft)` or check `n_swa_dft > 1 && llama_model_is_swa_all(model_dft)` — note `llama_hparams::is_swa_any()` already exists at `src/llama-hparams.cpp` and `is_swa(il)` can be checked over `0..n_layer-1`). With `swa_bound = 2048`, only the final 2048 prompt tokens are projected into DFlash2's KV cache.

---

### 1.4 CLI / Binary Support & Runtime Configuration Traps

1. **`llama-speculative` (`examples/speculative/speculative.cpp`) CANNOT run DFlash2:**
   - Lines 94–112 initialize `ctx_dft` via `common_init_from_params(params_dft)` without passing `ctx_other = ctx_tgt` (unlike `common_speculative_init_from_params` in `common/speculative.cpp`).
   - `src/llama-context.cpp:255-257` immediately throws `"dflash requires ctx_other"` because `Qwen4-35B-A3B-DFlash2` omits `token_embd.weight` and `output.weight`.
   - **Supported binaries:** `llama-cli` (routes through `server_context` → `common_speculative_init`), `llama-server` (`tools/server/server-context.cpp:3855-3970`), and `llama-speculative-simple` (`examples/speculative-simple/speculative-simple.cpp`).
2. **Default `--draft-max` is `3` (`common/common.h:351`), NOT `7`:**
   - `Qwen4-35B-A3B-DFlash2` is trained with `dflash.block_size = 8` (1 anchor token + 7 masked draft slots). Running without `--draft-max 7` cuts block utilization in half (4-token verify instead of 8-token verify) and loses ~1.5× dense-weight amortization.
   - `common_params_speculative::need_n_rs_seq()` (`common/common.h:423-434`) returns `draft.n_max`. When passed to target `cparams.n_rs_seq = 7`, `src/llama-context.cpp:192-206` automatically enables `cparams.rs_replay = true` on `qwen4exp`, giving O(1)-memory GDN recurrent-state replay rollback instead of expensive full-state snapshots.
   - **Recommended invocation:** `--draft-max 7` (with `--draft-min 1` or default). Also consider auto-defaulting `draft.n_max = block_size - 1` for DFlash/DFlash2 when the user did not explicitly override `--draft-max`.

---

### 1.5 Verified Compatible Mechanisms (No Changes Needed)

- **`dflash.attention.causal = True`:** Serialized to `"true"` by `llama-impl.cpp:153`, parsed at `common/speculative.cpp:1065-1067`, enforced via `llama_set_causal_attn(ctx_dft, true)` at L1154.
- **`tokenizer.ggml.mask_token_id = 248077`:** Loaded in `llama-vocab.cpp:2968`, read via `llama_vocab_mask()` at `common/speculative.cpp:1070`, valid index `< 248320` in target `token_embd.weight`.
- **DFlash2 auto-detection:** `has_selector` (`selector_hidden.weight` present) selects `VARIANT_DFLASH2` (`src/models/dflash.cpp:40, 48-49`); `common_speculative_types_from_gguf` (`common/speculative.cpp:3038-3043`) and `common_speculative_init` (`L3413-3437`) dispatch cleanly.
- **Zero-copy `layer_inp_dev` on Metal:** `supports_embd_row()` (`src/llama-context.cpp:1487-1507, 2366-2381`) succeeds because target & draft share the Metal backend and `target_layers = [20, 24, 28, 32, 36]` is strictly ascending (`common/speculative.cpp:1139-1149`).
- **All-SWA ISWA KV cache:** `llama_kv_cache_iswa` allocates 0 base layers + 5 SWA layers sized `GGML_PAD(min(n_ctx, 2048 * n_seq_max + n_ubatch), 256)` (~2.6 MB at `F16`).
- **DFlash2 Metal op coverage:** `GGML_OP_TOP_K` (radix path for `ncols = 248320`, `ggml-metal-ops.cpp:6251-6458`), `GGML_OP_PAD`, `GGML_OP_FILL`, `GGML_OP_GET_ROWS` (`Q4_K`/`F32`), and `GGML_OP_SET_ROWS` are all supported natively on Metal (`ggml-metal-device.m:1847-1856, 2070-2080`).

---

## 2. Metal Kernel, Fusion, & Runtime Bottlenecks on M3 Pro

### 2.1 Exact Weight & Active-Bandwidth Breakdown (`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`)

Measured directly from the GGUF header (all 882 tensors):

| Weight Category | Quant / Dtype | Total Size | Active / 1-tok (`N=1`) | Share (`N=1`) | Active / K=8 Verify (`N=8`) |
|---|---|---:|---:|---:|---:|
| Linear / GDN SSM (`attn_qkv_gate`, `ssm_out`) | `Q8_0` | 1,069.55 MB | 1,069.55 MB | 32.7% | 1,069.55 MB (1×) |
| MoE Experts (`ffn_{gate,up,down}_exps`, 8/256) | `Q4_K` | 18,119.40 MB | 566.23 MB | 17.3% | **~3,900–4,530 MB*** |
| Output LM Head (`output.weight`, `[2048, 248320]`) | `Q8_0` | 540.34 MB | 540.34 MB | 16.5% | 540.34 MB (1×) |
| Hyper-Connections FFN (`hc_ffn_{down_inject,up}`) | `BF16` | 338.17 MB | 338.17 MB | 10.4% | 338.17 MB (1×) |
| Full Attention (`attn_{q,k,v,output}`, 10 layers) | `Q8_0` | 289.67 MB | 289.67 MB | 8.9% | 289.67 MB (1×) |
| Hyper-Connections Attn (`hc_attn_{down_inject,up}`) | `Q8_0` | 179.65 MB | 179.65 MB | 5.5% | 179.65 MB (1×) |
| Shared Expert (`ffn_{gate,up,down}_shexp`) | `Q8_0` | 133.69 MB | 133.69 MB | 4.1% | 133.69 MB (1×) |
| MoE Router (`ffn_gate_inp`, `[2048, 256]` × 40) | `F32` | 83.89 MB | 83.89 MB | 2.6% | 83.89 MB (1×) |
| QSA Indexer (`indexer.{q,k}_proj`, 10 layers) | `BF16` | 26.21 MB | 26.21 MB | 0.8% | 26.21 MB (1×) |
| PLE Key/Value (`blk.1.ple_{key,value}`) | `Q8_0` | 22.29 MB | 22.29 MB | 0.7% | 22.29 MB (1×) |
| SSM Beta/Alpha (`ssm_beta_alpha`, 30 layers) | `BF16` | 7.86 MB | 7.86 MB | 0.2% | 7.86 MB (1×) |
| Norms, biases, conv1d, `output_hc_{down,up}` | `F32`/`Q4_K`/`BF16` | 9.42 MB | 9.42 MB | 0.3% | 9.42 MB (1×) |
| Token Embeddings (`token_embd.weight`) | `Q8_0` | 540.34 MB | 0.002 MB | 0.0% | 0.017 MB |
| Per-Layer Token Embd (`per_layer_token_embd`) | `IQ4_NL` | 11,520.30 MB | 0.001 MB | 0.0% | 0.009 MB |
| **Total** | — | **32.88 GB (30.62 GiB)** | **3.267 GB** | **100.0%** | **~6.60–7.23 GB** |

*\*For K=8 verification with 8 active experts out of 256: uniform random routing yields `256*(1 - (248/256)^8) ≈ 57.3` unique experts (~4.05 GB unique weights), while real text exhibits strong expert skew (typically ~35–48 unique experts = 2.5–3.4 GB unique weights). However, `llama.cpp` currently reads all 64 `(token, expert)` pairs unconditionally (~4.53 GB) because `mul_mv_id` does not group by expert.*

---

### 2.2 `Q8_0` `mul_mv` (68.4% of Decode) & `mul_mv_mma` (K=8 Verification)

#### Bottleneck 1: Scalar byte-by-byte inner loop & 2-barrier reduction in `kernel_mul_mv_q8_0_f32_impl`
- **Locations:** `ggml/src/ggml-metal/ggml-metal-impl.h:48-49` (`N_R0_Q8_0 = 2`, `N_SG_Q8_0 = 4`), `ggml/src/ggml-metal/ggml-metal-device.cpp:1141-1143`, `ggml/src/ggml-metal/kernels/mul_mv.metal:170-209, 544-598`.
- **What happens:**
  1. Each lane processes `ib = sgitg * 4 + ix` (`ix = tiisg / 4`, `il = tiisg % 4`), reading 8 `int8_t` weights (`qs[0..7]`) via a **scalar byte loop** (`mul_mv.metal:569-574`: `for (short i = 0; i < 8; ++i) sumq += qs[i] * yl[i];`). While `block_q8_0` is 34 bytes (2-byte aligned, not 4-byte aligned), `mul_mv_mma_q8_0` (`kernels/mul_mv_mma.metal:159`) already proves 2-byte-aligned `ushort4` loads (`*(device const ushort4 *)(qs)`) + unpack into `char4`/`half4` works cleanly and cuts load instructions 4×.
  2. `N_R0_Q8_0 = 2` reloads the `yl[8]` activation vector twice as often as `N_R0 = 4` (used by `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`). On `output.weight` (`[2048, 248320]`) and `attn_qkv_gate` (`[2048, 12288]`), `N_R0 = 4` halves activation L1/device traffic and threadgroup dispatch count.
  3. `helper_mv_reduce_and_write` (`mul_mv.metal:170-209`) executes **two `threadgroup_barrier`s** + shmem zeroing + two `simd_sum`s on every TG, even though `N_SG_Q8_0 = 4` only has 4 partial sums per row (1 barrier + direct 4-element lane sum in SG 0 suffices).
  4. On short-`ne00` `Q8_0` matrices (`blk.*.hc_attn_up.weight` `[256, 8192]`, 40 layers, `nb = 8` blocks): with `N_SG = 4` and 8 blocks/iter (`4 * 8 = 32` blocks/iter), **half of the 4 SIMDgroups (`sgitg = 2, 3`) do ZERO iterations** (`ib = 8..15 >= nb = 8`)! Dispatching `nsg = 2` (or `nsg = 1, nr0 = 4`) when `nb <= 8` doubles occupancy on all 40 `hc_attn_up` projections.

#### Bottleneck 2: M3 Ultra-tuned `mul_mv_mma` dispatch (`nsg = 16`) on 18-core M3 Pro
- **Locations:** `ggml/src/ggml-metal/ggml-metal-common.cpp:129-165`, `ggml/src/ggml-metal/ggml-metal-device.cpp:866, 902-925`, `ggml/src/ggml-metal/kernels/mul_mv_mma.metal:149-302`.
- **What happens:**
  - At DFlash2 `ne11 = 8`, `ggml_metal_op_mul_mat_use_mma` triggers and dispatches `kernel_mul_mv_mma_blk<NT, 1, mul_mv_mma_q8_0>` (good: uses `ushort4` loads + `simdgroup_half8x8` × `simdgroup_float8x8` MMA!).
  - **However**, `ggml-metal-device.cpp:866-925` uses constants explicitly tuned for **M3 Ultra** (60–80 GPU cores, see comment at `ggml-metal-common.cpp:129`):
    - `GGML_METAL_MIN_THREADGROUPS = 128`
    - `GGML_METAL_MMA_NSG_MID_ROWS = 16` (**512 threads/TG!**) for `ne01 <= 6144` — which hits almost **every single Qwen4 projection** (`attn_output` 2048, `ssm_out` 2048, `shexp` 512/2048, `attn_k/v` 512, `hc_attn_down_inject` 260)!
    - With `nsg = 16`, each TG allocates `16 * NT * 256 B` of threadgroup memory (4–16 KB/TG) and loops `for (short sg = 0; sg < NSG; ++sg)` in `mul_mv_mma_store` (`mul_mv_mma.metal:93-95`), while on M3 Pro (18 cores) `ne01 = 2048` with `NT = 4` (`32` rows/TG) only yields `64` TGs (3.5 TGs/core, uneven wave tail) and 512 threads/TG limits concurrent TG residency per core.
  - Lowering `nsg` to `4` or `8` (tuned via `props_dev->name` / GPU core count, or `ggml-metal-tuning.cpp`) improves TG/core concurrency and reduces `mul_mv_mma_store` reduction overhead on 18-core M3 Pro.
  - Also note: for `ne11 ∈ [9..16]` (`rt = 2`), `ggml-metal-common.cpp:62` excludes `Q8_0` from `mul_mv_mma_blk`, falling back to `kernel_mul_mv_mma_gen` (full F32 dequant + F32×F32 MMA = half Apple9 MMA throughput). Keeping DFlash2 at `block_size = 8` (`ne11 = 8`, `rt = 1`) avoids this cliff, and extending `mul_mv_mma_blk` to `rt = 2` (or using `ne11 <= 8`) keeps full FP16 MMA throughput.

---

### 2.3 `Q4_K` MoE `mul_mv_id` & K=8 Verification — Two Critical Bugs/Bottlenecks

#### Bottleneck 3 (CRITICAL — 50% SIMD Lane Waste on ALL 40 Layers): `ffn_down_exps` (`ne00 = 512`) in `kernel_mul_mv_q4_K_f32_impl`
- **Locations:** `ggml/src/ggml-metal/ggml-metal-impl.h:66-67` (`N_R0_Q4_K = 2`, `N_SG_Q4_K = 2`), `ggml/src/ggml-metal/kernels/mul_mv.metal:1640-1736, 3655`.
- **Exact Math:**
  - `blk.*.ffn_down_exps.weight` has shape `[512, 2048, 256]` (`Q4_K`).
  - `QK_K = 256`, so `nb = ne00 / QK_K = 512 / 256 = 2` blocks per row!
  - Inside `kernel_mul_mv_q4_K_f32_impl` (`mul_mv.metal:1653-1678`):
    ```metal
    const short ix = tiisg/8;  // 0..3 (4 groups of 8 lanes per 32-lane SIMDgroup)
    ...
    for (int ib = ix; ib < nb; ib += 4) {
    ```
  - Because `nb == 2`, **lanes 16..31 (`ix = 2` and `ix = 3`) NEVER ENTER THE LOOP!** Exactly **50% of every SIMDgroup (16 of 32 lanes) is 100% idle** across all 40 layers × 8 experts (`N=1`) and all 40 layers × 64 `(token, expert)` dispatches (`N=8`)!
- **Lossless Fix:** Add a `nb == 2` (or `ne00 == 512` / `nb % 4 == 2`) specialization (or template parameter `NB_PER_SG = 2`) where `ix = tiisg / 16` (`0..1`, 16 lanes per block, 2× finer split across the 8 sub-blocks of `Q4_K`: `il = (tiisg % 16) / 2`, `ir = tiisg % 2`, or assigning `ix = 0..1` to row 0 and `ix = 2..3` to row 1 so 1 SIMDgroup computes `2` rows simultaneously with **zero wasted lanes** and `NR0 = 4`!). Assigning `(ix & 1)` to block index and `(ix >> 1)` to row index doubles throughput per SIMDgroup with zero extra shared memory and identical FP32 accumulation!

#### Bottleneck 4 (CRITICAL FOR DFLASH2 K=8 VERIFY): `mul_mm_id` Threshold `ne21 >= 32` Forces Unbatched `mul_mv_id`
- **Locations:** `ggml/src/ggml-metal/ggml-metal-common.cpp:44-50`, `ggml/src/ggml-metal/ggml-metal-ops.cpp:3093-3257`.
- **What happens:**
  ```cpp
  bool ggml_metal_op_mul_mat_id_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
      return has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32;
  }
  ```
  - During DFlash2 K=8 verification (`ne21 = 8`, `ne20 = 8` active experts → 64 expert invocations per MoE projection × 3 projections × 40 layers = 7,680 invocations/verify step), `ne21 = 8 < 32` causes `ggml_metal_op_mul_mat_id_use_mm` to return **`false`**.
  - There is **no `mul_mv_mma_id` and no `mul_mv_ext_id`** in `ggml-metal`. It falls back to `kernel_mul_mv_id_q4_K_f32` (`ggml-metal-ops.cpp:3202-3257`), launching `grid.z = 8 * 8 = 64` **independent single-vector matvecs**.
  - **Two compounding penalties:**
    1. **Duplicate expert DRAM reads:** Whenever `m >= 2` tokens in the 8-token block route to the same expert (very frequent on high-prior experts, punctuation/code/formatting tokens: typically 15–40% duplicate rate across 64 slots), `mul_mv_id` reads that expert's `Q4_K` weights from unified memory `m` separate times instead of once!
    2. **Zero activation reuse across tokens:** Unlike `mul_mm_id` (which sorts `(token, expert)` pairs by expert via `kernel_mul_mm_id_map0`/`map1` at `ggml-metal-ops.cpp:3124-3195` and processes all tokens for an expert in a single tile), `mul_mv_id` cannot amortize weight loads across shared experts.
- **Lossless Fix (Two-stage):**
  1. **Quick win (testable immediately):** Benchmark lowering `ne21 >= 32` in `ggml_metal_op_mul_mat_id_use_mm` to `ne21 >= 8` (or `ne21 * ne20 >= 64` when `ne02 <= 256`), noting that `mul_mm_id` tiles `M=64, N=32` (`NR1 = 32`), so for an expert with `1..4` tokens, `mul_mm_id` pads `N` to 32 (wasting MMA compute, though still memory-bound!).
  2. **Optimal fix:** Add an **expert-grouped `mul_mv_id_grouped` / `mul_mv_mma_id`** kernel for `ne21 ∈ [2..31]` that reuses the lightweight `mul_mm_id_map0` expert-bucketing pass (only 256 experts × 8 tokens = 2 KB in TG memory!) and processes all `1..8` tokens routed to each unique active expert in one pass over the expert's `Q4_K` weights (register-tiling `sum[8]` or `simdgroup_half8x8` MMA). This eliminates 100% of duplicate expert DRAM reads **without** `mul_mm_id`'s 32-column padding waste, cutting MoE verify bandwidth by **20–35%**!

#### Bottleneck 5: DFlash2 Draft Model (`Q4_K` / `Q6_K`, `ne11 = 8`) Hits F32×F32 `mul_mv_mma_gen`
- **Locations:** `ggml/src/ggml-metal/ggml-metal-common.cpp:62-75`, `ggml/src/ggml-metal/kernels/mul_mv_mma.metal:655-753`.
- **What happens:** Every DFlash2 draft step processes `ne11 = 8` tokens through 5 layers + `fc` + `selector_{hidden,predecessor,successor}` — ALL quantized as `Q4_K` / `Q6_K`. Because `mul_mv_mma_blk` only supports `F16`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`MXFP4` (`ggml-metal-common.cpp:54-69`), `Q4_K` and `Q6_K` fall back to `kernel_mul_mv_mma_gen`, which dequantizes into `float4x4` and uses **F32×F32** `simdgroup_float8x8` MMA (half the throughput of `simdgroup_half8x8` on Apple9, plus 2× register pressure). Adding a `mul_mv_mma_q4_K` block-loader for `mul_mv_mma_blk` accelerates both DFlash2 drafting and `output_hc_{down,up}` verification.

---

### 2.4 Qwen4 Custom Ops Audit (`SSM_CONV`, `DSV4_HC`, `GATED_DELTA_NET`, `QSA`)

#### 1. `GGML_OP_SSM_CONV` — Extreme SIMD Underutilization (96.9% Idle at `N=1`, 75% Idle at `N=8`)
- **Locations:** `ggml/src/ggml-metal/ggml-metal-ops.cpp:1866-1901`, `ggml/src/ggml-metal/kernels/ssm.metal:38-160`.
- **Exact Dispatch:**
  ```cpp
  // ggml-metal-ops.cpp:1875-1900
  if (ne1 <= 16 && ne1 > 1) {
      ... // threads_per_tg = (BATCH_SIZE, 1, 1) where BATCH_SIZE = min(ne1, 16) = 8 at K=8!
      ggml_metal_encoder_dispatch_threadgroups(enc, ne01, (ne1 + bs - 1)/bs, ne2, bs, 1, 1);
  } else {
      ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne1, ne2, 1, 1, 1); // <--- 1 THREAD PER TG!!
  }
  ```
- **Impact on `qwen4exp`:** `ne01 = 8192` channels (`Q+K+V` concatenated, `d_conv = 4`) across **30 recurrent layers**.
  - At `N = 1`: launches **8,192 threadgroups of `(1, 1, 1)` thread each** per layer (**245,760 threadgroups/token**, 31 of 32 SIMD lanes wasted = **96.9% idle**!).
  - At `N = 8` (DFlash2 verify): launches **8,192 threadgroups of `(8, 1, 1)` threads** per layer (24 of 32 SIMD lanes wasted = **75% idle**!).
- **Lossless Fix:** Tile across `ne01` (channels) inside each threadgroup: dispatch `((ne01 + 127) / 128, (ne1 + bs - 1) / bs, ne2)` with `(32, 4, 1)` = 128 threads/TG (each thread handles 1 channel × `bs` tokens; or `(32, bs, 1)` for `bs ∈ [1..8]`). Cuts TG count by **32×–128×** and hits 100% SIMD lane occupancy with bit-exact FP32 math.

#### 2. `GGML_OP_DSV4_HC_PRE` & `GGML_OP_DSV4_HC_POST`
- **Locations:** `src/models/qwen4exp.cpp:399, 440-446, 578-580`, `ggml/src/ggml-metal/ggml-metal-ops.cpp:1625-1710`, `ggml/src/ggml-metal/kernels/misc.metal:690-980`.
- **Findings:**
  1. **Unfused `sigmoid(inject) * 2.0 + GGML_OP_DSV4_HC_POST` (`qwen4exp.cpp:440-446`):** Runs **80×/token** (Attn + FFN × 40 layers). Emits 3 separate kernels (`sigmoid`, `scale(2.0)`, `dsv4_hc_post_nocomb_f32`) with 2 encoder barriers for a 4-element vector (`[4, n_tokens]`). **Vulkan already fuses this exact pattern** (`ggml-vulkan-types.h:616, 625`: `hc_post_sigmoid_gate_pattern`); Metal does not! Adding `GGML_METAL_FUSION_HC_POST_SIGMOID` (or folding `sigmoid * 2.0` into a `gated` flag on `dsv4_hc_post_nocomb_f32`) eliminates **160 kernel dispatches + 160 barriers per forward pass**.
  2. **Missed `dsv4_hc_pre_gated` on `head_mix` (`qwen4exp.cpp:399, 578-580`):** `if (cparams.fused_dsv4_hc_pre && il >= 0)` skips the fused op when `il == -1` (`head_mix`), emitting 7 unfused kernels (`sigmoid + mul + cont + 3×add + scale`) instead of 1. Removing `&& il >= 0` (if `output_hc` dimensions match `n_hc = 4`) saves 6 dispatches.
  3. **Unfused `scale(1/n_hc) + silu` in `build_hc_mix` (`qwen4exp.cpp:387-394`):** 80×/token on `[256, n_tokens]` (160 dispatches → 80 if fused via `GGML_METAL_FUSION_SCALE_UNARY` or folded into `mul_mv` scale).

#### 3. `GGML_OP_GATED_DELTA_NET` (`rs_replay = true` & State Vectorization)
- **Locations:** `src/models/delta-net-base.cpp:200-285`, `ggml/src/ggml-metal/ggml-metal-ops.cpp:2084-2207`, `ggml/src/ggml-metal/ggml-metal-fusion.cpp:240-299`, `ggml/src/ggml-metal/kernels/gated_delta_net.metal:10-214`.
- **Verified GOOD:** `GGML_METAL_FUSION_GDN_CACHE` (`ggml-metal-fusion.cpp:240-299`) **DOES fuse** under `rs_replay = true` (DFlash2 mode) because `build_recurrent_attn_replay` sets `K = 1` (`n_written = 1`) and immediately follows `ggml_gated_delta_net_ext` with `ggml_cpy(new_state, state_dst)` (`delta-net-base.cpp:268-280`), avoiding an extra 128×128×32×4B = 2 MB state copy per layer (60 MB/step saved across 30 layers).
- **Remaining Kernel Bottlenecks:**
  1. `kernels/gated_delta_net.metal:91-210`: For `S_v = 128`, `NSG = 4`, each thread holds `ls[4]` at contiguous indices `is = tx * 4 + j`, yet loads/stores `s_ptr[is]`, `k_ptr[is]`, and `q_ptr[is]` via scalar `float` loops instead of vectorized **`float4`** loads/stores! Vectorizing `s_ptr`/`out_state` to `float4` cuts memory instructions 4× across 30 layers × 2 MB state = 60 MB read + 60 MB write (120 MB/step).
  2. All 4 SIMDgroups (`sgitg = 0..3`) independently re-read the exact same `k[128]` and `q[128]` vectors from device memory at every timestep (during K=8 verify + up to 7 replay steps = up to 15 timesteps/call). Caching `k[128]` and `q[128]` in 1 KB of `threadgroup float` memory eliminates 75% of `k`/`q` device reads.
  3. **GDN alpha/beta preprocessing (`src/models/qwen4exp.cpp:1256-1266`):** 4 sequential tiny kernels (`sigmoid(beta)`, `add(alpha, ssm_dt)`, `softplus`, `mul(ssm_a)`) on `[32, n_tokens]` × 30 layers = **120 tiny dispatches + barriers/step** — trivially collapsible into a single fused `gdn_gate_prep` op or `GGML_METAL_FUSION` pattern.

#### 4. QSA (`ggml_internal_top_k_rows` Missing on Metal)
- **Locations:** `src/models/qwen4exp.cpp:778-783, 858-889, 969-999`, `ggml/src/ggml-metal/ggml-metal-device.m:1864-1901, 1954-1956`.
- **Verified GOOD:** `qwen4exp.attention.indexer.key_length = 128` matches `OP_LIGHTNING_INDEXER_DK = 128` (`ggml-metal-impl.h:152`), so `GGML_OP_LIGHTNING_INDEXER` executes natively on Metal on all 10 full-attention layers.
- **Gap:** `qsa_top_k_rows` relies on custom op `"ggml_internal_top_k_rows"`, which is implemented **only** in `ggml-cpu/ops.cpp:12439` and `ggml-cuda/internal-ops.cu:665` — **NOT in `ggml-metal`**. Because `qwen4exp.cpp:984-985` probes backend support via `res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il})`, Metal automatically disables `cparams.fused_kv_rows` and falls back to `ggml_top_k_mask` (`qwen4exp.cpp:990-999`).
  - **Consequence:** At long contexts (`n_kv >> 2048`, e.g., 32K–256K), instead of passing a compact `[<=2048]` row index list to `ggml_flash_attn_ext_rows` (which Metal **already supports** at `ggml-metal-device.m:1864-1901`!), Metal allocates and writes a full `[n_kv, n_tokens]` F16 mask and forces Flash Attention to iterate/mask across the entire `n_kv` span on all 10 full-attention layers.
  - **Fix:** Implement `ggml_internal_top_k_rows` in `ggml-metal` (simple 1-kernel gather/dedup of `top_k` block indices + `extra` local window rows into `[n_sel_rows]` `I32`), unlocking `ggml_flash_attn_ext_rows` on Metal for O(2048) sparse attention regardless of context length.

---

### 2.5 `GGML_METAL_FUSION` Hit / Miss Matrix on `qwen4exp` + DFlash2

Inspected `ggml/src/ggml-metal/ggml-metal-fusion.cpp` (full, 1,351 lines):

| Pattern / Subgraph | Freq / Step | Metal Fusion Status | Exact Location & Opportunity |
|---|---:|---|---|
| `RMS_NORM + MUL(weight)` (`build_norm`) | ~142× | **HIT** (`NORM_MUL`) | `ggml-metal-fusion.cpp:890` |
| `RMS_NORM + SCALE` (`build_gdn_l2_norm`) | 60× | **HIT** (`NORM_SCALE`) | `ggml-metal-fusion.cpp:891`, `models.h:17` |
| `SSM_CONV + SILU` | 30× | **HIT** (`SSM_CONV_SILU`) | `ggml-metal-fusion.cpp:927`, `qwen4exp.cpp:1284-1287` |
| `GATED_DELTA_NET + CPY` (incl. `rs_replay`) | 30× | **HIT** (`GDN_CACHE`) | `ggml-metal-fusion.cpp:240-299, 898` |
| `TOPK_MOE` (softmax + argsort + get_rows + norm) | 40× | **HIT** (`TOPK_MOE`) | `ggml-metal-fusion.cpp:900-917` |
| `MOE_REDUCE` (8 experts) | 40× | **HIT** (`MOE_REDUCE_8`) | `ggml-metal-fusion.cpp:925` |
| `MUL_MAT + ADD` | `N∈[2..16]` only | **PARTIAL** | Only fused in `mul_mv_mma` (`N∈[2..16]`), NOT `mul_mv` (`N=1`) |
| **`SIGMOID + SCALE(2.0) + DSV4_HC_POST`** | **80×** | **MISS** | `qwen4exp.cpp:440-446` — 240 dispatches → 80 (Vulkan already fuses) |
| **`SCALE(1/hc) + SILU` (`build_hc_mix`)** | **80×** | **MISS** | `qwen4exp.cpp:387-394` — 160 dispatches → 80 |
| **GDN gate prep (`sigmoid`, `add`, `softplus`, `mul`)** | **30×** | **MISS** | `qwen4exp.cpp:1256-1266` — 120 dispatches → 30 |
| **`build_norm_gated` (`RMS_NORM*w` + `sigmoid(g)*x`)** | **30×** | **MISS** | `qwen4exp.cpp:725-728` — 90 dispatches → 30 (fold gated silu/sigmoid into norm) |
| **`sigmoid(gate) * cur` (full attn + shared expert)** | **50×** | **MISS** | `qwen4exp.cpp:1200-1203, 1385-1391` — 100 dispatches → 50 (`SIGMOID_MUL` / `SIGMOID_MUL_ADD`) |
| **`head_mix` (`il == -1`) `dsv4_hc_pre_gated`** | **1×** | **MISS** | `qwen4exp.cpp:399` skips fused op when `il < 0` (7 dispatches → 1) |
| **DFlash2 `build_dflash2_conv` (~16 ops × 2 × 5 layers)** | **10× / draft** | **MISS** | `src/models/dflash2.cpp:53-116` — **~160 tiny dispatches/draft → 10!** |

**Total reducible micro-kernel dispatches per `qwen4exp` forward pass:** ~**500+ dispatches & encoder barriers** (~20% of the entire graph's ~2,500–3,000 nodes), plus **~150 dispatches per DFlash2 draft pass**!

---

### 2.6 Command Buffer Splitting (`GGML_METAL_N_CB`), Residency Sets, Threadgroups & PLE Placement

#### 1. Command Buffer Chunking (`n_cb` / `n_nodes_chunk`)
- **Locations:** `ggml/src/ggml-metal/ggml-metal-context.m:569-609`, `ggml/src/ggml-metal/ggml-metal.cpp:707, 803`.
- **Behavior:** Default `n_cb = 1` uses the sequential 256-node chunked immediate-commit loop (`n_nodes_chunk = 256`, `ggml-metal-context.m:579`).
- **M3 Pro Impact:** A `qwen4exp` forward graph has ~2,500–3,200 nodes → **10–13 separate `MTLCommandBuffer` commits per forward pass**. Each chunk boundary forces an encoder end/commit, pays XNU/AGX submission overhead, and **terminates `ggml_metal_op_concurrency` across chunk edges** (breaking concurrent dispatch of independent Q/K/V or gate/up projections that straddle a 256-node boundary).
- **Optimization:** Use adaptive chunking (e.g., first chunk `64` nodes for minimal time-to-first-GPU-work, subsequent chunks `512–1024` nodes, or flush only at non-concurrent barrier points), reducing commits from ~12 to **3–4 per token** while preserving immediate GPU startup latency.

#### 2. Residency Sets & 36 GB Unified Memory Headroom
- **Locations:** `ggml/src/ggml-metal/ggml-metal-device.m:19-25, 933-1058, 2201-2219`.
- **Behavior:** On macOS 15+, `ggml-metal` attaches every Metal buffer to an `MTLResidencySet` with `[rset requestResidency]` and a 5 ms heartbeat thread (`keep_alive_s = 180`), wiring GPU buffers into physical RAM.
- **36 GB M3 Pro Memory Budget:**
  - macOS `recommendedMaxWorkingSetSize` on 36 GB M3 Pro defaults to ~24–27 GB (`sysctl iogpu.wired_limit_mb` can raise it if needed).
  - Target GPU-resident weights (`Qwen4-35B-A3B` excluding PLE): **19.89 GiB**
  - DFlash2 draft weights: **0.22 GiB**
  - Target recurrent state (30 layers × 2 MB) + QSA KV cache (10 layers, 2 KV heads × 256 dim, F16 = 20 KB/tok → 0.64 GiB at 32K ctx) + DFlash2 SWA KV (2.6 MB) + compute scratch (~0.8 GiB): **~1.6–2.0 GiB**
  - **Total GPU wired footprint (with lazy PLE): ~21.7–22.1 GiB** — fits cleanly inside 36 GB UM with zero swap/jetsam!
  - **If `per_layer_token_embd.weight` (10.73 GiB) were forced onto Metal:** total wired footprint jumps to **~32.8 GiB**, exceeding `recommendedMaxWorkingSetSize` and causing macOS page thrashing / severe slowdown or OOM!

#### 3. `per_layer_token_embd.weight` (`IQ4_NL`, 10.73 GiB) CPU vs Metal Placement
- **Locations:** `include/llama.h:220-223`, `common/common.h:520`, `src/llama-model.cpp:3714`, `src/llama-model-loader.cpp:1177-1207, 1500`, `src/models/qwen4exp.cpp:218-219, 480-488, 1490-1495`, `src/llama-impl.cpp:22-40`.
- **Verified Architecture:**
  - `qwen4exp.cpp:219` marks `per_layer_token_embd.weight` (`[128, 160003584]`, `IQ4_NL`, 10.73 GiB) with `TENSOR_READ_LAZY`.
  - Default `lazy_mode = LLAMA_LAZY_MODE_AUTO` (`include/llama.h:222`, `src/llama-model.cpp:3714`) automatically activates lazy CPU-mmap placement for any marked tensor `> 4 GiB` (requires `--mmap`, which is default on).
  - Before graph execution, `qwen4exp.cpp:1494` calls `llama_prefetch_rows(ple, idx.data(), idx.size())` (`src/llama-impl.cpp:22-40`), issuing async OS `madvise` prefetches for the **16 rows** (`ple.heads_per_ngram = 8` × 2 n-gram orders, layer 1 only) = **16 × 72 B = 1,152 bytes/tok** (9.2 KB at `K=8`).
  - `build_inp_ple` (`qwen4exp.cpp:480-488`) runs right beside `token_embd` at the start of the graph, so `ggml_get_rows` on CPU + 8 KB upload to Metal creates **only 1 tiny graph split at graph entry** (zero mid-graph GPU stalls!).
- **Verdict:** **Keep `per_layer_token_embd.weight` on CPU via default `LLAMA_LAZY_MODE_AUTO` (never `--no-mmap` and never force it to GPU).** The only pitfall to guard against is cold NVMe page faults on the first few tokens — if the external NVMe is USB/Thunderbolt, the 16 random 4 KB page reads/tok (`~64 KB`) can add ~0.5–1.5 ms on cold misses until the OS page cache warms hot n-gram buckets. Pre-touching common unigram/bigram buckets or ensuring `llama_prefetch_rows` fires as early as possible (before draft token verification starts) hides NVMe latency completely.

---

## 3. Prioritized Optimization Backlog

| Priority | Optimization | Target Files | Est. Speedup | Risk | Lossless Verification Method |
|---|---|---|---:|---|---|
| **P0** | **Implement `dflash.target_feature = "hc_mixed"`** | `include/llama.h`, `src/llama-arch.{h,cpp}`, `src/llama-cparams.h`, `src/llama-context.{h,cpp}`, `src/models/qwen4exp.cpp`, `common/speculative.cpp` | **Enables 2.0×–3.5× DFlash2** (fixes silent broken drafting) | Low | Compare DFlash2 acceptance rate (`mean_accept_len`) before vs after on fixed prompt; verify greedy output tokens match non-speculative target **100% bit-for-bit** (`temp=0`). |
| **P0** | **Enable All-SWA Bounded Replay + Default `--draft-max 7` for DFlash2** | `common/speculative.cpp:1084-1092`, `common/common.h:351` | **1.5×–1.8×** verify throughput vs default `draft-max=3`; cuts long-prompt draft prefill to O(2048) | Very Low | Greedy output identity vs target at `ctx > 4096`; verify draft KV replay skips tokens `< n_prompt - 2048`. |
| **P1** | **Fix 50% SIMD Lane Waste in `Q4_K` `mul_mv` / `mul_mv_id` for `nb == 2` (`ne00 = 512`)** | `ggml/src/ggml-metal/kernels/mul_mv.metal:1640-1736`, `ggml-metal-device.cpp:1173,1491` | **+8–15%** on `N=1` MoE; **+15–25%** on `N=8` MoE `ffn_down_exps` | Low | `test-backend-ops -o MUL_MAT_ID` & `MUL_MAT` (`Q4_K`, `ne00=512`); max abs diff `< 1e-5` vs reference; perplexity delta `0.0000`. |
| **P1** | **Expert-Grouped `mul_mv_id` / `mul_mv_mma_id` for `ne21 ∈ [2..31]`** | `ggml/src/ggml-metal/ggml-metal-common.cpp:44-50`, `ggml-metal-ops.cpp:3059-3257`, `kernels/mul_mv.metal` / `mul_mv_mma.metal` | **+18–30%** on DFlash2 `K=8` verify MoE stage (eliminates 20–35% duplicate expert DRAM reads) | Medium | `test-backend-ops -o MUL_MAT_ID` across `ne21=2..31` with duplicate & unique expert IDs; max abs logit diff `< 1e-4` vs `mul_mv_id`; greedy exact token match. |
| **P1** | **Vectorize `Q8_0` `mul_mv` (`ushort4` loads, `NR0=4`, 1-barrier reduce, `nsg=2` when `nb<=8`)** | `ggml/src/ggml-metal/kernels/mul_mv.metal:170-209, 544-598`, `ggml-metal-impl.h:48-49`, `ggml-metal-device.cpp:1141-1143` | **+10–18%** on `N=1` decode (targets 68.4% of total weight traffic!) | Low | `test-backend-ops -o MUL_MAT` (`Q8_0`, `ne00 ∈ {256, 512, 2048, 4096, 8192}`); max abs diff `< 1e-5`; perplexity delta `0.0000`. |
| **P2** | **Fix `GGML_OP_SSM_CONV` 1-Thread/TG Dispatch (Tile 128 Channels/TG)** | `ggml/src/ggml-metal/ggml-metal-ops.cpp:1866-1901`, `kernels/ssm.metal:38-160` | **+4–8%** overall decode & verify (eliminates 245K 1-thread TGs/tok) | Low | `test-backend-ops -o SSM_CONV` (`ne01=8192, d_conv=4, ne1 ∈ {1, 8, 64}`); bit-exact (`0.0` diff) vs existing kernel. |
| **P2** | **Tune `mul_mv_mma` `nsg` for 18-Core Apple9 (M3 Pro) + Add `Q4_K` `mul_mv_mma_blk`** | `ggml/src/ggml-metal/ggml-metal-device.cpp:866-925`, `ggml-metal-common.cpp:54-75`, `kernels/mul_mv_mma.metal` | **+8–15%** on `K=8` dense verify & **+20–35%** on DFlash2 draft model | Medium | `test-backend-ops -o MUL_MAT` (`Q8_0`, `Q4_K`, `ne11=2..16`); max abs diff `< 1e-3` (F16 MMA tolerance matching existing `mul_mv_mma_blk`). |
| **P2** | **Fuse Qwen4 & DFlash2 Micro-Ops (`HC_POST_SIGMOID`, `GDN_GATE_PREP`, `NORM_GATED`, `dflash2_conv`, `head_mix`)** | `ggml/src/ggml-metal/ggml-metal-fusion.cpp`, `ggml-metal-ops.cpp`, `kernels/misc.metal`, `src/models/qwen4exp.cpp:399`, `src/models/dflash2.cpp` | **+6–12%** decode/verify (~500 fewer dispatches/step) + **+15–25%** DFlash2 draft (~150 fewer dispatches/draft) | Low–Med | Unit test each fused pattern via `GGML_METAL_FUSION_DEBUG=2` + `GGML_METAL_FUSION_DISABLE=1` A/B comparison; max abs diff `< 1e-6`. |
| **P2** | **Vectorize `GGML_OP_GATED_DELTA_NET` (`float4` state + TG-cached `k`/`q`)** | `ggml/src/ggml-metal/kernels/gated_delta_net.metal:91-210` | **+3–6%** on 30 linear layers (120 MB/step state traffic + K=8 replay) | Low | `test-backend-ops -o GATED_DELTA_NET` (both standard and `rs_replay` modes); max abs diff `< 1e-6`. |
| **P3** | **Implement `ggml_internal_top_k_rows` on Metal (Unlock `flash_attn_ext_rows`)** | `ggml/src/ggml-metal/ggml-metal-device.m`, `ggml-metal-ops.cpp`, `kernels/misc.metal` | **1.5×–4×** on full-attention layers at long context (`n_kv >= 16K`) | Medium | Compare QSA layer outputs (`cparams.fused_kv_rows = true` vs `false` via `ggml_top_k_mask`) at `n_kv = 8192, 32768`; max abs diff `< 1e-4`. |
| **P3** | **Adaptive Command Buffer Chunking (`64` first chunk, `512–1024` subsequent)** | `ggml/src/ggml-metal/ggml-metal-context.m:569-609` | **+2–4%** decode latency (reduces 12 CB commits → 3–4, preserves concurrency) | Very Low | Bit-exact (`0.0` diff) vs `n_nodes_chunk = 256`; measure wall-clock decode/verify latency with `llama-bench`. |

---

## Appendix: Key Verification Commands (Post-Patch)

1. **Kernel numerical correctness (lossless check):**
   ```bash
   ./build/bin/test-backend-ops test -b Metal -o MUL_MAT
   ./build/bin/test-backend-ops test -b Metal -o MUL_MAT_ID
   ./build/bin/test-backend-ops test -b Metal -o SSM_CONV
   ./build/bin/test-backend-ops test -b Metal -o GATED_DELTA_NET
   ```
2. **DFlash2 lossless greedy parity & acceptance-rate benchmark:**
   ```bash
   # Target-only baseline (greedy):
   ./build/bin/llama-cli -m Qwen4-35B-A3B-Cyber-Q4_K_M.gguf --temp 0 -n 256 -p "<prompt>"
   # With DFlash2 (must match baseline output token-for-token at temp=0):
   ./build/bin/llama-cli -m Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
     -md Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
     --draft-max 7 --temp 0 -n 256 -p "<prompt>"
   ```
3. **Fusion & PLE residency diagnostics:**
   ```bash
   GGML_METAL_FUSION_DEBUG=1 ./build/bin/llama-bench -m Qwen4-35B-A3B-Cyber-Q4_K_M.gguf -p 512 -n 128
   ```
   Confirm log shows `per_layer_token_embd.weight` mapped lazily on CPU (`LLAMA_LAZY_MODE_AUTO`) and total Metal residency `< 23 GiB`.
