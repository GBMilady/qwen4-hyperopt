# Multi-Model Local Hyperoptimization Framework Design

This document specifies the reusable engineering architecture for hyperoptimizing local GGUF inference across arbitrary model families (dense transformers, sparse MoE, hybrid SSM/DeltaNet + attention, PLE/n-gram embeddings, hyper-connections, and multimodal VLMs) without further weight quantization.

---

## 1. The Five-Tier Lossless Optimization Stack

Every model added to this framework is systematically taken through five strictly ordered tiers. Higher tiers are never attempted until lower tiers are measured and locked down.

### Tier 0 — GGUF Structural Audit & Roofline Modeling
- Parse the GGUF header (`scripts/inspect_gguf.py`) before running a single token.
- Classify every tensor into:
  1. **Sparse row-lookup tables** (`token_embd.weight`, `per_layer_token_embd.weight`, n-gram tables) — touched at O(1) rows/token; prime candidates for CPU/`mmap` placement to protect GPU wired memory.
  2. **Dense per-token weights** (Attention QKV/O, SSM/DeltaNet, Shared Experts, Hyper-Connections, LM Head, Norms/Routers) — read 100% on every token; determine single-token baseline and **speculative-decoding amortization leverage**.
  3. **Sparse routed MoE experts** (`ffn_*_exps.weight`) — read at $k / N_{\text{exp}}$ per token (e.g., $8/256 = 3.125\%$); become increasingly dense as batch/verification width $B$ grows (birthday-problem expert union).
- Compute exact theoretical single-token decode ceiling:
  $$\text{TG}_{\max} = \frac{\text{BW}_{\text{DRAM}}}{\text{Bytes}_{\text{dense}} + \text{Bytes}_{\text{MoE, active}} + \text{Bytes}_{\text{KV, read}}}$$

### Tier 1 — Memory Placement & OS/Driver Hygiene
- Keep hot active weights 100% resident in GPU wired memory while placing multi-GB sparse lookup tables (`PLE`, `token_embd`) on CPU/`mmap` (`-ot <regex>=CPU`) so macOS Metal never pages or triggers Jetsam/swap pressure.
- Verify `iogpu.wired_limit_mb` and `iogpu.wired_lwm_mb` headroom.
- Measure `--mmap` vs `--no-mmap`, `mlock`, FlashAttention (`-fa on`), KV cache dtype, and CPU thread counts (P-cores only = 6 on M3 Pro, avoiding E-core straggler tail latency).

### Tier 2 — Graph Fusion & Command-Buffer Dispatch Minimization
- Eliminate CPU↔GPU synchronization bubbles and reduce per-token Metal encoder/command-buffer dispatch count (`GGML_METAL_N_CB`, `GGML_METAL_FUSION`).
- Fuse non-matmul chains (RMSNorm, RoPE, SwiGLU, Hyper-Connection `pre_gated`/`post`, DeltaNet state copy, QKV projections, residual adds) to eliminate intermediate DRAM round-trips.
- Avoid redundant host↔device copies on hybrid CPU/GPU ops (e.g., PLE gather on CPU → single tiny 1.1 KB transfer into unified memory).

### Tier 3 — Hardware-Specific Metal Kernel & Lossless Weight Layout Tuning
- Profile op-by-op GPU execution time (`GGML_METAL_LOG` / Metal counters / `llama-bench` micro-profiles).
- Tune SIMDgroup tiling (`N_SG`, `N_R0`, `N_DST`, register pressure vs occupancy) for the target Apple GPU generation (e.g., M3 Pro 18-core Metal 3 with Dynamic Caching).
- Apply **lossless load-time / cached weight repacking (AoS → SoA)** where interleaved GGUF blocks (e.g., 144-byte `block_q4_K`, 34-byte `block_q8_0`) cause misaligned/uncoalesced GPU loads — preserving 100% bit-identical dequantized values.

### Tier 4 — Algorithmic Lossless Roofline-Breaking (Speculative Decoding)
- Single-token decode can never exceed $\text{BW}_{\text{DRAM}} / \text{ActiveBytes}$.
- **Speculative decoding** (DFlash / DFlash2 block-diffusion drafters, native MTP heads, small sibling draft models, prompt-lookup / n-gram cache) transforms batch=1 GEMV into width-$K$ GEMM verification:
  - Dense weights ($\sim 82\%$ of `Qwen4-35B-A3B` traffic!) are read **once** for $K$ tokens.
  - Rejection sampling / greedy verification guarantees the **exact** target model distribution (mathematically 100% lossless).
- Optimize verification width $K$ empirically against target MoE expert-union bandwidth growth (cost-audit curve for $K \in \{1, 2, 4, 6, 8, 12, 16\}$).

### Tier 5 — Multi-Model & Multi-Backend Generalization
- Parameterize hardware profiles (`m3-pro-36gb`, future Apple M4/M5, CUDA, ROCm/Strix Halo).
- Maintain clean patch stacks under `patches/` + automated verification so upstream `llama.cpp` updates rebase cleanly.
- Incorporate proven cross-engine innovations (from Strata, Gufo, Tintero, MLX) as modular, documented components.

---

## 2. Verification Invariants (Non-Negotiable)

Every optimization commit MUST pass:
1. **Exact Greedy Equivalence (or Quantified Floating-Point Tolerance):** On the canonical prompt suite at `--temp 0 --seed 42`, record exact token IDs and text SHA-256. Any speculative decoding optimization MUST produce **100% byte-identical greedy output** to non-speculative target inference!
2. **Numerical Sanity:** For Metal kernel rewrites (e.g., SoA repack / fused shaders), verify logit RMSE $< 10^{-3}$ and top-1 agreement $> 99.5\%$ against reference `ggml-metal` / CPU F32.
3. **Sustained Stability:** Benchmark across warmup + multiple repetitions (`-r 5`) to expose thermal throttling, wired-memory pressure, or allocator fragmentation.

---

## 3. Storage Format vs. In-Memory Execution Layout (GGUF vs. MLX)

A recurring design question on Apple Silicon is whether the **MLX model format** (`safetensors` + `config.json` with separate 32-bit aligned `weight` / `scales` / `biases` tensors) is superfluous given GGUF. **It is not superfluous—GGUF and MLX optimize two orthogonal layers of the stack:**

| Dimension | GGUF (Storage & Distribution Winner) | MLX `safetensors` (In-Memory GPU Layout Winner) |
|---|---|---|
| **Memory Layout** | **AoS interleaved blocks** (`block_q8_0` = 34 B unaligned; `block_q4_K` = 144 B with 6-bit packed sub-scales) | **SoA aligned arrays** (`uint32` packed weights + separate `fp16`/`bf16` `scales` & `biases`) |
| **GPU Coalescing & MMA** | Requires bit-twiddling & careful lane-mapping; AoS prevents reading only high bits or scales | Native 128-bit `uint4` coalescing, trivial `simdgroup_matrix` / `Steel` / Metal 4 `NAX` tiling, ~2-op `fma(q, s, b)` dequant |
| **Quality per Bit (~4.5 bpw)** | **Superior**: non-uniform codebooks (`IQ4_NL`, `IQ4_XS`), double-quantized k-quants (`Q4_K_M`), imatrix, and **heterogeneous per-tensor precision** (`Q8_0` dense + `Q4_K` MoE + `IQ4_NL` PLE + `BF16` in one file) | Uniform affine integer grids (`bits ∈ {2,3,4,6,8}`, `group_size ∈ {32,64,128}`); lower quality-per-bit than `Q4_K_M`/`IQ4_NL` at matched size |
| **Memory / Lazy Streaming** | Single-file zero-copy `mmap` + native lazy CPU row-gather for multi-GB tables (e.g., 10.73 GiB PLE touching `1,152 B/tok`) | Multi-shard `safetensors` generally materialize eagerly unless custom lazy sharding is added |
| **Ecosystem & Portability** | Cross-platform (Metal, CUDA, ROCm/HIP, Vulkan, SYCL, CPU) from one immutable artifact | First-class Apple Silicon Python/C++ graph prototyping & LoRA/QLoRA fine-tuning |

**Framework Design Rule (Decouple Storage from Execution):**
- **Keep GGUF as the single canonical on-disk artifact** (maximum quality-per-byte, zero duplicate storage, cross-platform).
- **Apply lossless load-time GPU SoA repacking** (e.g., Patch `0009` repacking `Q8_0` `output.weight` into coalesced SoA `hi4 + d + rho` for **1.78×** `N=1` / **1.71×** `N=8` speedup without altering a single weight value, or Strata's `q4m` / `llama.cpp` CPU `Q4_0_4_8` repackers) for hot tensors where AoS GGUF blocks impede coalescing or bit-plane pruning.
- **When MLX format itself IS worth storing:** Active Apple Silicon LoRA/QLoRA fine-tuning, rapid custom-architecture prototyping in Python, or `pp`-heavy compute-bound workloads on uniform 4-bit/8-bit models where `mlx-lm`'s `gather_qmm` / Metal 4 `NAX` kernels outpace GGUF k-quant dequant ALU.
