# macOS Production Deployment (`qwen4-engine`)

Self-contained, R&D-isolated, **`launchd` socket-activated** macOS installation for `Qwen4-35B-A3B-Cyber` + `DFlash2` (`B=12`, `TAU=0.22`) running through **Patch `0102`** (`p0102-2520db0ac`, reconciled on upstream `llama.cpp` `9c6a37d`): 5-engine Apple Silicon co-execution (`G15S` Metal GPU with unified `Q2_K`/`Q3_K`/`Q4_K` parity, `2 MiB` `mach_vm_map` VM, opt-in lossless compressed-texture MMA & batched uncached `MTLIO` model loader + `H15` ANE 3-slot rolling `IOSurfaceSharedEvent` async `mmproj` with per-row `ANECIR INT8_W8A16` linears + `AMX GENLUT`/`MAC16` 7-quant Zoo with P+E work-stealing + `jpeg0+1`/`MSR16` zero-GPU vision), parallel PCIe NVMe `mmap` prefaulting, `ARMv8.1/8.3` `LSE+LRCPC` barriers, and `MTLResidencySet` wired-VRAM release.

## Architecture

- **0 processes at boot / while idle:** `~/Library/LaunchAgents/com.qwen4.engine.plist` uses `RunAtLoad=false`, `KeepAlive=false`, and `Sockets` on `127.0.0.1:18440` (kernel holds the port).
- **On-demand activation (`qwen4-proxy`):** First inference request (OpenCode, `curl`, or any agent) triggers `launchd` -> spawns `qwen4-proxy` -> starts `llama-server` (`qwen4-serve`) on internal loopback `127.0.0.1:18441` -> splices raw HTTP/SSE transparently. Passive `GET /health` and `GET /v1/models` reply immediately without waking the 31 GB model.
- **Fast PCIe NVMe Wake & Zero Re-Prefill (`Patches 0078, 0079, 0081–0084`):**
  - Keeping `models/`, `cold/` (Tier-C QSA 16-shard `F_NOCACHE` storage), and `state/` (`.state` session caches) on internal Apple PCIe NVMe alongside `LLAMA_MMAP_PREFAULT_THREADS=6` (`F_RDADVISE` + parallel PTE prefault) cuts **stone-cold wake from `~30s` to `~10–12s`** (`~2–4s` warm page-cache wake) and accelerates `>128K` random 4K QSA reads `5–10×` vs USB enclosures.
  - Precompiled `default.metallib` (`-DGGML_METAL_HAS_BF16`) + persistent `MTLBinaryArchive` (`100` deduped FC Metal pipelines at `run/qwen4_g15s.binarchive`) eliminate cold shader-compile spikes.
  - Multi-scale checkpoint protection, size-aware slot eviction, and `2048`-token `n_kv`/`kpool` padding `>16K` eliminate `77–679 s` returning-session and history-edit re-prefills.
- **5-Engine Apple Silicon Co-Execution & Unified Per-Quant Parity (`Patches 0085–0102`):**
  - **GPU (`G15S` Metal 3):** Chunked WY-Form MMA `GATED_DELTA_NET` (`4.70×` @ `pp2048`) + Grouped-Row `8:1` GQA MMA FlashAttention (`+28.0%` @ `pp8192`) + `2 MiB` `mach_vm_map` shared Metal VM (`0096`) + Unified `Q2_K`/`Q3_K`/`Q4_K` `dequantize<half4x4>` & fused MoE `gate+up+SwiGLU` (`0097`) + opt-in `MTLTextureCompressionTypeLossless` `0xcf` MMA GEMM (`0100`, `GGML_METAL_LOSSLESS_TEX=1`, up to `1.86×` on sparse F16/BF16) + batched uncached Metal 3 `MTLIO` model loader (`0101–0102`, `1.23×` vs stock `--no-mmap`, opt-in `METAL_MTLIO=1` in `config.env` while `mmap` `PREFAULT=6` stays faster default) + Exact Bit-Plane LM Head + `DFlash2 B=12`.
  - **ANE (`H15`):** Default-on 4-slot single-dispatch multi-function MIL `mmproj` with 3-slot rolling `IOSurfaceSharedEvent` async pipe (`ANE_MMPROJ=1`, `GGML_ANE_ASYNC_PIPE=1`, `GGML_ANE_PIPE_SLOTS=3` in `0098`) and per-row `ANECIR INT8_W8A16` attention linears (`ANE_MMPROJ_MODE=int8` default in `0102`, `-7.6%` cold compile, `cos=0.999243`, `2×` smaller attn blobs; opt-in `GGML_ANE_MMPROJ_GELU_INT8=1`; `0099` adds native `ANECIR` `INT8`/`Palette16Sparse` & zero-CPU-bounce `Metal↔ANE` hardware `SharedEvent` bridge for opt-in `ANE_SHEXP`; `ANE_SHEXP=0` & `ANE_DFLASH2=0` remain opt-in).
  - **AMX (`GENLUT` + `MAC16` 7-Quant Zoo) & CPU Sync:** Default-on pure-userland `Q4_0`/`Q4_K`/`Q5_0`/`Q5_K`/`Q2_K`/`TQ2_0`/`Q8_0` engine (`0.00 W` GPU, up to `2.38 TFLOPS`; `0098` 4-tile `AMX_FMA16` `M=1` Vector Mode; `0101` `AMX_MAC16` exact `Q8_0` up to `2.14×` / `1.54 TFLOPS` + lock-free P+E work-stealing + `ARMv8.1/8.3` `ldaddal+ldapr` `_ggml_barrier`).
  - **Media / Scaler (`jpeg0+1` + `MSR16`):** Default-on Zero-GPU ImageIO decode (`1/2` DCT subsample cap on `>=4MP` JPEGs in `0098`) + cascaded `<=3.75×` hardware vision resize (`2.63×` faster 4K VLM preprocess at `0.18 W` GPU).
- **Memory Citizenship, Exclusivity & Defense-in-Depth (`Patches 0072, 0074e–g, 0077/0077b`):**
  - **Metal GPU Exclusivity Guard (`Patch 0077/0077b`):** Both `qwen4-serve` (`ps -Ao pid=,ucomm=`) and `llama-server` (`flock` + `KERN_PROC_ALL` before `load_model()`) fail closed if another `llama-server` already owns the 36 GB UMA GPU (override with `LLAMA_ALLOW_CONCURRENT=1` on high-RAM hosts).
  - **Residency Yield (`Patch 0072`):** After `RSET_KEEPALIVE_S` idle (default `600s` in `qwen4-serve`, tunable in `config.env`) or immediately on macOS VM pressure, Metal calls `MTLResidencySet endResidency` to yield wired VRAM while keeping the KV cache warm.
  - **Idle Shutdown:** After `IDLE_SHUTDOWN_S=1800` (`30 min`) idle, `qwen4-proxy` cleanly `SIGTERM`s `llama-server` back to `0 B` RAM/GPU, then exits after `60s` so `launchd` re-arms `:18440` (`0` processes).
  - **Steering Lockoff (`Patches 0074e–0074g`):** `qwen4-serve` explicitly `unset`s all `LLAMA_STEERING_*` mutation env vars so production `POST /steering-vector` is always fail-closed (`HTTP 403`), while read-only `Qwen4-Scope` telemetry (`GET /telemetry(/stream)`, `1`-sync deferred readback) stays available.
- **R&D Isolation:**
  - Versioned binaries & `.dylib`s live in `~/.local/share/qwen4-engine/releases/<tag>/{bin,lib}` (`~30 MB`) with all build RPATHs rewritten to `@loader_path/../lib` and `@loader_path`.
  - GGUFs are isolated via APFS copy-on-write clones (`cp -c`, `0 B` extra disk on the same APFS volume) linked at `~/.local/share/qwen4-engine/models`.

## Fresh Install

From the `qwen4-hyperopt` repo root (after building `llama.cpp/build/bin/llama-server`):

```bash
./deploy/macos/install.sh --wire-opencode
```

Useful flags:
- `--models-dir <dir>` — choose where isolated GGUF clones live (auto-detects external APFS volume sibling `../qwen4-prod/models` to keep `31 GiB` off internal SSD).
- `--port <p>` / `--backend-port <p>` — customize public / internal loopback ports (default `18440` / `18441`).
- `--tag <name>` — explicit release tag (default `<YYYYMMDD>-<git_sha>`).

## Upgrading

After pulling new patches and rebuilding `llama.cpp`:

```bash
# Full upgrade (new binaries + updated proxy/serve/ctl/plist; preserves config.env!)
qwen4-ctl upgrade

# Or scripts-only upgrade (updates proxy/serve/ctl/plist without touching binaries)
qwen4-ctl upgrade --scripts-only

# Or refresh newly merged GGUF weights too
qwen4-ctl upgrade --sync-models

# Fast binary-only snapshot + atomic symlink flip (or instant rollback)
qwen4-ctl deploy
qwen4-ctl rollback
```

## Day-to-Day CLI (`qwen4-ctl`)

```bash
qwen4-ctl status                # inspect state without waking a cold engine
qwen4-ctl wake                  # pre-warm llama-server immediately
qwen4-ctl sleep                 # stop llama-server (0 B RAM/GPU), keep :18440 armed
qwen4-ctl logs -f               # tail ~/Library/Logs/qwen4-engine/server.log
qwen4-ctl logs --proxy -f       # tail ~/Library/Logs/qwen4-engine/proxy.log
qwen4-ctl restart [--wake]      # reset proxy/engine cleanly
qwen4-ctl disable | enable      # unload or re-arm the LaunchAgent
```

## Uninstall

```bash
./deploy/macos/uninstall.sh                # removes LaunchAgent, runtime, CLI (preserves models & logs)
./deploy/macos/uninstall.sh --purge-models --purge-logs
```
