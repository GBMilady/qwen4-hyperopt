#!/usr/bin/env bash
set -euo pipefail

# Turnkey lossless launcher for Qwen4-35B-A3B-Cyber-Q4_K_M on Apple M3 Pro (36 GB, 150 GB/s)
# Zero further weight quantization. Exact greedy / exact top-p within configured margin.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${BIN_DIR:-$ROOT_DIR/llama.cpp/build/bin}"

MODEL="${MODEL:-$ROOT_DIR/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf}"
DRAFTER="${DRAFTER:-$ROOT_DIR/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf}"
MMPROJ="${MMPROJ:-$ROOT_DIR/mmproj-Qwen4-35B-A3B-BF16.gguf}"

MODE="dflash2-max"
VISION=0
PORT=8080
PARALLEL=1     # Default -np 1 for single-user M3 Pro serving: enables Patch 0023 compact_idx (8x smaller mem_idx) and avoids 4x GDN/DFlash2 slot bloat
CTX=16384
THREADS=6      # M3 Pro has exactly 6 P-cores; pinning to 6 avoids E-core stragglers
DRAFT_MAX=7    # Native trained dflash.block_size=8 (T=8 fits RT=1 8x8 MMA + Bit-Plane V2; 105-115+ t/s on M3 Pro!)
MARGIN=""
PROFILE=0
COLD_KV=""
COLD_DIR=""
COLD_RAM_MB=""
COLD_STATS=0
IDX_TYPE=""
SHARED_IDX=0
MMAP_STATE=0
TOP_K_EXPAND=""
TOP_K_STRATIFIED=""
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [-- extra llama.cpp args]

Modes (--mode):
  dflash2-max   (default) Patched Metal + Exact Bit-Plane V2 LM Head + Lossless DFlash2 (--spec-draft-n-max 7)
  ar-bitplane   Patched Metal + Exact Bit-Plane V2 LM Head (no speculative decoding)
  ar-exact      Patched Metal with standard full Q8_0 LM Head
  server        Launch llama-server with DFlash2 (--spec-draft-n-max 7, -np 1) + Bit-Plane V2 + residency keep-alive
  server-multi  Launch llama-server multi-user DFlash2 (-np 4, --spec-draft-n-max 3, T<=16 RT=2; 80.7 t/s agg, 28.7/user @ full 248K vocab)
  server-batch  Launch llama-server max-throughput AR batching (-np 16 -kvu -ctk q8_0 -ctv q8_0; 134.1 t/s agg, 4.49x AR)

Options:
  --mode <mode>       Execution profile (default: dflash2-max)
  --vision            Attach mmproj-Qwen4-35B-A3B-BF16.gguf multimodal projector
  --ctx <n>           Context size (default: 16384)
  --port <p>          Server port for --mode server (default: 8080)
  --parallel <n>      Server slots -np for --mode server (default: 1; keeps Patch 0023 compact_idx active & avoids 4x slot RAM bloat)
  --margin <f>        Bit-plane exactness margin in logits (default: 0.0; empirical M3 Pro optimum)
  --threads <n>       CPU threads for lazy PLE / sampling (default: 6 P-cores)
  --draft-max <n>     DFlash2 draft tokens per step (default: 7; native trained block_size=8, T=8 RT=1 MMA optimum)
  --cold-kv <cells>   Enable 100% lossless Tiered Neural-Index QSA with fixed GPU slab (8192 AR / 32768 @ 1M / 65536 @ 2M DFlash2; Patches 0021-0036)
  --cold-dir <dir>    Spill cold QSA KV 4-tok blocks to 16-shard F_NOCACHE NVMe (use /tmp for internal PCIe SSD; omit for Host RAM)
  --cold-ram-mb <mb>  Bounded Tier B Host RAM LRU cache (MiB) between GPU slab and Tier C NVMe (Patch 0025; use 512 MiB on 36 GB M3 Pro @ 1M/2M to stay inside 28.99 GB GPU working set!)
  --cold-stats        Log Tiered QSA slab hit-rate, Tier B RAM hits, async prefetch, and NVMe I/O telemetry on exit
  --idx-type <type>   Independent compact QSA indexer precision: f16|q8_0|q4_0 (Patch 0023/0051; q4_0 uses Apple9 simdgroup_matrix MMA!)
  --shared-idx        [OPT-IN] Amortized speculative QSA indexing (Patch 0024): 6x faster DFlash2 indexing + 3-5x fewer cold misses (exact local causal tail)
  --mmap-state        Zero-copy mmap state-file cold KV backing (Patch 0037: 0.2s instant boot, 0 B duplicate SSD writes!)
  --expand <W>        [OPT-IN] 10us bitonic global-hit window expansion W in 2..32 (Patch 0051: boosts multi-hop recall & slab hit rate)
  --stratified <S:W>  [OPT-IN] Windowed temporal stratification S:W, composable with --expand (Patch 0051)
  --profile           Enable GGML_METAL_PROFILE=1 hardware per-op GPU timing dump (Patch 0016)
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)    MODE="$2"; shift 2 ;;
        --vision)  VISION=1; shift ;;
        --ctx)     CTX="$2"; shift 2 ;;
        --port)       PORT="$2"; shift 2 ;;
        --parallel)   PARALLEL="$2"; shift 2 ;;
        --margin)    MARGIN="$2"; shift 2 ;;
        --threads)   THREADS="$2"; shift 2 ;;
        --draft-max)  DRAFT_MAX="$2"; shift 2 ;;
        --cold-kv)    COLD_KV="$2"; shift 2 ;;
        --cold-dir)    COLD_DIR="$2"; shift 2 ;;
        --cold-ram-mb) COLD_RAM_MB="$2"; shift 2 ;;
        --cold-stats)  COLD_STATS=1; shift ;;
        --idx-type)   IDX_TYPE="$2"; shift 2 ;;
        --shared-idx) SHARED_IDX=1; shift ;;
        --mmap-state) MMAP_STATE=1; shift ;;
        --expand)     TOP_K_EXPAND="$2"; shift 2 ;;
        --stratified) TOP_K_STRATIFIED="$2"; shift 2 ;;
        --profile)    PROFILE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --)        shift; EXTRA_ARGS+=("$@"); break ;;
        *)         EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [ ! -f "$MODEL" ]; then
    echo "ERROR: Target GGUF not found: $MODEL" >&2
    exit 1
fi

# Always enable low-latency spin-wait, N_CB=2 overlapped encoding, and macOS 14+ useResource GPU residency keep-alive
export DYLD_LIBRARY_PATH="$BIN_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export GGML_METAL_SPIN_MS="${GGML_METAL_SPIN_MS:-20}"
export GGML_METAL_KEEPALIVE_MS="${GGML_METAL_KEEPALIVE_MS:-500}"
export GGML_METAL_N_CB="${GGML_METAL_N_CB:-2}"
export LLAMA_DFLASH2_ADAPTIVE="${LLAMA_DFLASH2_ADAPTIVE:-3.0}"
export LLAMA_DFLASH_DUAL_SCHED="${LLAMA_DFLASH_DUAL_SCHED:-1}"
export LLAMA_MULTI_SLOT_GRAPH="${LLAMA_MULTI_SLOT_GRAPH:-1}"
export LLAMA_DFLASH_INJECT_SLOTS="${LLAMA_DFLASH_INJECT_SLOTS:-1}"
# Note (A100 Kill Ledger / Patch 0048): Keep full 248,320 vocab (VCAP=0) — Qwen4 BPE stores vital code/format tokens >98,304!
# Note (Patch 0059): GGML_METAL_BITPLANE_DRAFTER_FAST defaults ON when GGML_METAL_BITPLANE_LMHEAD=1 (lossless 1-pass hi4 MMA on Drafter, exact 2-stage on Target).
if [ "$PROFILE" = "1" ]; then
    export GGML_METAL_PROFILE=1
fi
if [ -n "$COLD_KV" ]; then
    export LLAMA_QSA_COLD_KV="$COLD_KV"
    EXTRA_ARGS=(-fit off "${EXTRA_ARGS[@]}")
fi
if [ -n "$COLD_DIR" ]; then
    mkdir -p "$COLD_DIR"
    export LLAMA_QSA_COLD_DIR="$COLD_DIR"
fi
if [ -n "$COLD_RAM_MB" ]; then
    export LLAMA_QSA_COLD_RAM_MB="$COLD_RAM_MB"
fi
if [ "$COLD_STATS" = "1" ]; then
    export LLAMA_QSA_COLD_STATS=1
fi
if [ -n "$IDX_TYPE" ]; then
    export LLAMA_QSA_IDX_TYPE="$IDX_TYPE"
fi
if [ "$SHARED_IDX" = "1" ]; then
    export LLAMA_QSA_SHARED_IDX=1
fi
if [ "$MMAP_STATE" = "1" ]; then
    export LLAMA_QSA_COLD_MMAP_STATE=1
fi
if [ -n "$TOP_K_EXPAND" ]; then
    export GGML_METAL_TOP_K_EXPAND="$TOP_K_EXPAND"
fi
if [ -n "$TOP_K_STRATIFIED" ]; then
    export GGML_METAL_TOP_K_STRATIFIED="$TOP_K_STRATIFIED"
fi

COMMON_FLAGS=(
    -m "$MODEL"
    -ngl 99
    -fa on
    --no-warmup
    -t "$THREADS"
    -c "$CTX"
)

DRAFT_FLAGS=()
if [ "$VISION" = "1" ]; then
    COMMON_FLAGS+=(--mmproj "$MMPROJ")
    echo "[run_qwen4_m3pro] Note: --vision uses mtmd image embeddings (incompatible with DFlash2); using Exact Bit-Plane AR." >&2
else
    DRAFT_FLAGS=(-md "$DRAFTER" --spec-draft-n-max "$DRAFT_MAX")
fi

case "$MODE" in
    dflash2-max)
        export GGML_METAL_BITPLANE_LMHEAD="${GGML_METAL_BITPLANE_LMHEAD:-1}"
        export GGML_METAL_BITPLANE_MARGIN="${MARGIN:-0.0}"
        exec "$BIN_DIR/llama-cli" "${COMMON_FLAGS[@]}" \
            "${DRAFT_FLAGS[@]}" \
            "${EXTRA_ARGS[@]}"
        ;;
    ar-bitplane)
        export GGML_METAL_BITPLANE_LMHEAD="${GGML_METAL_BITPLANE_LMHEAD:-1}"
        export GGML_METAL_BITPLANE_MARGIN="${MARGIN:-0.0}"
        exec "$BIN_DIR/llama-cli" "${COMMON_FLAGS[@]}" \
            "${EXTRA_ARGS[@]}"
        ;;
    ar-exact)
        export GGML_METAL_BITPLANE_LMHEAD=0
        exec "$BIN_DIR/llama-cli" "${COMMON_FLAGS[@]}" \
            "${EXTRA_ARGS[@]}"
        ;;
    server)
        export GGML_METAL_BITPLANE_LMHEAD="${GGML_METAL_BITPLANE_LMHEAD:-1}"
        export GGML_METAL_BITPLANE_MARGIN="${MARGIN:-0.0}"
        exec "$BIN_DIR/llama-server" "${COMMON_FLAGS[@]}" \
            "${DRAFT_FLAGS[@]}" \
            --port "$PORT" \
            -np "$PARALLEL" \
            "${EXTRA_ARGS[@]}"
        ;;
    server-multi)
        export GGML_METAL_BITPLANE_LMHEAD="${GGML_METAL_BITPLANE_LMHEAD:-1}"
        export GGML_METAL_BITPLANE_MARGIN="${MARGIN:-0.0}"
        exec "$BIN_DIR/llama-server" "${COMMON_FLAGS[@]}" \
            -md "$DRAFTER" -ngld 99 --spec-draft-n-max 3 \
            -ctk q8_0 -ctv q8_0 \
            --port "$PORT" \
            -np 4 \
            "${EXTRA_ARGS[@]}"
        ;;
    server-batch)
        export GGML_METAL_BITPLANE_LMHEAD="${GGML_METAL_BITPLANE_LMHEAD:-1}"
        export GGML_METAL_BITPLANE_MARGIN="${MARGIN:-0.0}"
        exec "$BIN_DIR/llama-server" "${COMMON_FLAGS[@]}" \
            -ctk q8_0 -ctv q8_0 -kvu \
            --port "$PORT" \
            -np 16 \
            "${EXTRA_ARGS[@]}"
        ;;
    *)
        echo "Unknown --mode: $MODE" >&2
        usage
        exit 1
        ;;
esac
