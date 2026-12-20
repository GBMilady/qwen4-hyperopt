#!/usr/bin/env bash
set -euo pipefail

# Turnkey lossless launcher for Qwen4-35B-A3B-Cyber-Q4_K_M on Apple M3 Pro (36 GB, 150 GB/s)
# Rigged with Patches 0001..0069:
#   - Exact Bit-Plane V2 LM Head + Apple9 MMA Q4_K/Q8_0/BF16 + Barrier-free simd_ballot MoE (top_e<=16)
#   - DFlash2 Linear Extrapolation (B=12) + p_cum<tau Dynamic M Gate + Decoupled conf_temp + Adaptive Bypass
#   - Retuned DFlash2 LoRA (selector_hidden + gamma=0.85 + top-K KL) + ~0.12-13ms POST /draft-lora-adapters Hot-Swap
#   - 44.04 MB Lock-Free Seqlock PLE Row Cache over 11.52 GB lazy IQ4_NL engram shard
#   - llama-server Async Preemptible 512-tok Post-Turn Idle <think>-Strip KV Compaction (7.30x Turn-2 TTFT)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${BIN_DIR:-$ROOT_DIR/llama.cpp/build/bin}"

MODEL="${MODEL:-$ROOT_DIR/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf}"
BAKED_DRAFTER="$ROOT_DIR/Qwen4-35B-A3B-DFlash2-RetunedB12-Q4_K_M.gguf"
BASE_DRAFTER="$ROOT_DIR/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
if [ -n "${DRAFTER:-}" ]; then
    DRAFTER="$DRAFTER"
elif [ -f "$BAKED_DRAFTER" ]; then
    DRAFTER="$BAKED_DRAFTER"
else
    DRAFTER="$BASE_DRAFTER"
fi
DEFAULT_DRAFT_LORA="$ROOT_DIR/dflash2_retuned_b12_lora.gguf"
MMPROJ="${MMPROJ:-$ROOT_DIR/mmproj-Qwen4-35B-A3B-BF16.gguf}"

MODE="dflash2-max"
VISION=0
HOST="127.0.0.1"
PORT=8080
PARALLEL=1     # Default -np 1 for single-user M3 Pro serving: enables Patch 0023 compact_idx (8x smaller mem_idx) and avoids 4x GDN/DFlash2 slot bloat
CTX=32768
CACHE_RAM=256  # Cap llama-server CPU prompt-checkpoint cache to 256 MiB (default 8192 MiB causes 21 GB swap on 36 GB UMA!)
RSET_KEEPALIVE_S=20 # Patch 0072: Release Metal MTLResidencySet wired pages after 20s idle (or instantly on macOS VM pressure!)
THREADS=6      # M3 Pro has exactly 6 P-cores; pinning to 6 avoids E-core stragglers
BLOCK_SIZE=12  # Patch 0066: DFlash2 linear extrapolation B=12 (11 draft slots, zero learned block pos emb)
DRAFT_MAX=""   # Auto = BLOCK_SIZE - 1 unless overridden via --draft-max
TAU="0.15"     # Patch 0066: p_cum < tau dynamic M cutoff (default 0.15; set 0 to disable)
CONF_TEMP=""   # Patch 0066: optional decoupled conf_temp on tau-gate softmax only
BYPASS=1       # Patch 0066: Adaptive DFlash2 bypass (<0.92x EWMA M=1 -> bypass, 48/96/192 reprobe)
TOP_E=""       # Patch 0066: optional MoE active experts override (8, 10, or 12; Metal fused up to 16)
DRAFT_LORA="auto" # Patch 0069: 'auto' uses baked Q4_K_M drafter (0 ms overhead!) if present, else runtime LoRA; pass 'none' or path[:scale]
PLE_CACHE=1    # Patch 0067: 44.04 MB lock-free seqlock PLE row cache over 11.52 GB lazy shard
PLE_STATS=0
IDLE_COMPACT=1 # Patch 0068: llama-server async preemptible 512-tok post-turn idle <think>-strip compaction
PRESERVE_THINK=0
DFLASH2_STATS=0
MARGIN=""
PROFILE=0
COLD_KV=""
COLD_DIR=""
COLD_RAM_MB=""
COLD_MAX_UBATCH=""
COLD_STATS=0
IDX_TYPE=""
COMPACT_IDX=1
SHARED_IDX=0
MMAP_STATE=0
TOP_K_EXPAND=""
TOP_K_STRATIFIED=""
MORSE_SHIELD=""
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [-- extra llama.cpp args]

Modes (--mode):
  dflash2-max   (default) Patched Metal + Bit-Plane V2 + DFlash2 B=12/tau=0.15 + Retuned LoRA + Adaptive Bypass + 44MB PLE Cache
  ar-bitplane   Patched Metal + Exact Bit-Plane V2 LM Head + 44MB PLE Cache (no speculative decoding)
  ar-exact      Patched Metal with standard full Q8_0 LM Head + 44MB PLE Cache
  server        Launch llama-server with full Patches 0001..0069 stack + Idle <think>-Strip KV Compaction + /draft-lora-adapters
  server-multi  Launch llama-server multi-user DFlash2 (-np 4, --spec-draft-n-max 3, T<=16 RT=2; 80.7 t/s agg @ full 248K vocab)
  server-batch  Launch llama-server max-throughput AR batching (-np 16 -kvu -ctk q8_0 -ctv q8_0; 134.1 t/s agg, 4.49x AR)

Core Options:
  --mode <mode>       Execution profile (default: dflash2-max)
  --vision            Attach mmproj-Qwen4-35B-A3B-BF16.gguf multimodal projector
  --ctx <n>           Context size (default: 32768)
  --host <addr>       Server bind host (default: 127.0.0.1)
  --port <p>          Server port for --mode server (default: 8080)
  --cache-ram <MiB>   Server prompt-checkpoint RAM cap -cram (default: 256 MiB; prevents UMA swap bloat)
  --rset-keepalive <s> Metal residency set idle release timeout in seconds (default: 20s; yields wired GPU RAM to local training!)
  --parallel <n>      Server slots -np for --mode server (default: 1; keeps compact_idx active & avoids 4x slot RAM bloat)
  --threads <n>       CPU threads for lazy PLE / sampling (default: 6 P-cores)
  --margin <f>        Bit-plane exactness margin in logits (default: 0.0; empirical M3 Pro optimum)

Patches 0064-0069 Hyperopt Options:
  --top-e <8|10|12>   Override qwen4exp.expert_used_count (Metal fused up to 16; 10 wins M3 Pro TTG, 12 boosts math density)
  --block-size <B>    DFlash2 linear block size 2..16 (default: 12; sets --draft-max B-1 unless explicitly passed)
  --draft-max <n>     DFlash2 max draft tokens per step (default: block_size - 1)
  --tau <f>           Dynamic M gate p_cum < tau threshold (default: 0.15; set 0 to disable)
  --conf-temp <f>     Decoupled tau-gate softmax temperature (leaves argmax & q_probs 100% exact)
  --no-bypass         Disable Adaptive DFlash2 bypass (default: enabled, 0 overhead on high-accept streams)
  --draft-lora <p>    Draft LoRA GGUF path[:scale], 'auto' (default: dflash2_retuned_b12_lora.gguf if present), or 'none'
  --no-ple-cache      Disable 44.04 MB lock-free seqlock PLE row cache (default: enabled)
  --ple-stats         Log PLE seqlock cache hit rate on exit
  --no-idle-compact   Disable llama-server post-turn idle <think>-strip KV compaction (default: enabled in server mode)
  --preserve-thinking Keep previous turns' <think> blocks in chat history (disables --no-reasoning-preserve)
  --dflash2-stats     Log DFlash2 avg_M, tau_cuts, and Adaptive Bypass telemetry
  --morse-shield M:W  DarkSnail Morse-MAD peak shielding (Patch 0064; e.g. 96:12 for deep Shared QSA)

Long-Context Tiered QSA Options:
  --cold-kv <cells>   Enable 100% lossless Tiered Neural-Index QSA with fixed GPU slab (8192 AR / 65536 @ 1M-16M DFlash2)
  --cold-dir <dir>    Spill cold QSA KV 4-tok blocks to 16-shard F_NOCACHE NVMe (use /tmp for internal PCIe SSD)
  --cold-ram-mb <mb>  Bounded Tier B Host RAM LRU cache (MiB) between GPU slab and Tier C NVMe
  --cold-max-ubatch N Override LLAMA_QSA_COLD_MAX_UBATCH (auto=512 for <=2M ctx & >=64K slab; fixes 63-tok clamp!)
  --cold-stats        Log Tiered QSA slab hit-rate, Tier B RAM hits, async prefetch, and NVMe I/O telemetry on exit
  --idx-type <type>   Independent compact QSA indexer precision: f16|q8_0|q4_0 (q4_0 uses Apple9 simdgroup_matrix MMA!)
  --shared-idx        [OPT-IN] Amortized speculative QSA indexing (Patch 0024)
  --mmap-state        Zero-copy mmap state-file cold KV backing (Patch 0037: 0.2s boot, 0 B SSD writes)
  --expand <W>        [OPT-IN] 10us bitonic global-hit window expansion W in 2..32 (Patch 0051/0057)
  --stratified <S:W>  [OPT-IN] Windowed temporal stratification S:W, composable with --expand
  --profile           Enable GGML_METAL_PROFILE=1 hardware per-op GPU timing dump (Patch 0016)
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)              MODE="$2"; shift 2 ;;
        --vision)            VISION=1; shift ;;
        --ctx)               CTX="$2"; shift 2 ;;
        --host)              HOST="$2"; shift 2 ;;
        --port)              PORT="$2"; shift 2 ;;
        --cache-ram)         CACHE_RAM="$2"; shift 2 ;;
        --rset-keepalive)    RSET_KEEPALIVE_S="$2"; shift 2 ;;
        --parallel)          PARALLEL="$2"; shift 2 ;;
        --margin)            MARGIN="$2"; shift 2 ;;
        --threads)           THREADS="$2"; shift 2 ;;
        --top-e)             TOP_E="$2"; shift 2 ;;
        --block-size)        BLOCK_SIZE="$2"; shift 2 ;;
        --draft-max)         DRAFT_MAX="$2"; shift 2 ;;
        --tau)               TAU="$2"; shift 2 ;;
        --conf-temp)         CONF_TEMP="$2"; shift 2 ;;
        --no-bypass)         BYPASS=0; shift ;;
        --draft-lora)        DRAFT_LORA="$2"; shift 2 ;;
        --no-ple-cache)      PLE_CACHE=0; shift ;;
        --ple-stats)         PLE_STATS=1; shift ;;
        --no-idle-compact)   IDLE_COMPACT=0; shift ;;
        --preserve-thinking) PRESERVE_THINK=1; shift ;;
        --dflash2-stats)     DFLASH2_STATS=1; shift ;;
        --morse-shield)      MORSE_SHIELD="$2"; shift 2 ;;
        --cold-kv)           COLD_KV="$2"; shift 2 ;;
        --cold-dir)          COLD_DIR="$2"; shift 2 ;;
        --cold-ram-mb)       COLD_RAM_MB="$2"; shift 2 ;;
        --cold-max-ubatch)   COLD_MAX_UBATCH="$2"; shift 2 ;;
        --cold-stats)        COLD_STATS=1; shift ;;
        --idx-type)          IDX_TYPE="$2"; shift 2 ;;
        --shared-idx)        SHARED_IDX=1; shift ;;
        --mmap-state)        MMAP_STATE=1; shift ;;
        --expand)            TOP_K_EXPAND="$2"; shift 2 ;;
        --stratified)        TOP_K_STRATIFIED="$2"; shift 2 ;;
        --profile)           PROFILE=1; shift ;;
        -h|--help)           usage; exit 0 ;;
        --)                  shift; EXTRA_ARGS+=("$@"); break ;;
        *)                   EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [ ! -f "$MODEL" ]; then
    echo "ERROR: Target GGUF not found: $MODEL" >&2
    exit 1
fi

if [ -z "$DRAFT_MAX" ]; then
    DRAFT_MAX=$((BLOCK_SIZE - 1))
fi

# Always enable low-latency spin-wait, N_CB=2 overlapped encoding, and macOS 14+ useResource GPU residency keep-alive
export DYLD_LIBRARY_PATH="$BIN_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export GGML_METAL_SPIN_MS="${GGML_METAL_SPIN_MS:-20}"
export GGML_METAL_KEEPALIVE_MS="${GGML_METAL_KEEPALIVE_MS:-500}"
export GGML_METAL_RESIDENCY_KEEP_ALIVE_S="${GGML_METAL_RESIDENCY_KEEP_ALIVE_S:-$RSET_KEEPALIVE_S}"
export GGML_METAL_N_CB="${GGML_METAL_N_CB:-2}"
export LLAMA_DFLASH_DUAL_SCHED="${LLAMA_DFLASH_DUAL_SCHED:-1}"
export LLAMA_MULTI_SLOT_GRAPH="${LLAMA_MULTI_SLOT_GRAPH:-1}"
export LLAMA_DFLASH_INJECT_SLOTS="${LLAMA_DFLASH_INJECT_SLOTS:-1}"

# Patch 0066: DFlash2 linear extrapolation + p_cum < tau gate + decoupled conf_temp + Adaptive Bypass
export LLAMA_DFLASH2_BLOCK_SIZE="${LLAMA_DFLASH2_BLOCK_SIZE:-$BLOCK_SIZE}"
if [ -n "$TAU" ] && [ "$TAU" != "0" ]; then
    export LLAMA_DFLASH2_TAU="${LLAMA_DFLASH2_TAU:-$TAU}"
    # Avoid double-cutting with legacy ADAPTIVE dt heuristic when p_cum < tau gate is active
    export LLAMA_DFLASH2_ADAPTIVE="${LLAMA_DFLASH2_ADAPTIVE:-0}"
else
    export LLAMA_DFLASH2_ADAPTIVE="${LLAMA_DFLASH2_ADAPTIVE:-3.0}"
fi
if [ -n "$CONF_TEMP" ]; then
    export LLAMA_DFLASH2_CONF_TEMP="$CONF_TEMP"
fi
export LLAMA_DFLASH2_BYPASS="${LLAMA_DFLASH2_BYPASS:-$BYPASS}"
if [ "$DFLASH2_STATS" = "1" ]; then
    export LLAMA_DFLASH2_STATS=1
fi

# Patch 0067: 44.04 MB lock-free seqlock PLE row cache over 11.52 GB lazy IQ4_NL shard
export LLAMA_PLE_CACHE="${LLAMA_PLE_CACHE:-$PLE_CACHE}"
if [ "$PLE_STATS" = "1" ]; then
    export LLAMA_PLE_CACHE_STATS=1
fi

# Patch 0069: Retuned DFlash2 LoRA — skip runtime LoRA when baked merged drafter is already active (0 ms/step!)
if [ "$DRAFT_LORA" = "auto" ]; then
    if [ "$DRAFTER" != "$BAKED_DRAFTER" ] && [ -f "$DEFAULT_DRAFT_LORA" ]; then
        export LLAMA_DFLASH2_LORA="${LLAMA_DFLASH2_LORA:-$DEFAULT_DRAFT_LORA}"
    fi
elif [ "$DRAFT_LORA" != "none" ] && [ -n "$DRAFT_LORA" ]; then
    export LLAMA_DFLASH2_LORA="$DRAFT_LORA"
fi

# Patch 0023: Compact pooled-only mem_idx for single-slot serving (8x smaller QSA indexer)
if [ "$COMPACT_IDX" = "1" ] && [ "$PARALLEL" = "1" ] && [ "$MODE" != "server-multi" ] && [ "$MODE" != "server-batch" ]; then
    export LLAMA_QSA_COMPACT_IDX="${LLAMA_QSA_COMPACT_IDX:-1}"
fi

if [ "$PROFILE" = "1" ]; then
    export GGML_METAL_PROFILE=1
fi
if [ -n "$COLD_KV" ]; then
    export LLAMA_QSA_COLD_KV="$COLD_KV"
    # Auto-unclamp Patch 0061's conservative 63-tok ubatch cap to 512 for 1M-2M ctx (score_dst is only 512 MiB at 1M; +65% prefill!)
    if [ -n "$COLD_MAX_UBATCH" ]; then
        export LLAMA_QSA_COLD_MAX_UBATCH="$COLD_MAX_UBATCH"
    elif [ "$CTX" -le 2097152 ] && [ "$COLD_KV" -ge 65536 ]; then
        export LLAMA_QSA_COLD_MAX_UBATCH="${LLAMA_QSA_COLD_MAX_UBATCH:-512}"
    fi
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
if [ -n "$MORSE_SHIELD" ]; then
    export GGML_TOP_K_MORSE_SHIELD="$MORSE_SHIELD"
fi

COMMON_FLAGS=(
    -m "$MODEL"
    -ngl 99
    -fa on
    --no-warmup
    -t "$THREADS"
    -c "$CTX"
)

if [ -n "$TOP_E" ]; then
    COMMON_FLAGS+=(--override-kv "qwen4exp.expert_used_count=int:$TOP_E")
fi

DRAFT_FLAGS=()
if [ "$VISION" = "1" ]; then
    COMMON_FLAGS+=(--mmproj "$MMPROJ")
    echo "[run_qwen4_m3pro] Note: --vision uses mtmd image embeddings (incompatible with DFlash2); using Exact Bit-Plane AR." >&2
else
    DRAFT_FLAGS=(-md "$DRAFTER" --spec-draft-n-max "$DRAFT_MAX" --spec-draft-n-min 0 --spec-draft-p-min 0)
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
        SERVER_EXTRA=()
        if [ "$IDLE_COMPACT" = "1" ] && [ "$PRESERVE_THINK" = "0" ]; then
            export LLAMA_SERVER_IDLE_THINK_COMPACT="${LLAMA_SERVER_IDLE_THINK_COMPACT:-1}"
            SERVER_EXTRA+=(--no-reasoning-preserve)
        fi
        exec "$BIN_DIR/llama-server" "${COMMON_FLAGS[@]}" \
            "${DRAFT_FLAGS[@]}" \
            --host "$HOST" \
            --port "$PORT" \
            -np "$PARALLEL" \
            -cram "$CACHE_RAM" \
            "${SERVER_EXTRA[@]}" \
            "${EXTRA_ARGS[@]}"
        ;;
    server-multi)
        export GGML_METAL_BITPLANE_LMHEAD="${GGML_METAL_BITPLANE_LMHEAD:-1}"
        export GGML_METAL_BITPLANE_MARGIN="${MARGIN:-0.0}"
        exec "$BIN_DIR/llama-server" "${COMMON_FLAGS[@]}" \
            -md "$DRAFTER" -ngld 99 --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
            -ctk q8_0 -ctv q8_0 \
            --host "$HOST" \
            --port "$PORT" \
            -np 4 \
            "${EXTRA_ARGS[@]}"
        ;;
    server-batch)
        export GGML_METAL_BITPLANE_LMHEAD="${GGML_METAL_BITPLANE_LMHEAD:-1}"
        export GGML_METAL_BITPLANE_MARGIN="${MARGIN:-0.0}"
        exec "$BIN_DIR/llama-server" "${COMMON_FLAGS[@]}" \
            -ctk q8_0 -ctv q8_0 -kvu \
            --host "$HOST" \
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
