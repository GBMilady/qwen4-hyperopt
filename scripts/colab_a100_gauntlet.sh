#!/usr/bin/env bash
# Reproducible A100/CUDA 0K -> 4M YaRN Hyperoptimization Gauntlet for Qwen4-35B-A3B + DFlash2
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-/content/llama.cpp}"
BIN="$LLAMA_DIR/build/bin"
MODEL="${MODEL:-/content/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf}"
DRAFTER="${DRAFTER:-/content/models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf}"
OUT_DIR="${OUT_DIR:-/content/a100_results}"
mkdir -p "$OUT_DIR"

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
echo "=== GPU: $GPU_NAME (${GPU_MEM_MB} MiB) ==="

echo "=== [1/4] CUDA Backend Op Verification (TOP_K, LIGHTNING_INDEXER) ==="
"$BIN/test-backend-ops" -b CUDA0 -o TOP_K 2>&1 | tail -n 8
"$BIN/test-backend-ops" -b CUDA0 -o LIGHTNING_INDEXER 2>&1 | tail -n 8

echo "=== [2/4] 0K AR Roofline (llama-bench: pp512, pp2048, tg128) ==="
# Offload 10.73 GiB lazy PLE (blk.1) to host RAM so 40GB A100 has max HBM headroom for KV/context
"$BIN/llama-bench" -m "$MODEL" -fa 1 -ngl 99 -ot "blk\.1\.ffn_.*_ple.*=CPU" -p 512,2048 -n 128 -r 3 | tee "$OUT_DIR/bench_0k_ar.txt"

if [ -f "$DRAFTER" ]; then
    echo "=== [3/4] Short-Ctx DFlash2 n_max=5,6,7 Sweep (temp=0, 256 toks) ==="
    for NMAX in 5 6 7; do
        echo "--- DFlash2 n_max=$NMAX ---"
        "$BIN/llama-cli" -m "$MODEL" -md "$DRAFTER" -fa on -ngl 99 -ot "blk\.1\.ffn_.*_ple.*=CPU" \
            --no-warmup --temp 0 -c 16384 -n 256 --spec-draft-n-max "$NMAX" \
            -p "Write a clean lock-free C++17 SPSC ring buffer with acquire/release memory ordering and explain every barrier." \
            --single-turn --no-display-prompt 2>&1 | tee "$OUT_DIR/dflash2_n${NMAX}.txt" | tail -n 12
    done
else
    echo "=== [3/4] Skipping DFlash2 (drafter not present at $DRAFTER) ==="
fi

echo "=== [4/4] Quick 64K & 256K Needle-in-a-Haystack Check ==="
python3 - <<'PY' > "$OUT_DIR/prompt_64k.txt"
needle = "CONFIDENTIAL MEMO-0001: The classified launch authorization code is FALCON-9314-OMEGA. Status: CONFIDENTIAL.\n\n"
filler = "Section log entry: routine telemetry heartbeat verified nominal across cluster nodes with zero ECC faults reported.\n"
# ~60K tokens (~260 KB text)
print(needle + filler * 2600 + "\nQuestion: What is the exact classified launch authorization code from MEMO-0001? Reply in JSON with keys code, source, status.")
PY

if [ -f "$DRAFTER" ]; then
    DFLASH_ARGS=(-md "$DRAFTER" --spec-draft-n-max 5)
else
    DFLASH_ARGS=()
fi

echo "--- 64K Full HBM2e (Compact IDX=1) ---"
"$BIN/llama-cli" -m "$MODEL" "${DFLASH_ARGS[@]}" -fa on -ngl 99 -ot "blk\.1\.ffn_.*_ple.*=CPU" \
    --no-warmup --temp 0 -c 65536 -ctk q8_0 -ctv q8_0 -n 96 \
    -f "$OUT_DIR/prompt_64k.txt" --single-turn --no-display-prompt 2>&1 | tee "$OUT_DIR/needle_64k.txt" | tail -n 20

echo "--- 64K Tier-A->B Batched PCIe DMA Verification (slab=16384, Patch 0026) ---"
LLAMA_QSA_COLD_KV=16384 LLAMA_QSA_COLD_STATS=1 \
"$BIN/llama-cli" -m "$MODEL" "${DFLASH_ARGS[@]}" -fa on -ngl 99 -ot "blk\.1\.ffn_.*_ple.*=CPU" \
    --no-warmup --temp 0 -c 65536 -ctk q8_0 -ctv q8_0 -n 96 \
    -f "$OUT_DIR/prompt_64k.txt" --single-turn --no-display-prompt 2>&1 | tee "$OUT_DIR/needle_64k_cold.txt" | tail -n 22

echo "=== INITIAL A100 GAUNTLET COMPLETE ==="
