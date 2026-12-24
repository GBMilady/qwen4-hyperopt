#!/usr/bin/env bash
set -euo pipefail

# Reproducibly apply all verified hyperoptimization patches onto upstream llama.cpp
# and compile native Apple Silicon (Metal 3 + Accelerate AMX/BLAS) release binaries.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT_DIR/llama.cpp}"
BUILD_DIR="${BUILD_DIR:-$LLAMA_DIR/build}"
PATCH_DIR="$ROOT_DIR/patches"
ROLLUP_PATCH="${ROLLUP_PATCH:-$PATCH_DIR/rollup/qwen4-hyperopt-over-9c6a37dab.patch}"
BASE_COMMIT="${BASE_COMMIT:-9c6a37dab}"
BRANCH="${BRANCH:-m3pro-hyperopt}"

echo "=== Qwen4 / Multi-Model Metal Hyperopt Engine Builder ==="
echo "Root:    $ROOT_DIR"
echo "Engine:  $LLAMA_DIR (branch: $BRANCH)"
echo "Patches: $(ls "$PATCH_DIR"/*.patch 2>/dev/null | wc -l | tr -d ' ') patches"

if [ ! -d "$LLAMA_DIR/.git" ]; then
    echo "[1/4] Cloning upstream ggml-org/llama.cpp..."
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

cd "$LLAMA_DIR"

if [ "${REAPPLY:-0}" = "1" ]; then
    echo "[2/4] Resetting branch '$BRANCH' to upstream base $BASE_COMMIT and applying reconciled rollup patch..."
    git checkout -B "$BRANCH" "$BASE_COMMIT"
    if [ -f "$ROLLUP_PATCH" ]; then
        echo "  -> Applying rollup $(basename "$ROLLUP_PATCH")"
        git apply --3way "$ROLLUP_PATCH"
        git add -A
        git commit -m "Apply qwen4-hyperopt rollup over upstream $BASE_COMMIT"
    else
        for p in "$PATCH_DIR"/*.patch; do
            echo "  -> Applying $(basename "$p")"
            git am --3way "$p"
        done
    fi
else
    echo "[2/4] Keeping existing '$BRANCH' checkout (set REAPPLY=1 to cleanly replay rollup over $BASE_COMMIT)."
fi

echo "[3/4] Configuring CMake (Release, Metal 3 embedded library, native ARM64 dotprod+i8mm, Accelerate BLAS)..."
cmake -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_BLAS=ON \
    -DGGML_BLAS_VENDOR=Apple \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_EXAMPLES=ON \
    -DLLAMA_BUILD_SERVER=ON

echo "[4/4] Building production binaries..."
cmake --build "$BUILD_DIR" --target \
    llama-cli llama-server llama-bench llama-speculative-simple test-backend-ops \
    -j"$(sysctl -n hw.ncpu)"

if [ "${RUN_TESTS:-0}" = "1" ]; then
    echo "=== Running Metal backend correctness suite ==="
    "$BUILD_DIR/bin/test-backend-ops" test -b MTL0 -o SSM_CONV
    "$BUILD_DIR/bin/test-backend-ops" test -b MTL0 -o MUL_MAT -p "type_a=q8_0"
    "$BUILD_DIR/bin/test-backend-ops" test -b MTL0 -o MUL_MAT -p "type_a=q4_K"
    "$BUILD_DIR/bin/test-backend-ops" test -b MTL0 -o MUL_MAT_ID -p "type_a=q4_K"
    "$BUILD_DIR/bin/test-backend-ops" test -b MTL0 -o LIGHTNING_INDEXER
fi

echo "=== Build complete: $BUILD_DIR/bin ==="
