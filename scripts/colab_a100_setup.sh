#!/usr/bin/env bash
# Reproducible Linux/CUDA setup & build script for Qwen4-35B-A3B + Patches 0001..0095 (reconciled over upstream 9c6a37dab) on A100/H100/L4/consumer CUDA
set -euo pipefail

WORK_DIR="${WORK_DIR:-/content}"
PATCH_TAR="${PATCH_TAR:-$WORK_DIR/qwen4_patches.tar.gz}"
LLAMA_DIR="$WORK_DIR/llama.cpp"
MODEL_DIR="$WORK_DIR/models"
BASE_COMMIT="${BASE_COMMIT:-9c6a37dab}"
ROLLUP_REL="${ROLLUP_REL:-patches/rollup/qwen4-hyperopt-over-9c6a37dab.patch}"
CUDA_ARCH="${CUDA_ARCH:-80;90}"

echo "=== [1/5] Host & GPU Inventory ==="
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv
nvcc --version | tail -n 2
echo "CPUs: $(nproc) | AVX2: $(grep -o avx2 /proc/cpuinfo | head -n1 || echo no)"
free -h
df -h "$WORK_DIR"

echo "=== [2/5] Tooling (ninja, ccache, hf_transfer) ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ninja-build ccache libcurl4-openssl-dev >/dev/null
pip install -q --upgrade huggingface_hub hf_transfer

echo "=== [3/5] Unpack patches & prepare llama.cpp @ $BASE_COMMIT ==="
mkdir -p "$WORK_DIR/overlay" "$MODEL_DIR"
tar -xzf "$PATCH_TAR" -C "$WORK_DIR/overlay"

if [ ! -d "$LLAMA_DIR/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
git fetch --all --tags --quiet || true
git am --abort 2>/dev/null || true
git checkout -f "$BASE_COMMIT"
git clean -fd

git config user.name "Hyperopt Builder"
git config user.email "hyperopt@local"
if [ -f "$WORK_DIR/overlay/$ROLLUP_REL" ]; then
    echo "Applying reconciled rollup patch $ROLLUP_REL over $BASE_COMMIT..."
    git apply --3way "$WORK_DIR/overlay/$ROLLUP_REL"
    git add -A
    git commit -m "Apply qwen4-hyperopt rollup over upstream $BASE_COMMIT"
else
    echo "Applying $(ls "$WORK_DIR/overlay/patches/"*.patch | wc -l) patches..."
    git am "$WORK_DIR/overlay/patches/"*.patch
fi
echo "Patched HEAD: $(git rev-parse --short HEAD) ($(git log -1 --pretty=%s))"

echo "=== [4/5] Build Release CUDA binaries (CUDA_ARCH=$CUDA_ARCH) ==="
cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DGGML_NATIVE=ON \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_CCACHE=ON \
    -DLLAMA_BUILD_TESTS=ON
cmake --build build -j"$(nproc)" --target llama-cli llama-bench llama-server llama-speculative-simple test-backend-ops

echo "=== [5/5] Fetch Qwen4-35B-A3B-Cyber-Q4_K_M.gguf (cached across runs) ==="
if [ ! -f "$MODEL_DIR/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf" ]; then
    HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY'
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
    filename="Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
    local_dir="/content/models",
)
print("Downloaded:", path)
PY
else
    echo "Model already cached: $MODEL_DIR/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
fi
ls -lh "$MODEL_DIR"
echo "=== SETUP COMPLETE ==="
