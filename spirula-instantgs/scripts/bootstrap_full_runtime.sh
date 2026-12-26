#!/usr/bin/env bash
# bootstrap_full_runtime.sh — maintainer recipe: build the SELF-CONTAINED InstantGS training
# runtime that gets embedded in dist/spgs-studio.run (no conda, no pip at user side).
#
# Result: $RUNTIME_SRC/{python/, site-packages/}
#   python/          standalone relocatable CPython 3.11 (uv managed, python-build-standalone)
#   site-packages/   torch 2.8.0+cu128 (cu128 libs from nvidia-* wheels), pillow 12.3.0, numpy,
#                    instantgs compiled from third_party/InstantGS with nvcc 12.8.93 for sm_89 (RTX 4060)
#
# Requires (maintainer machine only): ~4 GB free disk, network (Aliyun mirrors), sudo apt, gcc 11,
#   nvcc 12.8 (NVIDIA cuda-nvcc-12-8 + cuda-nvvm-12-8 .deb), libglfw3-dev libvulkan-dev glslang-tools.
# NOTE: it does NOT need a GPU — setup.py's GPU probe is bypassed with TORCH_CUDA_ARCH_LIST.
#       The resulting runtime is verified by `import torch, instantgs, _instantgs` + --help runs,
#       NOT by real GPU training (no GPU on the build box).
#
# Usage: bash scripts/bootstrap_full_runtime.sh
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CACHE="${SPGS_BUNDLE_CACHE:-$HOME/.cache/spgs_bundle}"
RT="${SPGS_RUNTIME_SRC:-$CACHE/rt_stage}"
UV="${UV_SRC:-$CACHE/uv/uv}"
CUDA_BUILD="$CACHE/cuda_build"
IG="$ROOT/third_party/InstantGS"
PYPI=https://mirrors.aliyun.com/pypi/simple/
TORCH_INDEX=https://mirrors.aliyun.com/pytorch-wheels/cu129/   # serves the cu128 build as of 2026-12
NVIDIA_REPO=https://developer.download.nvidia.cn/compute/cuda/repos/ubuntu2204/x86_64

echo "==> 0. apt build deps (glfw / vulkan / glslang / ninja)"
command -v glslangValidator >/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq libglfw3-dev libvulkan-dev glslang-tools ninja-build; }

echo "==> 1. standalone CPython 3.11 → $RT/python"
rm -rf "$RT"; mkdir -p "$RT"
UV_PYTHON_INSTALL_DIR=/tmp/spgs_uvpy UV_CACHE_DIR=/tmp/spgs_uvcache "$UV" python install 3.11
cp -a /tmp/spgs_uvpy/cpython-3.11*-linux-x86_64-gnu "$RT/python"

echo "==> 2. torch 2.8.0 + pillow + numpy → $RT/site-packages"
"$UV" pip install --python "$RT/python/bin/python3" --target "$RT/site-packages" \
  --index-strategy unsafe-best-match --index-url "$TORCH_INDEX" --extra-index-url "$PYPI" \
  "torch==2.8.0" "pillow==12.3.0" numpy

echo "==> 3. nvcc 12.8 toolkit pieces (build only) → $CUDA_BUILD/cuda"
rm -rf "$CUDA_BUILD"; mkdir -p "$CUDA_BUILD/site" "$CUDA_BUILD/cuda"
"$UV" pip install --python "$RT/python/bin/python3" --target "$CUDA_BUILD/site" --index-url "$PYPI" \
  "nvidia-cuda-nvcc-cu12==12.8.*" "nvidia-cuda-cccl-cu12==12.8.*"
curl -sL -o "$CUDA_BUILD/nvcc.deb" "$NVIDIA_REPO/cuda-nvcc-12-8_12.8.93-1_amd64.deb"
curl -sL -o "$CUDA_BUILD/nvvm.deb" "$NVIDIA_REPO/cuda-nvvm-12-8_12.8.93-1_amd64.deb"
dpkg-deb -x "$CUDA_BUILD/nvcc.deb" "$CUDA_BUILD/nvcc"; dpkg-deb -x "$CUDA_BUILD/nvvm.deb" "$CUDA_BUILD/nvvm"
CUDA="$CUDA_BUILD/cuda"; N="$CUDA_BUILD/nvcc/usr/local/cuda-12.8"; V="$CUDA_BUILD/nvvm/usr/local/cuda-12.8"
mkdir -p "$CUDA"/{bin,nvvm/bin,nvvm/lib64,nvvm/libdevice,include,lib64}
cp -a "$N/bin/." "$CUDA/bin/"; cp -a "$V/nvvm/bin/." "$CUDA/nvvm/bin/"; cp -a "$V/nvvm/lib64/." "$CUDA/nvvm/lib64/"
cp -a "$V/nvvm/libdevice/." "$CUDA/nvvm/libdevice/"; cp -a "$N/include/." "$CUDA/include/" 2>/dev/null || true
cp -a "$N/targets/x86_64-linux/include/." "$CUDA/include/" 2>/dev/null || true
S="$RT/site-packages"
cp -a "$S/nvidia/cuda_runtime/include/." "$CUDA/include/"
cp -a "$CUDA_BUILD/site/nvidia/cuda_nvcc/include/." "$CUDA/include/"      # crt/*.h
cp -a "$CUDA_BUILD/site/nvidia/cuda_cccl/include/." "$CUDA/include/" 2>/dev/null || true
cp -a "$S/nvidia/cublas/include/." "$CUDA/include/" 2>/dev/null || true
for d in "$S"/nvidia/*/lib "$S"/nvidia/*/lib64; do [ -d "$d" ] && ln -sf "$d"/*.so* "$CUDA/lib64/" 2>/dev/null || true; done
( cd "$CUDA/lib64" && for f in lib*.so.*; do b=${f%%.so.*}; [ -e "$b.so" ] || ln -sf "$f" "$b.so"; done )

echo "==> 4. build instantgs extension (nvcc 12.8, TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9})"
mkdir -p "$RT/python/lib" "$CUDA_BUILD/shim"
ln -sf /usr/lib/x86_64-linux-gnu/libglfw.so "$RT/python/lib/libglfw.so"
ln -sf /usr/lib/x86_64-linux-gnu/libvulkan.so "$RT/python/lib/libvulkan.so"
ln -sf /usr/lib/x86_64-linux-gnu/libjpeg.so "$RT/python/lib/libjpeg.so"
ln -sf /usr/lib/x86_64-linux-gnu/libdeflate.so "$RT/python/lib/libdeflate.so"
ln -sf "$S/nvidia/cuda_runtime/lib/libcudart.so.12" "$RT/python/lib/libcudart.so"
ln -sf "$(command -v glslangValidator)" "$CUDA_BUILD/shim/glslang"     # upstream setup.py calls `glslang`
export CUDA_HOME="$CUDA" PATH="$CUDA_BUILD/shim:$CUDA/bin:$PATH" \
       TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}" MAX_JOBS="${MAX_JOBS:-$(nproc)}" \
       PYTHONPATH="$S" UV_CACHE_DIR=/tmp/spgs_uvcache UV_LINK_MODE=copy
( cd "$IG" && "$UV" pip install --python "$RT/python/bin/python3" --target "$RT/site-packages" \
    --no-build-isolation --no-deps "$IG" )

echo "==> 5. prune (triton / headers / pycache) + verify imports"
rm -rf "$S/triton" "$S/triton-3.4.0.dist-info" "$S/torch/include"
find "$RT" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
# remove ONLY the build-time header/symlink stubs from python/lib (keep stdlib python/lib/python3.11!)
rm -f "$RT/python/lib/libglfw.so" "$RT/python/lib/libvulkan.so" "$RT/python/lib/libjpeg.so" \
      "$RT/python/lib/libdeflate.so" "$RT/python/lib/libcudart.so"
PYTHONPATH="$S" "$RT/python/bin/python3" -c "import torch, instantgs, _instantgs, instantgs_cuda_context, instantgs_image_loader; print('[ok] torch', torch.__version__, 'cuda', torch.version.cuda)"
PYTHONPATH="$S" "$RT/python/bin/python3" "$IG/train.py" --help | head -1
PYTHONPATH="$S" "$RT/python/bin/python3" "$IG/render.py" --help | head -1
echo "runtime ready: $RT  ($(du -sh "$RT" | cut -f1)) — now run: bash scripts/build_bundle_full.sh"
rm -rf "$CUDA_BUILD" /tmp/spgs_uvpy /tmp/spgs_uvcache