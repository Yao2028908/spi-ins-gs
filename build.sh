#!/bin/bash
# Builds:
#   flashsfm/libflashsfm.so  CUDA kernels (plain C ABI; still usable through ctypes / Python)
#   flashsfm_sfm             native C++ SfM executable (no Python, no PyTorch)
# Works with the project toolchain (toolchain/cuda, toolchain/igs) or a system CUDA toolkit + libturbojpeg-dev.
set -e
cd "$(dirname "$0")"
ROOT=$PWD
T=$ROOT/toolchain
ARCH=${CUDA_ARCH:-sm_89}
mkdir -p build/csrc build/cpp flashsfm

if [ -z "$NVCC" ]; then
  if [ -x "$T/cuda/bin/nvcc" ]; then NVCC=$T/cuda/bin/nvcc; else NVCC=$(command -v nvcc || true); fi
fi
if [ -z "$NVCC" ] || [ ! -x "$NVCC" ]; then
  echo "nvcc not found: run setup/install.sh or install the CUDA toolkit" >&2
  exit 1
fi
NVCC_DIR=$(dirname "$(readlink -f "$NVCC")")
CUDA_ROOT=$(dirname "$NVCC_DIR")
if [ -d "$T/cuda/include" ]; then CUDA_ROOT=$T/cuda; fi
CUDA_INC=$CUDA_ROOT/include
CUDA_LIB=$CUDA_ROOT/lib64
[ -d "$CUDA_LIB" ] || CUDA_LIB=$CUDA_ROOT/lib

if [ -f "$T/igs/include/turbojpeg.h" ]; then
  JPG_INC=$T/igs/include
  JPG_LIB=$T/igs/lib
else
  JPG_INC=/usr/include
  JPG_LIB=""
fi

# --- CUDA kernel library -------------------------------------------------------
pids=()
for f in csrc/*.cu; do
  o=build/csrc/$(basename $f .cu).o
  if [ ! -f $o ] || [ $f -nt $o ] || [ csrc/common.h -nt $o ] || [ csrc/mat.h -nt $o ]; then
    $NVCC -O3 -std=c++17 --use_fast_math -arch=$ARCH -diag-suppress 177 \
      -Xcompiler -fPIC,-O3,-march=native -c $f -o $o & pids+=($!)
  fi
done
if [ csrc/ra.cpp -nt build/csrc/ra.o ] || [ ! -f build/csrc/ra.o ]; then
  g++ -O3 -march=native -ffast-math -fopenmp-simd -std=c++17 -fPIC -c csrc/ra.cpp -o build/csrc/ra.o
fi
for p in "${pids[@]}"; do wait $p; done
$NVCC -shared build/csrc/*.o -o flashsfm/libflashsfm.so

# --- native C++ SfM core -------------------------------------------------------
if [ ! -f "$CUDA_INC/cuda_runtime.h" ]; then
  echo "missing CUDA runtime headers in $CUDA_INC; run setup/install.sh first" >&2
  exit 1
fi
if [ ! -f "$JPG_INC/turbojpeg.h" ]; then
  echo "missing turbojpeg.h (use toolchain/igs or install libturbojpeg0-dev)" >&2
  exit 1
fi

if [ ! -f build/cpp/gpu_ops.o ] || [ cpp/gpu_ops.cu -nt build/cpp/gpu_ops.o ] || [ cpp/gpu_ops.h -nt build/cpp/gpu_ops.o ]; then
  $NVCC -O3 -std=c++17 --use_fast_math -arch=$ARCH -Xcompiler -fPIC,-O3 \
    -Icpp -I$CUDA_INC -c cpp/gpu_ops.cu -o build/cpp/gpu_ops.o
fi
if [ ! -f build/cpp/video_gpu.o ] || [ cpp/video_gpu.cu -nt build/cpp/video_gpu.o ] || [ cpp/video.h -nt build/cpp/video_gpu.o ]; then
  $NVCC -O3 -std=c++17 --use_fast_math -arch=$ARCH -Xcompiler -fPIC,-O3 \
    -Icpp -I$CUDA_INC -c cpp/video_gpu.cu -o build/cpp/video_gpu.o
fi
for f in pipeline export image main video; do
  o=build/cpp/$f.o
  if [ ! -f $o ] || [ cpp/$f.cpp -nt $o ] || [ cpp/core.h -nt $o ] || [ cpp/gpu_ops.h -nt $o ] || [ cpp/sfm_c.h -nt $o ] || [ cpp/video.h -nt $o ]; then
    g++ -O3 -std=c++17 -march=native -fPIC -Icpp -I$CUDA_INC -I$JPG_INC -c cpp/$f.cpp -o $o
  fi
done

LINK_EXTRA=(-L$CUDA_LIB -lcudart -lturbojpeg -ldl)
RPATH=(-Xlinker "-rpath,\$ORIGIN/flashsfm" -Xlinker "-rpath,$CUDA_LIB")
if [ -n "$JPG_LIB" ]; then
  LINK_EXTRA+=(-L$JPG_LIB)
  RPATH+=(-Xlinker "-rpath,$JPG_LIB")
fi
$NVCC -O3 -arch=$ARCH -o flashsfm_sfm build/cpp/gpu_ops.o build/cpp/video_gpu.o build/cpp/pipeline.o \
  build/cpp/export.o build/cpp/image.o build/cpp/main.o build/cpp/video.o \
  -Lflashsfm -lflashsfm "${LINK_EXTRA[@]}" "${RPATH[@]}"
echo "build done: flashsfm/libflashsfm.so, flashsfm_sfm"
