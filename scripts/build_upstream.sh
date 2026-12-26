#!/usr/bin/env bash
# Build the upstream InstantGS C++/CUDA core VERBATIM (no source edits) against the
# torch-free ATen shim. Produces libupstream.a + a link smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
UP=$ROOT/upstream
SHIM=$ROOT/upstream_shim
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
NVCC=$CUDA_HOME/bin/nvcc
OUT=$ROOT/build_upstream
mkdir -p "$OUT"
GENCODE=${GENCODE:--gencode arch=compute_120,code=sm_120}
HOSTFLAGS="-O3 -std=c++17 -fPIC -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ -I$UP -I$SHIM -I$CUDA_HOME/include"
NVCCFLAGS="-O3 -std=c++17 --expt-relaxed-constexpr --extra-device-vectorization -Xptxas -O3,--allow-expensive-optimizations=true -Xcompiler -fPIC $GENCODE -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ -I$UP -I$SHIM -I$CUDA_HOME/include"

CU=$(find "$UP" -name '*.cu' | sort)
CPP=$(find "$UP" -name '*.cpp' | sort)

pids=()
for f in $CU; do
  o="$OUT/$(echo "$f" | sed "s|$UP/||; s|/|_|g; s|\.cu$|.o|")"
  ( "$NVCC" $NVCCFLAGS -c "$f" -o "$o" 2> "$o.log" || { echo "FAIL $f"; cat "$o.log"; exit 1; } ) &
  pids+=($!)
done
for f in $CPP; do
  o="$OUT/$(echo "$f" | sed "s|$UP/||; s|/|_|g; s|\.cpp$|.o|")"
  ( g++ $HOSTFLAGS -c "$f" -o "$o" 2> "$o.log" || { echo "FAIL $f"; cat "$o.log"; exit 1; } ) &
  pids+=($!)
done
"$NVCC" $NVCCFLAGS -c "$SHIM/aten_shim_kernels.cu" -o "$OUT/aten_shim_kernels.o" 2> "$OUT/shim.log" || { echo "FAIL shim"; cat "$OUT/shim.log"; exit 1; }
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = 0 ] || { echo "BUILD FAILED"; exit 1; }
ar rcs "$OUT/libupstream.a" "$OUT"/*.o
echo "OK libupstream.a ($(du -h "$OUT/libupstream.a" | cut -f1))"