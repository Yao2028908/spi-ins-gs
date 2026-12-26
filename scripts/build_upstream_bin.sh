#!/usr/bin/env bash
# Build the torch-free igs-upstream driver against the verbatim libupstream.a.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
UP=$ROOT/upstream; SHIM=$ROOT/upstream_shim; SRC=$ROOT/src
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
OUT=$ROOT/build_upstream
GENCODE=${GENCODE:--gencode arch=compute_120,code=sm_120}
HOSTFLAGS="-O3 -std=c++17 -fPIC -ffp-contract=off -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ -I$UP -I$SHIM -I$SRC -I$CUDA_HOME/include"
mkdir -p "$OUT"
OBJS=""
for f in upstream_main upstream_schedule colmap_io image_io; do
  g++ $HOSTFLAGS -c "$SRC/$f.cpp" -o "$OUT/bin_$f.o" 2> "$OUT/bin_$f.o.log" || { echo "FAIL $f"; cat "$OUT/bin_$f.o.log"; exit 1; }
  OBJS="$OBJS $OUT/bin_$f.o"
done
g++ $HOSTFLAGS $OBJS "$OUT/libupstream.a" -o "$OUT/igs-upstream" -L$CUDA_HOME/lib64 -lcudart -lcuda -lpthread 2> "$OUT/link.log" || { echo "LINK FAIL"; cat "$OUT/link.log"; exit 1; }
echo "OK $OUT/igs-upstream ($(du -h "$OUT/igs-upstream" | cut -f1))"