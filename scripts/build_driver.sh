#!/usr/bin/env bash
# Build the verbatim-engine driver (igs-upstream) and link against libupstream.a.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
UP=$ROOT/upstream
SHIM=$ROOT/upstream_shim
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
OUT=$ROOT/build_upstream
[ -f "$OUT/libupstream.a" ] || { echo "run build_upstream.sh first"; exit 1; }
HOSTFLAGS="-O3 -std=c++17 -fPIC -ffp-contract=off -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ -I$UP -I$SHIM -I$ROOT/src -I$CUDA_HOME/include"
g++ $HOSTFLAGS -c "$ROOT/src/upstream_main.cpp" -o "$OUT/upstream_main.o" 2> "$OUT/driver.log" || { echo FAIL driver; cat "$OUT/driver.log"; exit 1; }
g++ $HOSTFLAGS -c "$ROOT/src/colmap_io.cpp" -o "$OUT/colmap_io.o" 2> "$OUT/colmap.log" || { echo FAIL colmap; cat "$OUT/colmap.log"; exit 1; }
g++ -O3 -std=c++17 "$OUT/upstream_main.o" "$OUT/colmap_io.o" "$OUT/libupstream.a" \
    -L$CUDA_HOME/lib64 -lcudart -lcuda -lpthread -ldl -o "$OUT/igs-upstream" 2> "$OUT/link.log" || { echo FAIL link; cat "$OUT/link.log"; exit 1; }
echo "OK $OUT/igs-upstream ($(du -h "$OUT/igs-upstream" | cut -f1))"