#!/usr/bin/env bash
# Runs inside WSL2. NVIDIA WSL2 driver exposes libcuda.so.1 under /usr/lib/wsl/lib.
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
DIR=$(cd "$(dirname "$0")" && pwd)
if [ $# -eq 0 ]; then
  exec "$DIR/igs-upstream-linux-x64" -s "$DIR/garden_train" --images images -m "$DIR/out" --iterations 1000 --structure-interval 100000 --eval
else
  exec "$DIR/igs-upstream-linux-x64" "$@"
fi
