#!/usr/bin/env bash
# Build dist/spgs-studio.run — ONE self-extracting, ZERO-external-dependency file:
#   spirula        Spirula Studio v2026.12.15 Linux release (GUI + SfM + tools)
#   spgs           PyInstaller one-file CLI (adapt / check / train / from-workspace / run / …)
#   ffmpeg         static ffmpeg (GPL)
#   InstantGS/     InstantGS source (reference; spgs reads its colmap readers via python)
#   runtime/       self-contained training runtime (NO conda, NO pip, NO system Python):
#                    python/        standalone CPython 3.11 (relocatable)
#                    site-packages/ torch 2.8.0+cu128 (+cublas/cudnn/cufft-cu12 libs, pillow, numpy)
#                                   + instantgs compiled here with nvcc 12.8.93, TORCH_CUDA_ARCH_LIST=8.9
#                    lib/           libjpeg.so.8 + libdeflate.so.0 (for instantgs_image_loader)
#
# How runtime/ was produced (see scripts/bootstrap_full_runtime.sh, run once by the maintainer):
#   uv python install 3.11 → copy to runtime/python
#   uv pip install --target runtime/site-packages torch==2.8.0 pillow==12.3.0 numpy
#       (aliyun pytorch-wheels; note: mirror's "cu129" path served the cu128 build — pinned to cu128)
#   CUDA_HOME = nvcc 12.8.93 (NVIDIA cuda-nvcc + cuda-nvvm .deb) + cudart/cccl/cublas headers from wheels
#   uv pip install --no-build-isolation --no-deps --target runtime/site-packages third_party/InstantGS
#   prune: triton, torch/include, __pycache__
#
# Inputs (env-overridable):
#   SPGS_RUNTIME_SRC   ~/.cache/spgs_bundle/rt_stage   (contains python/ and site-packages/)
#   SPIRULA_BIN_SRC    ~/.cache/spgs_bundle/spirula_linux/spirula
#   FFMPEG_SRC         ~/.cache/spgs_bundle/ffmpeg_x/bin/ffmpeg
#   FFMPEG_LICENSE     ~/.cache/spgs_bundle/ffmpeg_x/LICENSE.txt
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CACHE="${SPGS_BUNDLE_CACHE:-$HOME/.cache/spgs_bundle}"
VERSION="${SPGS_BUNDLE_VERSION:-0.2.0}"
RTSRC="${SPGS_RUNTIME_SRC:-$CACHE/rt_stage}"
STAGE="$ROOT/build/bundle/stage"
OUT="$ROOT/dist/spgs-studio.run"
SPIRULA_BIN="${SPIRULA_BIN_SRC:-$CACHE/spirula_linux/spirula}"
FFMPEG="${FFMPEG_SRC:-$CACHE/ffmpeg_x/bin/ffmpeg}"
FFMPEG_LICENSE="${FFMPEG_LICENSE:-$CACHE/ffmpeg_x/LICENSE.txt}"
SPGS="$ROOT/dist/spgs"
IG="$ROOT/third_party/InstantGS"

for f in "$SPIRULA_BIN" "$FFMPEG" "$SPGS" "$IG/train.py" "$RTSRC/python/bin/python3" \
         "$RTSRC/site-packages/torch/__init__.py" "$RTSRC/site-packages/instantgs/__init__.py" \
         "$ROOT/scripts/bundle/spgs-studio"; do
  [ -e "$f" ] || { echo "missing bundle input: $f" >&2; exit 1; }
done

rm -rf "$STAGE"; mkdir -p "$STAGE/InstantGS" "$STAGE/licenses" "$ROOT/dist"
echo "==> staging ($VERSION)"
# payload binaries (real copies)
cp "$SPIRULA_BIN" "$STAGE/spirula"
cp "$SPGS" "$STAGE/spgs"
cp "$FFMPEG" "$STAGE/ffmpeg"
chmod +x "$STAGE/spirula" "$STAGE/spgs" "$STAGE/ffmpeg"
cp "$ROOT/scripts/bundle/spgs-studio" "$STAGE/spgs-studio"; chmod +x "$STAGE/spgs-studio"
echo "$VERSION" > "$STAGE/VERSION"
"$SPGS" --version 2>/dev/null | head -1 | sed 's/^spgs //' > "$STAGE/spgs.version" || echo "0.1.0" > "$STAGE/spgs.version"
"$STAGE/spirula" --version >/dev/null 2>&1 && "$STAGE/spirula" --version | head -1 > "$STAGE/spirula.version" || echo "2026.12.15 (3b01378)" > "$STAGE/spirula.version"

# licenses
cp "$FFMPEG_LICENSE" "$STAGE/licenses/ffmpeg-LICENSE.txt"
for f in LICENSE LICENSE.md COPYING; do [ -f "$IG/$f" ] && { cp "$IG/$f" "$STAGE/licenses/InstantGS-$f"; break; }; done
cp "$ROOT/LICENSE" "$STAGE/licenses/spgs-LICENSE.txt" 2>/dev/null || true
cp "$ROOT/NOTICE.md" "$STAGE/licenses/NOTICE.md" 2>/dev/null || true
[ -f "$ROOT/third_party/spirula-studio/LICENSE.md" ] && cp "$ROOT/third_party/spirula-studio/LICENSE.md" "$STAGE/licenses/spirula-LICENSE.md" || true
# torch/nvidia licenses (best effort)
for f in "$RTSRC/site-packages/torch-2.8.0.dist-info/LICENSE" "$RTSRC/site-packages/torch-2.8.0.dist-info/NOTICE"; do
  [ -f "$f" ] && cp "$f" "$STAGE/licenses/torch-$(basename "$f")" || true
done

# InstantGS source (small)
( cd "$IG" && tar -cf - --exclude=.git --exclude='*.pyc' --exclude=__pycache__ --exclude=build --exclude='*.egg-info' --exclude='.pytest_cache' . ) | tar -xf - -C "$STAGE/InstantGS"

# runtime (hardlinks: same fs → no extra disk during staging)
echo "==> linking runtime (hardlink copy)"
cp -al "$RTSRC" "$STAGE/runtime"
mkdir -p "$STAGE/runtime/lib"
cp -L /usr/lib/x86_64-linux-gnu/libjpeg.so.8   "$STAGE/runtime/lib/libjpeg.so.8"
cp -L /usr/lib/x86_64-linux-gnu/libdeflate.so.0 "$STAGE/runtime/lib/libdeflate.so.0"
# strip dangling build-time symlinks placed in python/lib during compile (NOT the stdlib in python/lib/python3.11!)
rm -f "$STAGE/runtime/python/lib/libglfw.so" "$STAGE/runtime/python/lib/libvulkan.so" \
      "$STAGE/runtime/python/lib/libjpeg.so" "$STAGE/runtime/python/lib/libdeflate.so" \
      "$STAGE/runtime/python/lib/libcudart.so"
[ -d "$STAGE/runtime/python/lib/python3.11/encodings" ] || { echo "FATAL: stdlib missing in runtime/python" >&2; exit 1; }
# drop the optional InstantGS viewer binary (needs system glfw/vulkan/X11 at run time)
rm -f "$STAGE/runtime/site-packages/bin/instantgs-viewer"
ls "$STAGE/runtime/lib"

du -sh "$STAGE" "$STAGE"/* | sort -h | tail -12
df -h / | tail -1

echo "==> compressing payload → build/bundle/payload.tar.xz (xz -T0 -6) …"
tar -C "$STAGE" -cf - . | xz -T0 -6 > "$ROOT/build/bundle/payload.tar.xz"
ls -lh "$ROOT/build/bundle/payload.tar.xz"
rm -rf "$STAGE"

HDR="$ROOT/build/bundle/header.sh"
cat > "$HDR" <<'HDR_EOF'
#!/bin/sh
# spgs-studio — single-file, self-extracting, zero-external-dependency studio
set -e
VERSION="__VERSION__"
BASE="${SPGS_STUDIO_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/spgs-studio}"
DIR="$BASE/$VERSION"
LINE=@LINE@
if [ ! -f "$DIR/.complete" ]; then
  mkdir -p "$BASE"
  TMP="$BASE/.unpack.$$"
  rm -rf "$TMP"; mkdir -p "$TMP"
  echo "[spgs-studio] 首次运行：解压到 $DIR（一次性，约 6 GB）…" >&2
  tail -n +"$LINE" "$0" | tar -xJ -C "$TMP"
  : > "$TMP/.complete"
  rm -rf "$DIR"; mv "$TMP" "$DIR"
fi
exec "$DIR/spgs-studio" "$@"
exit 0
__SPGS_PAYLOAD__
HDR_EOF
sed -i "s/__VERSION__/$VERSION/" "$HDR"
LINE=$(awk '/^__SPGS_PAYLOAD__$/{print NR+1; exit}' "$HDR")
sed -i "s/^LINE=@LINE@/LINE=$LINE/" "$HDR"

cat "$HDR" "$ROOT/build/bundle/payload.tar.xz" > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
chmod +x "$OUT"
rm -f "$ROOT/build/bundle/payload.tar.xz"
echo "==> built $OUT"
ls -lh "$OUT"
sha256sum "$OUT" | tee "$OUT.sha256"