#!/usr/bin/env bash
# Build dist/spgs-studio-<VERSION>.run — ONE self-extracting, ZERO-external-dependency file:
#   spirula        Spirula Studio v2026.12.15 Linux release (GUI + SfM + tools) — unmodified
#   spgs           PyInstaller one-file CLI 0.3.0 (adapt / check / train / from-workspace / run / render / …)
#   igs-native     native InstantGS trainer, C++/CUDA build (sm_80/sm_86/sm_89 + compute_89 PTX), torch-free
#   libcudart.so.12 CUDA 12.8 runtime (igs-native rpath = $ORIGIN)
#   ffmpeg         static ffmpeg (GPL)
#   licenses/      ffmpeg / spirula / InstantGS / spgs licenses
#
# NO python runtime, NO torch, NO conda: the training stage is the native binary.
#
# Inputs (env-overridable):
#   SPGS_BUNDLE_CACHE   ~/.cache/spgs_bundle
#   SPIRULA_BIN_SRC     $CACHE/spirula_linux/spirula
#   FFMPEG_SRC          $CACHE/ffmpeg_x/bin/ffmpeg
#   IGS_NATIVE_SRC      ../instantgs-native/bin/igs-native-cuda
#   CUDART_SRC          $CACHE/cuda_build/cuda/lib64/libcudart.so.12
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CACHE="${SPGS_BUNDLE_CACHE:-$HOME/.cache/spgs_bundle}"
VERSION="${SPGS_BUNDLE_VERSION:-0.3.0}"
STAGE="$ROOT/build/bundle_native/stage"
OUT="$ROOT/dist/spgs-studio-${VERSION}.run"
SPIRULA_BIN="${SPIRULA_BIN_SRC:-$CACHE/spirula_linux/spirula}"
FFMPEG="${FFMPEG_SRC:-$CACHE/ffmpeg_x/bin/ffmpeg}"
FFMPEG_LICENSE="${FFMPEG_LICENSE:-$CACHE/ffmpeg_x/LICENSE.txt}"
SPGS="$ROOT/dist/spgs"
IGS_NATIVE="${IGS_NATIVE_SRC:-$ROOT/../instantgs-native/bin/igs-native-cuda}"
CUDART="${CUDART_SRC:-$CACHE/cuda_build/cuda/lib64/libcudart.so.12}"
IG="$ROOT/third_party/InstantGS"

for f in "$SPIRULA_BIN" "$FFMPEG" "$SPGS" "$IGS_NATIVE" "$CUDART" "$ROOT/scripts/bundle/spgs-studio"; do
  [ -e "$f" ] || { echo "missing bundle input: $f" >&2; exit 1; }
done

rm -rf "$STAGE"; mkdir -p "$STAGE/licenses" "$ROOT/dist" "$ROOT/build/bundle_native"
echo "==> staging ($VERSION)"
cp "$SPIRULA_BIN" "$STAGE/spirula"
cp "$SPGS" "$STAGE/spgs"
cp "$FFMPEG" "$STAGE/ffmpeg"
# bundle name `igs-native` (Linux NATIVE_EXE) — CUDA build, finds libcudart via $ORIGIN rpath
cp "$IGS_NATIVE" "$STAGE/igs-native"
cp -L "$CUDART" "$STAGE/libcudart.so.12"
chmod +x "$STAGE/spirula" "$STAGE/spgs" "$STAGE/ffmpeg" "$STAGE/igs-native"
cp "$ROOT/scripts/bundle/spgs-studio" "$STAGE/spgs-studio"; chmod +x "$STAGE/spgs-studio"
printf '%s\n' "$VERSION" > "$STAGE/VERSION"
"$SPGS" --version 2>/dev/null | head -1 | sed 's/^spgs //' > "$STAGE/spgs.version" || printf '0.3.0\n' > "$STAGE/spgs.version"
LD_LIBRARY_PATH="$CACHE/cuda_build/cuda/lib64" "$STAGE/igs-native" --version 2>/dev/null | head -1 > "$STAGE/igs-native.version" || printf 'igs-native 0.5.0\n' > "$STAGE/igs-native.version"
"$STAGE/spirula" --version >/dev/null 2>&1 && "$STAGE/spirula" --version 2>/dev/null | head -1 > "$STAGE/spirula.version" || printf '2026.12.15 (3b01378)\n' > "$STAGE/spirula.version"
"$STAGE/ffmpeg" -version 2>/dev/null | head -1 > "$STAGE/ffmpeg.version" || printf 'ffmpeg (static)\n' > "$STAGE/ffmpeg.version"

# licenses
cp "$FFMPEG_LICENSE" "$STAGE/licenses/ffmpeg-LICENSE.txt"
for f in LICENSE LICENSE.md COPYING; do [ -f "$IG/$f" ] && { cp "$IG/$f" "$STAGE/licenses/InstantGS-$f"; break; }; done
cp "$ROOT/LICENSE" "$STAGE/licenses/spgs-LICENSE.txt" 2>/dev/null || true
cp "$ROOT/NOTICE.md" "$STAGE/licenses/NOTICE.md" 2>/dev/null || true
[ -f "$ROOT/third_party/spirula-studio/LICENSE.md" ] && cp "$ROOT/third_party/spirula-studio/LICENSE.md" "$STAGE/licenses/spirula-LICENSE.md" || true
[ -f "$ROOT/third_party/spirula-studio/LICENSE" ] && cp "$ROOT/third_party/spirula-studio/LICENSE" "$STAGE/licenses/spirula-LICENSE" || true
[ -f "$ROOT/../instantgs-native/LICENSE" ] && cp "$ROOT/../instantgs-native/LICENSE" "$STAGE/licenses/instantgs-native-LICENSE" || true
cat > "$STAGE/README.txt" <<'EOF'
spgs-studio (Linux 单文件, 0 外部依赖)
  spirula      Spirula Studio v2026.12.15  (GUI / SfM / 全部工具，原样未改)
  spgs         流程胶水 0.3.0 (frames → sfm → adapt → check → train → export)
  igs-native   原生 InstantGS 训练器 (C++/CUDA, 无 PyTorch, 对齐 InstantGS e2a14b9)
  ffmpeg       静态 ffmpeg

用法：
  ./spgs-studio-0.3.0.run                   打开 Spirula GUI
  ./spgs-studio-0.3.0.run doctor            环境自检
  ./spgs-studio-0.3.0.run from-workspace WS -o OUT
  ./spgs-studio-0.3.0.run run VIDEO.mp4 -o OUT
  ./spgs-studio-0.3.0.run --help            全部入口

首次运行会解压到 ~/.cache/spgs-studio/0.3.0（一次性，约 500 MB 解压后）。
环境要求：Linux x86-64, glibc >= 2.38 (Ubuntu 24.04+), NVIDIA 驱动 + Vulkan。
EOF

du -sh "$STAGE" "$STAGE"/* | sort -h | tail -10
echo "==> compressing payload → build/bundle_native/payload.tar.xz (xz -T0 -6) …"
tar -C "$STAGE" -cf - . | xz -T0 -6 > "$ROOT/build/bundle_native/payload.tar.xz"
ls -lh "$ROOT/build/bundle_native/payload.tar.xz"
rm -rf "$STAGE"

HDR="$ROOT/build/bundle_native/header.sh"
cat > "$HDR" <<'HDR_EOF'
#!/bin/sh
# spgs-studio — single-file, self-extracting, zero-external-dependency studio
# (Spirula GUI/SfM untouched + spgs CLI + native InstantGS trainer igs-native, torch-free)
set -e
VERSION="__VERSION__"
BASE="${SPGS_STUDIO_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/spgs-studio}"
DIR="$BASE/$VERSION"
LINE=@LINE@
if [ ! -f "$DIR/.complete" ]; then
  mkdir -p "$BASE"
  TMP="$BASE/.unpack.$$"
  rm -rf "$TMP"; mkdir -p "$TMP"
  echo "[spgs-studio] 首次运行：解压到 $DIR（一次性，约 500 MB）…" >&2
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

cat "$HDR" "$ROOT/build/bundle_native/payload.tar.xz" > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
chmod +x "$OUT"
rm -f "$ROOT/build/bundle_native/payload.tar.xz"
echo "==> built $OUT"
ls -lh "$OUT"
sha256sum "$OUT" | tee "$OUT.sha256"