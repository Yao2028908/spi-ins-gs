#!/usr/bin/env bash
# Build dist/spgs-studio-<VERSION>.exe — ONE Windows x64 self-extracting file (no installer, no runtime):
#   spirula.exe      Spirula Studio v2026.12.15 (GUI + SfM + tools) — unmodified
#   spgs.exe         PyInstaller one-file CLI 0.3.0 (adapt / check / train / from-workspace / run / render / …)
#   igs-native.exe   native InstantGS trainer, CPU backend (C++17, std::thread; mingw static build; no CUDA runtime needed)
#   ffmpeg.exe       ffmpeg 9.0.2 essentials (gyan.dev build via imageio-ffmpeg wheel)
#   VERSION / *.version / README.txt / licenses/
#
# Layout: [stub PE (mingw static + miniz)] [payload.zip] [uint64 zip_size LE] [SPGSZIP1]
# First run extracts to %LOCALAPPDATA%\spgs-studio\<VERSION>\ (cached, marker .complete).
#
# Inputs (env-overridable):
#   CACHE=$HOME/.cache/spgs_bundle
#   SPIRULA_EXE_SRC  $CACHE/spirula_win/x/spirula.exe
#   FFMPEG_EXE_SRC   $CACHE/ffmpeg_win/ffmpeg.exe
#   IGS_NATIVE_EXE   ../instantgs-native/bin/igs-native.exe
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CACHE="${SPGS_BUNDLE_CACHE:-$HOME/.cache/spgs_bundle}"
VERSION="${SPGS_BUNDLE_VERSION:-0.3.0}"
OUT="$ROOT/dist/spgs-studio-${VERSION}.exe"
STAGE="$ROOT/build/sfx/stage"
SPIRULA_EXE="${SPIRULA_EXE_SRC:-$CACHE/spirula_win/x/spirula.exe}"
FFMPEG_EXE="${FFMPEG_EXE_SRC:-$CACHE/ffmpeg_win/ffmpeg.exe}"
SPGS_EXE="$ROOT/dist/spgs.exe"
IGS_EXE="${IGS_NATIVE_EXE:-$ROOT/../instantgs-native/bin/igs-native.exe}"
STUB="$ROOT/build/sfx/spgs-studio-stub.exe"
MINGW="${MINGW:-x86_64-w64-mingw32-g++-posix}"
if ! command -v "$MINGW" >/dev/null 2>&1; then
  for c in x86_64-w64-mingw32-g++ g++-mingw-w64 g++; do
    if command -v "$c" >/dev/null 2>&1; then MINGW="$c"; break; fi
  done
fi
command -v "$MINGW" >/dev/null 2>&1 || { echo "no mingw g++ found (need x86_64-w64-mingw32-g++)" >&2; exit 1; }
echo "==> using mingw: $MINGW"
PY="$(command -v python3 || command -v python)"

for f in "$SPIRULA_EXE" "$FFMPEG_EXE" "$SPGS_EXE" "$IGS_EXE"; do
  [ -e "$f" ] || { echo "missing input: $f" >&2; exit 1; }
done

echo "==> 1/4 building SFX stub"
mkdir -p "$ROOT/build/sfx"
"$MINGW" -O2 -std=c++17 -static -static-libgcc -static-libstdc++ -I"$ROOT/third_party/miniz" \
  -DBUNDLE_VERSION="\"$VERSION\"" -o "$STUB" \
  "$ROOT/scripts/sfx/win_sfx.cpp" "$ROOT/third_party/miniz/miniz.c" -lshell32 -ladvapi32 2>&1 | grep -v "warning:\|^In file\|note:\|^ \|^third_party\|^scripts" || true
ls -l "$STUB"

echo "==> 2/4 staging payload"
rm -rf "$STAGE"; mkdir -p "$STAGE/licenses"
cp "$SPIRULA_EXE" "$STAGE/spirula.exe"
cp "$SPGS_EXE" "$STAGE/spgs.exe"
cp "$IGS_EXE" "$STAGE/igs-native.exe"
cp "$FFMPEG_EXE" "$STAGE/ffmpeg.exe"

# Self-contained runtime DLLs: the Vulkan loader and the MSVC C++ runtime.
# Windows resolves DLLs from the executable's own directory first, so dropping them
# next to the exes is enough — no vc_redist.exe, no Vulkan SDK install on the target.
RUNTIME_DIR="${RUNTIME_DLL_DIR:-$ROOT/runtime}"
if [ -d "$RUNTIME_DIR" ]; then
  echo "==> staging runtime DLLs from $RUNTIME_DIR"
  for dll in vulkan-1.dll vcruntime140.dll vcruntime140_1.dll msvcp140.dll; do
    if [ -f "$RUNTIME_DIR/$dll" ]; then
      cp "$RUNTIME_DIR/$dll" "$STAGE/$dll"
      echo "    + $dll"
    else
      echo "    ! $dll missing (target machine must provide it)"
    fi
  done
fi
printf '%s\r\n' "$VERSION" > "$STAGE/VERSION.txt"
"$SPGS_EXE" --version 2>/dev/null | head -1 | sed 's/^spgs //' | tr -d '\r' > "$STAGE/spgs.version" || printf '0.3.0\n' > "$STAGE/spgs.version"
printf 'igs-native 0.6.1 (torch-free; native rasterizer: pinhole + equirect(17) + fisheye(5); CUDA 12.8 static, sm_80/86/89/90/100/120 + PTX)\n' > "$STAGE/igs-native.version"
printf '2026.12.15 (3b01378)\n' > "$STAGE/spirula.version"

cp "$CACHE/ffmpeg_x/LICENSE.txt" "$STAGE/licenses/ffmpeg-LICENSE.txt" 2>/dev/null || true
for f in LICENSE LICENSE.md COPYING; do [ -f "$ROOT/third_party/InstantGS/$f" ] && { cp "$ROOT/third_party/InstantGS/$f" "$STAGE/licenses/InstantGS-$f"; break; }; done || true
cp "$ROOT/LICENSE" "$STAGE/licenses/spgs-LICENSE.txt" 2>/dev/null || true
cp "$ROOT/NOTICE.md" "$STAGE/licenses/NOTICE.md" 2>/dev/null || true
[ -f "$ROOT/third_party/spirula-studio/LICENSE.md" ] && cp "$ROOT/third_party/spirula-studio/LICENSE.md" "$STAGE/licenses/spirula-LICENSE.md" || true
cp "$ROOT/third_party/miniz/LICENSE" "$STAGE/licenses/miniz-LICENSE.txt" || true
cp "$ROOT/../instantgs-native/LICENSE" "$STAGE/licenses/instantgs-native-LICENSE" 2>/dev/null || true

cat > "$STAGE/README.txt" <<EOF
spgs-studio $VERSION (Windows x64 单文件, 0 外部依赖)
  spirula.exe      Spirula Studio v2026.12.15  (GUI / SfM / 全部工具，原样未改)
  spgs.exe         流程胶水 0.3.0 (frames → sfm → adapt → check → train → export)
  igs-native.exe   原生 InstantGS 训练器 0.6.0 (官方 C++/CUDA 内核原样编译; 无 PyTorch / 无 conda / 无 Python 运行时)
                   CUDA 12.8 静态链接, 覆盖 sm_80/86/89/90/100/120 + compute_120 PTX (30/40/50 系 + Blackwell)
  ffmpeg.exe       静态 ffmpeg
  vulkan-1.dll     Vulkan 加载器（随包，不需要单独装 Vulkan Runtime）
  vcruntime140.dll / vcruntime140_1.dll / msvcp140.dll   MSVC C++ 运行库（随包，不需要装 vc_redist）

用法（PowerShell / cmd）：
  spgs-studio-$VERSION.exe                             打开 Spirula GUI（双击即可）
  spgs-studio-$VERSION.exe doctor                      环境自检
  spgs-studio-$VERSION.exe from-workspace WS -o OUT    GUI 工作区 → 去畸变 → 校验 → igs-native 训练 → scene.ply
  spgs-studio-$VERSION.exe run VIDEO.mp4 -o OUT        一条龙：抽帧 → SfM → 适配 → 训练 → ply
  spgs-studio-$VERSION.exe --help                      全部入口
  spgs-studio-$VERSION.exe --sfx-info                  打印解压目录

首次运行解压到 %LOCALAPPDATA%\\spgs-studio\\$VERSION（一次性）。
环境要求：Windows 10/11 x64 + NVIDIA 显卡驱动（显卡驱动自带的 Vulkan 与 CUDA 驱动是唯一的系统依赖）。
  训练 (igs-native.exe)：CUDA 12.x 运行库已内置，只需驱动。
  SfM (Spirula)：Vulkan 加载器已随包，只需驱动提供的 nvidia_icd.json。
EOF

du -sh "$STAGE" "$STAGE"/* | sort -h | tail -8

echo "==> 3/4 zipping payload (zip -9)"
rm -f "$ROOT/build/sfx/payload.zip"
( cd "$STAGE" && if command -v zip >/dev/null 2>&1; then zip -9 -r -q "$ROOT/build/sfx/payload.zip" .; else "$PY" -c "import zipfile,os,sys; z=zipfile.ZipFile(sys.argv[1],'w',zipfile.ZIP_DEFLATED); [z.write(os.path.join(r,f),os.path.relpath(os.path.join(r,f),'.')) for r,_,fs in os.walk('.') for f in fs]; z.close()" "$ROOT/build/sfx/payload.zip"; fi )
ls -lh "$ROOT/build/sfx/payload.zip"

echo "==> 4/4 assembling SFX"
cat "$STUB" "$ROOT/build/sfx/payload.zip" > "$OUT.tmp"
"$PY" - "$ROOT/build/sfx/payload.zip" "$OUT.tmp" <<'PY'
import os, struct, sys
zsize = os.path.getsize(sys.argv[1])
with open(sys.argv[2], 'ab') as f:
    f.write(struct.pack('<Q', zsize))
    f.write(b'SPGSZIP1')
print('appended footer: zip_size=%d' % zsize)
PY
mv "$OUT.tmp" "$OUT"
ls -lh "$OUT"
sha256sum "$OUT" | tee "$OUT.sha256"
file "$OUT" || true