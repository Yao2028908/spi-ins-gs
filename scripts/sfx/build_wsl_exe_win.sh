#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/igs-native-src
MINGW=x86_64-w64-mingw32-g++-posix
VER=1.0.0
OUT=$ROOT/dist/igs-cuda-wsl-$VER.exe
STAGE=$ROOT/build/wslstage
mkdir -p "$ROOT/dist" "$ROOT/build"
echo "== stub =="
$MINGW -O2 -std=c++17 -static -static-libgcc -static-libstdc++ -I/root/miniz \
  -DBUNDLE_VERSION="\"$VER\"" -o "$ROOT/build/wsl_stub.exe" \
  "$ROOT/scripts/sfx/wsl_sfx.cpp" /root/miniz/miniz.c -lshell32 -ladvapi32
echo "== stage =="
rm -rf "$STAGE"; mkdir -p "$STAGE"
cp "$ROOT/build_upstream/igs-upstream-static" "$STAGE/igs-upstream-linux-x64"
chmod +x "$STAGE/igs-upstream-linux-x64"
cp -r /root/autodl-tmp/ds/garden_train "$STAGE/garden_train"
cp "$ROOT/scripts/sfx/run_wsl.sh" "$STAGE/run_wsl.sh"
cat > "$STAGE/README.txt" <<'TXT'
igs-cuda-wsl 1.0.0 — Windows 单文件 exe，经 WSL2 用你的 NVIDIA 显卡跑 CUDA 训练（无 PyTorch）。
前提：Windows 10/11 + WSL2(Ubuntu) + NVIDIA 显卡驱动（WSL2 CUDA 直通）。
双击 = 用内置 garden 数据训练1000步+评测；或命令行传参透传给引擎：
  igs-cuda-wsl-1.0.0.exe -s <COLMAP目录在WSL内路径> --images images -m out --iterations 1000 --eval
首次运行解包到 %LOCALAPPDATA%\igs-cuda-wsl\1.0.0。
引擎为 Linux 全架构 CUDA 二进制(sm_80/86/89/90/100/120+PTX)，在 WSL2 内以原生 CUDA 运行。
TXT
echo "== zip =="
rm -f "$ROOT/build/wsl_payload.zip"
( cd "$STAGE" && zip -9 -r -q "$ROOT/build/wsl_payload.zip" . )
echo "== assemble =="
cat "$ROOT/build/wsl_stub.exe" "$ROOT/build/wsl_payload.zip" > "$OUT.tmp"
python3 - "$ROOT/build/wsl_payload.zip" "$OUT.tmp" <<'PY'
import os,struct,sys
z=os.path.getsize(sys.argv[1])
with open(sys.argv[2],'ab') as f:
    f.write(struct.pack('<Q',z)); f.write(b'IGSWSL01')
print('footer zip_size=%d'%z)
PY
mv "$OUT.tmp" "$OUT"
ls -lh "$OUT"; file "$OUT"
