#!/usr/bin/env bash
# Cross-build dist/spgs.exe (Windows PE, x86-64, PyInstaller one-file) on Linux,
# without a Windows machine: Wine (>= 9, WoW64 build) + official Windows
# *embeddable* Python + win_amd64 wheels.
#
# Why this works: PyInstaller cannot cross-compile, so we run the *Windows*
# PyInstaller inside Wine and let it produce a real Windows exe.
#
# Prerequisites (once):
#   * Wine 10.x amd64-wow64 build (plain, no 32-bit libs needed):
#       https://github.com/Kron4ek/Wine-Builds/releases  -> wine-10.8-amd64-wow64.tar.xz
#     set WINE_HOME=/path/to/extracted  (contains bin/wine, bin/wineserver)
#   * Xvfb only if your container has no X display (we still use it in CI).
#   * Mirrors (override to taste; default = Aliyun, fast from CN):
#       PY_EMBED_URL, PIP_INDEX_URL, WINE_URL
#
# Usage:
#   WINE_HOME=/home/user/.local/wine-10.8 bash scripts/build_exe_windows_cross.sh
# Output:
#   dist/spgs.exe       (PE32+ console x86-64)
#   build/win_env/      (embeddable Python + site-packages, reusable next time)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY_VER="${PY_VER:-3.12.8}"
PY_EMBED_URL="${PY_EMBED_URL:-https://mirrors.aliyun.com/python-release/windows/python-${PY_VER}-embed-amd64.zip}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
WINE_HOME="${WINE_HOME:-/home/user/.local/wine-10.8}"
CACHE="${SPGS_WIN_CACHE:-/home/user/.cache/spgs_win}"

[ -x "$WINE_HOME/bin/wine" ] || { echo "WINE_HOME=$WINE_HOME/bin/wine not found (see header)"; exit 2; }

export PATH="$WINE_HOME/bin:$PATH"
export WINEPREFIX="${WINEPREFIX:-$HOME/.wine-spgs10}"
export WINEDEBUG="${WINEDEBUG:--all}"
export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:-mscoree,mshtml=}"
RUN=(xvfb-run -a)   # harmless with a real DISPLAY; needed on headless containers

mkdir -p "$CACHE" "$ROOT/build"
WINPY_DIR="$ROOT/build/win_env/Py312"

echo "==> 1/4 Windows embeddable Python $PY_VER ($PY_EMBED_URL)"
if [ ! -f "$WINPY_DIR/python.exe" ]; then
  rm -rf "$WINPY_DIR" && mkdir -p "$WINPY_DIR"
  curl -fsSL -o "$CACHE/py-embed.zip" "$PY_EMBED_URL"
  unzip -q -o "$CACHE/py-embed.zip" -d "$WINPY_DIR"
  # The embeddable distribution ignores site-packages unless we uncomment this.
  sed -i 's/^#import site/import site/' "$WINPY_DIR"/python3*._pth
fi
WINPY="$WINPY_DIR/python.exe"

echo "==> 2/4 win_amd64 wheels -> $WINPY_DIR/Lib/site-packages"
# NOTE: pip resolves *host* env markers with --platform, so win32-only deps
# (pywin32-ctypes, pefile) must be requested explicitly.
if [ ! -d "$WINPY_DIR/Lib/site-packages/numpy" ]; then
  rm -rf "$CACHE/wheels" && mkdir -p "$CACHE/wheels"
  python3 -m pip download --only-binary=:all: \
    --platform win_amd64 --python-version 3.12 --implementation cp --abi cp312 \
    -d "$CACHE/wheels" -i "$PIP_INDEX_URL" \
    "numpy>=1.24" "Pillow>=9.0" "opencv-python-headless>=4.5" pyinstaller \
    pywin32-ctypes pefile
  SP="$WINPY_DIR/Lib/site-packages"; mkdir -p "$SP"
  for w in "$CACHE"/wheels/*.whl; do unzip -q -o "$w" -d "$SP"; done
fi
echo "==>    import check:"
"${RUN[@]}" wine "$WINPY" -c "import numpy, PIL, cv2, PyInstaller; print('deps OK: numpy', numpy.__version__, '/ Pillow', PIL.__version__, '/ cv2', cv2.__version__, '/ PyInstaller', PyInstaller.__version__)" 2>&1 | grep -a "deps OK" | tail -1

echo "==> 3/4 PyInstaller one-file (runs the Windows PyInstaller inside Wine)"
WROOT="$(winepath -w "$ROOT" 2>/dev/null | tr -d '\r')"
[ -n "$WROOT" ] || { echo "winepath failed"; exit 1; }
rm -rf build/pyinstaller_win build/win_env/spgs.spec dist/spgs.exe
"${RUN[@]}" wine "$(winepath -w "$WINPY")" -m PyInstaller \
  --noconfirm --clean --onefile --name spgs \
  --paths "$WROOT" \
  --exclude-module tkinter --exclude-module matplotlib --exclude-module PyQt5 \
  --exclude-module PySide6 --exclude-module IPython --exclude-module pytest \
  --exclude-module scipy --exclude-module pandas \
  --distpath "$WROOT\\dist" --workpath "$WROOT\\build\\pyinstaller_win" --specpath "$WROOT\\build\\win_env" \
  "$WROOT\\scripts\\spgs_cli.py"

echo "==> 4/4 verify PE header + smoke test under Wine"
file dist/spgs.exe
"${RUN[@]}" wine "$(winepath -w "$ROOT/dist/spgs.exe")" --version 2>&1 | grep -a "^spgs " | tail -1
echo "built: dist/spgs.exe ($(du -h dist/spgs.exe | cut -f1))"