#!/usr/bin/env bash
# Build single-file CLI executables for the current OS:
#   dist/spgs      native one-file binary (PyInstaller, ~60-120 MB, no Python needed)
#   dist/spgs.pyz  tiny zipapp (needs python3 + numpy + Pillow [+ opencv] on the host)
#
# Windows: run scripts/build_exe_windows.ps1 instead (PyInstaller cannot cross-compile).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
# Optional mirror (e.g. PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple)
PIP_ARGS=()
if [ -n "${PIP_INDEX_URL:-}" ]; then PIP_ARGS=(-i "$PIP_INDEX_URL"); fi

echo "==> installing PyInstaller (if missing)"
"$PY" -m PyInstaller --version >/dev/null 2>&1 || "$PY" -m pip install --user "${PIP_ARGS[@]}" pyinstaller

echo "==> building one-file binary"
rm -rf build/pyinstaller dist/spgs
"$PY" -m PyInstaller \
  --noconfirm --clean --onefile --name spgs \
  --paths "$ROOT" \
  --exclude-module tkinter --exclude-module matplotlib --exclude-module PyQt5 \
  --exclude-module PySide6 --exclude-module IPython --exclude-module pytest \
  --exclude-module scipy --exclude-module pandas \
  --distpath "$ROOT/dist" --workpath "$ROOT/build/pyinstaller" --specpath "$ROOT/build" \
  "$ROOT/scripts/spgs_cli.py"
echo "    -> dist/spgs ($(du -h dist/spgs | cut -f1))"

echo "==> building zipapp"
rm -rf build/pyz
mkdir -p build/pyz
cp -r spgs build/pyz/spgs
find build/pyz -name '__pycache__' -type d -prune -exec rm -rf {} +
cat > build/pyz/__main__.py <<'EOF'
from spgs.cli import main

raise SystemExit(main())
EOF
"$PY" -m zipapp build/pyz -o dist/spgs.pyz -p "/usr/bin/env python3"
chmod +x dist/spgs.pyz
echo "    -> dist/spgs.pyz ($(du -h dist/spgs.pyz | cut -f1))"

echo "==> smoke test"
./dist/spgs --version
./dist/spgs --help | head -12