#!/usr/bin/env bash
# Build dist/spgs-studio.run — ONE self-extracting file that carries:
#   spirula            Spirula Studio v2026.12.15 Linux release binary (GUI + SfM + mesh/sam/…)
#   spgs               PyInstaller one-file CLI (adapt / check / train / from-workspace / …)
#   ffmpeg             static ffmpeg (GPL) for video → frames
#   InstantGS/         InstantGS Python+CUDA source (train.py / render.py / full_eval.py / viewer)
#   uv                 static uv binary (no-conda private runtime bootstrap)
#   spgs-studio        launcher;  bootstrap.sh  on-demand training runtime provisioning
#
# Inputs (override with env):
#   SPIRULA_BIN_SRC   ~/.cache/spgs_bundle/spirula_linux/spirula
#   FFMPEG_SRC        ~/.cache/spgs_bundle/ffmpeg_x/bin/ffmpeg
#   FFMPEG_LICENSE    ~/.cache/spgs_bundle/ffmpeg_x/LICENSE.txt
#   UV_SRC            ~/.cache/spgs_bundle/uv/uv
#   dist/spgs         (build first: bash scripts/build_exe.sh)
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CACHE="${SPGS_BUNDLE_CACHE:-$HOME/.cache/spgs_bundle}"
VERSION=$(PYTHONPATH="$ROOT" python3 -c "import spgs;print(spgs.__version__)" 2>/dev/null || echo 0.1.0)
STAGE="$ROOT/build/bundle/stage"
OUT="$ROOT/dist/spgs-studio.run"
SPIRULA_BIN="${SPIRULA_BIN_SRC:-$CACHE/spirula_linux/spirula}"
FFMPEG="${FFMPEG_SRC:-$CACHE/ffmpeg_x/bin/ffmpeg}"
FFMPEG_LICENSE="${FFMPEG_LICENSE:-$CACHE/ffmpeg_x/LICENSE.txt}"
UV="${UV_SRC:-$CACHE/uv/uv}"
SPGS="$ROOT/dist/spgs"
IG="$ROOT/third_party/InstantGS"

for f in "$SPIRULA_BIN" "$FFMPEG" "$UV" "$SPGS" "$IG/train.py" \
         "$ROOT/scripts/bundle/spgs-studio" "$ROOT/scripts/bundle/bootstrap.sh"; do
  [ -e "$f" ] || { echo "missing bundle input: $f" >&2; exit 1; }
done

rm -rf "$STAGE"; mkdir -p "$STAGE/InstantGS" "$STAGE/licenses" "$ROOT/dist"
echo "==> staging ($VERSION)"
cp "$SPIRULA_BIN" "$STAGE/spirula"
cp "$SPGS" "$STAGE/spgs"
cp "$FFMPEG" "$STAGE/ffmpeg"
cp "$UV" "$STAGE/uv"
cp "$ROOT/scripts/bundle/spgs-studio" "$STAGE/spgs-studio"
cp "$ROOT/scripts/bundle/bootstrap.sh" "$STAGE/bootstrap.sh"
chmod +x "$STAGE/spirula" "$STAGE/spgs" "$STAGE/ffmpeg" "$STAGE/uv" "$STAGE/spgs-studio" "$STAGE/bootstrap.sh"
echo "$VERSION" > "$STAGE/VERSION"
"$SPGS" --version 2>/dev/null | head -1 | sed 's/^spgs //' > "$STAGE/spgs.version" || echo "$VERSION" > "$STAGE/spgs.version"

# licenses (GPL ffmpeg + GPL spirula + Apache InstantGS + spgs)
cp "$FFMPEG_LICENSE" "$STAGE/licenses/ffmpeg-LICENSE.txt"
for f in LICENSE LICENSE.md COPYING; do
  if [ -f "$IG/$f" ]; then cp "$IG/$f" "$STAGE/licenses/InstantGS-$f"; break; fi
done
cp "$ROOT/LICENSE" "$STAGE/licenses/spgs-LICENSE.txt" 2>/dev/null || true
cp "$ROOT/NOTICE.md" "$STAGE/licenses/NOTICE.md" 2>/dev/null || true
[ -f "$ROOT/third_party/spirula-studio/LICENSE" ] && cp "$ROOT/third_party/spirula-studio/LICENSE" "$STAGE/licenses/spirula-LICENSE.md" || true
curl -sL --max-time 20 "https://raw.githubusercontent.com/harry7557558/spirula-studio/main/LICENSE.md" -o "$STAGE/licenses/spirula-LICENSE.md" 2>/dev/null || true

# spirula version stamp (only if runnable on this host's glibc; else record from the release tag)
if "$STAGE/spirula" --version >/dev/null 2>&1; then
  "$STAGE/spirula" --version 2>/dev/null | head -1 > "$STAGE/spirula.version"
else
  echo "2026.12.15 (3b01378)" > "$STAGE/spirula.version"
fi

# InstantGS source (everything except VCS / build junk; small — ~2 MB)
( cd "$IG" && tar -cf - --exclude=.git --exclude='*.pyc' --exclude=__pycache__ \
    --exclude=build --exclude='*.egg-info' --exclude='.pytest_cache' . ) | tar -xf - -C "$STAGE/InstantGS"

du -sh "$STAGE" "$STAGE"/* | sort -h | tail -12

echo "==> compressing payload → build/bundle/payload.tar.xz (xz -T0 -6) …"
tar -C "$STAGE" -cf - . | xz -T0 -6 > "$ROOT/build/bundle/payload.tar.xz"
ls -lh "$ROOT/build/bundle/payload.tar.xz"

HDR="$ROOT/build/bundle/header.sh"
cat > "$HDR" <<'HDR_EOF'
#!/bin/sh
# spgs-studio — single-file, self-extracting: Spirula GUI + spgs CLI + ffmpeg + InstantGS + uv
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

cat "$HDR" "$ROOT/build/bundle/payload.tar.xz" > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
chmod +x "$OUT"
echo "==> built $OUT"
ls -lh "$OUT"
sha256sum "$OUT" | tee "$OUT.sha256"