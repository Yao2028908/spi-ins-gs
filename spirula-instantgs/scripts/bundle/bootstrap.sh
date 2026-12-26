#!/bin/sh
# bootstrap.sh — provision the private InstantGS *training* runtime WITHOUT conda.
#
# What it does (all inside $RUNTIME, default <bundle-dir>/runtime):
#   1. embedded static `uv` installs a standalone CPython 3.11 + creates a venv
#   2. installs torch==2.8.0+cu129 from the PyTorch wheel mirror (Aliyun by default)
#   3. installs the CUDA 12.9 toolkit bits pip wheels provide (nvcc, cudart, cccl)
#      and composes a CUDA_HOME ($RUNTIME/cuda) for torch's CUDAExtension build
#   4. installs the few apt dev libs the InstantGS viewer extension links
#      (glfw / vulkan / jpeg / deflate / glslang) — skipped if already present
#   5. builds & installs the `instantgs` CUDA extension (nvcc, needs a real GPU machine)
#   6. writes $RUNTIME/.spgs_ready
#
# Usage: bootstrap.sh [--force] [--no-apt] [--status]
# Env overrides: SPGS_STUDIO_RUNTIME, SPGS_PYPI, SPGS_TORCH_INDEX,
#                UV_PYTHON_INSTALL_MIRROR, TORCH_CUDA_ARCH_LIST, MAX_JOBS
set -e

DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
RUNTIME="${SPGS_STUDIO_RUNTIME:-$DIR/runtime}"
UV="$DIR/uv"
IG="$DIR/InstantGS"

FORCE=0; NO_APT=0
for a in "$@"; do
  case "$a" in
    --force) FORCE=1 ;;
    --no-apt) NO_APT=1 ;;
    --status) if [ -f "$RUNTIME/.spgs_ready" ]; then echo "runtime ready: $RUNTIME"; else echo "runtime missing: $RUNTIME"; fi; exit 0 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

log() { echo "[setup] $*" >&2; }
die() { echo "[setup][ERROR] $*" >&2; exit 1; }

[ -x "$DIR/spirula" ] || true
[ -x "$UV" ] || die "embedded uv not found: $UV"
[ -f "$IG/train.py" ] || die "InstantGS source not found: $IG"

if [ -f "$RUNTIME/.spgs_ready" ] && [ "$FORCE" != 1 ]; then
  log "runtime already ready: $RUNTIME (use --force to rebuild)"
  exit 0
fi

# --- network preamble ---------------------------------------------------------
command -v nvidia-smi >/dev/null 2>&1 || log "WARN: nvidia-smi not found — InstantGS needs an NVIDIA GPU (Ampere+ / 驱动≥575). Will still try to compile."
echo "/usr/local/nvidia/lib" >/dev/null 2>&1 || true

# --- mirrors (default: Aliyun, per user preference; override with env) --------
PYPI="${SPGS_PYPI:-https://mirrors.aliyun.com/pypi/simple/}"
TORCH_INDEX="${SPGS_TORCH_INDEX:-https://mirrors.aliyun.com/pytorch-wheels/cu129/}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$DIR/uv-python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$DIR/uv-cache}"
export UV_LINK_MODE=copy

mkdir -p "$RUNTIME"

# --- 1. standalone CPython 3.11 + venv ----------------------------------------
PY="$RUNTIME/bin/python"
if [ "$FORCE" = 1 ] || [ ! -x "$PY" ]; then
  log "installing standalone CPython 3.11 (uv managed)…"
  if ! "$UV" python install 3.11; then
    log "direct download failed; retrying via ghfast mirror…"
    UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR:-https://ghfast.top/https://github.com/astral-sh/python-build-standalone/releases/download}" \
      "$UV" python install 3.11 || log "WARN: managed python download failed; falling back to system python3"
  fi
  if ! "$UV" venv --allow-existing --python 3.11 "$RUNTIME" 2>/dev/null; then
    "$UV" venv --allow-existing --python python3 "$RUNTIME"
  fi
fi
[ -x "$PY" ] || die "python not created at $PY"
export VIRTUAL_ENV="$RUNTIME"
"$PY" --version

log "installing base build tools (setuptools wheel ninja pillow numpy)…"
"$UV" pip install --python "$PY" --index-url "$PYPI" "setuptools>=70" wheel ninja "pillow==12.3.0" numpy

# --- 2. torch 2.8.0 + cu129 ----------------------------------------------------
if [ "$FORCE" = 1 ] || ! "$PY" -c "import torch" >/dev/null 2>&1; then
  log "installing torch==2.8.0 (cu129) from $TORCH_INDEX … (≈1 GB download)"
  "$UV" pip install --python "$PY" --index-strategy unsafe-best-match \
    --index-url "$TORCH_INDEX" --extra-index-url "$PYPI" "torch==2.8.0"
fi
"$PY" -c "import torch;print('[setup] torch', torch.__version__, 'cuda', torch.version.cuda)"

# --- 3. CUDA toolkit bits for nvcc compile (pip wheels, pinned 12.9) -----------
if [ "$FORCE" = 1 ] || [ ! -d "$RUNTIME/cuda/bin" ] || [ ! -x "$RUNTIME/cuda/bin/nvcc" ]; then
  log "installing CUDA 12.9 compile bits (nvcc / runtime headers / cccl)…"
  "$UV" pip install --python "$PY" --index-url "$PYPI" \
    "nvidia-cuda-nvcc-cu12==12.9.*" "nvidia-cuda-runtime-cu12==12.9.*" "nvidia-cuda-cccl-cu12==12.9.*"
  SITE=$("$PY" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
  CUDA="$RUNTIME/cuda"
  rm -rf "$CUDA"; mkdir -p "$CUDA/bin" "$CUDA/include" "$CUDA/lib64" "$CUDA/nvvm"
  [ -d "$SITE/nvidia/cuda_nvcc/bin" ] && cp -a "$SITE"/nvidia/cuda_nvcc/bin/. "$CUDA/bin/"
  [ -d "$SITE/nvidia/cuda_nvcc/nvvm" ] && cp -a "$SITE"/nvidia/cuda_nvcc/nvvm/. "$CUDA/nvvm/"
  for d in "$SITE"/nvidia/*/include; do [ -d "$d" ] && cp -a "$d"/. "$CUDA/include/" 2>/dev/null || true; done
  for d in "$SITE"/nvidia/*/lib "$SITE"/nvidia/*/lib64; do
    [ -d "$d" ] && ln -sf "$d"/*.so* "$CUDA/lib64/" 2>/dev/null || true
  done
  [ -x "$CUDA/bin/nvcc" ] || die "nvcc not found after CUDA wheel install (looked in $CUDA/bin)"
fi
CUDA="$RUNTIME/cuda"
"$CUDA/bin/nvcc" --version | tail -2

# --- 4. apt dev libs the InstantGS viewer extension links ----------------------
if [ "$NO_APT" != 1 ]; then
  missing=""
  if ! { [ -f /usr/include/jpeglib.h ] || [ -f /usr/include/x86_64-linux-gnu/jconfig.h ]; }; then missing="$missing libjpeg-turbo8-dev"; fi
  [ -f /usr/include/libdeflate.h ] || missing="$missing libdeflate-dev"
  [ -f /usr/include/GLFW/glfw3.h ] || missing="$missing libglfw3-dev"
  [ -f /usr/include/vulkan/vulkan.h ] || missing="$missing libvulkan-dev"
  command -v glslang >/dev/null 2>&1 || missing="$missing glslang-tools"
  command -v g++ >/dev/null 2>&1 || missing="$missing build-essential"
  if [ -n "$missing" ] && command -v apt-get >/dev/null 2>&1; then
    log "apt installing build deps:$missing"
    SUDO=""; [ "$(id -u)" != "0" ] && SUDO="sudo"
    $SUDO apt-get update -qq || true
    $SUDO apt-get install -y $missing || die "apt install failed for:$missing — install manually then re-run this script"
  fi
fi
# prefix/lib is where InstantGS setup.py looks for glfw/vulkan/jpeg/deflate/cudart
mkdir -p "$RUNTIME/lib"
for l in libglfw.so libglfw.so.3 libvulkan.so libvulkan.so.1 libjpeg.so libjpeg.so.8 libdeflate.so libdeflate.so.0; do
  p=$(ldconfig -p 2>/dev/null | awk -v L="$l" '$1==L{print $NF; exit}')
  [ -n "$p" ] && ln -sf "$p" "$RUNTIME/lib/$l"
done
[ -e "$RUNTIME/lib/libcudart.so" ] || ln -sf "$CUDA/lib64/libcudart.so.12" "$RUNTIME/lib/libcudart.so" 2>/dev/null || true

# --- 5. build & install the InstantGS CUDA extension ---------------------------
export CUDA_HOME="$CUDA"
export PATH="$CUDA/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  if [ -n "$cap" ]; then TORCH_CUDA_ARCH_LIST="$cap"; else TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0"; fi
  export TORCH_CUDA_ARCH_LIST
fi
log "compiling InstantGS extension (nvcc, TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST, MAX_JOBS=$MAX_JOBS)…"
if [ "$FORCE" = 1 ] || ! "$PY" -c "import instantgs, _instantgs" >/dev/null 2>&1; then
  "$UV" pip install --python "$PY" --no-build-isolation --index-url "$PYPI" "$IG"
fi

# --- 6. verify + mark ready -----------------------------------------------------
"$PY" - <<'PYEOF'
import torch, instantgs, _instantgs  # noqa: F401
print("[setup] instantgs import OK · torch", torch.__version__, "· cuda avail:", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("[setup][WARN] 当前机器 torch.cuda.is_available()=False（无 GPU 或驱动不匹配）；扩展已编译，但训练需 NVIDIA GPU。")
PYEOF
: > "$RUNTIME/.spgs_ready"
log "runtime ready → $RUNTIME"
log "now run:  spgs-studio from-workspace <gui-workspace> -o <out>"