"""Stage runners: ffmpeg frames -> spirula sfm auto -> InstantGS train.py -> ply.

Every stage is a plain subprocess call with an explicit argv that is recorded
in the run manifest, so each one can be replayed by hand without this package.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from .presets import build_train_args
from .util import CommandResult, SpgsError, find_executable, run_command

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".insv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def project_root() -> Path:
    """Where third_party/ lives: the repo root, or next to a frozen `spgs` binary."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = project_root()


# --------------------------------------------------------------------------- #
# tool resolution
# --------------------------------------------------------------------------- #
def _third_party_roots(root: Path) -> List[Path]:
    """Where third_party/ may sit: next to the repo / binary, or one level up.

    The PyInstaller binary lives in ``dist/`` inside the repo, so when frozen
    ``project_root()`` is ``dist/`` and the real checkout is one level up.
    """
    out: List[Path] = []
    for base in (root, root.parent):
        tp = base / "third_party"
        if tp.is_dir() and tp not in out:
            out.append(tp)
    if not out:
        out = [root / "third_party", root.parent / "third_party"]
    return out


def resolve_spirula(explicit: Optional[str] = None, root: Path = PROJECT_ROOT) -> Path:
    candidates: List[Path] = []
    for tp in _third_party_roots(root):
        ss = tp / "spirula-studio"
        candidates += [ss / "build_vulkan" / "spirula", ss / "build_cuda" / "spirula", ss / "build" / "spirula"]
    candidates.append(Path.home() / ".local" / "bin" / "spirula")
    exe = find_executable(explicit, "SPIRULA_BIN", candidates, ["spirula", "spirula-sfm"])
    if exe is None:
        searched = "\n  ".join(str(c) for c in candidates[:3])
        tp = _third_party_roots(root)[0]
        raise SpgsError(
            "spirula executable not found. Looked in:\n  " + searched + "\n"
            "If third_party is missing:  scripts/fetch_upstream.sh\n"
            "Then build the Vulkan tree (SfM is Vulkan-only):\n"
            f"  cd {tp / 'spirula-studio'} && bash build_develop.bash -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF\n"
            "or point to an existing binary with --spirula-bin / $SPIRULA_BIN"
        )
    return exe


def spirula_sfm_prefix(exe: Path) -> List[str]:
    # A copy/symlink named spirula-sfm dispatches straight into the sfm tool.
    if exe.name.startswith("spirula-"):
        return [str(exe)]
    return [str(exe), "sfm"]


def find_third_party_dir(name: str, root: Path = PROJECT_ROOT) -> Path:
    """First existing ``third_party/<name>`` next to the repo/binary or one level up."""
    for tp in _third_party_roots(root):
        cand = tp / name
        if cand.is_dir():
            return cand
    return _third_party_roots(root)[0] / name


def resolve_instantgs_dir(explicit: Optional[str] = None, root: Path = PROJECT_ROOT) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
    else:
        env = os.environ.get("SPGS_INSTANTGS_DIR")
        p = Path(env).expanduser().resolve() if env else find_third_party_dir("InstantGS", root)
    if not (p / "train.py").is_file():
        raise SpgsError(f"{p}: InstantGS checkout not found (train.py missing). "
                        "Run scripts/fetch_upstream.sh or pass --instantgs-dir")
    return p


def resolve_python(explicit: Optional[str] = None) -> str:
    """Interpreter that has InstantGS' environment (torch + CUDA extensions)."""
    if explicit:
        return explicit
    env = os.environ.get("SPGS_INSTANTGS_PYTHON")
    if env:
        return env
    if getattr(sys, "frozen", False):
        # The single-file binary is not a Python interpreter: find a real one.
        for cand in (os.environ.get("SPGS_PYTHON"), "python3", "python"):
            found = shutil.which(cand) if cand in ("python3", "python") else cand
            if found:
                return found
        raise SpgsError(
            "running from the single-file binary and no python interpreter was found: "
            "pass --python /path/to/conda/envs/instantgs/bin/python or set $SPGS_INSTANTGS_PYTHON"
        )
    return sys.executable


# --------------------------------------------------------------------------- #
# 1. frames
# --------------------------------------------------------------------------- #
def _parse_time(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    parts = text.split(":")
    if len(parts) in (2, 3):
        secs = 0.0
        for p in parts:
            secs = secs * 60.0 + float(p)
        return secs
    raise SpgsError(f"cannot parse time {value!r} (use seconds or HH:MM:SS)")


def _laplacian_variance(path: Path) -> float:
    try:
        import cv2  # type: ignore
        import numpy as np
    except Exception:
        return 0.0
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    h, w = img.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def extract_frames(
    video: Path,
    out_dir: Path,
    *,
    fps: float = 2.0,
    max_side: Optional[int] = None,
    pick_sharpest: int = 1,
    start: Optional[str] = None,
    end: Optional[str] = None,
    force: bool = False,
    echo: bool = True,
    log_path: Optional[Path] = None,
) -> dict:
    """Video -> JPEG frames.

    ``pick_sharpest=K>1`` extracts K candidates per target frame and keeps the
    sharpest (Laplacian variance), the cheap equivalent of Spirula GUI's
    FrameSelect.
    """
    video = Path(video)
    out_dir = Path(out_dir)
    if not video.is_file():
        raise SpgsError(f"video not found: {video}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SpgsError("ffmpeg not found on PATH (needed to extract frames from video)")
    if fps <= 0:
        raise SpgsError("--fps must be > 0")
    pick_sharpest = max(1, int(pick_sharpest))

    if out_dir.is_dir() and any(out_dir.glob("frame_*.jpg")) and not force:
        existing = sorted(out_dir.glob("frame_*.jpg"))
        print(f"[frames] reusing {len(existing)} frames in {out_dir} (use --force to re-extract)")
        return {"dir": str(out_dir), "count": len(existing), "reused": True, "seconds": 0.0}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    scale = f",scale='min(iw,{int(max_side)})':-2" if max_side else ""
    vf = f"fps={fps * pick_sharpest:.6f}{scale}"
    base = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    t_start, t_end = _parse_time(start), _parse_time(end)
    if t_start:
        base += ["-ss", f"{t_start:.3f}"]
    if t_end and t_start is not None:
        base += ["-t", f"{max(0.0, t_end - t_start):.3f}"]
    elif t_end is not None:
        base += ["-to", f"{t_end:.3f}"]

    tmp_dir: Optional[Path] = None
    if pick_sharpest == 1:
        cmd = base + ["-i", str(video), "-vf", vf, "-q:v", "2", str(out_dir / "frame_%06d.jpg")]
        run_command(cmd, echo=echo, log_path=log_path)
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="spgs_cand_", dir=str(out_dir.parent)))
        cmd = base + ["-i", str(video), "-vf", vf, "-q:v", "2", str(tmp_dir / "cand_%06d.jpg")]
        run_command(cmd, echo=echo, log_path=log_path)
        cands = sorted(tmp_dir.glob("cand_*.jpg"))
        if not cands:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise SpgsError(f"ffmpeg produced no frames from {video}")
        keep_idx = 1
        for w0 in range(0, len(cands), pick_sharpest):
            window = cands[w0:w0 + pick_sharpest]
            best = max(window, key=_laplacian_variance)
            shutil.move(str(best), str(out_dir / f"frame_{keep_idx:06d}.jpg"))
            keep_idx += 1
        shutil.rmtree(tmp_dir, ignore_errors=True)

    frames = sorted(out_dir.glob("frame_*.jpg"))
    seconds = time.perf_counter() - t0
    if not frames:
        raise SpgsError(f"ffmpeg produced no frames from {video} — is it a valid video?")
    print(f"[frames] {video.name} -> {len(frames)} frames @ {fps:g} fps in {seconds:.2f}s ({out_dir})")
    return {"dir": str(out_dir), "count": len(frames), "fps": fps, "reused": False, "seconds": round(seconds, 3)}


# --------------------------------------------------------------------------- #
# 2. spirula sfm auto
# --------------------------------------------------------------------------- #
def run_sfm(
    spirula_exe: Path,
    images_dir: Path,
    workspace: Path,
    *,
    quality: str = "high",
    camera_model: str = "opencv",
    extra: Sequence[str] = (),
    force: bool = False,
    echo: bool = True,
    log_path: Optional[Path] = None,
) -> dict:
    """Run Spirula's native SfM and return timing + the sparse model location."""
    images_dir = Path(images_dir).resolve()
    workspace = Path(workspace).resolve()
    if not images_dir.is_dir():
        raise SpgsError(f"images dir not found: {images_dir}")
    ws_images = workspace / "images"
    if images_dir != ws_images.resolve() and (workspace / "sparse" / "0" / "images.bin").exists() and not force:
        print(f"[sfm] reusing existing reconstruction {workspace / 'sparse' / '0'} (use --force to re-run)")
        return {"workspace": str(workspace), "sparse": str(workspace / "sparse" / "0"),
                "reused": True, "seconds": 0.0}

    workspace.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_path) if log_path else workspace / "sfm.log"
    cmd = spirula_sfm_prefix(spirula_exe) + [
        "auto", str(images_dir), "-o", str(workspace),
        "--quality", str(quality), "--camera-model", str(camera_model),
    ] + [str(a) for a in extra]
    print(f"[sfm] {' '.join(cmd)}")
    # Exit code 3 = reconstructed but partial (documented in Spirula's SfmRunner).
    res = run_command(cmd, echo=echo, log_path=log_path, accepted_codes=(0, 3))
    partial = res.returncode == 3
    sparse = workspace / "sparse" / "0"
    if not (sparse / "images.bin").exists():
        candidates = sorted((workspace / "sparse").glob("*/images.bin")) if (workspace / "sparse").is_dir() else []
        if not candidates:
            raise SpgsError(f"spirula sfm finished but no sparse model was written under {workspace / 'sparse'}")
        sparse = candidates[0].parent
    n_imgs = None
    try:
        from .colmap_bin import read_images_binary
        n_imgs = len(read_images_binary(sparse / "images.bin"))
    except Exception:
        pass
    print(f"[sfm] {'partial ' if partial else ''}model: {sparse} ({n_imgs} registered views) in {res.seconds:.2f}s")
    return {
        "workspace": str(workspace),
        "sparse": str(sparse),
        "registered_images": n_imgs,
        "partial": partial,
        "reused": False,
        "seconds": round(res.seconds, 3),
        "argv": cmd,
        "log": str(log_path),
    }


# --------------------------------------------------------------------------- #
# 3. InstantGS train.py
# --------------------------------------------------------------------------- #
def find_latest_ply(model_dir: Path) -> Optional[Path]:
    root = Path(model_dir) / "point_cloud"
    if not root.is_dir():
        return None
    cands = [p for p in root.glob("iteration_*/point_cloud.ply") if p.is_file()]
    if not cands:
        return None

    def key(p: Path) -> int:
        try:
            return int(p.parent.name.split("_")[-1])
        except ValueError:
            return -1

    return max(cands, key=key)


def run_train(
    python: str,
    instantgs_dir: Path,
    scene: Path,
    model_dir: Path,
    *,
    preset: str = "fast",
    iterations: Optional[int] = None,
    compact_box_mult: Optional[float] = 0.25,
    lambda_dssim: Optional[float] = 0.65,
    extra: Sequence[str] = (),
    force: bool = False,
    echo: bool = True,
    log_path: Optional[Path] = None,
) -> dict:
    scene = Path(scene).resolve()
    model_dir = Path(model_dir).resolve()
    instantgs_dir = Path(instantgs_dir).resolve()
    if not (scene / "sparse" / "0" / "images.bin").exists() and not (scene / "sparse" / "images.bin").exists():
        raise SpgsError(f"{scene}: not an adapted scene (sparse/0/images.bin missing)")
    if model_dir.exists() and find_latest_ply(model_dir) and not force:
        ply = find_latest_ply(model_dir)
        print(f"[train] reusing existing model {ply} (use --force to retrain)")
        return {"model_dir": str(model_dir), "ply": str(ply), "reused": True, "seconds": 0.0}

    args, final_iters = build_train_args(
        preset, iterations=iterations, compact_box_mult=compact_box_mult,
        lambda_dssim=lambda_dssim, extra=list(extra),
    )
    log_path = Path(log_path) if log_path else model_dir / "train.log"
    model_dir.mkdir(parents=True, exist_ok=True)
    cmd = [python, "train.py", "-s", str(scene), "-m", str(model_dir), "-i", "images"] + args
    print(f"[train] {' '.join(cmd)}")
    res: CommandResult = run_command(cmd, cwd=instantgs_dir, echo=echo, log_path=log_path)
    out = res.stdout

    def grab(pattern: str, cast=float):
        m = re.search(pattern, out)
        return cast(m.group(1)) if m else None

    metrics = {
        "train_time_sec": grab(r"Training time:\s*([0-9.eE+-]+)"),
        "structure_tensor_time_sec": grab(r"Structure tensor time:\s*([0-9.eE+-]+)"),
        "gaussian_number": grab(r"Gaussian number:\s*(\d+)", int),
    }
    ply = model_dir / "point_cloud" / f"iteration_{final_iters}" / "point_cloud.ply"
    if not ply.is_file():
        ply = find_latest_ply(model_dir)
    if ply is None or not ply.is_file():
        raise SpgsError(f"InstantGS finished but no point_cloud.ply under {model_dir / 'point_cloud'}")
    t = metrics["train_time_sec"]
    print(f"[train] done in {res.seconds:.2f}s wall"
          + (f" (trainer reports {t:.3f}s, {metrics['gaussian_number']} gaussians)" if t is not None else "")
          + f" -> {ply}")
    return {
        "model_dir": str(model_dir),
        "ply": str(ply),
        "reused": False,
        "preset": preset,
        "iterations": final_iters,
        "wall_seconds": round(res.seconds, 3),
        **metrics,
        "argv": cmd,
        "log": str(log_path),
    }


# --------------------------------------------------------------------------- #
# 4. export
# --------------------------------------------------------------------------- #
def export_ply(model_dir: Path, out_path: Path, *, iteration: Optional[int] = None, force: bool = False) -> Path:
    model_dir = Path(model_dir).resolve()
    out_path = Path(out_path).resolve()
    if iteration is not None:
        ply = model_dir / "point_cloud" / f"iteration_{int(iteration)}" / "point_cloud.ply"
        if not ply.is_file():
            raise SpgsError(f"{ply} not found")
    else:
        ply = find_latest_ply(model_dir)
        if ply is None:
            raise SpgsError(f"{model_dir}: no trained point_cloud.ply found (run `spgs train` first)")
    if out_path.exists() and not force:
        raise SpgsError(f"{out_path} exists; pass --force to overwrite")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ply, out_path)
    print(f"[export] {ply} -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path