"""Native InstantGS trainer bridge (instantgs-native: C++17 / CUDA, no PyTorch).

``spgs`` historically drove InstantGS through ``InstantGS/train.py`` with a
conda env (torch + CUDA extensions).  The native trainer replaces that stage
with a single self-contained binary (``igs-native`` / ``igs-native.exe``) that
implements the same training schedule (``--algo upstream``, InstantGS e2a14b9:
upstream loss / SH & resolution schedule / long-axis split / opacity reset /
structure-tensor densification / probe / optimizer prune), but is torch-free.

The contract with the rest of spgs is kept identical: the model directory
layout is the InstantGS one (``<model>/point_cloud/iteration_<N>/point_cloud.ply``
plus ``train.log``), and the returned metrics dict carries the same keys
(``train_time_sec``, ``gaussian_number``, ...) so manifests keep their shape.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .presets import PRESETS
from .stages import PROJECT_ROOT, find_latest_ply
from .util import CommandResult, SpgsError, find_executable, run_command

NATIVE_EXE = "igs-native.exe" if os.name == "nt" else "igs-native"


def resolve_igs_native(explicit: Optional[str] = None, root: Path = PROJECT_ROOT) -> Optional[Path]:
    """Locate the native trainer: --igs-native > $SPGS_IGS_NATIVE > next to spgs > third_party > PATH."""
    root = Path(root)
    candidates: List[Path] = []
    for base in (root, root.parent, root / "bin", root.parent / "bin"):
        candidates.append(base / NATIVE_EXE)
    candidates.append(root / "third_party" / "instantgs-native" / "bin" / NATIVE_EXE)
    return find_executable(explicit, "SPGS_IGS_NATIVE", candidates, [NATIVE_EXE, "igs-native-cuda"])


def igs_native_version(exe: Path) -> Optional[str]:
    """`igs-native --version` → e.g. 'igs-native 0.5.0 (torch-free; ...)' (first line) or None."""
    try:
        import subprocess

        out = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=20)
    except Exception:  # noqa: BLE001
        return None
    if out.returncode != 0:
        return None
    text = (out.stdout or out.stderr or "").strip()
    return text.splitlines()[0] if text else None


def _native_plan(preset: str, iterations: Optional[int]) -> tuple[int, List[str], List[str]]:
    """(iterations, extra native argv, notes) for a spgs preset.

    The native trainer always runs the InstantGS-aligned schedule
    (``--algo upstream``); the ``quality`` preset only carries upstream-CLI
    tuning flags (--batch_sizes / --lambda_opacity_entropy / ...) that have no
    native equivalent, so it maps to its iteration count with a note.
    """
    if preset not in PRESETS:
        raise SpgsError(f"unknown preset {preset!r} (choose from {', '.join(PRESETS)})")
    spec = PRESETS[preset]
    iters = int(iterations) if iterations is not None else int(spec["iterations"] or 1000)
    notes: List[str] = []
    if preset == "quality":
        notes.append("preset 'quality': the native trainer uses the InstantGS default schedule; only its "
                     "iteration count (1600) is applied (quality_args tuning flags are upstream-only)")
    return iters, [], notes


def run_train_native(
    igs_bin: Path,
    scene: Path,
    model_dir: Path,
    *,
    preset: str = "fast",
    iterations: Optional[int] = None,
    algo: str = "upstream",
    extra: Sequence[str] = (),
    force: bool = False,
    echo: bool = True,
    log_path: Optional[Path] = None,
) -> dict:
    """Train with the native InstantGS trainer; output layout = InstantGS' ``model/`` tree."""
    scene = Path(scene).resolve()
    model_dir = Path(model_dir).resolve()
    igs_bin = Path(igs_bin)
    if not (scene / "sparse" / "0" / "images.bin").exists() and not (scene / "sparse" / "images.bin").exists():
        raise SpgsError(f"{scene}: not an adapted scene (sparse/0/images.bin missing)")
    if model_dir.exists() and find_latest_ply(model_dir) and not force:
        ply = find_latest_ply(model_dir)
        print(f"[train] reusing existing model {ply} (use --force to retrain)")
        return {"model_dir": str(model_dir), "ply": str(ply), "reused": True, "seconds": 0.0}

    iters, _, notes = _native_plan(preset, iterations)
    for n in notes:
        print(f"[train] note: {n}")
    log_path = Path(log_path) if log_path else model_dir / "train.log"
    model_dir.mkdir(parents=True, exist_ok=True)
    # InstantGS writes <model>/point_cloud/iteration_<N>/point_cloud.ply; put the native run there too so
    # `spgs export`, `find_latest_ply` and any downstream tooling see the familiar layout.
    out_dir = model_dir / "point_cloud" / f"iteration_{iters}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd: List[str] = [
        str(igs_bin), "train",
        "--data", str(scene),
        "--output", str(out_dir),
        "--algo", str(algo),
        "--iterations", str(iters),
        "--threads", "0",            # auto = hardware_concurrency
        "--log-every", "50",
    ] + [str(a) for a in extra]
    print(f"[train] {' '.join(cmd)}")
    res: CommandResult = run_command(cmd, echo=echo, log_path=log_path)
    if not res.ok:
        tail = "\n".join((res.stdout or "").strip().splitlines()[-8:])
        raise SpgsError(f"igs-native train failed (exit {res.returncode}); log: {log_path}\n{tail}")

    result_path = out_dir / "result.json"
    meta: dict = {}
    if result_path.is_file():
        try:
            meta = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
    ply = out_dir / "point_cloud.ply"
    if not ply.is_file():
        ply = find_latest_ply(model_dir)
    if ply is None or not ply.is_file():
        raise SpgsError(f"igs-native finished but no point_cloud.ply under {out_dir}")
    metrics = {
        "trainer": "igs-native",
        "train_time_sec": meta.get("seconds"),
        "structure_tensor_time_sec": None,
        "gaussian_number": meta.get("gaussians"),
        "gaussians_initial": meta.get("gaussians_initial"),
        "first_loss": meta.get("first_loss"),
        "last_loss": meta.get("last_loss"),
        "backend": meta.get("backend"),
        "algo": meta.get("algo", algo),
        "native_version": meta.get("version"),
        "native_result": meta,
    }
    t = metrics["train_time_sec"]
    print(f"[train] done in {res.seconds:.2f}s wall"
          + (f" (trainer reports {t:.3f}s, {metrics['gaussian_number']} gaussians)" if t is not None else "")
          + f" -> {ply}")
    return {
        "model_dir": str(model_dir),
        "ply": str(ply),
        "reused": False,
        "preset": preset,
        "iterations": iters,
        "wall_seconds": round(res.seconds, 3),
        **metrics,
        "argv": cmd,
        "log": str(log_path),
    }


def run_eval_native(
    igs_bin: Path,
    ply: Path,
    scene: Path,
    *,
    threads: int = 0,
    max_images: Optional[int] = None,
    save_dir: Optional[Path] = None,
    backend: Optional[str] = None,
    echo: bool = True,
    log_path: Optional[Path] = None,
) -> CommandResult:
    """`igs-native eval`: per-camera PSNR / SSIM / L1 (+ optional PPM renders)."""
    cmd: List[str] = [str(igs_bin), "eval", "--ply", str(ply), "--data", str(scene), "--threads", str(threads)]
    if max_images is not None:
        cmd += ["--max-images", str(max_images)]
    if save_dir is not None:
        cmd += ["--save", str(save_dir)]
    if backend:
        cmd += ["--backend", backend]
    print(f"[render] {' '.join(cmd)}")
    res = run_command(cmd, echo=echo, log_path=log_path)
    if not res.ok:
        tail = "\n".join((res.stdout or "").strip().splitlines()[-8:])
        raise SpgsError(f"igs-native eval failed (exit {res.returncode})\n{tail}")
    return res