"""The missing middle: turn a Spirula SfM workspace into an InstantGS-ready scene.

What Spirula writes vs what InstantGS reads
-------------------------------------------
Spirula  ``spirula sfm auto frames/ -o ws/``:
    ws/sparse/0/{cameras,images,points3D}.bin
    * camera model defaults to OPENCV (distortion)   -> InstantGS rejects it
    * image names may carry sub-folders (cam0/...)   -> InstantGS rejects names with '/'
    * images live wherever the frames were           -> InstantGS wants <scene>/images

InstantGS  ``train.py -s scene -i images``:
    scene/sparse/0/{cameras,images,points3D}.bin
    * cameras must be PINHOLE / SIMPLE_PINHOLE       (utils/colmap.py)
    * image names must be flat and stems unique      (check_flat_image_name)
    * <scene>/<images>/<name> must exist with the camera's width x height
    * points3D.ply is derived from points3D.bin on first load

This module bridges the gap: it resolves every registered image, rectifies
distorted lenses onto a fitted PINHOLE camera (or hard-links the original when
the lens is already pinhole and no resize was asked for), flattens names, and
writes a self-contained scene directory plus ``adapt_report.json``.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .camera import PinholePlan, plan_pinhole
from .colmap_bin import (Camera, ImageRecord, Points3D, read_model, write_model)
from .undistort import rectify_file
from .util import SpgsError, write_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
KEEP_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
FLAT_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


# --------------------------------------------------------------------------- #
# locating the model
# --------------------------------------------------------------------------- #
def find_sparse_model_dir(workspace: Path) -> Path:
    """Spirula workspace / GUI dataset -> the sparse model directory to adapt.

    Covers both layouts Spirula itself reads (docs/datasets.md): COLMAP under
    ``sparse/`` or ``colmap/sparse/`` (numbered sub-dirs ranked by registered
    image count), ``sparse/0`` first.
    """
    workspace = Path(workspace)
    candidates: List[Path] = []
    for rel in (("sparse", "0"), ("sparse",), (), ("colmap", "sparse", "0"), ("colmap", "sparse"), ("colmap",)):
        d = workspace.joinpath(*rel) if rel else workspace
        if (d / "images.bin").exists() and d not in candidates:
            candidates.append(d)
    for sparse_root in (workspace / "sparse", workspace / "colmap" / "sparse"):
        if sparse_root.is_dir():
            for sub in sorted(sparse_root.iterdir()):
                if sub.is_dir() and (sub / "images.bin").exists() and sub not in candidates:
                    candidates.append(sub)
    if not candidates:
        raise SpgsError(
            f"{workspace}: no COLMAP sparse model found (looked for sparse/0/images.bin, "
            "colmap/sparse/0/images.bin). Make one first: Spirula GUI SfM (`spgs-studio gui`) "
            "or `spgs sfm <images_dir> -o <workspace>`."
        )
    if len(candidates) == 1:
        return candidates[0]
    # Several partial models: take the one with the most registered images.
    from .colmap_bin import read_images_binary
    return max(candidates, key=lambda d: len(read_images_binary(d / "images.bin")))


# --------------------------------------------------------------------------- #
# resolving image files
# --------------------------------------------------------------------------- #
class ImageResolver:
    def __init__(self, roots: Sequence[Path]):
        self.roots = [Path(r).resolve() for r in roots]
        self.by_rel: Dict[str, Path] = {}
        self.by_rel_ci: Dict[str, Path] = {}
        self.by_stem: Dict[str, List[Path]] = {}
        self.by_base: Dict[str, List[Path]] = {}
        self.by_base_stem: Dict[str, List[Path]] = {}
        for root in self.roots:
            if not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in ("masks", "sparse", "__pycache__"))
                for fn in sorted(filenames):
                    if Path(fn).suffix.lower() not in IMAGE_EXTS:
                        continue
                    p = Path(dirpath) / fn
                    rel = p.relative_to(root).as_posix()
                    self.by_rel.setdefault(rel, p)
                    self.by_rel_ci.setdefault(rel.lower(), p)
                    self.by_stem.setdefault(os.path.splitext(rel)[0], []).append(p)
                    self.by_base.setdefault(fn, []).append(p)
                    self.by_base_stem.setdefault(os.path.splitext(fn)[0], []).append(p)

    def resolve(self, name: str) -> Optional[Path]:
        clean = name.replace("\\", "/").lstrip("./")
        for root in self.roots:
            cand = root / clean
            if cand.is_file():
                return cand
        if clean in self.by_rel:
            return self.by_rel[clean]
        base = os.path.basename(clean)
        for root in self.roots:
            cand = root / base
            if cand.is_file():
                return cand
        stem = os.path.splitext(clean)[0]
        if stem in self.by_stem and len(self.by_stem[stem]) == 1:
            return self.by_stem[stem][0]
        if base in self.by_base and len(self.by_base[base]) == 1:
            return self.by_base[base][0]
        bstem = os.path.splitext(base)[0]
        cands = self.by_base_stem.get(bstem, [])
        if len(cands) == 1:
            return cands[0]
        if stem.lower() in {k.lower() for k in self.by_stem}:
            for k, v in self.by_stem.items():
                if k.lower() == stem.lower() and len(v) == 1:
                    return v[0]
        return None

    def describe(self) -> dict:
        return {
            "roots": [str(r) for r in self.roots],
            "indexed_images": len(self.by_base),
        }


def flat_name(name: str, image_id: int, used: set) -> str:
    """Flatten ``cam0/0001.jpg`` -> ``cam0_0001.jpg``; guarantee unique stems."""
    p = Path(name.replace("\\", "/"))
    stem, ext = p.stem, p.suffix.lower()
    if ext not in KEEP_EXTS:
        ext = ".png"
    clean = FLAT_NAME_RE.sub("_", stem).strip("_") or "image"
    cand = clean
    if cand in used:
        cand = f"{clean}_{image_id}"
        n = 2
        while cand in used:
            cand = f"{clean}_{image_id}_{n}"
            n += 1
    used.add(cand)
    lead = name.replace("\\", "/")
    if "/" in lead:
        folder = FLAT_NAME_RE.sub("_", str(p.parent)).strip("_")
        if folder and folder != ".":
            prefixed = f"{folder}_{clean}"
            if prefixed not in used:
                used.discard(cand)
                used.add(prefixed)
                return prefixed + ext
    return cand + ext


# --------------------------------------------------------------------------- #
# adapt
# --------------------------------------------------------------------------- #
@dataclass
class AdaptReport:
    sparse_dir: str
    scene_dir: str
    num_images: int
    num_points: int
    cameras: List[dict] = field(default_factory=list)
    link_mode: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)


def adapt_scene(
    sparse_dir: Path,
    images_roots: Sequence[Path],
    out_scene: Path,
    *,
    max_side: Optional[int] = None,
    jpeg_quality: int = 95,
    border: str = "replicate",
    margin: float = 0.01,
    force: bool = False,
    keep_observations: bool = False,
    log=print,
) -> AdaptReport:
    started = time.perf_counter()
    sparse_dir = Path(sparse_dir)
    out_scene = Path(out_scene)
    report_path = out_scene / "adapt_report.json"

    if report_path.exists() and not force:
        import json
        prev = json.loads(report_path.read_text())
        log(f"[adapt] reusing existing scene {out_scene} (use --force to rebuild)")
        return AdaptReport(**{k: prev[k] for k in AdaptReport.__dataclass_fields__ if k in prev})

    model = read_model(sparse_dir)
    if not model.images:
        raise SpgsError(f"{sparse_dir}: images.bin holds no registered images")
    if model.points is None or len(model.points.ids) == 0:
        raise SpgsError(f"{sparse_dir}: points3D.bin is missing or empty — SfM produced no sparse points")

    resolver = ImageResolver(list(images_roots) + [sparse_dir.parent, sparse_dir.parent.parent])
    warnings: List[str] = []

    # --- 1. resolve every registered image ---------------------------------
    resolved: List[Tuple[ImageRecord, Path]] = []
    missing: List[str] = []
    for img_id in sorted(model.images):
        rec = model.images[img_id]
        p = resolver.resolve(rec.name)
        if p is None:
            missing.append(rec.name)
        else:
            resolved.append((rec, p))
    if missing:
        sample = "\n  ".join(missing[:10])
        raise SpgsError(
            f"{len(missing)} of {len(model.images)} registered images could not be found "
            f"(searched {', '.join(resolver.describe()['roots'])}):\n  {sample}\n"
            "Pass the frames directory with --images, or re-run SfM with the right images dir."
        )

    # --- 2. plan a PINHOLE camera per source camera ------------------------
    used_cam_ids = sorted({rec.camera_id for rec, _ in resolved})
    plans: Dict[int, PinholePlan] = {}
    dst_cameras: Dict[int, Camera] = {}
    cam_reports: List[dict] = []
    for cid in used_cam_ids:
        if cid not in model.cameras:
            raise SpgsError(f"images.bin references camera id {cid} that cameras.bin does not define")
        src_cam = model.cameras[cid]
        try:
            plan = plan_pinhole(src_cam, max_side=max_side, margin=margin)
        except ValueError as exc:
            raise SpgsError(str(exc)) from exc
        plans[cid] = plan
        dst_cameras[cid] = plan.camera
        if plan.valid_fraction < 0.70:
            warnings.append(
                f"camera {cid} ({src_cam.model}): only {plan.valid_fraction * 100:.0f}% of the rectified "
                "frame lands inside the source image; the distortion fit may be poor"
            )
        cam_reports.append({
            "camera_id": cid,
            "source_model": src_cam.model,
            "source_size": [src_cam.width, src_cam.height],
            "source_params": [round(float(v), 8) for v in src_cam.params],
            "dst_model": "PINHOLE",
            "dst_size": [plan.camera.width, plan.camera.height],
            "dst_params": [round(float(v), 6) for v in plan.camera.params],
            "identity": plan.identity,
            "valid_fraction": round(plan.valid_fraction, 4),
            "note": plan.note,
        })
        log(f"[adapt] camera {cid}: {src_cam.model} {src_cam.width}x{src_cam.height} -> "
            f"PINHOLE {plan.camera.width}x{plan.camera.height} f={plan.camera.params[0]:.1f} "
            f"({'link original' if plan.identity else plan.note}, valid={plan.valid_fraction:.2f})")

    # --- 3. write scene: images/ + sparse/0 --------------------------------
    if out_scene.exists():
        if not force and any(out_scene.iterdir()):
            raise SpgsError(f"{out_scene} exists and is not empty; pass --force to rebuild it")
        if (out_scene / "images").exists():
            shutil.rmtree(out_scene / "images")
        if (out_scene / "sparse").exists():
            shutil.rmtree(out_scene / "sparse")
    img_out = out_scene / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    used_names: set = set()
    dst_images: Dict[int, ImageRecord] = {}
    link_mode = {"linked": 0, "rectified": 0}
    for rec, src_path in resolved:
        new_name = flat_name(rec.name, rec.id, used_names)
        dst_path = img_out / new_name
        plan = plans[rec.camera_id]
        if plan.identity:
            try:
                os.link(src_path, dst_path)
                link_mode["linked"] += 1
            except OSError:
                shutil.copy2(src_path, dst_path)
                link_mode["linked"] += 1
        else:
            rectify_file(src_path, dst_path, model.cameras[rec.camera_id], plan.camera,
                         border=border, jpeg_quality=jpeg_quality)
            link_mode["rectified"] += 1
        dst_images[rec.id] = ImageRecord(
            id=rec.id, qvec=rec.qvec, tvec=rec.tvec, camera_id=rec.camera_id, name=new_name,
        )

    write_model(out_scene / "sparse" / "0", dst_cameras, dst_images, model.points,
                keep_observations=keep_observations)

    report = AdaptReport(
        sparse_dir=str(sparse_dir),
        scene_dir=str(out_scene),
        num_images=len(dst_images),
        num_points=int(len(model.points.ids)),
        cameras=cam_reports,
        link_mode=link_mode,
        seconds=round(time.perf_counter() - started, 3),
        warnings=warnings,
    )
    write_json(report_path, report.__dict__)
    log(f"[adapt] {len(dst_images)} images ({link_mode['linked']} linked, {link_mode['rectified']} rectified), "
        f"{report.num_points} points -> {out_scene} in {report.seconds:.2f}s")
    for w in warnings:
        log(f"[adapt] WARNING: {w}")
    return report