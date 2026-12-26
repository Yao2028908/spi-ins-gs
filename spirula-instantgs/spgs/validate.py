"""Static validation of an InstantGS scene (no torch needed).

Mirrors the constraints of InstantGS' reader —
``scene/dataset_readers.py::read_colmap_scene_info`` +
``utils/colmap.py`` — so a broken scene fails here in milliseconds instead of
after CUDA has initialised:

  * sparse dir = ``scene/sparse/0`` if it holds images.bin, else ``scene/sparse``
  * cameras: only PINHOLE / SIMPLE_PINHOLE, positive focal lengths
  * image names: flat (no '/' or '\\'), unique stems
  * ``scene/<images arg>/<name>`` exists and matches the camera's W x H
  * points3D.bin parses completely and is non-empty
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from PIL import Image

from .colmap_bin import INSTANTGS_MODELS, read_cameras_binary, read_images_binary, read_points3d_binary


@dataclass
class ValidationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def sparse_dir_for(scene: Path) -> Path:
    scene = Path(scene)
    if (scene / "sparse" / "0" / "images.bin").exists():
        return scene / "sparse" / "0"
    return scene / "sparse"


def validate_scene(scene: Path, images: str = "images", *, require_images: bool = True,
                   instantgs_dir: Optional[Path] = None) -> ValidationResult:
    scene = Path(scene)
    errors: List[str] = []
    warnings: List[str] = []
    info: dict = {}

    sparse = sparse_dir_for(scene)
    if not (sparse / "images.bin").exists():
        return ValidationResult(False, [f"{scene}: sparse/0/images.bin not found (looked in {sparse})"], [], {})
    if not (sparse / "cameras.bin").exists():
        return ValidationResult(False, [f"{sparse}: cameras.bin missing"], [], {})

    # ---- cameras ----------------------------------------------------------
    try:
        cameras = read_cameras_binary(sparse / "cameras.bin")
    except Exception as exc:  # noqa: BLE001
        return ValidationResult(False, [f"cameras.bin: {exc}"], [], {})
    for cid, cam in cameras.items():
        if cam.model not in INSTANTGS_MODELS:
            errors.append(
                f"camera {cid}: model {cam.model} is not accepted by InstantGS "
                "(only PINHOLE / SIMPLE_PINHOLE); run `spgs adapt` first"
            )
        if cam.width < 2 or cam.height < 2:
            errors.append(f"camera {cid}: degenerate size {cam.width}x{cam.height}")
        fx, fy = (cam.params[0], cam.params[0]) if cam.model == "SIMPLE_PINHOLE" else \
            ((cam.params[0], cam.params[1]) if cam.model == "PINHOLE" else (0.0, 0.0))
        if cam.model in INSTANTGS_MODELS and not (fx > 0 and fy > 0):
            errors.append(f"camera {cid}: non-positive focal length ({fx}, {fy})")

    # ---- images -----------------------------------------------------------
    try:
        images_map = read_images_binary(sparse / "images.bin")
    except Exception as exc:  # noqa: BLE001
        return ValidationResult(False, [f"images.bin: {exc}"], [], {"cameras": len(cameras)})
    if len(images_map) < 2:
        errors.append(f"only {len(images_map)} registered image(s); InstantGS needs at least 2 views")

    seen_stems = {}
    images_root = scene / images
    missing_files, dim_mismatch = [], []
    for img_id, rec in sorted(images_map.items()):
        if "/" in rec.name or "\\" in rec.name:
            errors.append(f"image {img_id}: name {rec.name!r} contains a folder separator "
                          "(InstantGS check_flat_image_name rejects it)")
        stem = os.path.splitext(rec.name)[0]
        if stem in seen_stems:
            errors.append(f"image {img_id}: duplicate stem {stem!r} (also used by image {seen_stems[stem]})")
        seen_stems[stem] = img_id
        if rec.camera_id not in cameras:
            errors.append(f"image {img_id}: camera_id {rec.camera_id} not in cameras.bin")
            continue
        cam = cameras[rec.camera_id]
        path = images_root / rec.name
        if not path.is_file():
            missing_files.append(str(path))
            continue
        if require_images:
            try:
                with Image.open(path) as im:
                    w, h = im.size
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{path}: cannot open image ({exc})")
                continue
            if (w, h) != (cam.width, cam.height):
                dim_mismatch.append(f"{rec.name}: file {w}x{h} vs camera {cam.width}x{cam.height}")
    if missing_files:
        preview = "; ".join(missing_files[:5])
        errors.append(f"{len(missing_files)} image file(s) missing under {images_root}: {preview}")
    if dim_mismatch:
        preview = "; ".join(dim_mismatch[:5])
        errors.append(f"{len(dim_mismatch)} image(s) disagree with their camera size: {preview}")

    # ---- points -----------------------------------------------------------
    n_points = 0
    if not (sparse / "points3D.bin").exists():
        errors.append(f"{sparse}: points3D.bin missing")
    else:
        try:
            pts = read_points3d_binary(sparse / "points3D.bin")
            n_points = int(len(pts.ids))
            if n_points == 0:
                errors.append("points3D.bin is empty; InstantGS needs an initial point cloud")
            elif not (pts.xyz == pts.xyz).all():  # NaN check
                errors.append("points3D.bin contains NaN coordinates")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"points3D.bin: {exc}")

    # ---- optional: run InstantGS' own readers -----------------------------
    upstream_checked = False
    if instantgs_dir:
        colmap_py = Path(instantgs_dir) / "utils" / "colmap.py"
        if colmap_py.is_file():
            try:
                spec = importlib.util.spec_from_file_location("_instantgs_colmap", colmap_py)
                mod = importlib.util.module_from_spec(spec)
                assert spec.loader is not None
                spec.loader.exec_module(mod)
                if mod.sparse_directory(str(scene)) != str(sparse):
                    errors.append("InstantGS sparse_directory() resolves to a different folder than checked")
                up_cam = mod.read_intrinsics_binary(str(sparse / "cameras.bin"))
                up_img = mod.read_extrinsics_binary(str(sparse / "images.bin"))
                mod.read_points3d_binary(str(sparse / "points3D.bin"))
                upstream_checked = True
                info["instantgs_readers"] = {"cameras": len(up_cam), "images": len(up_img)}
            except Exception as exc:  # noqa: BLE001
                errors.append(f"InstantGS readers rejected the scene: {exc}")

    # ---- eval split sanity (InstantGS: sorted names, rows[::8] -> test) ---
    if len(images_map) >= 2 and len(images_map) < 16:
        warnings.append(f"{len(images_map)} views: with --eval only {len(images_map) // 8} would be held out")

    info.update({
        "scene": str(scene),
        "sparse": str(sparse),
        "images": len(images_map),
        "cameras": len(cameras),
        "points": n_points,
        "camera_models": sorted({c.model for c in cameras.values()}),
        "upstream_checked": upstream_checked,
    })
    return ValidationResult(not errors, errors, warnings, info)