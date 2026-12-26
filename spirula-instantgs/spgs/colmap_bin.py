"""COLMAP sparse model I/O (binary + text read, binary write).

This is the interchange format both sides speak:
  * Spirula's SfM writes  ``sparse/<k>/{cameras,images,points3D}.bin``
  * InstantGS reads       ``<scene>/sparse/0/{cameras,images,points3D}.bin``

Only the parts COLMAP and both tools agree on are implemented here; nothing
from either upstream is copied, the layout follows COLMAP's documented binary
format (``colmap/src/colmap/scene/database`` / ``scripts/python/read_write_model.py``).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# COLMAP model ids -> (name, number of params)
CAMERA_MODELS: Dict[int, Tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    17: ("EQUIRECTANGULAR", 2),
}
NAME_TO_MODEL_ID = {name: mid for mid, (name, _) in CAMERA_MODELS.items()}

# Camera models InstantGS accepts without any conversion.
INSTANTGS_MODELS = {"SIMPLE_PINHOLE", "PINHOLE"}


class ColmapFormatError(ValueError):
    pass


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    @property
    def model_id(self) -> int:
        return NAME_TO_MODEL_ID[self.model]

    def copy(self) -> "Camera":
        return Camera(self.id, self.model, self.width, self.height, np.array(self.params, dtype=np.float64))


@dataclass
class ImageRecord:
    id: int
    qvec: Tuple[float, float, float, float]  # COLMAP order: w, x, y, z (world -> camera)
    tvec: Tuple[float, float, float]
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    point3D_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))


@dataclass
class Points3D:
    """Only the fields InstantGS reads (xyz, rgb) plus the COLMAP error field."""
    ids: np.ndarray  # (N,) uint64
    xyz: np.ndarray  # (N, 3) float64
    rgb: np.ndarray  # (N, 3) uint8
    error: np.ndarray  # (N,) float64
    tracks: Optional[List[Tuple[int, int]]] = None  # flattened (image_id, point2D_idx), optional


# --------------------------------------------------------------------------- #
# cameras.bin
# --------------------------------------------------------------------------- #
_CAMERA_HEAD = struct.Struct("<iiQQ")


def read_cameras_binary(path: Path) -> Dict[int, Camera]:
    data = Path(path).read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    offset = 8
    cameras: Dict[int, Camera] = {}
    for _ in range(count):
        cam_id, model_id, width, height = _CAMERA_HEAD.unpack_from(data, offset)
        offset += _CAMERA_HEAD.size
        if model_id not in CAMERA_MODELS:
            raise ColmapFormatError(f"{path}: unknown COLMAP camera model id {model_id}")
        name, n = CAMERA_MODELS[model_id]
        params = np.array(struct.unpack_from(f"<{n}d", data, offset), dtype=np.float64)
        offset += 8 * n
        cameras[cam_id] = Camera(cam_id, name, int(width), int(height), params)
    return cameras


def write_cameras_binary(path: Path, cameras: Dict[int, Camera]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(cameras)))
        for cam in cameras.values():
            model_id, (_, n) = cam.model_id, CAMERA_MODELS[cam.model_id]
            params = np.asarray(cam.params, dtype=np.float64).ravel()
            if params.size != n:
                raise ColmapFormatError(
                    f"camera {cam.id} ({cam.model}) expects {n} params, got {params.size}"
                )
            fh.write(_CAMERA_HEAD.pack(int(cam.id), model_id, int(cam.width), int(cam.height)))
            fh.write(struct.pack(f"<{n}d", *params.tolist()))


# --------------------------------------------------------------------------- #
# images.bin
# --------------------------------------------------------------------------- #
_IMAGE_HEAD = struct.Struct("<I7dI")
_POINT2D = struct.Struct("<ddq")


def read_images_binary(path: Path) -> Dict[int, ImageRecord]:
    data = Path(path).read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    offset = 8
    images: Dict[int, ImageRecord] = {}
    for _ in range(count):
        img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = _IMAGE_HEAD.unpack_from(data, offset)
        offset += _IMAGE_HEAD.size
        end = data.index(b"\x00", offset)
        name = data[offset:end].decode("utf-8")
        offset = end + 1
        (n2d,) = struct.unpack_from("<Q", data, offset)
        offset += 8
        xys = np.zeros((n2d, 2), dtype=np.float64)
        ids = np.full((n2d,), -1, dtype=np.int64)
        for k in range(n2d):
            x, y, pid = _POINT2D.unpack_from(data, offset)
            offset += _POINT2D.size
            xys[k] = (x, y)
            ids[k] = pid
        images[img_id] = ImageRecord(int(img_id), (qw, qx, qy, qz), (tx, ty, tz), int(cam_id), name, xys, ids)
    return images


def write_images_binary(path: Path, images: Dict[int, ImageRecord], *, keep_points2d: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(images)))
        for img in images.values():
            qw, qx, qy, qz = img.qvec
            tx, ty, tz = img.tvec
            fh.write(_IMAGE_HEAD.pack(int(img.id), qw, qx, qy, qz, tx, ty, tz, int(img.camera_id)))
            fh.write(img.name.encode("utf-8") + b"\x00")
            if keep_points2d and img.xys is not None and len(img.xys):
                fh.write(struct.pack("<Q", len(img.xys)))
                for (x, y), pid in zip(img.xys.tolist(), img.point3D_ids.tolist()):
                    fh.write(_POINT2D.pack(float(x), float(y), int(pid)))
            else:
                fh.write(struct.pack("<Q", 0))


# --------------------------------------------------------------------------- #
# points3D.bin
# --------------------------------------------------------------------------- #
_POINT3D_HEAD = struct.Struct("<Q3d3BdQ")
_TRACK_ELEM = struct.Struct("<II")


def read_points3d_binary(path: Path) -> Points3D:
    """Fast parse that keeps all points and their tracks (tracks: flattened)."""
    path = Path(path)
    data = path.read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    ids = np.empty((count,), dtype=np.uint64)
    xyz = np.empty((count, 3), dtype=np.float64)
    rgb = np.empty((count, 3), dtype=np.uint8)
    error = np.empty((count,), dtype=np.float64)
    tracks: List[Tuple[int, int]] = []
    offset = 8
    for k in range(count):
        pid, x, y, z, r, g, b, err, tlen = _POINT3D_HEAD.unpack_from(data, offset)
        offset += _POINT3D_HEAD.size
        ids[k] = pid
        xyz[k] = (x, y, z)
        rgb[k] = (r, g, b)
        error[k] = err
        for _ in range(tlen):
            img_id, idx = _TRACK_ELEM.unpack_from(data, offset)
            offset += _TRACK_ELEM.size
            tracks.append((img_id, idx))
    return Points3D(ids, xyz, rgb, error, tracks)


def write_points3d_binary(path: Path, pts: Points3D, *, keep_tracks: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(pts.ids)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", count))
        if count:
            for i in range(count):
                r, g, b = (int(v) for v in pts.rgb[i])
                x, y, z = (float(v) for v in pts.xyz[i])
                fh.write(_POINT3D_HEAD.pack(int(pts.ids[i]), x, y, z, r, g, b, float(pts.error[i]), 0))
    # Track membership is never read by InstantGS (it only consumes xyz + rgb to
    # build points3D.ply), and a normalised scene drops the 2D observations, so
    # writing empty tracks keeps the file self-consistent.


# --------------------------------------------------------------------------- #
# model directory (binary preferred, sparse text fallback for COLMAP runs)
# --------------------------------------------------------------------------- #
@dataclass
class Model:
    cameras: Dict[int, Camera]
    images: Dict[int, ImageRecord]
    points: Optional[Points3D]


def read_model(model_dir: Path) -> Model:
    model_dir = Path(model_dir)
    if (model_dir / "cameras.bin").exists():
        cams = read_cameras_binary(model_dir / "cameras.bin")
        images = read_images_binary(model_dir / "images.bin") if (model_dir / "images.bin").exists() else {}
        points = read_points3d_binary(model_dir / "points3D.bin") if (model_dir / "points3D.bin").exists() else None
        return Model(cams, images, points)
    if (model_dir / "cameras.txt").exists():
        return _read_text_model(model_dir)
    raise ColmapFormatError(f"{model_dir}: neither cameras.bin nor cameras.txt found")


def write_model(model_dir: Path, cameras: Dict[int, Camera], images: Dict[int, ImageRecord],
                points: Optional[Points3D], *, keep_observations: bool = False) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_binary(model_dir / "cameras.bin", cameras)
    write_images_binary(model_dir / "images.bin", images, keep_points2d=keep_observations)
    if points is not None:
        write_points3d_binary(model_dir / "points3D.bin", points, keep_tracks=keep_observations)


def _read_text_model(model_dir: Path) -> Model:
    cams: Dict[int, Camera] = {}
    for line in (model_dir / "cameras.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        elems = line.split()
        cid, name, w, h = int(elems[0]), elems[1], int(elems[2]), int(elems[3])
        cams[cid] = Camera(cid, name, w, h, np.array([float(v) for v in elems[4:]], dtype=np.float64))
    images: Dict[int, ImageRecord] = {}
    img_path = model_dir / "images.txt"
    if img_path.exists():
        lines = [l for l in img_path.read_text().splitlines() if l and not l.startswith("#")]
        i = 0
        while i < len(lines):
            elems = lines[i].split()
            img_id = int(elems[0])
            qvec = tuple(float(v) for v in elems[1:5])
            tvec = tuple(float(v) for v in elems[5:8])
            cam_id = int(elems[8])
            name = " ".join(elems[9:])
            images[img_id] = ImageRecord(img_id, qvec, tvec, cam_id, name)
            i += 2  # skip the 2D points line
    pts: Optional[Points3D] = None
    p3d_path = model_dir / "points3D.txt"
    if p3d_path.exists():
        ids, xyz, rgb, err = [], [], [], []
        for line in p3d_path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            ids.append(int(elems[0]))
            xyz.append([float(v) for v in elems[1:4]])
            rgb.append([int(v) for v in elems[4:7]])
            err.append(float(elems[7]))
        pts = Points3D(np.array(ids, dtype=np.uint64), np.array(xyz, dtype=np.float64).reshape(-1, 3),
                       np.array(rgb, dtype=np.uint8).reshape(-1, 3), np.array(err, dtype=np.float64))
    return Model(cams, images, pts)