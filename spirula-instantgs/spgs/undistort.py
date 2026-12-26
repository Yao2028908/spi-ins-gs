"""Lens rectification / resampling: source camera image -> destination PINHOLE image.

Mapping direction (see camera.py):
    destination pixel (u', v')
        -> undistorted normalized (x, y) = ((u' - cx') / fx', (v' - cy') / fy')
        -> source lens forward distortion (xd, yd)
        -> source pixel (u, v) = (fx * xd + cx, fy * yd + cy)
    destination[u', v'] = sample(source, u, v)

Uses OpenCV's ``remap`` when available (fast, separable, SIMD) and falls back
to a plain NumPy bilinear gather so the adapter also runs in a bare Python env.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from .camera import Lens, distort_normalized, normalized_to_pixel, parse_camera
from .colmap_bin import Camera
from .util import SpgsError

try:  # optional but present in most environments (and in InstantGS' conda env)
    import cv2  # type: ignore
except Exception:  # pragma: no cover - exercised only without OpenCV
    cv2 = None


def build_remap(src_cam: Camera, dst_cam: Camera) -> Tuple[np.ndarray, np.ndarray]:
    """Return float32 ``(map_x, map_y)`` of shape ``(dst_h, dst_w)`` into the source image."""
    src_lens: Lens = parse_camera(src_cam)
    p = np.asarray(dst_cam.params, dtype=np.float64)
    fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    js, is_ = np.meshgrid(
        np.arange(dst_cam.height, dtype=np.float64),
        np.arange(dst_cam.width, dtype=np.float64),
        indexing="ij",
    )
    x = (is_ - cx) / fx
    y = (js - cy) / fy
    xd, yd = distort_normalized(src_lens, x, y)
    u, v = normalized_to_pixel(src_lens, xd, yd)
    return u.astype(np.float32), v.astype(np.float32)


def _remap_numpy(src: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, border: str) -> np.ndarray:
    h, w = src.shape[:2]
    mx = map_x.astype(np.float32)
    my = map_y.astype(np.float32)
    if border == "replicate":
        mx = np.clip(mx, 0.0, w - 1.0)
        my = np.clip(my, 0.0, h - 1.0)
    x0 = np.floor(mx).astype(np.int64)
    y0 = np.floor(my).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    wx = (mx - x0).astype(np.float32)
    wy = (my - y0).astype(np.float32)
    if src.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    if border == "black":
        invalid = (mx < -0.5) | (mx > w - 0.5) | (my < -0.5) | (my > h - 0.5)
        if src.ndim == 3:
            invalid = invalid[..., None]
    top = src[y0c, x0c].astype(np.float32) * (1 - wx) + src[y0c, x1].astype(np.float32) * wx
    bot = src[y1, x0c].astype(np.float32) * (1 - wx) + src[y1, x1].astype(np.float32) * wx
    out = top * (1 - wy) + bot * wy
    if border == "black":
        out = np.where(invalid, np.float32(0.0), out)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8) if src.dtype == np.uint8 else out.astype(src.dtype)


def remap_array(src: np.ndarray, src_cam: Camera, dst_cam: Camera, *, border: str = "replicate") -> np.ndarray:
    """Resample ``src`` (H, W[, C], uint8 or float32) as seen by ``dst_cam``."""
    if src.shape[0] != src_cam.height or src.shape[1] != src_cam.width:
        raise SpgsError(
            f"image size {src.shape[1]}x{src.shape[0]} does not match camera {src_cam.id} "
            f"({src_cam.width}x{src_cam.height})"
        )
    map_x, map_y = build_remap(src_cam, dst_cam)
    if cv2 is not None:
        mode = cv2.BORDER_REPLICATE if border == "replicate" else cv2.BORDER_CONSTANT
        return cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=mode, borderValue=0)
    return _remap_numpy(src, map_x, map_y, border)


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im)


def save_image(path: Path, rgb: np.ndarray, *, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(rgb)
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        im.save(path, quality=int(quality), subsampling=0)
    elif suffix == ".png":
        im.save(path, compress_level=3)
    elif suffix == ".webp":
        im.save(path, quality=int(quality))
    else:
        im.save(path)


def rectify_file(src_path: Path, dst_path: Path, src_cam: Camera, dst_cam: Camera, *,
                 border: str = "replicate", jpeg_quality: int = 95) -> None:
    rgb = load_image(src_path)
    if rgb.shape[0] != src_cam.height or rgb.shape[1] != src_cam.width:
        raise SpgsError(
            f"{src_path}: image is {rgb.shape[1]}x{rgb.shape[0]} but camera {src_cam.id} says "
            f"{src_cam.width}x{src_cam.height}; SfM model and images disagree — re-run SfM on this folder"
        )
    out = remap_array(rgb, src_cam, dst_cam, border=border)
    save_image(dst_path, out, quality=jpeg_quality)