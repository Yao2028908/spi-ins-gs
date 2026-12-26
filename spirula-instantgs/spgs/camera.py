"""COLMAP camera models: forward distortion, inverse (undistortion) and the
conversion of any supported camera into an InstantGS-compatible PINHOLE.

InstantGS only accepts ``SIMPLE_PINHOLE`` / ``PINHOLE`` (see its
``utils/colmap.py::unsupported_camera_model``), while ``spirula sfm auto``
defaults to ``--camera-model opencv``.  The functions here define the bridge:
every supported lens is modelled as a forward map from undistorted normalized
ray coordinates ``(x, y) = (X/Z, Y/Z)`` to distorted normalized coordinates,
which is exactly the direction a rectifying ``remap`` needs:

    destination pinhole pixel -> undistorted normalized (x, y)
        -> forward-distort (xd, yd) -> source pixel

so no per-pixel iterative inversion is needed to build the remap grid.  The
inverse (pixel -> undistorted ray) is only needed to *plan* the destination
focal length and principal point, i.e. for a few thousand border samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .colmap_bin import Camera

# Models whose distortion map can be rectified onto a pinhole camera.
SUPPORTED_RECTIFY = {
    "SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV",
    "FULL_OPENCV", "OPENCV_FISHEYE", "FOV",
}
# Models with no perspective pinhole equivalent we implement here.
UNSUPPORTED_RECTIFY = {
    "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "THIN_PRISM_FISHEYE", "EQUIRECTANGULAR",
}


@dataclass(frozen=True)
class Lens:
    """Parsed intrinsics in a uniform layout.

    ``kind`` is one of: pinhole, radial, opencv, fisheye, fov.
    """
    kind: str
    fx: float
    fy: float
    cx: float
    cy: float
    k: Tuple[float, ...] = ()


def parse_camera(cam: Camera) -> Lens:
    p = np.asarray(cam.params, dtype=np.float64).ravel().tolist()
    m = cam.model
    if m == "SIMPLE_PINHOLE":
        return Lens("pinhole", p[0], p[0], p[1], p[2])
    if m == "PINHOLE":
        return Lens("pinhole", p[0], p[1], p[2], p[3])
    if m == "SIMPLE_RADIAL":
        return Lens("radial", p[0], p[0], p[1], p[2], (p[3],))
    if m == "RADIAL":
        return Lens("radial", p[0], p[0], p[1], p[2], (p[3], p[4]))
    if m == "OPENCV":
        # uniform tuple: k1 k2 k3 p1 p2 k4 k5 k6  (no rational terms -> zeros)
        return Lens("opencv", p[0], p[1], p[2], p[3], (p[4], p[5], 0.0, p[6], p[7], 0.0, 0.0, 0.0))
    if m == "FULL_OPENCV":
        # COLMAP order: fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6
        # Uniform opencv tuple: k1 k2 k3 p1 p2 k4 k5 k6
        k1, k2, p1, p2, k3, k4, k5, k6 = p[4:12]
        return Lens("opencv", p[0], p[1], p[2], p[3], (k1, k2, k3, p1, p2, k4, k5, k6))
    if m == "OPENCV_FISHEYE":
        return Lens("fisheye", p[0], p[1], p[2], p[3], tuple(p[4:8]))
    if m == "FOV":
        return Lens("fov", p[0], p[0], p[1], p[2], (p[3],))
    raise ValueError(f"camera {cam.id}: unsupported model {m}")


def is_pinhole(cam: Camera) -> bool:
    return cam.model in ("PINHOLE", "SIMPLE_PINHOLE")


def has_zero_distortion(cam: Camera) -> bool:
    """True when the model is pinhole, or a distortion model whose coefficients are ~0."""
    lens = parse_camera(cam)
    if not lens.k:
        return True
    return all(abs(v) < 1e-12 for v in lens.k)


def distort_normalized(lens: Lens, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Undistorted normalized (x, y) -> distorted normalized (xd, yd). Vectorised."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if lens.kind == "pinhole":
        return x, y
    if lens.kind == "radial":
        r2 = x * x + y * y
        k1 = lens.k[0]
        k2 = lens.k[1] if len(lens.k) > 1 else 0.0
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        return x * radial, y * radial
    if lens.kind == "opencv":
        k1, k2, k3, p1, p2, k4, k5, k6 = lens.k
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        radial = num / den
        xy = x * y
        xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
        return xd, yd
    if lens.kind == "fisheye":
        k1, k2, k3, k4 = lens.k
        r = np.sqrt(x * x + y * y)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2 * t2 + k3 * t2 ** 3 + k4 * t2 ** 4)
        # r -> 0: theta_d / r -> 1
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(r > 1e-12, theta_d / np.maximum(r, 1e-12), 1.0)
        return x * scale, y * scale
    if lens.kind == "fov":
        omega = float(lens.k[0])
        r = np.sqrt(x * x + y * y)
        if abs(omega) < 1e-9:
            return x, y
        tan_half = np.tan(omega / 2.0)
        theta_d = np.arctan(2.0 * r * tan_half) / omega
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(r > 1e-12, theta_d / np.maximum(r, 1e-12), 1.0)
        return x * scale, y * scale
    raise ValueError(f"distort_normalized: unknown lens kind {lens.kind}")


def normalized_to_pixel(lens: Lens, xd: np.ndarray, yd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return lens.fx * xd + lens.cx, lens.fy * yd + lens.cy


def pixel_to_normalized(lens: Lens, u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return (u - lens.cx) / lens.fx, (v - lens.cy) / lens.fy


def undistort_normalized(lens: Lens, xd: np.ndarray, yd: np.ndarray,
                         iters: int = 40, tol: float = 1e-11) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert the distortion map by damped Newton on the forward model.

    Returns ``(x, y, converged)``.  Only used for a few thousand planning samples.
    """
    xd_in = np.asarray(xd, dtype=np.float64)
    yd_in = np.asarray(yd, dtype=np.float64)
    shape = xd_in.shape
    xd = xd_in.ravel()
    yd = yd_in.ravel()
    x = xd.copy()
    y = yd.copy()
    if lens.kind == "pinhole":
        return x.reshape(shape), y.reshape(shape), np.ones(shape, dtype=bool)
    h = 1e-7
    active = np.ones(x.shape, dtype=bool)
    converged = np.zeros(x.shape, dtype=bool)
    for _ in range(iters):
        act_idx = np.flatnonzero(active)
        if act_idx.size == 0:
            break
        fx, fy = distort_normalized(lens, x[act_idx], y[act_idx])
        rx = fx - xd[act_idx]
        ry = fy - yd[act_idx]
        err = np.hypot(rx, ry)
        done = err < tol
        if done.any():
            done_idx = act_idx[done]
            converged[done_idx] = True
            active[done_idx] = False
        keep_idx = act_idx[~done]
        if keep_idx.size == 0:
            continue
        xa, ya = x[keep_idx], y[keep_idx]
        rxa, rya = rx[~done], ry[~done]
        f0x, f0y = fx[~done], fy[~done]
        fx1, fy1 = distort_normalized(lens, xa + h, ya)
        fx2, fy2 = distort_normalized(lens, xa, ya + h)
        j11 = (fx1 - f0x) / h
        j21 = (fy1 - f0y) / h
        j12 = (fx2 - f0x) / h
        j22 = (fy2 - f0y) / h
        det = j11 * j22 - j12 * j21
        det = np.where(np.abs(det) < 1e-14, np.where(det >= 0, 1e-14, -1e-14), det)
        dx = (j22 * rxa - j12 * rya) / det
        dy = (-j21 * rxa + j11 * rya) / det
        step = np.hypot(dx, dy)
        scale = np.minimum(1.0, 0.5 / np.maximum(step, 1e-30))
        x[keep_idx] = np.clip(xa - dx * scale, -50.0, 50.0)
        y[keep_idx] = np.clip(ya - dy * scale, -50.0, 50.0)
        chk_x, chk_y = distort_normalized(lens, x[keep_idx], y[keep_idx])
        stuck = np.hypot(chk_x - xd[keep_idx], chk_y - yd[keep_idx]) > 1e3
        if stuck.any():
            active[keep_idx[stuck]] = False
    return x.reshape(shape), y.reshape(shape), converged.reshape(shape)


@dataclass
class PinholePlan:
    """Result of turning one source camera into a PINHOLE camera."""
    camera: Camera                      # destination PINHOLE camera (new width/height/params)
    identity: bool                      # True: no geometric change (link the file as is)
    valid_fraction: float = 1.0         # fraction of destination pixels that sample inside the source frame
    bbox_norm: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    note: str = ""


def plan_pinhole(cam: Camera, *, max_side: Optional[int] = None, margin: float = 0.01,
                 keep_resolution: bool = True) -> PinholePlan:
    """Plan the rectified PINHOLE camera for ``cam``.

    The destination focal length is chosen so the bounding box of the *whole*
    undistorted source frame fits inside the destination image (minus a small
    margin), which preserves the field of view without black/duplicated borders
    eating the frame.
    """
    if cam.model in UNSUPPORTED_RECTIFY:
        raise ValueError(
            f"camera {cam.id}: model {cam.model} has no pinhole rectification here; "
            "re-run `spirula sfm auto` with `--camera-model opencv` (or radial/pinhole) "
            "or fall back to `spirula train` which handles this lens natively"
        )
    lens = parse_camera(cam)
    w, h = int(cam.width), int(cam.height)

    # Output scale from --max-side
    scale = 1.0
    if max_side and max(w, h) > max_side:
        scale = float(max_side) / float(max(w, h))
    out_w = max(2, int(round(w * scale)))
    out_h = max(2, int(round(h * scale)))

    # Nothing to rectify: pinhole (or effectively zero distortion) and no resize.
    if (is_pinhole(cam) or has_zero_distortion(cam)) and abs(scale - 1.0) < 1e-9:
        dst = Camera(cam.id, "PINHOLE", w, h,
                     np.array([lens.fx, lens.fy, lens.cx, lens.cy], dtype=np.float64))
        return PinholePlan(dst, identity=True)

    if (is_pinhole(cam) or has_zero_distortion(cam)):
        # Pure resize (still needs resampling, but no lens math).
        nx = lens.fx * scale
        ny = lens.fy * scale
        dst = Camera(cam.id, "PINHOLE", out_w, out_h,
                     np.array([nx, ny, (lens.cx + 0.5) * scale - 0.5, (lens.cy + 0.5) * scale - 0.5]))
        note = f"resize x{scale:.3f}"
        return PinholePlan(dst, identity=False, valid_fraction=1.0, note=note)

    # Sample the source frame: border (dense) + interior grid, invert to undistorted rays.
    n_border = 1024
    t = np.linspace(0.0, 1.0, n_border)
    us = np.concatenate([t * (w - 1), np.full(n_border, w - 1.0), t * (w - 1), np.zeros(n_border)])
    vs = np.concatenate([np.zeros(n_border), t * (h - 1), np.full(n_border, h - 1.0), t * (h - 1)])
    gu, gv = np.meshgrid(np.linspace(0, w - 1, 25), np.linspace(0, h - 1, 25))
    all_u = np.concatenate([us, gu.ravel()])
    all_v = np.concatenate([vs, gv.ravel()])
    xd, yd = pixel_to_normalized(lens, all_u, all_v)
    xu, yu, ok = undistort_normalized(lens, xd, yd)

    good = ok & np.isfinite(xu) & np.isfinite(yu) & (np.abs(xu) < 20) & (np.abs(yu) < 20)
    if good.sum() < 16:
        raise ValueError(
            f"camera {cam.id} ({cam.model}): distortion inversion failed on the frame border "
            f"({int(good.sum())}/{len(ok)} samples converged); the lens coefficients are likely "
            "degenerate — re-run SfM or pass `--camera-model radial`"
        )
    xu_g, yu_g = xu[good], yu[good]
    xmin, xmax = float(xu_g.min()), float(xu_g.max())
    ymin, ymax = float(yu_g.min()), float(yu_g.max())
    span_x = max(xmax - xmin, 1e-9)
    span_y = max(ymax - ymin, 1e-9)

    m = float(np.clip(margin, 0.0, 0.2))
    # Pixel-centre convention (pixel (u, v) is a sample point, COLMAP/OpenCV
    # style): u' = f * x + cx', u' ranges over [0, out_w - 1].
    f = min((out_w - 1 - 2.0 * m * out_w) / span_x, (out_h - 1 - 2.0 * m * out_h) / span_y)
    cx_px = 0.5 * (out_w - 1) - f * 0.5 * (xmin + xmax)
    cy_px = 0.5 * (out_h - 1) - f * 0.5 * (ymin + ymax)
    dst = Camera(cam.id, "PINHOLE", out_w, out_h, np.array([f, f, cx_px, cy_px], dtype=np.float64))

    # How much of the destination frame actually lands inside the source?
    valid_fraction = estimate_valid_fraction(lens, dst, source_w=w, source_h=h)
    note = f"{cam.model} -> PINHOLE (f={f:.1f})"
    return PinholePlan(dst, identity=False, valid_fraction=valid_fraction,
                       bbox_norm=(xmin, ymin, xmax, ymax), note=note)


def estimate_valid_fraction(src_lens: Lens, dst: Camera, *, source_w: int, source_h: int,
                            grid: int = 96) -> float:
    """Fraction of destination pixels whose forward-distorted sample lands in the source frame."""
    p = np.asarray(dst.params, dtype=np.float64)
    fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    vv, uu = np.meshgrid(np.linspace(0, dst.height - 1, grid), np.linspace(0, dst.width - 1, grid),
                         indexing="ij")
    x = (uu - cx) / fx
    y = (vv - cy) / fy
    xd, yd = distort_normalized(src_lens, x, y)
    u, v = normalized_to_pixel(src_lens, xd, yd)
    inside = (u >= -0.5) & (u <= source_w - 0.5) & (v >= -0.5) & (v <= source_h - 0.5)
    return float(inside.mean())