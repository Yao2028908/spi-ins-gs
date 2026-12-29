#!/usr/bin/env python3
"""Merge per-tile 3DGS PLYs into one cloud, keeping the overlap band once.

Ownership rule is the same one tile_split.py used: a gaussian belongs to the
tile whose centre is nearest.  Because each tile trained a thin band beyond its
border (so boundary gaussians were supervised from both sides), simply
concatenating would duplicate them; filtering by nearest-centre keeps exactly
one copy.

Usage:
  tile_merge.py --tiles-dir /root/tiles4 --out /root/merged.ply
                [--ply-name point_cloud.ply]
"""
import argparse
import glob
import json
import os

import numpy as np

PLY = {1: "<i1", 2: "<i2", 4: "<i4", 8: "<f8"}
PLY_TYPE = {
    "char": "<i1", "int8": "<i1", "uchar": "<u1", "uint8": "<u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


def read_ply(path):
    with open(path, "rb") as f:
        raw = f.read()
    k = raw.find(b"end_header\n")
    if k < 0:
        raise SystemExit("%s: no end_header" % path)
    hdr = raw[:k].decode("ascii", "replace")
    body = raw[k + len(b"end_header\n"):]
    fmt, n, props = None, 0, []
    other_elements = False
    for line in hdr.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            if t[1] == "vertex":
                n = int(t[2])
            else:
                other_elements = True
        elif t[0] == "property" and len(t) == 3:
            props.append((t[1], t[2]))
    if other_elements:
        raise SystemExit("%s: extra elements besides vertex are not supported" % path)
    if fmt != "binary_little_endian":
        raise SystemExit("%s: format %s not supported (binary_little_endian only)" % (path, fmt))
    dt = np.dtype([(name, PLY_TYPE[typ]) for typ, name in props])
    arr = np.frombuffer(body[: n * dt.itemsize], dtype=dt)
    return hdr, props, dt, arr


def write_ply(path, hdr_lines, props, dt, arr):
    lines = [l for l in hdr_lines.splitlines() if not l.startswith("element vertex")]
    idx = next(i for i, l in enumerate(lines) if l.startswith("format"))
    lines.insert(idx + 1, "element vertex %d" % len(arr))
    txt = "\n".join(lines) + "\nend_header\n"
    with open(path, "wb") as f:
        f.write(txt.encode("ascii"))
        f.write(arr.astype(dt, copy=False).tobytes())
    return len(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ply-name", default="point_cloud.ply")
    a = ap.parse_args()

    tj = os.path.join(a.tiles_dir, "tiles.json")
    if os.path.exists(tj):
        meta = json.load(open(tj))
        centers = np.array(meta["centers"], dtype=np.float64)
    else:
        centers = None

    tile_dirs = sorted(glob.glob(os.path.join(a.tiles_dir, "tile*")))
    clouds, cs = [], []
    for d in tile_dirs:
        p = os.path.join(d, a.ply_name)
        if not os.path.exists(p):
            alt = sorted(glob.glob(os.path.join(d, "*.ply")))
            if not alt:
                raise SystemExit("%s: no ply" % d)
            p = alt[0]
        hdr, props, dt, arr = read_ply(p)
        tjf = os.path.join(d, "tile.json")
        c = json.load(open(tjf))["center"] if os.path.exists(tjf) else None
        clouds.append((p, hdr, props, dt, arr))
        cs.append(c)
        print("  %s  %d gaussians" % (p, len(arr)))

    if centers is None:
        centers = np.array(cs, dtype=np.float64)
    n_tiles = len(centers)

    base_props = clouds[0][2]
    dt = clouds[0][3]
    for p, hdr, props, d_, arr in clouds[1:]:
        if props != base_props:
            raise SystemExit("%s: property layout differs from %s" % (p, clouds[0][0]))

    keep_parts, before = [], 0
    for i, (p, hdr, props, d_, arr) in enumerate(clouds):
        xyz = np.stack([arr["x"].astype(np.float64), arr["y"].astype(np.float64),
                        arr["z"].astype(np.float64)], axis=1)
        d2 = ((xyz[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        owner = np.argmin(d2, axis=1)
        keep = arr[owner == i]
        keep_parts.append(keep)
        before += len(arr)
        print("  tile%d: kept %d / %d (%.1f%% trimmed as overlap duplicates)"
              % (i, len(keep), len(arr), 100.0 * (len(arr) - len(keep)) / max(1, len(arr))))

    merged = np.concatenate(keep_parts) if keep_parts else np.zeros(0, dtype=dt)
    n = write_ply(a.out, clouds[0][1], base_props, dt, merged)
    print("merged %d gaussians (from %d, removed %d duplicates) -> %s"
          % (n, before, before - n, a.out))


if __name__ == "__main__":
    main()
