#!/usr/bin/env python3
"""COLMAP scene -> balanced spatial tiles (kd-tree split + Voronoi ownership).

Why this shape: a 1-D PCA cut is unstable on scenes whose cameras are not
spread along one line (it produced zero-width tiles here).  A kd-tree median
split is balanced by camera count *and* spatially compact for any distribution.

  * cameras: recursively split the camera centres along the widest-variance
    axis at the median until N leaves -> every tile gets the same image count
  * overlap cameras: each tile also takes the K nearest cameras of the other
    leaves (measured from its own leaf centre) -> boundary keeps co-visibility
  * points: owned by the nearest leaf centre (Voronoi, exactly one owner, no
    gap and no duplicate); a tile also *uses* points whose distance ratio to
    another centre is < 1 + margin, i.e. a thin band right across the border
    so boundary gaussians get supervised from both sides
  * tile.json stores the leaf centre + margin; tile_merge.py applies the same
    rule so the band is trained twice but kept once

Usage:
  tile_split.py --data /root/ds300 --out /root/tiles4 --tiles 4
                [--overlap-images 12] [--point-margin 0.25] [--report]
"""
import argparse
import json
import os
import struct

import numpy as np

CAM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


# ---------------------------------------------------------------- COLMAP bin
def read_cameras(path):
    out = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            k = CAM_PARAMS[model]
            params = struct.unpack("<%dd" % k, f.read(8 * k))
            out.append({"id": cid, "model": model, "w": w, "h": h, "params": list(params)})
    return out


def write_cameras(path, cams):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for c in cams:
            f.write(struct.pack("<iiQQ", c["id"], c["model"], c["w"], c["h"]))
            f.write(struct.pack("<%dd" % len(c["params"]), *c["params"]))


def read_images(path):
    out = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid = struct.unpack("<i", f.read(4))[0]
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<i", f.read(4))[0]
            buf = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                buf += ch
            name = buf.decode("utf-8", "replace")
            m = struct.unpack("<Q", f.read(8))[0]
            pts = [struct.unpack("<ddq", f.read(24)) for _ in range(m)]
            out.append({"id": iid, "q": q, "t": t, "cam": cid, "name": name, "p2d": pts})
    return out


def write_images(path, imgs):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(imgs)))
        for im in imgs:
            f.write(struct.pack("<i", im["id"]))
            f.write(struct.pack("<4d", *im["q"]))
            f.write(struct.pack("<3d", *im["t"]))
            f.write(struct.pack("<i", im["cam"]))
            f.write(im["name"].encode() + b"\x00")
            f.write(struct.pack("<Q", len(im["p2d"])))
            for x, y, pid in im["p2d"]:
                f.write(struct.pack("<ddq", x, y, pid))


def read_points(path):
    out = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            rgb = struct.unpack("<3B", f.read(3))
            err = struct.unpack("<d", f.read(8))[0]
            tl = struct.unpack("<Q", f.read(8))[0]
            tr = [struct.unpack("<ii", f.read(8)) for _ in range(tl)]
            out.append({"id": pid, "xyz": xyz, "rgb": rgb, "err": err, "track": tr})
    return out


def write_points(path, pts):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for p in pts:
            f.write(struct.pack("<Q", p["id"]))
            f.write(struct.pack("<3d", *p["xyz"]))
            f.write(struct.pack("<3B", *p["rgb"]))
            f.write(struct.pack("<d", p["err"]))
            f.write(struct.pack("<Q", len(p["track"])))
            for a, b in p["track"]:
                f.write(struct.pack("<ii", a, b))


# ------------------------------------------------------------------ geometry
def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def camera_centers(imgs):
    return np.array([-qvec2rotmat(im["q"]).T @ np.array(im["t"]) for im in imgs])


def find_sparse(scene):
    if os.path.exists(os.path.join(scene, "cameras.bin")):
        return scene
    for cand in ("sparse/0", "sparse"):
        if os.path.exists(os.path.join(scene, cand, "cameras.bin")):
            return os.path.join(scene, cand)
    raise SystemExit("no cameras.bin under %s" % scene)


def find_images_dir(scene):
    d = os.path.join(scene, "images")
    return d if os.path.isdir(d) else scene


def kd_split(C, K):
    """balanced-by-count kd-tree leaves over camera centres"""
    leaves = [np.arange(len(C))]
    while len(leaves) < K:
        sizes = [len(l) for l in leaves]
        i = int(np.argmax(sizes))
        leaf = leaves[i]
        if len(leaf) < 2:
            break
        pts = C[leaf]
        ax = int(np.argmax(pts.var(axis=0)))
        order = leaf[np.argsort(pts[:, ax])]
        h = len(order) // 2
        leaves[i:i + 1] = [order[:h], order[h:]]
    return leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--overlap-images", type=int, default=12)
    ap.add_argument("--point-margin", type=float, default=0.25)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    scene = a.data
    sp = find_sparse(scene)
    img_dir = find_images_dir(scene)
    cams = read_cameras(os.path.join(sp, "cameras.bin"))
    imgs = read_images(os.path.join(sp, "images.bin"))
    pts = read_points(os.path.join(sp, "points3D.bin"))
    imgs.sort(key=lambda x: x["name"])
    n = len(imgs)

    C = camera_centers(imgs)
    pxyz = np.array([p["xyz"] for p in pts], dtype=np.float64) if pts else np.zeros((0, 3))

    leaves = kd_split(C, a.tiles)
    centers = np.array([C[l].mean(axis=0) for l in leaves])

    # camera -> leaf (by construction) ; overlap band = K nearest cameras of other leaves
    tiles = []
    set_of = np.zeros(n, dtype=int)
    for t, l in enumerate(leaves):
        set_of[l] = t
    for t, l in enumerate(leaves):
        others = np.where(set_of != t)[0]
        if a.overlap_images > 0 and len(others):
            d = ((C[others] - centers[t]) ** 2).sum(axis=1)
            ov = others[np.argsort(d)[:a.overlap_images]]
        else:
            ov = np.zeros(0, dtype=int)
        cam_idx = np.concatenate([l, ov]).astype(int)
        tiles.append(dict(index=t, strict_idx=l, cam_idx=cam_idx, center=centers[t].tolist(),
                          bbox=[C[l].min(axis=0).tolist(), C[l].max(axis=0).tolist()]))

    # point ownership: nearest leaf centre; use band: d_t <= d_min * (1 + margin)
    if len(pxyz):
        d2 = ((pxyz[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        owner = np.argmin(d2, axis=1)
        dmin = np.sqrt(d2.min(axis=1))
        used_mask = np.sqrt(d2) <= dmin[:, None] * (1.0 + a.point_margin)
    else:
        d2 = np.zeros((0, len(centers)))
        owner = np.zeros(0, dtype=int)
        used_mask = np.zeros((0, len(centers)), dtype=bool)

    print("[report] scene=%s images=%d cams=%d points=%d tiles=%d" % (scene, n, len(cams), len(pts), len(tiles)))
    total_used = 0
    for t, tl in enumerate(tiles):
        nused = int(used_mask[:, t].sum()) if len(pxyz) else 0
        total_used += nused
        tl["stat"] = dict(images=len(tl["cam_idx"]), images_strict=len(tl["strict_idx"]),
                          points_owned=int((owner == t).sum()) if len(pxyz) else 0,
                          points_used=nused)
        bmin = np.round(tl["bbox"][0], 2).tolist()
        bmax = np.round(tl["bbox"][1], 2).tolist()
        print("[report] tile%d cams=%d(+%d overlap) pts_owned=%d pts_used=%d bbox=%s..%s"
              % (t, len(tl["strict_idx"]), len(tl["cam_idx"]) - len(tl["strict_idx"]),
                 tl["stat"]["points_owned"], nused, bmin, bmax))
    print("[report] camera duplication: %d image-slots (%.1f%% extra)"
          % (sum(len(t["cam_idx"]) for t in tiles) - n,
             100.0 * (sum(len(t["cam_idx"]) for t in tiles) - n) / max(1, n)))
    print("[report] point duplication: %d slots (%.1f%% extra training, kept once on merge)"
          % (total_used - len(pts), 100.0 * (total_used - len(pts)) / max(1, len(pts))))

    if a.report:
        return

    os.makedirs(a.out, exist_ok=True)
    for t, tl in enumerate(tiles):
        d = os.path.join(a.out, "tile%02d" % t)
        os.makedirs(d, exist_ok=True)
        sel_idx = sorted(set(int(i) for i in tl["cam_idx"]), key=lambda i: imgs[i]["name"])
        sel_imgs = [imgs[i] for i in sel_idx]
        sel_ids = set(im["id"] for im in sel_imgs)
        keep = np.where(used_mask[:, t])[0] if len(pxyz) else []
        keep = np.unique(np.concatenate([keep, np.where(owner == t)[0]])) if len(pxyz) else []
        sel_pts = []
        for k in keep:
            p = dict(pts[int(k)])
            p["track"] = [(a_, b_) for a_, b_ in p["track"] if a_ in sel_ids]
            sel_pts.append(p)

        write_cameras(os.path.join(d, "cameras.bin"), cams)
        write_images(os.path.join(d, "images.bin"), sel_imgs)
        write_points(os.path.join(d, "points3D.bin"), sel_pts)

        idir = os.path.join(d, "images")
        os.makedirs(idir, exist_ok=True)
        for im in sel_imgs:
            src = os.path.join(img_dir, im["name"])
            dst = os.path.join(idir, im["name"])
            if not os.path.exists(dst):
                try:
                    os.symlink(src, dst)
                except OSError:
                    pass

        meta = dict(tile=t, tiles=len(tiles), center=tl["center"], bbox=tl["bbox"],
                    point_margin=a.point_margin, overlap_images=a.overlap_images,
                    images=len(sel_imgs), points=len(sel_pts), stat=tl["stat"])
        with open(os.path.join(d, "tile.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print("  wrote %s  images=%d points=%d" % (d, len(sel_imgs), len(sel_pts)))

    with open(os.path.join(a.out, "tiles.json"), "w") as f:
        json.dump(dict(centers=centers.tolist(),
                       tiles=[{k: v for k, v in t.items() if k not in ("strict_idx", "cam_idx")} for t in tiles],
                       point_margin=a.point_margin, overlap_images=a.overlap_images,
                       n_points=len(pts), n_images=n), f, indent=1)
    print("done -> %s" % a.out)


if __name__ == "__main__":
    main()
