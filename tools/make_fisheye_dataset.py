#!/usr/bin/env python3
"""Make a tiny COLMAP OPENCV_FISHEYE dataset (8 x 128x128 PNG + sparse/0) for smoke tests."""
import os, struct, zlib, math, random, sys

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fishds"
W = H = 128
N_IMG = 8
N_PT = 400
random.seed(7)

os.makedirs(f"{out}/images", exist_ok=True)
os.makedirs(f"{out}/sparse/0", exist_ok=True)

# --- points in front of the camera ---
pts = []
for i in range(N_PT):
    x = random.uniform(-1.5, 1.5)
    y = random.uniform(-1.5, 1.5)
    z = random.uniform(3.0, 5.0)
    r = random.randint(40, 255)
    g = random.randint(40, 255)
    b = random.randint(40, 255)
    pts.append((x, y, z, r, g, b))

# --- camera: COLMAP OPENCV_FISHEYE (model 5), 8 params ---
fx = fy = 0.27 * W
cx = cy = W / 2.0
k = (0.0307, 0.0062, -0.00076, -0.00082)


def png(path, pixels, w, h):
    """pixels: list of rows, each row a list of (r,g,b)."""
    raw = bytearray()
    for row in pixels:
        raw.append(0)  # filter type 0
        for r, g, b in row:
            raw += bytes((r, g, b))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    hdr = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return hdr + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


def project(x, y, z):
    """OPENCV_FISHEYE projection matching src/raster_cpu.cpp fish_terms()."""
    if z <= 1e-6:
        return None
    xn, yn = x / z, y / z
    r = math.hypot(xn, yn)
    if r < 1e-9:
        return (fx * 0.0 + cx, fy * 0.0 + cy)
    th = math.atan(r)
    th2 = th * th
    thd = th * (1 + k[0] * th2 + k[1] * th2**2 + k[2] * th2**3 + k[3] * th2**4)
    s = thd / r
    return (fx * xn * s + cx, fy * yn * s + cy)


# per-image camera pose: identical, CAM forward +Z, camera centre at origin
# COLMAP stores world->camera: R = I, t = (0,0,0)
per_img_vis = []  # list of (pt_index, u, v)
for img in range(N_IMG):
    vis = []
    rows = [[(8, 8, 8)] * W for _ in range(H)]
    for pi, (x, y, z, r, g, b) in enumerate(pts):
        uv = project(x, y, z)
        if uv is None:
            continue
        u, v = uv
        ui, vi = int(round(u)), int(round(v))
        if 1 <= ui < W - 1 and 1 <= vi < H - 1:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    rows[vi + dy][ui + dx] = (r, g, b)
            vis.append((pi, u, v))
    with open(f"{out}/images/img{img:03d}.png", "wb") as f:
        f.write(png(f"{out}/images/img{img:03d}.png", rows, W, H))
    per_img_vis.append(vis)

# --- cameras.bin ---
with open(f"{out}/sparse/0/cameras.bin", "wb") as f:
    f.write(struct.pack("<Q", 1))
    f.write(struct.pack("<iiQQ", 1, 5, W, H))
    f.write(struct.pack("<8d", fx, fy, cx, cy, *k))

# --- images.bin ---
with open(f"{out}/sparse/0/images.bin", "wb") as f:
    f.write(struct.pack("<Q", N_IMG))
    for img in range(N_IMG):
        f.write(struct.pack("<i", img + 1))
        f.write(struct.pack("<dddd", 1.0, 0.0, 0.0, 0.0))  # qw qx qy qz
        f.write(struct.pack("<ddd", 0.0, 0.0, 0.0))       # tx ty tz
        f.write(struct.pack("<i", 1))                      # camera_id
        name = f"img{img:03d}.png".encode() + b"\x00"
        f.write(name)
        vis = per_img_vis[img]
        f.write(struct.pack("<Q", len(vis)))
        for pi, u, v in vis:
            f.write(struct.pack("<ddq", u, v, pi + 1))

# --- points3D.bin ---
tracks = {}
for img in range(N_IMG):
    for pi, u, v in per_img_vis[img]:
        tracks.setdefault(pi, []).append((img + 1, u, v))

with open(f"{out}/sparse/0/points3D.bin", "wb") as f:
    f.write(struct.pack("<Q", len(tracks)))
    for pi in sorted(tracks):
        x, y, z, r, g, b = pts[pi]
        f.write(struct.pack("<q", pi + 1))
        f.write(struct.pack("<ddd", x, y, z))
        f.write(struct.pack("<BBB", r, g, b))
        f.write(struct.pack("<d", 0.5))
        tr = tracks[pi]
        f.write(struct.pack("<Q", len(tr)))
        for img_id, u, v in tr:
            f.write(struct.pack("<ii", img_id, 0))

print(f"{out}: {N_IMG} images {W}x{H} model=5(OPENCV_FISHEYE), {len(tracks)} points3D")
