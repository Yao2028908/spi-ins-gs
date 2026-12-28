// colmap_io.cpp — COLMAP binary model readers
#include "colmap_io.h"

#include <cstdio>
#include <cstring>
#include <sys/stat.h>

#include "win_utf8.h"

namespace {

struct BinReader {
    FILE* f = nullptr;
    ~BinReader() { if (f) std::fclose(f); }
    bool open(const std::string& path) {
        f = igs_fopen(path.c_str(), "rb");
        return f != nullptr;
    }
    template <class T> bool read(T* dst, size_t n = 1) { return std::fread(dst, sizeof(T), n, f) == n; }
    bool skip(size_t bytes) { return std::fseek(f, (long)bytes, SEEK_CUR) == 0; }
};

bool is_file(const std::string& p) {
    struct stat st;
    return igs_stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
}  // namespace

// param counts of COLMAP camera models (ids as in colmap/src/colmap/sensor/models.h)
static int model_num_params(int model) {
    switch (model) {
        case 0: return 3;   // SIMPLE_PINHOLE  f, cx, cy
        case 1: return 4;   // PINHOLE         fx, fy, cx, cy
        case 2: return 4;   // SIMPLE_RADIAL
        case 3: return 5;   // RADIAL
        case 4: return 8;   // OPENCV
        case 5: return 8;   // OPENCV_FISHEYE
        case 6: return 12;  // FULL_OPENCV
        case 7: return 5;   // FOV
        case 8: return 4;   // SIMPLE_RADIAL_FISHEYE
        case 9: return 5;   // RADIAL_FISHEYE
        case 10: return 12; // THIN_PRISM_FISHEYE
        case 17: return 2;  // EQUIRECTANGULAR  (W, H) as written by Spirula
        default: return -1;
    }
}

bool read_cameras_bin(const std::string& path, std::vector<ColmapCamera>& out, std::string* err) {
    BinReader r;
    if (!r.open(path)) { if (err) *err = "cannot open " + path; return false; }
    uint64_t n = 0;
    if (!r.read(&n)) { if (err) *err = "truncated cameras.bin"; return false; }
    out.clear();
    out.reserve((size_t)n);
    for (uint64_t i = 0; i < n; i++) {
        int32_t cid = 0, mid = 0;
        uint64_t w = 0, h = 0;
        if (!r.read(&cid) || !r.read(&mid) || !r.read(&w) || !r.read(&h)) { if (err) *err = "truncated camera record"; return false; }
        const int np = model_num_params(mid);
        if (np < 0) { if (err) *err = "unknown COLMAP camera model id " + std::to_string(mid); return false; }
        double params[12];
        if (!r.read(params, (size_t)np)) { if (err) *err = "truncated camera params"; return false; }
        ColmapCamera c;
        c.id = cid; c.model = mid; c.width = (int)w; c.height = (int)h;
        if (mid == 1) {          // PINHOLE
            c.fx = (float)params[0]; c.fy = (float)params[1]; c.cx = (float)params[2]; c.cy = (float)params[3];
        } else if (mid == 0) {   // SIMPLE_PINHOLE
            c.fx = c.fy = (float)params[0]; c.cx = (float)params[1]; c.cy = (float)params[2];
        } else if (mid == 5) {  // OPENCV_FISHEYE: fx, fy, cx, cy, k1, k2, k3, k4
            c.fx = (float)params[0]; c.fy = (float)params[1];
            c.cx = (float)params[2]; c.cy = (float)params[3];
            for (int q = 0; q < 4; q++) c.k[q] = (float)params[4 + q];
        } else if (mid == 17) {  // EQUIRECTANGULAR: params are (W, H); the kernel derives all
                                 // projection terms from width/height, so no focal is used.
            c.fx = c.fy = 0.0f;
            c.cx = (float)w * 0.5f;
            c.cy = (float)h * 0.5f;
        } else {
            if (err) *err = "unsupported COLMAP camera model id " + std::to_string(mid) +
                            " (only PINHOLE=1 / SIMPLE_PINHOLE=0 supported; run `spgs adapt` to convert)";
            return false;
        }
        out.push_back(c);
    }
    return true;
}

bool read_images_bin(const std::string& path, std::vector<ColmapImage>& out, std::string* err) {
    BinReader r;
    if (!r.open(path)) { if (err) *err = "cannot open " + path; return false; }
    uint64_t n = 0;
    if (!r.read(&n)) { if (err) *err = "truncated images.bin"; return false; }
    out.clear();
    out.reserve((size_t)n);
    for (uint64_t i = 0; i < n; i++) {
        int32_t iid = 0, cid = 0;
        double q[4], t[3];
        if (!r.read(&iid) || !r.read(q, 4) || !r.read(t, 3) || !r.read(&cid)) { if (err) *err = "truncated image record"; return false; }
        // null-terminated name
        std::string name;
        for (;;) {
            char ch = 0;
            if (!r.read(&ch)) { if (err) *err = "truncated image name"; return false; }
            if (ch == '\0') break;
            name.push_back(ch);
            if (name.size() > 4096) { if (err) *err = "image name too long"; return false; }
        }
        uint64_t npts = 0;
        if (!r.read(&npts)) { if (err) *err = "truncated points2D count"; return false; }
        if (!r.skip((size_t)npts * 24)) { if (err) *err = "truncated points2D"; return false; }  // (x,y:2*double + id:int64) = 24 B

        ColmapImage im;
        im.id = iid; im.camera_id = cid; im.name = name;
        const float qf[4] = {(float)q[0], (float)q[1], (float)q[2], (float)q[3]};
        quat_to_R(qf, im.R);
        im.t[0] = (float)t[0]; im.t[1] = (float)t[1]; im.t[2] = (float)t[2];
        out.push_back(im);
    }
    return true;
}

bool read_points3d_bin(const std::string& path, std::vector<ColmapPoint>& out, std::string* err) {
    BinReader r;
    if (!r.open(path)) { if (err) *err = "cannot open " + path; return false; }
    uint64_t n = 0;
    if (!r.read(&n)) { if (err) *err = "truncated points3D.bin"; return false; }
    out.clear();
    out.reserve((size_t)n);
    for (uint64_t i = 0; i < n; i++) {
        uint64_t pid = 0;
        double xyz[3];
        uint8_t rgb[3];
        double err_px = 0;
        uint64_t track_len = 0;
        if (!r.read(&pid) || !r.read(xyz, 3) || !r.read(rgb, 3) || !r.read(&err_px) || !r.read(&track_len)) {
            if (err) *err = "truncated points3D record";
            return false;
        }
        if (!r.skip((size_t)track_len * 8)) { if (err) *err = "truncated track"; return false; }
        ColmapPoint p;
        p.xyz[0] = (float)xyz[0]; p.xyz[1] = (float)xyz[1]; p.xyz[2] = (float)xyz[2];
        p.rgb[0] = (float)rgb[0]; p.rgb[1] = (float)rgb[1]; p.rgb[2] = (float)rgb[2];
        out.push_back(p);
    }
    return true;
}

std::string find_sparse_dir(const std::string& scene_dir) {
    std::string base = scene_dir;
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    const char* cands[] = {"sparse/0", "sparse", "colmap/sparse/0", "colmap/sparse", ""};
    for (const char* c : cands) {
        std::string d = std::string(base) + (c[0] ? "/" : "") + c;
        if (is_file(d + "/cameras.bin") && is_file(d + "/images.bin")) return d;
    }
    return std::string();
}