// main.cpp — igs-native CLI: torch-free C++/CUDA 3DGS (InstantGS-style) trainer, v0.4
//   v0.4 adds `--algo upstream`: InstantGS (e2a14b9) aligned schedule/loss/init/densify (see upstream.h).
//   igs-native info   --data <scene_dir>
//   igs-native train  --data <scene_dir> --output <out_dir> [options]   (or --init-ply <ply> instead of points3D)
//   igs-native render --ply <cloud.ply> --data <scene_dir> [--image K] [--output <out.ppm>]
//   igs-native eval   --ply <cloud.ply> --data <scene_dir> [--max-images N] [--save <dir>]
//   igs-native version
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>

#include "win_utf8.h"
#include "colmap_io.h"
#include "igs.h"
#include "image_io.h"
#include "loss.h"
#include "pipeline.h"
#include "ply_io.h"
#include "raster.h"
#include "structure.h"
#include "train_core.h"

static const char* kVersion = "0.6.1";

static void print_usage() {
    std::printf(
        "igs-native %s — torch-free native 3DGS trainer (C++/CPU tiled rasterizer, optional CUDA kernels)\n"
        "\n"
        "Usage:\n"
        "  igs-native train  --data <scene_dir> --output <out_dir> [options]\n"
        "  igs-native info   --data <scene_dir>\n"
        "  igs-native render --ply <cloud.ply> --data <scene_dir> [--image N] [--output <out.ppm>]\n"
        "  igs-native eval   --ply <cloud.ply> --data <scene_dir> [--max-images N] [--save <dir>]\n"
        "  igs-native version\n"
        "\n"
        "train options:\n"
        "  --data DIR            scene dir: sparse/(0)/{cameras,images,points3D}.bin + images/...\n"
        "  --output DIR          output dir (point_cloud.ply, result.json)\n"
        "  --init-ply FILE       warm-start from a 3DGS PLY instead of points3D.bin (SH degree follows the file)\n"
        "  --iterations N        training iterations (default 300; --algo upstream default 1000)\n"
        "  --algo NAME           native (default, our own trainer) | upstream (InstantGS e2a14b9 aligned: 3x3 zero-pad\n"
        "                        SSIM + 6*L2 loss, SH 150/350/550, res 4x/2x/1x, batch 4->2, exp lr, per-element Adam\n"
        "                        b1 0.6 b2 0.9985, 3-NN + bbox-face init, long-axis split / prune / opacity reset)\n"
        "  --no-bbox-faces       upstream: skip the 6*16*16 box-face gaussians at init\n"
        "  --lambda-dssim F      upstream: D-SSIM weight (InstantGS --lambda_dssim; default 0.2; Mip-NeRF360=0.65)\n"
        "  --lambda-l2 F         upstream: extra L2 weight (InstantGS --lambda_l2; default 6.0)\n"
        "  --debug-timing        print load_scene / init timings to stderr\n"
        "  --max-scale F         upstream: safety clamp exp(log_scale) <= F after each Adam step (0 = off, default)\n"
        "  --structure-disable   upstream: turn the structure-densify event into cap+prune only (v0.4 behaviour)\n"
        "  --structure-grad-threshold F       upstream: structure densify |mean dL/dmean2D| threshold (default 2e-4)\n"
        "  --structure-grad-abs-threshold F   upstream: |mean dL/dmean2D|_abs threshold for grid split (default 2e-4)\n"
        "  --percent-dense F     upstream: small/large split = F * scene radius (default 0.001; dense_extent_threshold)\n"
        "  --split-ratio-threshold F          upstream: eta_high / view_count threshold (default 0.8)\n"
        "  --split-ratio-grad-threshold F     upstream: |mean grad| for the high-frequency split path (default 1e-5)\n"
        "  --prune-ratio-threshold F          upstream: eta_low / view_count threshold (default 0.8)\n"
        "  --importance-score-threshold F     upstream: freq view_count > F to be 'important' (default 0.5)\n"
        "  --structure-child-scale-power F    upstream: child log_scale -= F * log(k) (default 1.0)\n"
        "  --structure-child-opacity-scale F  upstream: child opacity = parent * F (default 1.0 = unchanged)\n"
        "  --optimizer-prune-fraction F       upstream: fraction of gaussians pruned by optimizer score (default 0.25; 0=off)\n"
        "  --probe-radius F                   upstream: probe cell spacing in parent-sigma units (default 1.0)\n"
        "  --probe-split-ratio-threshold F    upstream: probe high-view ratio threshold (default 0.6; <=0 = probes off)\n"
        "  --probe-loss-ratio-threshold F     upstream: probe loss-gradient ratio threshold (default 0.7)\n"
        "  --freq-stats-interval N            upstream: freq stats collected every N iterations (default 20)\n"
        "  --freq-opacity-threshold F         upstream: active if opacity > F (default 0.4)\n"
        "  --freq-transmittance-threshold F   upstream: active if max T_before > F (default 0.9)\n"
        "  --eta-high-threshold F             upstream: eta > F -> high frequency (default 0.75)\n"
        "  --eta-low-threshold F              upstream: eta <= F -> low frequency (default 0.1)\n"
        "  --capacity N                       upstream: max gaussians, caps both structure and long-axis spans (default 500000)\n"
        "  --structure-opacity-ceiling F      upstream: opacity cap after a structure event (default 0.8)\n"
        "  --structure-prune-min-opacity F    upstream: structure prune opacity threshold (default 0.05)\n"
        "  --compact-box-mult F  InstantGS compact_box_mult: tile/eval box scale (default 1.0; Mip-NeRF360 0.25)\n"
#ifdef IGS_WITH_CUDA
        "  --backend NAME        cuda (tiled, default) | cuda-ref (naive)\n"
        "                        [this build is CUDA-only: the cpu and cpu-ref backends were removed]\n"
#else
        "  --backend NAME        cpu (tiled, default) | cpu-ref (naive) | cuda (tiled) | cuda-ref (naive)\n"
        "                        (cuda* need the -cuda build)\n"
#endif
        "  --sh-degree N         spherical-harmonics degree 0..3 (default 3; with --init-ply: default = file's degree,\n"
        "                        smaller truncates, larger is an error)\n"
        "  --ssim-weight F       D-SSIM weight in loss = (1-w)*L1 + w*(1-SSIM) (default 0.2; 0 = L1 only)\n"
        "  --lr-xyz F  --lr-fdc F  --lr-frest F  --lr-opacity F  --lr-scale F  --lr-quat F\n"
        "                        (--lr-frest default = lr_fdc / 20)\n"
        "  --densify             enable adaptive density control (clone / split / prune)\n"
        "  --densify-from N      first densify iteration (default 100)\n"
        "  --densify-until N     last densify iteration (default 1500)\n"
        "  --densify-interval N  densify every N iterations (default 100)\n"
        "  --densify-grad-threshold F   screenspace gradient threshold (default 2e-4)\n"
        "  --percent-dense F     split if max scale > F * scene_extent, else clone (default 0.01)\n"
        "  --opacity-reset-interval N   reset opacities every N iterations (0 = off, default 0)\n"
        "  --min-opacity F       prune gaussians below this opacity (default 0.005)\n"
        "  --max-gaussians N     densify cap (default 2000000)\n"
        "  --warmup-iters N      first N iterations at half resolution (default 0 = off)\n"
        "  --threads N           CPU rasterizer threads (default 0 = auto; 1 = deterministic single)\n"
        "  --log-every N         log every N iterations (default 50)\n"
        "  --scale-mult F        initial Gaussian scale multiplier, COLMAP init only (default 1.0)\n"
        "  --seed N              RNG seed (default 0)\n"
        "  --test-cameras N      upstream: test-split size of the scene when --eval was used (default 0;\n"
        "                        Mip-NeRF360 --eval = 24), keeps Python random.shuffle RNG stream aligned\n"
        "  --render              also save the final render of camera 0 as <out>/render_first.ppm\n"
        "  --quiet               less logging\n"
        "\n"
        "render / eval options:\n"
        "  --ply FILE            Gaussian PLY (our writer or standard 3DGS exporter; f_rest 0/9/24/45 inferred)\n"
        "  --data DIR            scene dir (cameras; eval also loads images)\n"
        "  --image N             camera index to render (default 0)\n"
        "  --output FILE         render output PPM path (default render.ppm)\n"
        "  --max-images N        eval: only the first N cameras (default all)\n"
        "  --save DIR            eval: also write per-camera renders render_0000.ppm ...\n"
        "  --backend NAME / --threads N as in train\n",
        kVersion);
}

static std::string join_path(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (a.back() == '/') return a + b;
    return a + "/" + b;
}

static int mkdir_p(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); i++) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) igs_mkdir(cur.c_str());
    }
    if (!path.empty()) igs_mkdir(path.c_str());
    struct stat st;
    return (igs_stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) ? 0 : -1;
}

static bool file_exists(const std::string& p) {
    struct stat st;
    return igs_stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

struct Scene {
    std::vector<Camera> cams;
    std::vector<std::vector<float>> images;  // per camera; empty if load_images == false
    std::vector<std::string> names;
    std::vector<float> pts_xyz;
    std::vector<float> pts_rgb01;
    int total_images = 0;
    int loaded_images = 0;
    int skipped_images = 0;
    int num_cameras = 0;
    int num_points = 0;
};

static bool load_scene(const std::string& scene_dir, Scene& sc, std::string* err, bool load_images) {
    const std::string sparse = find_sparse_dir(scene_dir);
    if (sparse.empty()) {
        if (err) *err = "no COLMAP sparse model found under " + scene_dir +
                        " (looked for sparse/0, sparse, colmap/sparse/0, colmap/sparse, <dir>)";
        return false;
    }
    std::vector<ColmapCamera> ccams;
    if (!read_cameras_bin(join_path(sparse, "cameras.bin"), ccams, err)) return false;
    std::vector<ColmapImage> cimgs;
    if (!read_images_bin(join_path(sparse, "images.bin"), cimgs, err)) return false;

    std::map<int, ColmapCamera> cam_by_id;
    for (const auto& c : ccams) cam_by_id[c.id] = c;
    sc.num_cameras = (int)ccams.size();
    sc.total_images = (int)cimgs.size();

    const size_t nimg = cimgs.size();
    std::vector<Camera> all_cams(nimg);
    std::vector<std::string> paths(nimg);   // empty = image file missing
    for (size_t idx = 0; idx < nimg; idx++) {
        const auto& im = cimgs[idx];
        auto it = cam_by_id.find(im.camera_id);
        if (it == cam_by_id.end()) {
            if (err) *err = "image " + im.name + " references unknown camera id " + std::to_string(im.camera_id);
            return false;
        }
        const ColmapCamera& cc = it->second;
        Camera c;
        c.width = cc.width; c.height = cc.height;
        c.fx = cc.fx; c.fy = cc.fy; c.cx = cc.cx; c.cy = cc.cy;
        c.model = cc.model;
        for (int q = 0; q < 4; q++) c.k[q] = cc.k[q];
        for (int k = 0; k < 9; k++) c.R[k] = im.R[k];
        for (int k = 0; k < 3; k++) c.t[k] = im.t[k];
        all_cams[idx] = c;
        if (load_images) {
            const std::string cand1 = join_path(join_path(scene_dir, "images"), im.name);
            const std::string cand2 = join_path(scene_dir, im.name);
            if (file_exists(cand1)) paths[idx] = cand1;
            else if (file_exists(cand2)) paths[idx] = cand2;
        }
    }
    std::vector<std::vector<float>> dec(nimg);
    std::vector<char> ok(nimg, 0);
    std::vector<std::string> ierrs(nimg);
    if (load_images && nimg > 0) {
        // decode + convert on the CPU thread budget (stbi_decode was single-threaded here)
        parallel_for_strided((int)nimg, [&](int k) {
            std::vector<float> rgb;
            int W = 0, H = 0;
            if (!load_image_rgb(paths[(size_t)k], W, H, rgb, &ierrs[(size_t)k])) return;
            if (W != all_cams[(size_t)k].width || H != all_cams[(size_t)k].height) {
                std::vector<float> resized;
                resize_bilinear(rgb, W, H, resized, all_cams[(size_t)k].width, all_cams[(size_t)k].height);
                rgb.swap(resized);
            }
            dec[(size_t)k] = std::move(rgb);
            ok[(size_t)k] = 1;
        });
    }
    for (size_t idx = 0; idx < nimg; idx++) {
        if (load_images) {
            if (paths[idx].empty()) {
                std::fprintf(stderr, "[warn] image file missing for %s, skipped\n", cimgs[idx].name.c_str());
                sc.skipped_images++;
                continue;
            }
            if (!ok[idx]) {
                std::fprintf(stderr, "[warn] %s, skipped\n", ierrs[idx].c_str());
                sc.skipped_images++;
                continue;
            }
            sc.loaded_images++;
        }
        sc.cams.push_back(all_cams[idx]);
        sc.images.push_back(std::move(dec[idx]));
        sc.names.push_back(cimgs[idx].name);
    }

    std::vector<ColmapPoint> pts;
    std::string perr;
    const std::string p3d = join_path(sparse, "points3D.bin");
    if (file_exists(p3d)) {
        if (!read_points3d_bin(p3d, pts, &perr)) {
            if (err) *err = perr;
            return false;
        }
    }
    sc.num_points = (int)pts.size();
    sc.pts_xyz.resize((size_t)pts.size() * 3);
    sc.pts_rgb01.resize((size_t)pts.size() * 3);
    for (size_t i = 0; i < pts.size(); i++) {
        for (int k = 0; k < 3; k++) {
            sc.pts_xyz[i * 3 + k] = pts[i].xyz[k];
            sc.pts_rgb01[i * 3 + k] = pts[i].rgb[k] / 255.f;
        }
    }
    return true;
}

static double psnr_rgb(const float* a, const float* b, size_t n) {
    double mse = 0.0;
    for (size_t i = 0; i < n; i++) {
        float va = a[i]; if (va < 0.f) va = 0.f; if (va > 1.f) va = 1.f;
        float vb = b[i]; if (vb < 0.f) vb = 0.f; if (vb > 1.f) vb = 1.f;
        const double d = (double)va - (double)vb;
        mse += d * d;
    }
    mse /= (double)n;
    if (mse <= 1e-12) return 99.0;
    return 10.0 * std::log10(1.0 / mse);
}

struct CommonOpts {
    std::map<std::string, std::string> opt;
    bool has(const char* k) const { return opt.find(k) != opt.end(); }
    std::string get_str(const char* k, const std::string& def) const {
        auto it = opt.find(k);
        return it == opt.end() ? def : it->second;
    }
    int get_int(const char* k, int def) const {
        auto it = opt.find(k);
        return it == opt.end() ? def : std::atoi(it->second.c_str());
    }
    float get_flt(const char* k, float def) const {
        auto it = opt.find(k);
        return it == opt.end() ? def : (float)std::atof(it->second.c_str());
    }
};

// cgroup CPU quota (containers): v2 /sys/fs/cgroup/cpu.max or v1 cpu.cfs_quota_us/period_us.
// Returns 0 when unlimited/unreadable. hardware_concurrency() reports the host cores (e.g. 208),
// spawning that many threads under a 25-core quota thrashes (measured 1.47s vs 0.08s).
static int cgroup_cpu_limit() {
    FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r");
    if (f) {
        char q[32] = {0};
        long long period = 0;
        const int n = std::fscanf(f, "%31s %lld", q, &period);
        std::fclose(f);
        if (n == 2 && std::string(q) != "max" && period > 0) {
            const long long quota = std::atoll(q);
            if (quota > 0) return (int)std::max(1LL, (quota + period - 1) / period);
        }
    }
    long long quota = -1, period = 0;
    f = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
    if (f) { if (std::fscanf(f, "%lld", &quota) != 1) quota = -1; std::fclose(f); }
    f = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
    if (f) { if (std::fscanf(f, "%lld", &period) != 1) period = 0; std::fclose(f); }
    if (quota > 0 && period > 0) return (int)std::max(1LL, (quota + period - 1) / period);
    return 0;
}

static int default_thread_count() {
    const unsigned hw = std::thread::hardware_concurrency();
    int t = hw > 0 ? (int)hw : 1;
    const int q = cgroup_cpu_limit();
    if (q > 0 && q < t) t = q;
    return t > 0 ? t : 1;
}

static void apply_threads(const CommonOpts& o) {
    const int t = o.get_int("threads", 0);
    g_igs_threads = t > 0 ? t : default_thread_count();
}

static const RenderBackend* select_backend(const CommonOpts& o, std::string& name_out) {
#ifdef IGS_WITH_CUDA
    const std::string backend = o.get_str("backend", "cuda");  // CUDA build: GPU by default
#else
    const std::string backend = o.get_str("backend", "cpu");
#endif
    name_out = backend;
    g_igs_lazy_tiles = false;
#ifdef IGS_WITH_CUDA
    // CUDA-only build: the CPU backends are deliberately not selectable. A CPU fallback must never be
    // silent -- one accidental --backend cpu used to turn a 10 s run into an hour of host rasterization.
    if (backend == "cpu" || backend == "cpu-ref") {
        std::fprintf(stderr,
                     "error: --backend %s is not available in this CUDA-only build. Use --backend cuda "
                     "(build the CPU binary with `make cpu` if you really need the host rasterizer)\n",
                     backend.c_str());
        return nullptr;
    }
    if (backend == "cuda") {
        g_igs_lazy_tiles = true;
        return &kBackendCuda;
    }
    if (backend == "cuda-ref") {
        g_igs_lazy_tiles = true;
        return &kBackendCudaRef;
    }
#else
    if (backend == "cpu") return &kBackendCpu;
    if (backend == "cpu-ref") return &kBackendCpuRef;
    if (backend == "cuda" || backend == "cuda-ref") {
        std::fprintf(stderr, "error: --backend %s requested but this binary was built without CUDA (use `make cuda`)\n",
                     backend.c_str());
        return nullptr;
    }
#endif
#ifdef IGS_WITH_CUDA
    std::fprintf(stderr, "error: unknown --backend %s (cuda|cuda-ref)\n", backend.c_str());
#else
    std::fprintf(stderr, "error: unknown --backend %s (cpu|cpu-ref|cuda|cuda-ref)\n", backend.c_str());
#endif
    return nullptr;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    // decode the wide command line into UTF-8 argv (Chinese paths / output)
    std::vector<std::string> _argv_store;
    std::vector<char*> _argv_ptrs;
    igs_utf8_argv(argc, argv, _argv_store, _argv_ptrs);
#endif
    if (argc < 2) { print_usage(); return 1; }
    const std::string cmd = argv[1];
    if (cmd == "version" || cmd == "--version") {
#ifdef IGS_WITH_CUDA
        std::printf("igs-native %s (torch-free; CUDA-only tiled rasterizer, pinhole + equirect(17) + fisheye(5), "
                    "SH 0-3, D-SSIM, densify, warmup, PLY read/write; no CPU backend in this build)\n",
                    kVersion);
#else
        std::printf("igs-native %s (torch-free; tiled CPU rasterizer, pinhole + equirect(17) + fisheye(5), "
                    "SH 0-3, D-SSIM, densify, warmup, PLY read/write)\n",
                    kVersion);
#endif
        return 0;
    }
    if (cmd == "help" || cmd == "--help" || cmd == "-h") { print_usage(); return 0; }
    if (cmd != "train" && cmd != "info" && cmd != "render" && cmd != "eval") {
        std::fprintf(stderr, "unknown command: %s\n", cmd.c_str());
        print_usage();
        return 1;
    }

    // ---- parse options ----
    CommonOpts o;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--", 0) != 0) { std::fprintf(stderr, "unexpected argument: %s\n", a.c_str()); return 1; }
        std::string key = a.substr(2);
        std::string val = "1";
        const size_t eq = key.find('=');
        if (eq != std::string::npos) { val = key.substr(eq + 1); key = key.substr(0, eq); }
        else if (i + 1 < argc && argv[i + 1][0] != '-') { val = argv[++i]; }
        o.opt[key] = val;
    }

    const std::string data = o.get_str("data", "");
    if (data.empty()) { std::fprintf(stderr, "error: --data <scene_dir> is required\n"); return 1; }
    if (o.has("compact-box-mult")) g_igs_compact_box_mult = o.get_flt("compact-box-mult", 1.0f);

    if (cmd == "info") {
        Scene sc;
        std::string err;
        if (!load_scene(data, sc, &err, false)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
        std::printf("scene        : %s\n", data.c_str());
        std::printf("sparse model : %s\n", find_sparse_dir(data).c_str());
        std::printf("cameras      : %d\n", sc.num_cameras);
        std::printf("images       : %d (listed; image files not loaded by `info`)\n", sc.total_images);
        std::printf("points3D     : %d\n", sc.num_points);
        std::printf("backend      : ");
#ifdef IGS_WITH_CUDA
        std::printf("cpu + cuda (tiled; cpu-ref/cuda-ref = naive reference)\n");
#else
        std::printf("cpu only (tiled; cpu-ref = naive reference; build with `make cuda` for CUDA)\n");
#endif
        return 0;
    }

    if (cmd == "render" || cmd == "eval") {
        const std::string ply = o.get_str("ply", "");
        if (ply.empty()) { std::fprintf(stderr, "error: --ply <cloud.ply> is required\n"); return 1; }
        apply_threads(o);
        std::string be_name;
        const RenderBackend* be = select_backend(o, be_name);
        if (!be) return 1;
        Gaussians g;
        std::string err;
        if (!read_gaussian_ply(ply, g, &err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
        Scene sc;
        const bool eval_mode = (cmd == "eval");
        if (!load_scene(data, sc, &err, eval_mode)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
        if (sc.cams.empty()) { std::fprintf(stderr, "error: no cameras in %s\n", data.c_str()); return 1; }

        if (!eval_mode) {
            const int k = o.get_int("image", 0);
            if (k < 0 || k >= (int)sc.cams.size()) {
                std::fprintf(stderr, "error: --image %d out of range [0, %d)\n", k, (int)sc.cams.size());
                return 1;
            }
            const std::string out = o.get_str("output", "render.ppm");
            const Camera& c = sc.cams[k];
            std::vector<float> img((size_t)c.width * c.height * 3);
            Projection pj;
            build_proj(g, c, pj);
            be->forward(pj, c.width, c.height, img.data());
            if (!write_ppm(out, img.data(), c.width, c.height, &err)) {
                std::fprintf(stderr, "error: %s\n", err.c_str());
                return 1;
            }
            std::printf("[render] ply=%s (%d gaussians, SH deg %d)  camera %d (%s) %dx%d  backend=%s -> %s\n",
                        ply.c_str(), g.n, g.sh_degree, k, sc.names[k].c_str(), c.width, c.height, be_name.c_str(),
                        out.c_str());
            return 0;
        }

        // ---- eval: PSNR / SSIM over cameras ----
        if (sc.loaded_images == 0) { std::fprintf(stderr, "error: no images could be loaded for eval\n"); return 1; }
        int max_images = o.get_int("max-images", (int)sc.cams.size());
        if (max_images <= 0 || max_images > (int)sc.cams.size()) max_images = (int)sc.cams.size();
        const std::string save_dir = o.get_str("save", "");
        if (!save_dir.empty() && mkdir_p(save_dir) != 0) {
            std::fprintf(stderr, "error: cannot create --save dir %s\n", save_dir.c_str());
            return 1;
        }
        std::printf("[eval] ply=%s (%d gaussians, SH deg %d)  scene=%s  images=%d  backend=%s\n", ply.c_str(), g.n,
                    g.sh_degree, data.c_str(), max_images, be_name.c_str());
        std::printf("%5s  %-28s %9s %9s %9s\n", "idx", "name", "PSNR", "SSIM", "L1");
        double sum_psnr = 0.0, sum_ssim = 0.0, sum_l1 = 0.0;
        for (int k = 0; k < max_images; k++) {
            const Camera& c = sc.cams[k];
            const std::vector<float>& gt = sc.images[k];
            if ((int)gt.size() != c.width * c.height * 3) continue;
            std::vector<float> img((size_t)c.width * c.height * 3);
            Projection pj;
            build_proj(g, c, pj);
            be->forward(pj, c.width, c.height, img.data());
            const size_t npix3 = (size_t)c.width * c.height * 3;
            const double psnr = psnr_rgb(img.data(), gt.data(), npix3);
            double l1 = 0.0;
            for (size_t i = 0; i < npix3; i++) {
                float va = img[i]; if (va < 0.f) va = 0.f; if (va > 1.f) va = 1.f;
                l1 += std::fabs((double)va - (double)gt[i]);
            }
            l1 /= (double)npix3;
            // SSIM on clamped image: dssim_loss expects unclamped and internally clamps? feed clamped copy
            std::vector<float> img_c = img;
            for (auto& v : img_c) { if (v < 0.f) v = 0.f; if (v > 1.f) v = 1.f; }
            const double ssim = 1.0 - dssim_loss(img_c.data(), gt.data(), c.width, c.height, nullptr);
            std::printf("%5d  %-28s %9.3f %9.4f %9.4f\n", k, sc.names[k].substr(0, 28).c_str(), psnr, ssim, l1);
            sum_psnr += psnr; sum_ssim += ssim; sum_l1 += l1;
            if (!save_dir.empty()) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "render_%04d.ppm", k);
                write_ppm(join_path(save_dir, buf), img.data(), c.width, c.height, nullptr);
            }
        }
        const int used = std::max(1, max_images);
        std::printf("[eval] mean  PSNR=%.3f  SSIM=%.4f  L1=%.4f  (over %d images)\n", sum_psnr / used, sum_ssim / used,
                    sum_l1 / used, max_images);
        return 0;
    }

    // ---- train ----
    apply_threads(o);   // before load_scene: the parallel image decode uses this budget
    const std::string out_dir = o.get_str("output", "out");
    if (mkdir_p(out_dir) != 0) { std::fprintf(stderr, "error: cannot create output dir %s\n", out_dir.c_str()); return 1; }

    Scene sc;
    std::string err;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!load_scene(data, sc, &err, true)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    if (sc.cams.empty()) { std::fprintf(stderr, "error: no usable images (files missing or unreadable)\n"); return 1; }
    if (o.has("debug-timing"))
        std::fprintf(stderr, "[timing] load_scene %.3fs (%zu images)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count(), sc.cams.size());

    const std::string algo = o.get_str("algo", "native");
    if (algo != "native" && algo != "upstream") {
        std::fprintf(stderr, "error: unknown --algo %s (native|upstream)\n", algo.c_str());
        return 1;
    }
    bool up_mode = (algo == "upstream");
    if (up_mode) {
        int wide = 0;
        for (const auto& c : sc.cams)
            if (cam_is_wide(c.model)) wide++;
        if (wide > 0) {
            // The verbatim InstantGS upstream kernel is pinhole-only.  Hard-failing here would
            // make a GUI "Train" button unusable on .insv/.360 data, so degrade to the native
            // rasterizer instead (it implements equirect/fisheye on the host side).
            std::fprintf(stderr,
                         "[train] --algo upstream is pinhole-only, but %d/%zu cameras are equirect/fisheye; "
                         "falling back to --algo native\n",
                         wide, sc.cams.size());
            up_mode = false;
        }
    }
    if (!up_mode) {
        int wide = 0;
        for (const auto& c : sc.cams)
            if (cam_is_wide(c.model)) wide++;
        if (wide > 0)
            std::fprintf(stderr, "[train] wide cameras: %d/%zu images use equirect/fisheye (native backend)\n", wide,
                         sc.cams.size());
    }

    const std::string init_ply = o.get_str("init-ply", "");
    const bool has_sh_opt = o.has("sh-degree");
    int sh_degree = o.get_int("sh-degree", 3);
    if (sh_degree < 0) sh_degree = 0;
    if (sh_degree > 3) sh_degree = 3;

    TrainConfig cfg;
    if (up_mode) {
        cfg.algo = 1;
        cfg.upstream.iterations = o.get_int("iterations", 1000);
        cfg.upstream.no_sample_bbox_faces = o.has("no-bbox-faces");
        cfg.upstream.max_scale = o.get_flt("max-scale", 0.f);
        // v0.5 structure densification knobs (all default = InstantGS arguments/__init__.py)
        UpstreamOpts& u = cfg.upstream;
        if (o.has("structure-grad-threshold")) u.structure_grad_threshold = o.get_flt("structure-grad-threshold", u.structure_grad_threshold);
        if (o.has("structure-grad-abs-threshold")) u.structure_grad_abs_threshold = o.get_flt("structure-grad-abs-threshold", u.structure_grad_abs_threshold);
        if (o.has("percent-dense")) u.percent_dense = o.get_flt("percent-dense", u.percent_dense);
        if (o.has("split-ratio-threshold")) u.split_ratio_threshold = o.get_flt("split-ratio-threshold", u.split_ratio_threshold);
        if (o.has("split-ratio-grad-threshold")) u.split_ratio_grad_threshold = o.get_flt("split-ratio-grad-threshold", u.split_ratio_grad_threshold);
        if (o.has("prune-ratio-threshold")) u.prune_ratio_threshold = o.get_flt("prune-ratio-threshold", u.prune_ratio_threshold);
        if (o.has("prune-ratio")) u.prune_ratio_threshold = o.get_flt("prune-ratio", u.prune_ratio_threshold);
        if (o.has("importance-score-threshold")) u.importance_score_threshold = o.get_flt("importance-score-threshold", u.importance_score_threshold);
        if (o.has("structure-child-scale-power")) u.structure_child_scale_power = o.get_flt("structure-child-scale-power", u.structure_child_scale_power);
        if (o.has("structure-child-opacity-scale")) u.structure_child_opacity_scale = o.get_flt("structure-child-opacity-scale", u.structure_child_opacity_scale);
        if (o.has("optimizer-prune-fraction")) u.optimizer_prune_fraction = o.get_flt("optimizer-prune-fraction", u.optimizer_prune_fraction);
        if (o.has("probe-radius")) u.probe_radius = o.get_flt("probe-radius", u.probe_radius);
        if (o.has("probe-split-ratio-threshold")) u.probe_split_ratio_threshold = o.get_flt("probe-split-ratio-threshold", u.probe_split_ratio_threshold);
        if (o.has("probe-loss-ratio-threshold")) u.probe_loss_ratio_threshold = o.get_flt("probe-loss-ratio-threshold", u.probe_loss_ratio_threshold);
        if (o.has("freq-stats-interval")) u.freq_stats_interval = o.get_int("freq-stats-interval", u.freq_stats_interval);
        if (o.has("freq-opacity-threshold")) u.freq_opacity_threshold = o.get_flt("freq-opacity-threshold", u.freq_opacity_threshold);
        if (o.has("freq-transmittance-threshold")) u.freq_transmittance_threshold = o.get_flt("freq-transmittance-threshold", u.freq_transmittance_threshold);
        if (o.has("eta-high-threshold")) u.eta_high_threshold = o.get_flt("eta-high-threshold", u.eta_high_threshold);
        if (o.has("eta-low-threshold")) u.eta_low_threshold = o.get_flt("eta-low-threshold", u.eta_low_threshold);
        if (o.has("capacity")) u.capacity = o.get_int("capacity", u.capacity);
        if (o.has("structure-opacity-ceiling")) u.structure_opacity_ceiling = o.get_flt("structure-opacity-ceiling", u.structure_opacity_ceiling);
        if (o.has("structure-prune-min-opacity")) u.prune_min_opacity = o.get_flt("structure-prune-min-opacity", u.prune_min_opacity);
        if (o.has("structure-disable")) u.structure_grad_threshold = 1e30f;  // disables structure events entirely
        // InstantGS train.py --lambda_dssim / --lambda_l2 (upstream config: default 0.2 / 6.0)
        if (o.has("lambda-dssim")) u.lambda_dssim = o.get_flt("lambda-dssim", u.lambda_dssim);
        if (o.has("lambda-l2")) u.lambda_l2 = o.get_flt("lambda-l2", u.lambda_l2);
        cfg.loss.ssim_weight = u.lambda_dssim;
        if (u.freq_stats_interval < 1) u.freq_stats_interval = 1;
        if (u.capacity < 1) u.capacity = 1;
        sh_degree = 3;  // storage degree: the active degree follows the schedule (0 -> 3)
        if (o.has("sh-degree") || o.has("ssim-weight") || o.has("warmup-iters") || o.has("densify") ||
            o.has("lr-xyz") || o.has("lr-fdc") || o.has("lr-frest") || o.has("lr-opacity") || o.has("lr-scale") ||
            o.has("lr-quat") || o.has("scale-mult"))
            std::printf("[train] note: --algo upstream uses the InstantGS schedule/loss/lr; native-only options "
                        "(--sh-degree/--ssim-weight/--warmup-iters/--densify*/--lr-*/--scale-mult) are ignored\n");
    }

    Gaussians g;
    const char* init_src = "colmap";
    if (up_mode && !init_ply.empty()) {
        if (!read_gaussian_ply(init_ply, g, &err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
        init_src = "ply";
        resize_sh_degree(g, 3);
        if (g.n == 0) { std::fprintf(stderr, "error: --init-ply contains no gaussians\n"); return 1; }
    } else if (up_mode) {
        if (sc.pts_xyz.empty()) {
            std::fprintf(stderr, "error: no points3D.bin points to initialise Gaussians (or pass --init-ply)\n");
            return 1;
        }
        const int npts = (int)(sc.pts_xyz.size() / 3);
        if (npts < 4) {
            std::fprintf(stderr, "error: --algo upstream needs at least 4 sparse points (got %d)\n", npts);
            return 1;
        }
        const auto t_init0 = std::chrono::steady_clock::now();
        init_upstream_from_points(sc.pts_xyz.data(), sc.pts_rgb01.data(), npts, cfg.upstream, g);
        if (o.has("debug-timing"))
            std::fprintf(stderr, "[timing] init_upstream_from_points %.3fs (%d pts -> %d gaussians)\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count(), npts, g.n);
        init_src = cfg.upstream.no_sample_bbox_faces ? "colmap-upstream(nobbox)" : "colmap-upstream(bbox)";
    } else if (!init_ply.empty()) {
        if (!read_gaussian_ply(init_ply, g, &err)) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
        init_src = "ply";
        if (has_sh_opt) {
            if (sh_degree > g.sh_degree) {
                std::fprintf(stderr, "error: --sh-degree %d exceeds the PLY's SH degree %d\n", sh_degree, g.sh_degree);
                return 1;
            }
            truncate_sh(g, sh_degree);
        } else {
            sh_degree = g.sh_degree;
        }
        if (g.n == 0) { std::fprintf(stderr, "error: --init-ply contains no gaussians\n"); return 1; }
    } else {
        if (sc.pts_xyz.empty()) {
            std::fprintf(stderr, "error: no points3D.bin points to initialise Gaussians (or pass --init-ply)\n");
            return 1;
        }
        init_from_points(g, sc.pts_xyz, sc.pts_rgb01, o.get_flt("scale-mult", 1.0f), (unsigned)o.get_int("seed", 0),
                         sh_degree);
    }

    cfg.iterations = o.get_int("iterations", up_mode ? cfg.upstream.iterations : 300);
    if (up_mode) cfg.upstream.iterations = cfg.iterations;
    cfg.lr_xyz = o.get_flt("lr-xyz", cfg.lr_xyz);
    cfg.lr_fdc = o.get_flt("lr-fdc", cfg.lr_fdc);
    cfg.lr_frest = o.has("lr-frest") ? o.get_flt("lr-frest", -1.f) : -1.f;
    cfg.lr_opacity = o.get_flt("lr-opacity", cfg.lr_opacity);
    cfg.lr_scale = o.get_flt("lr-scale", cfg.lr_scale);
    cfg.lr_quat = o.get_flt("lr-quat", cfg.lr_quat);
    cfg.log_every = o.get_int("log-every", 50);
    cfg.seed = (unsigned)o.get_int("seed", 0);
    cfg.eval_test_cameras = o.get_int("test-cameras", 0);
    cfg.verbose = !o.has("quiet");
    cfg.warmup_iters = o.get_int("warmup-iters", 0);

    if (!up_mode) {  // upstream: --lambda-dssim (set above) wins; native uses --ssim-weight
        cfg.loss.ssim_weight = o.get_flt("ssim-weight", 0.2f);
        if (cfg.loss.ssim_weight < 0.f) cfg.loss.ssim_weight = 0.f;
        if (cfg.loss.ssim_weight > 1.f) cfg.loss.ssim_weight = 1.f;
    }

    DensifyConfig& dc = cfg.densify;
    dc.enabled = o.has("densify");
    dc.from_iter = o.get_int("densify-from", dc.from_iter);
    dc.until_iter = o.get_int("densify-until", dc.until_iter);
    dc.interval = o.get_int("densify-interval", dc.interval);
    dc.grad_threshold = o.get_flt("densify-grad-threshold", dc.grad_threshold);
    dc.percent_dense = o.get_flt("percent-dense", dc.percent_dense);
    dc.opacity_reset_interval = o.get_int("opacity-reset-interval", dc.opacity_reset_interval);
    dc.min_opacity = o.get_flt("min-opacity", dc.min_opacity);
    dc.max_gaussians = o.get_int("max-gaussians", dc.max_gaussians);

    apply_threads(o);
    cfg.threads = g_igs_threads;

    std::string backend;
    const RenderBackend* be = select_backend(o, backend);
    if (!be) return 1;

    std::printf("[train] scene=%s  images=%d (skipped %d)  gaussians=%d (init=%s)  iterations=%d  backend=%s\n",
                data.c_str(), sc.loaded_images, sc.skipped_images, g.n, init_src, cfg.iterations, backend.c_str());
    if (up_mode) {
        std::printf("[train] algo=upstream (InstantGS e2a14b9 aligned)  loss=(1-%.2f)L1 + %.2f(1-SSIM3) + %.1f*L2  "
                    "threads=%d\n",
                    cfg.upstream.lambda_dssim, cfg.upstream.lambda_dssim, cfg.upstream.lambda_l2, g_igs_threads);
    } else {
        std::printf("[train] sh_degree=%d  ssim_weight=%.2f  warmup_iters=%d  threads=%d  densify=%s\n", sh_degree,
                    cfg.loss.ssim_weight, cfg.warmup_iters, g_igs_threads, dc.enabled ? "on" : "off");
    }

    const TrainResult res = up_mode ? train_loop_upstream(g, sc.cams, sc.images, cfg, *be)
                                    : train_loop(g, sc.cams, sc.images, cfg, *be);

    if (res.iterations_done == 0) {
        std::fprintf(stderr, "error: training did not complete any iteration (see messages above)\n");
        return 3;
    }

    const std::string ply_path = join_path(out_dir, "point_cloud.ply");
    std::string perr;
    if (!write_gaussian_ply(g, ply_path, &perr)) { std::fprintf(stderr, "error: %s\n", perr.c_str()); return 1; }

    if (o.has("render")) {
        const Camera& c0 = sc.cams[0];
        std::vector<float> out_img((size_t)c0.width * c0.height * 3);
        Projection pj;
        build_proj(g, c0, pj);
        be->forward(pj, c0.width, c0.height, out_img.data());
        write_ppm(join_path(out_dir, "render_first.ppm"), out_img.data(), c0.width, c0.height, nullptr);
    }

    // result.json
    {
        FILE* f = igs_fopen(join_path(out_dir, "result.json").c_str(), "wb");
        if (f) {
            std::fprintf(f,
                         "{\n"
                         "  \"version\": \"%s\",\n"
                         "  \"backend\": \"%s\",\n"
                         "  \"algo\": \"%s\",\n"
                         "  \"torch_free\": true,\n"
                         "  \"init\": \"%s\",\n"
                         "  \"sh_degree\": %d,\n"
                         "  \"ssim_weight\": %.3f,\n"
                         "  \"warmup_iters\": %d,\n"
                         "  \"threads\": %d,\n"
                         "  \"densify\": %s,\n"
                         "  \"gaussians_initial\": %d,\n"
                         "  \"gaussians\": %d,\n"
                         "  \"densify_cloned\": %d,\n"
                         "  \"densify_split\": %d,\n"
                         "  \"densify_pruned\": %d,\n"
                         "  \"images_used\": %d,\n"
                         "  \"images_skipped\": %d,\n"
                         "  \"iterations\": %d,\n"
                         "  \"first_loss\": %.8f,\n"
                         "  \"last_loss\": %.8f,\n"
                         "  \"seconds\": %.3f,\n"
                         "  \"upstream\": {\"scene_radius\": %.6f, \"long_axis_splits\": %d, \"structure_events\": %d, "
                         "\"resets\": %d, \"prune_events\": %d, \"capped\": %d, "
                         "\"structure_clones\": %d, \"structure_splits\": %d, \"structure_pruned\": %d, "
                         "\"optimizer_pruned\": %d}\n"
                         "}\n",
                         kVersion, backend.c_str(), algo.c_str(), init_src, sh_degree, cfg.loss.ssim_weight,
                         cfg.warmup_iters, g_igs_threads, dc.enabled ? "true" : "false", res.gaussians_initial, g.n,
                         res.total_cloned, res.total_split, res.total_pruned, sc.loaded_images, sc.skipped_images,
                         res.iterations_done, res.first_loss, res.last_loss, res.seconds, res.up_scene_radius,
                         res.up_long_axis_splits, res.up_structure_events, res.up_resets, res.up_prune_events,
                         res.up_capped, res.up_structure_clones, res.up_structure_splits, res.up_structure_pruned,
                         res.up_optimizer_pruned);
            std::fclose(f);
        }
    }

    std::printf("[done] iters=%d  first_loss=%.6f  last_loss=%.6f  gaussians=%d  time=%.2fs\n", res.iterations_done,
                res.first_loss, res.last_loss, g.n, res.seconds);
    std::printf("[saved] %s\n", ply_path.c_str());
    std::printf("[saved] %s\n", join_path(out_dir, "result.json").c_str());
    return 0;
}