// train_core.cpp — torch-free 3DGS training loop (v0.2)
#include "train_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

#include "image_io.h"
#include "optim.h"
#include "structure.h"
#include "train_cuda.h"
#include "loss_cuda.h"

// v0.6.2: frequency-pass timing, [0] = host CPU path, [1] = device path. Reported once per run.
static double g_freq_ms[2] = {0.0, 0.0};
static long g_freq_cnt[2] = {0, 0};

static double now_seconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void init_from_points(Gaussians& g, const std::vector<float>& xyz, const std::vector<float>& rgb01,
                      float scale_mult, unsigned seed, int sh_degree) {
    const int n = (int)(xyz.size() / 3);
    if (sh_degree < 0) sh_degree = 0;
    if (sh_degree > 3) sh_degree = 3;
    g.alloc(n, sh_degree);
    if (n == 0) return;

    std::mt19937 rng(seed ? seed : 12345u);
    // nearest-neighbour distance for the initial isotropic scale (brute force for small n,
    // random-sample estimate for larger n)
    const int kSample = 128;
    std::vector<float> nn((size_t)n, 0.f);
    for (int i = 0; i < n; i++) {
        const float xi = xyz[3 * i + 0], yi = xyz[3 * i + 1], zi = xyz[3 * i + 2];
        float best = 1e30f;
        if (n <= 2048) {
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                const float dx = xyz[3 * j + 0] - xi, dy = xyz[3 * j + 1] - yi, dz = xyz[3 * j + 2] - zi;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 0.f && d2 < best) best = d2;
            }
        } else {
            for (int s = 0; s < kSample; s++) {
                const int j = (int)(rng() % (unsigned)n);
                if (j == i) continue;
                const float dx = xyz[3 * j + 0] - xi, dy = xyz[3 * j + 1] - yi, dz = xyz[3 * j + 2] - zi;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 0.f && d2 < best) best = d2;
            }
        }
        nn[i] = (best < 1e29f) ? std::sqrt(best) : 0.01f;
    }
    // median as fallback for degenerate entries
    std::vector<float> sorted = nn;
    std::nth_element(sorted.begin(), sorted.begin() + n / 2, sorted.end());
    const float med = sorted[n / 2];
    const float opacity0 = -2.1972246f;  // logit(0.1)
    for (int i = 0; i < n; i++) {
        g.mean[3 * i + 0] = xyz[3 * i + 0];
        g.mean[3 * i + 1] = xyz[3 * i + 1];
        g.mean[3 * i + 2] = xyz[3 * i + 2];
        float s = (nn[i] > 1e-6f ? nn[i] : med) * scale_mult;
        s = std::max(1e-6f, std::min(s, 1.0f));
        g.log_scale[3 * i + 0] = g.log_scale[3 * i + 1] = g.log_scale[3 * i + 2] = std::log(s);
        g.quat[4 * i + 0] = 1.f; g.quat[4 * i + 1] = g.quat[4 * i + 2] = g.quat[4 * i + 3] = 0.f;
        g.opacity_logit[i] = opacity0;
        for (int c = 0; c < 3; c++) g.f_dc[3 * i + c] = (rgb01[3 * i + c] - 0.5f) / SH_C0;
    }
}

void downsample_camera_image(const Camera& cam, const std::vector<float>& img, int factor,
                             Camera& cam_out, std::vector<float>& img_out) {
    if (factor < 1) factor = 1;
    cam_out = cam;
    cam_out.width = std::max(1, cam.width / factor);
    cam_out.height = std::max(1, cam.height / factor);
    const float inv = 1.f / (float)factor;
    cam_out.fx = cam.fx * inv;
    cam_out.fy = cam.fy * inv;
    cam_out.cx = cam.cx * inv;
    cam_out.cy = cam.cy * inv;
    resize_bilinear(img, cam.width, cam.height, img_out, cam_out.width, cam_out.height);
}

static float compute_scene_extent(const Gaussians& g) {
    if (g.n == 0) return 1.f;
    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
    for (int i = 0; i < g.n; i++)
        for (int k = 0; k < 3; k++) {
            mn[k] = std::min(mn[k], g.mean[(size_t)i * 3 + k]);
            mx[k] = std::max(mx[k], g.mean[(size_t)i * 3 + k]);
        }
    const float e = std::max(mx[0] - mn[0], std::max(mx[1] - mn[1], mx[2] - mn[2]));
    return (e > 1e-6f) ? e : 1.f;
}

TrainResult train_loop(Gaussians& g, const std::vector<Camera>& cams,
                       const std::vector<std::vector<float>>& images, const TrainConfig& cfg,
                       const RenderBackend& be) {
    TrainResult res;
    const double t0 = now_seconds();
    if (cfg.threads > 0) g_igs_threads = cfg.threads;
    const int ncam = (int)cams.size();
    if (ncam == 0 || g.n == 0) { res.seconds = 0.0; return res; }

    res.gaussians_initial = g.n;
    const float extent = (cfg.scene_extent > 0.f) ? cfg.scene_extent : compute_scene_extent(g);
    const float lr_frest = (cfg.lr_frest >= 0.f) ? cfg.lr_frest : cfg.lr_fdc / 20.f;

    // progressive resolution: half-resolution copies used for the first `warmup_iters` iterations
    std::vector<Camera> cams_half;
    std::vector<std::vector<float>> images_half;
    const bool use_warmup = cfg.warmup_iters > 0 && cfg.warmup_iters < cfg.iterations;
    if (use_warmup) {
        cams_half.resize(ncam);
        images_half.resize(ncam);
        for (int i = 0; i < ncam; i++)
            downsample_camera_image(cams[i], images[i], 2, cams_half[i], images_half[i]);
        if (cfg.verbose)
            std::printf("[train] warmup: %d iterations at half resolution (%dx%d -> %dx%d)\n",
                        cfg.warmup_iters, cams[0].width, cams[0].height, cams_half[0].width, cams_half[0].height);
    }

    Adam a_xyz, a_fdc, a_frest, a_op, a_ls, a_q;
    auto reinit_adams = [&]() {
        a_xyz.init(g.mean.size());
        a_fdc.init(g.f_dc.size());
        a_frest.init(g.f_rest.size());
        a_op.init(g.opacity_logit.size());
        a_ls.init(g.log_scale.size());
        a_q.init(g.quat.size());
    };
    reinit_adams();

    std::mt19937 rng(cfg.seed ? cfg.seed : 1u);
    std::vector<int> order(ncam);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    Grads grads;
    std::vector<double> losses;
    losses.reserve((size_t)cfg.iterations);
    // densification gradient statistics
    std::vector<float> grad_acc(g.n, 0.f);
    std::vector<int> grad_den(g.n, 0);
    const bool densify_on = cfg.densify.enabled;

    for (int it = 0; it < cfg.iterations; it++) {
        if (it > 0 && it % ncam == 0) std::shuffle(order.begin(), order.end(), rng);
        const int ci = order[it % ncam];
        const bool warm = use_warmup && it < cfg.warmup_iters;
        const Camera& cam = warm ? cams_half[ci] : cams[ci];
        const std::vector<float>& gt = warm ? images_half[ci] : images[ci];
        if ((int)gt.size() != cam.width * cam.height * 3) continue;

        std::vector<float> out_img((size_t)cam.width * cam.height * 3);
        const double loss = raster_step(be, g, cam, gt.data(), out_img.data(), &grads, cfg.loss);
        if (!std::isfinite(loss)) {
            if (cfg.verbose) std::printf("[%s] iter %d: non-finite loss, stopping\n", be.name, it);
            break;
        }
        losses.push_back(loss);
        if (cfg.verbose && (it % std::max(1, cfg.log_every) == 0 || it == cfg.iterations - 1))
            std::printf("[%s] iter %4d/%d  cam %2d  %s loss = %.6f  (n=%d)\n", be.name, it, cfg.iterations, ci,
                        warm ? "half" : "full", loss, g.n);

        a_xyz.step(g.mean, grads.mean, cfg.lr_xyz);
        a_fdc.step(g.f_dc, grads.f_dc, cfg.lr_fdc);
        if (!g.f_rest.empty()) a_frest.step(g.f_rest, grads.f_rest, lr_frest);
        a_op.step(g.opacity_logit, grads.opacity_logit, cfg.lr_opacity);
        a_ls.step(g.log_scale, grads.log_scale, cfg.lr_scale);
        a_q.step(g.quat, grads.quat, cfg.lr_quat);
        // keep scales in a sane range (avoid exp overflow)
        for (auto& v : g.log_scale) {
            if (v > 2.f) v = 2.f;
            if (v < -14.f) v = -14.f;
        }

        // ---- adaptive density control ----
        if (densify_on) {
            const int N = g.n;
            if ((int)grad_acc.size() != N) { grad_acc.assign(N, 0.f); grad_den.assign(N, 0); }
            for (int i = 0; i < N; i++) {
                const float gx = grads.m2d[(size_t)i * 2 + 0], gy = grads.m2d[(size_t)i * 2 + 1];
                const float gn = std::sqrt(gx * gx + gy * gy);
                if (gn > 0.f) { grad_acc[i] += gn; grad_den[i] += 1; }
            }
            const int iter1 = it + 1;
            const bool in_range = iter1 >= cfg.densify.from_iter && iter1 <= cfg.densify.until_iter;
            if (in_range && cfg.densify.interval > 0 && (iter1 - cfg.densify.from_iter) % cfg.densify.interval == 0) {
                std::vector<float> stat((size_t)N, 0.f);
                for (int i = 0; i < N; i++) stat[i] = (grad_den[i] > 0) ? grad_acc[i] / (float)grad_den[i] : 0.f;
                const DensifyStats st = densify_step(g, stat, extent, cfg.densify, rng);
                res.total_cloned += st.cloned;
                res.total_split += st.split;
                res.total_pruned += st.pruned;
                res.densify_events++;
                if (g.n != N) {
                    reinit_adams();
                    grad_acc.assign(g.n, 0.f);
                    grad_den.assign(g.n, 0);
                }
                if (cfg.verbose && (st.cloned || st.split || st.pruned))
                    std::printf("[%s] iter %4d densify: %d -> %d  (cloned %d, split %d, pruned %d)\n", be.name, it,
                                st.before, st.after, st.cloned, st.split, st.pruned);
            }
            if (in_range && cfg.densify.opacity_reset_interval > 0 &&
                (iter1 % cfg.densify.opacity_reset_interval == 0)) {
                const int nreset = reset_opacity(g, cfg.densify.reset_opacity);
                const DensifyStats st = prune_gaussians(g, extent, cfg.densify);
                res.total_pruned += st.pruned;
                if (g.n != N) {
                    reinit_adams();
                    grad_acc.assign(g.n, 0.f);
                    grad_den.assign(g.n, 0);
                }
                if (cfg.verbose)
                    std::printf("[%s] iter %4d opacity reset (%d gaussians -> %.3f), pruned %d -> n=%d\n", be.name, it,
                                nreset, cfg.densify.reset_opacity, st.pruned, g.n);
            }
        }
        res.iterations_done = it + 1;
    }

    res.gaussians_final = g.n;
    res.seconds = now_seconds() - t0;
    if (!losses.empty()) {
        res.first_loss = losses.front();
        const int k = std::min<int>(10, (int)losses.size());
        double s = 0.0;
        for (int i = (int)losses.size() - k; i < (int)losses.size(); i++) s += losses[(size_t)i];
        res.last_loss = s / k;
    }
    return res;
}
// ===========================================================================
// v0.4: upstream InstantGS (e2a14b9) aligned training loop
// ===========================================================================
// Area-average downsample + quantization to 1/255 (approximates upstream
// at::_upsample_bilinear2d_aa -> uint8 quantization). Intrinsics scale with W'/W.
static void downstream_view(const Camera& cam, const std::vector<float>& img, float scale, Camera& co,
                            std::vector<float>& io) {
    const int W = cam.width, H = cam.height;
    const int W2 = std::max(1, (int)std::lround((double)W / (double)scale));
    const int H2 = std::max(1, (int)std::lround((double)H / (double)scale));
    co = cam;
    co.width = W2;
    co.height = H2;
    const float sx = (float)W2 / (float)W, sy = (float)H2 / (float)H;
    co.fx = cam.fx * sx; co.fy = cam.fy * sy; co.cx = cam.cx * sx; co.cy = cam.cy * sy;
    io.assign((size_t)W2 * H2 * 3, 0.f);
    if (W2 == W && H2 == H) {
        io = img;
    } else {
        for (int y = 0; y < H2; y++) {
            const int y0 = (int)std::floor((double)y * H / H2);
            const int y1 = std::max(y0 + 1, (int)std::ceil((double)(y + 1) * H / H2));
            const int ye = std::min(H, y1);
            for (int x = 0; x < W2; x++) {
                const int x0 = (int)std::floor((double)x * W / W2);
                const int x1 = std::max(x0 + 1, (int)std::ceil((double)(x + 1) * W / W2));
                const int xe = std::min(W, x1);
                float acc[3] = {0, 0, 0};
                int cnt = 0;
                for (int yy = y0; yy < ye; yy++)
                    for (int xx = x0; xx < xe; xx++) {
                        const float* p = &img[((size_t)yy * W + xx) * 3];
                        acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2];
                        cnt++;
                    }
                const float inv = cnt > 0 ? 1.f / (float)cnt : 0.f;
                for (int c = 0; c < 3; c++) {
                    const float v = acc[c] * inv;
                    io[((size_t)y * W2 + x) * 3 + c] = std::round(v * 255.f) / 255.f;
                }
            }
        }
    }
    // quantize to 1/255 even if not downscaled (uint8 targets upstream)
    for (auto& v : io) v = std::round(v * 255.f) / 255.f;
}

static void grads_add_scaled(Grads& dst, const Grads& src, float w) {
    auto addv = [&](std::vector<float>& d, const std::vector<float>& s) {
        for (size_t i = 0; i < d.size(); i++) d[i] += w * s[i];
    };
    addv(dst.mean, src.mean);
    addv(dst.log_scale, src.log_scale);
    addv(dst.quat, src.quat);
    addv(dst.opacity_logit, src.opacity_logit);
    addv(dst.f_dc, src.f_dc);
    addv(dst.f_rest, src.f_rest);
    addv(dst.m2d, src.m2d);
    addv(dst.m2d_abs, src.m2d_abs);
}

TrainResult train_loop_upstream(Gaussians& g, const std::vector<Camera>& cams,
                                const std::vector<std::vector<float>>& images, const TrainConfig& cfg,
                                const RenderBackend& be) {
    TrainResult res;
    res.algo = 1;
    const double t0 = now_seconds();
    if (cfg.threads > 0) g_igs_threads = cfg.threads;
    const int ncam = (int)cams.size();
    if (ncam == 0 || g.n == 0) return res;
    res.gaussians_initial = g.n;

    UpstreamOpts o = cfg.upstream;
    if (o.iterations < 2) o.iterations = 2;
    const int N = o.iterations;

    // spatial_lr_scale = upstream scene radius (from camera centers: C = -R^T t)
    {
        std::vector<float> centers((size_t)ncam * 3);
        for (int i = 0; i < ncam; i++) {
            for (int j = 0; j < 3; j++)
                centers[(size_t)i * 3 + j] = -(cams[i].R[0 * 3 + j] * cams[i].t[0] + cams[i].R[1 * 3 + j] * cams[i].t[1] +
                                               cams[i].R[2 * 3 + j] * cams[i].t[2]);
        }
        o.spatial_lr_scale = upstream_scene_radius(centers.data(), ncam, g.mean.data(), g.n);
    }
    res.up_scene_radius = o.spatial_lr_scale;
    const UpstreamPlan pl = make_upstream_plan(o);

    // resolution levels: index 0 = full, 1 = /4 (res_downscales[0]), 2 = /2 (res_downscales[1])
    std::vector<Camera> lvl_cams[3];
    std::vector<std::vector<float>> lvl_imgs[3];
    lvl_cams[0] = cams;
    // level 0 is the caller's `images` itself: copying the full-res float buffer doubled the image RAM
    const std::vector<std::vector<float>>* lvl_img[3] = {&images, &lvl_imgs[1], &lvl_imgs[2]};
    for (int lv = 1; lv <= 2; lv++) {
        const float sc = o.res_downscales[lv - 1];
        lvl_cams[lv].resize(ncam);
        lvl_imgs[lv].resize(ncam);
        parallel_for_strided(ncam, [&](int i) { downstream_view(cams[i], images[i], sc, lvl_cams[lv][i], lvl_imgs[lv][i]); });
    }

    // camera batch schedule (same-shape cameras only)
    std::vector<std::array<int, 2>> shapes(ncam);
    for (int i = 0; i < ncam; i++) shapes[i] = {cams[i].width, cams[i].height};
    // upstream scene/__init__.py: random.seed(0) -> random.shuffle(train) -> random.shuffle(test); the
    // sampler then draws with CPython random.shuffle (upstream_sample_batches_py reproduces it exactly).
    const std::vector<std::vector<int>> batches =
        upstream_sample_batches_py(pl, shapes, cfg.eval_test_cameras, cfg.seed);

    // upstream loss: (1-ld)L1 + ld*(1-SSIM3 zero-pad) + l2*L2
    LossConfig lc;
    lc.mode = 1;
    lc.l2_weight = o.lambda_l2;
    lc.upstream_dssim = o.lambda_dssim;

    UpstreamAdam adam;
    adam.init(g, o);
    UpstreamDensifyStats stats;
    stats.resize(g.n);
    double t_ev_dl = 0, t_ev_apply = 0, t_ev_up = 0, t_ev_all = 0;

    // device-resident fast path: the whole per-view hot loop (proj/sort/tiles/forward/loss/
    // backward/chain/adam/stats) runs on the GPU; host state syncs at freq/log/event points.
#ifdef IGS_WITH_CUDA
    GpuUpstreamSession* gsess = nullptr;
    if (be.name && std::string(be.name) == "cuda" && !g_igs_smooth) {
        gsess = new GpuUpstreamSession(o);
        gsess->upload(g, adam, stats);
        if (cfg.verbose)
            std::printf("[upstream] device-resident GPU training: proj/sort/tiles/loss/chain/adam on cuda\n");
    }
    if (!gsess) {
        // This build ships no CPU trainer. Failing loudly beats silently running the host path.
        std::fprintf(stderr, "error: the CUDA training session could not be created; this build is GPU-only\n");
        return TrainResult();
    }
#endif
    const int last_densify_iter = o.long_axis_split_iters.empty() ? -1 : o.long_axis_split_iters.back();
    const int last_structure_iter = o.structure_densify_iters.empty() ? -1 : o.structure_densify_iters.back();
    const int stats_until = std::max(last_densify_iter, last_structure_iter);

    // v0.5: frequency / probe statistics state + full-res structure-tensor maps (one per camera)
    UpstreamFreqStats freq;
    freq.resize(g.n);
    const bool probes_on = o.probe_split_ratio_threshold > 0.f;
    std::vector<StructureTensorMap> st_maps((size_t)ncam);
    bool st_ok = last_structure_iter > 0 && o.freq_stats_interval > 0 && g.n > 0;
    if (st_ok) {
        // The structure-tensor split works in normalized pinhole coordinates (tan_half_fov from
        // fx), which is meaningless for equirect / fisheye. Keep the plain 3DGS densifier instead.
        for (int i = 0; i < ncam; i++)
            if (cam_is_wide(cams[(size_t)i].model)) {
                st_ok = false;
                if (cfg.verbose)
                    std::printf("[upstream] structure densify off: wide camera model (equirect / fisheye)\n");
                break;
            }
    }
    if (st_ok) {
        const double st0 = now_seconds();
#ifdef IGS_WITH_CUDA
        // upstream runs the structure-tensor kernels on CUDA: use the GPU port with the cuda backend
        const bool st_on_gpu = be.name && (std::string(be.name) == "cuda" || std::string(be.name) == "cuda-ref");
#else
        const bool st_on_gpu = false;
#endif
        // GPUs: cameras are independent, so give each one its own non-blocking stream and let the CPU
        // workers overlap them (the per-camera arena in structure_cuda.cu keeps the alloc path quiet).
        // CPU path stays serial: its blur kernels already use the shared thread pool internally.
        // GPUs: cameras are independent, run them concurrently on per-worker streams.
        // CPU: the blur kernels already use the shared thread pool internally, so stay serial here.
        std::string st_err;
        if (st_on_gpu) {
#ifdef IGS_WITH_CUDA
            std::vector<const float*> simg((size_t)ncam);
            std::vector<int> sh((size_t)ncam), sw((size_t)ncam);
            std::vector<StructureTensorMap*> sout((size_t)ncam);
            for (int i = 0; i < ncam; i++) {
                simg[(size_t)i] = images[(size_t)i].data();
                sh[(size_t)i] = cams[i].height;
                sw[(size_t)i] = cams[i].width;
                sout[(size_t)i] = &st_maps[(size_t)i];
            }
            if (!compute_structure_tensors_multi_cuda(simg, sh, sw, sout, &st_err)) st_ok = false;
#else
            st_ok = false;
#endif
        } else {
            for (int i = 0; i < ncam; i++) {
                std::string err;
                if (!compute_structure_tensor(images[(size_t)i].data(), cams[i].height, cams[i].width, st_maps[(size_t)i],
                                              &err)) {
                    st_ok = false;
                    st_err = err;
                    break;
                }
            }
        }
        if (!st_ok && cfg.verbose) std::printf("[upstream] structure tensor disabled: %s\n", st_err.c_str());
        if (cfg.verbose && st_ok)
            std::printf("[upstream] structure tensors: %.3fs for %d cams (%s)\n", now_seconds() - st0, ncam,
                        st_on_gpu ? "cuda" : "cpu threads");
    }
    struct FreqViewRef { int ci; FreqViewData vd; };

    std::vector<double> losses;
    losses.reserve((size_t)N);
    // async loss pipeline: batch i's loss sums are queued at the end of batch i and collected at the
    // start of batch i+1, so the host never joins the queue it just filled.
    bool pend_have = false;
    int pend_ring = 0, pend_k = 0, pend_W = 0, pend_H = 0;
    double pend_lsum[12] = {0};
    Grads total;
    Grads view;

    if (cfg.verbose) {
        std::printf("[upstream] InstantGS-aligned training: N=%d iters (loop 1..%d), scene_radius=%.4f, cams=%d\n",
                    N, N - 1, o.spatial_lr_scale, ncam);
    }

    for (int it = 1; it < N; it++) {
        const int raw_n = g.n;
        g_igs_active_sh_degree = pl.sh_degree[it];
        const int lv = pl.res_index[it];
        const std::vector<int>& batch = batches[it];
        if (batch.empty()) continue;
        const int k = (int)batch.size();
#ifdef IGS_WITH_CUDA
        if (gsess)
            gsess->zero_total_grads();
        else
#endif
        {
            total.resize(g);
            total.zero(g);
        }
        bool ok = true;
        double loss_sum = 0.0;
        double loss_prev = NAN;
#ifdef IGS_WITH_CUDA
        if (pend_have && gsess) {
            pend_have = false;
            if (!gsess->flush_losses_wait(pend_ring, pend_k, pend_lsum)) {
                ok = false;
            } else {
                double sp = 0.0;
                for (int bi2 = 0; bi2 < pend_k; bi2++) {
                    const double vl = upstream_loss_cuda_finish(&pend_lsum[(size_t)bi2 * 3], pend_W, pend_H,
                                                                o.lambda_dssim, o.lambda_l2);
                    if (!std::isfinite(vl)) { ok = false; break; }
                    sp += vl;
                }
                if (ok) {
                    loss_prev = sp / (double)pend_k;
                    losses.push_back(loss_prev);
                }
            }
        }
#endif
        // v0.5: per-view pre-Adam state for the frequency statistics pass (run after the Adam step)
        std::vector<FreqViewRef> freq_views;
        const bool collect_freq = st_ok && it <= last_structure_iter && (it % o.freq_stats_interval == 0) &&
                                  freq.size() == g.n && (int)stats.ever_visible.size() == g.n;
        for (int bi = 0; bi < k; bi++) {
            const int ci = batch[bi];
            const Camera& cam = lvl_cams[lv][ci];
            const std::vector<float>& gt = (*lvl_img[lv])[ci];
            if ((int)gt.size() != cam.width * cam.height * 3) continue;
#ifdef IGS_WITH_CUDA
            if (gsess) {
                FreqViewRef fv;
                gsess->view_step(g, cam, gt.data(), pl.sh_degree[it], o.lambda_dssim, o.lambda_l2, 1.f / (float)k,
                                 it <= stats_until && (int)stats.accum.size() == g.n,
                                 pixel_gradient_scale(cam.width * cam.height),
                                 collect_freq ? &fv.vd : nullptr, (it & 1) * 4 + bi, ci);
                if (collect_freq) {
                    fv.ci = ci;
                    const uint64_t seed_base = (uint64_t)(cfg.seed ? cfg.seed : 12345u);
                    const uint64_t draw_index = (uint64_t)it * 8ull + (uint64_t)bi;
                    freq_seed_hash(seed_base ^ draw_index, fv.vd.seed0, fv.vd.seed1);
                    freq_views.push_back(std::move(fv));
                }
                continue;
            }
#endif
            std::vector<float> out_img((size_t)cam.width * cam.height * 3);
            // inlined raster_step (raster_step in pipeline.cpp) so the Projection + d_out + hit flags stay available
            Projection pj;
            build_proj(g, cam, pj);
            be.forward(pj, cam.width, cam.height, out_img.data());
            std::vector<float> d_out((size_t)cam.width * cam.height * 3);
            const double loss = compute_loss(out_img.data(), gt.data(), cam.width, cam.height, lc, d_out.data());
            if (!std::isfinite(loss)) { ok = false; break; }
            be.backward(g, cam, pj, d_out.data(), view);
            loss_sum += loss;
            grads_add_scaled(total, view, 1.f / (float)k);
            // upstream stores per-view gradients scaled by pixelGradientScale(W*H) (loss.cu gradient_scale = views*pgs)
            const float pgs = pixel_gradient_scale(cam.width * cam.height);
            const bool have_hit = (int)view.hit.size() == g.n;
            if (it <= stats_until && (int)stats.accum.size() == g.n) {
                for (int i = 0; i < g.n; i++) {
                    if (!have_hit || (view.hit[(size_t)i] & 1) == 0) continue;  // only visible gaussians add stats
                    const float gx = view.m2d[(size_t)i * 2 + 0] * pgs, gy = view.m2d[(size_t)i * 2 + 1] * pgs;
                    const float ax = view.m2d_abs[(size_t)i * 2 + 0] * pgs, ay = view.m2d_abs[(size_t)i * 2 + 1] * pgs;
                    const float gn = std::sqrt(gx * gx + gy * gy);
                    const float an = std::sqrt(ax * ax + ay * ay);
                    stats.add(i, gn, an);
                    if ((int)stats.ever_visible.size() == g.n) stats.ever_visible[(size_t)i] = 1;
                }
            }
            if (collect_freq) {
                FreqViewRef fv;
                fv.ci = ci;
                fv.vd.W = cam.width;
                fv.vd.H = cam.height;
                fv.vd.proj = pj.proj;
                fv.vd.m2d = view.m2d;
                fv.vd.hit = have_hit ? view.hit : std::vector<unsigned char>((size_t)g.n, 0);
                fv.vd.d_out = d_out;
                const uint64_t seed_base = (uint64_t)(cfg.seed ? cfg.seed : 12345u);
                const uint64_t draw_index = (uint64_t)it * 8ull + (uint64_t)bi;  // upstream: step*kMaxBatchViews + index
                freq_seed_hash(seed_base ^ draw_index, fv.vd.seed0, fv.vd.seed1);
                freq_views.push_back(std::move(fv));
            }
        }
#ifdef IGS_WITH_CUDA
        if (ok && gsess) {
            // queue this batch's k loss slots; they are read at the start of the next batch
            if (!gsess->flush_losses_async(it & 1, k)) {
                ok = false;
            } else {
                pend_have = true;
                pend_ring = it & 1;
                pend_k = k;
                const Camera& lc2 = lvl_cams[lv][batch[(size_t)k - 1]];
                pend_W = lc2.width;
                pend_H = lc2.height;
            }
        }
#endif
        if (!ok) {
            if (cfg.verbose) std::printf("[upstream] iter %d: non-finite loss, stopping\n", it);
            break;
        }
        const double loss = std::isfinite(loss_prev) ? loss_prev : 0.0;

        // ---- per-element Adam step with the plan's lr ----
#ifdef IGS_WITH_CUDA
        if (gsess) {
            const float lr6[6] = {pl.lr_xyz[it], pl.lr_scale[it], pl.lr_quat[it], o.opacity_lr, o.feature_lr,
                                  o.feature_rest_lr};
            gsess->adam_step(lr6, o.max_scale);
        } else
#endif
        {
            adam.slot[0].step(g.mean, total.mean, pl.lr_xyz[it]);
            adam.slot[1].step(g.log_scale, total.log_scale, pl.lr_scale[it]);
            adam.slot[2].step(g.quat, total.quat, pl.lr_quat[it]);
            adam.slot[3].step(g.opacity_logit, total.opacity_logit, o.opacity_lr);
            adam.slot[4].step(g.f_dc, total.f_dc, o.feature_lr);
            if (!g.f_rest.empty()) adam.slot[5].step(g.f_rest, total.f_rest, o.feature_rest_lr);
            if (o.max_scale > 0.f) {  // optional safeguard (not in upstream): clamp exp(log_scale) <= max_scale
                const float hi = std::log(o.max_scale);
                for (auto& v : g.log_scale) if (v > hi) v = hi;
            }
        }
        // v0.5: frequency / 27-cell probe statistics (upstream: UpdateFreqStatsCUDA after backwardAndApplyAdam,
        // so the gaussians are post-Adam while projection / gradients are from this iteration's forward)
        if (!freq_views.empty()) {
            const auto tf0 = std::chrono::steady_clock::now();
            bool gpu_freq = false;
#ifdef IGS_WITH_CUDA
            gpu_freq = gsess && freq_views.front().vd.gpu_slot >= 0;
#endif
            if (gpu_freq) {
#ifdef IGS_WITH_CUDA
                // v0.6.2: the whole frequency/probe pass runs on the device. Post-Adam geometry and this
                // view's pre-Adam projection + gradients are all already device-resident.
                for (auto& fv : freq_views) {
                    const char* ferr = nullptr;
                    if (fv.vd.gpu_slot < 0) continue;
                    if (!gsess->freq_stats(fv.vd.gpu_slot, fv.ci, cams[(size_t)fv.ci], st_maps[(size_t)fv.ci], o,
                                           probes_on, fv.vd.seed0, fv.vd.seed1, &ferr)) {
                        if (cfg.verbose) std::printf("[upstream] iter %d: freq stats failed (%s)\n", it, ferr ? ferr : "?");
                        ok = false;
                        break;
                    }
                }
#endif
            } else {
#ifdef IGS_WITH_CUDA
                if (gsess) gsess->download_params(g);  // host freq pass needs post-Adam geometry
#endif
                for (auto& fv : freq_views)
                    upstream_freq_stats_view(g, cams[(size_t)fv.ci], fv.vd, st_maps[(size_t)fv.ci], o, freq,
                                             probes_on);
            }
            // The host path pays a full pre-Adam download plus 27 CPU probe samples per gaussian, so
            // time it explicitly instead of guessing from end-to-end numbers.
            {
                const int mi = gpu_freq ? 1 : 0;
                g_freq_ms[mi] +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                g_freq_cnt[mi]++;
            }
        }
        res.iterations_done = it;

        if (cfg.verbose && (it % std::max(1, cfg.log_every) == 0 || it == N - 1)) {
#ifdef IGS_WITH_CUDA
            if (gsess) gsess->download_params(g);
#endif
            float max_s = 0.f, max_pos = 0.f;
            for (int i = 0; i < g.n; i++) {
                for (int q = 0; q < 3; q++) {
                    max_s = std::fmax(max_s, std::exp(g.log_scale[(size_t)i * 3 + q]));
                    max_pos = std::fmax(max_pos, std::fabs(g.mean[(size_t)i * 3 + q]));
                }
            }
            std::printf("[%s|upstream] iter %4d/%d  %dx%d  batch %d  sh %d  loss = %.6f  n=%d max_scale=%.4g max|xyz|=%.4g\n",
                        be.name, it, N - 1, lvl_cams[lv][batch[0]].width, lvl_cams[lv][batch[0]].height, k,
                        pl.sh_degree[it], loss, g.n, max_s, max_pos);
        }

        // ---- density event ----
        if (pl.any_event(it)) {
            const auto& ev = pl.event[it];
            const double t_ev0 = now_seconds();
            double t_dl = 0.0, t_ap = 0.0;
            UpstreamEventResult er;
            bool event_done = false;
            // v0.7: IGS_EVENT_GPU (default on) runs the whole density event against the device-resident
            // arrays: select / optimizer prune / append / survivor compaction never leave VRAM. Set it to 0
            // to use the old download -> host upstream_apply_event -> upload path.
            static const bool gpu_events = []() {
                const char* e = std::getenv("IGS_EVENT_GPU");
                return !(e && e[0] == '0');
            }();
#ifdef IGS_WITH_CUDA
            if (gsess && gpu_events) {
                const char* gerr = "";
                const double t_g0 = now_seconds();
                event_done = gsess->event_apply(o, pl, it, g, adam, stats, freq, &er, &gerr);
                t_ap = now_seconds() - t_g0;
                if (!event_done) {
                    std::fprintf(stderr, "[event] device event failed (%s): aborting the run\n", gerr);
                    ok = false;
                }
            }
#endif
            if (!event_done && ok) {
                const double t_d0 = now_seconds();
#ifdef IGS_WITH_CUDA
                if (gsess) {
                    gsess->download(g, adam, stats);  // events run on the host
                    // v0.6.2: the frequency accumulators live on the device; pull them once per event
                    if (gsess->freq_device_mode() && !gsess->freq_to_host(freq)) ok = false;
                }
#endif
                t_dl = now_seconds() - t_d0;
                if (std::getenv("IGS_EVENT_GPU_DEBUG")) {
                    std::fprintf(stderr, "[evdbg] host n=%d:", g.n);
                    for (int q = 0; q < 8 && q < g.n; q++)
                        std::fprintf(stderr, " (%g,%g,%d)", stats.accum[(size_t)q], stats.accum_abs[(size_t)q],
                                     stats.denom[(size_t)q]);
                    std::fprintf(stderr, "\n");
                }
                const double t_a = now_seconds();
                er = upstream_apply_event(g, it, pl, o, adam, &stats, &freq);
                t_ap = now_seconds() - t_a;
            }
            if (ev.structure) {
                res.densify_events++;
                res.up_structure_events++;
                res.up_structure_clones += er.structure_clones;
                res.up_structure_splits += er.structure_splits;
                res.up_structure_pruned += er.structure_pruned;
                res.up_optimizer_pruned += er.optimizer_pruned;
            }
            if (ev.long_axis) res.up_long_axis_splits += er.split_parents;
            if (ev.reset) res.up_resets++;
            if (ev.prune || ev.structure) res.up_prune_events++;
            res.total_pruned += er.pruned;
            res.up_capped += er.capped;
            if (er.split_parents > 0) res.total_split += er.split_parents;
            if ((int)stats.accum.size() != g.n) stats.resize(g.n);
            if ((int)freq.size() != g.n) freq.resize(g.n);
            const double t_ev3 = now_seconds();
#ifdef IGS_WITH_CUDA
            // a device event already left the device holding exactly what the host now holds, so the
            // re-upload is skipped there
            if (gsess && !event_done) gsess->upload(g, adam, stats);
#endif
            {
                const double t_ev4 = now_seconds();
                t_ev_dl += t_dl;
                t_ev_apply += t_ap;
                t_ev_up += t_ev4 - t_ev3;
                t_ev_all += t_ev4 - t_ev0;
            }
            if (cfg.verbose) {
                std::printf("[%s|upstream] iter %4d event %s%s%s%s: n %d -> %d  (split %d, pruned %d, capped %d)\n",
                            be.name, it, ev.structure ? "S" : "", ev.long_axis ? "L" : "", ev.reset ? "R" : "",
                            ev.prune ? "P" : "", raw_n, g.n, er.split_parents, er.pruned, er.capped);
                if (ev.structure) {
                    std::printf("[%s|upstream]   structure: clones %d, grid-split children %d, structure-pruned %d "
                                "(optimizer %d, capped %d)%s%s\n",
                                be.name, er.structure_clones, er.structure_splits, er.structure_pruned,
                                er.optimizer_pruned, er.capped,
                                er.structure_skipped_capacity ? " [SKIPPED: capacity]" : "",
                                er.structure_skipped_grid ? " [grid overflow: parent skipped]" : "");
                }
            }
        }
    }
#ifdef IGS_WITH_CUDA
    if (pend_have && gsess && gsess->flush_losses_wait(pend_ring, pend_k, pend_lsum)) {
        double sp = 0.0;
        for (int bi2 = 0; bi2 < pend_k; bi2++) {
            const double vl = upstream_loss_cuda_finish(&pend_lsum[(size_t)bi2 * 3], pend_W, pend_H, o.lambda_dssim,
                                                        o.lambda_l2);
            if (std::isfinite(vl)) sp += vl;
        }
        losses.push_back(sp / (double)pend_k);
    }
    pend_have = false;
#endif
    if (t_ev_all > 0.0)
        std::printf("[time] events=%.2fs (download=%.2f apply=%.2f upload=%.2f)\n", t_ev_all, t_ev_dl, t_ev_apply,
                    t_ev_up);
#ifdef IGS_WITH_CUDA
    if (gsess) {
        gsess->download_params(g);
        delete gsess;
    }
#endif
    g_igs_active_sh_degree = -1;

    if (g_freq_cnt[0] || g_freq_cnt[1])
        std::printf("[freq] host path %.0f ms / %ld passes | device path %.0f ms / %ld passes\n", g_freq_ms[0],
                    g_freq_cnt[0], g_freq_ms[1], g_freq_cnt[1]);
    res.gaussians_final = g.n;
    res.seconds = now_seconds() - t0;
    if (!losses.empty()) {
        res.first_loss = losses.front();
        const int kk = std::min<int>(10, (int)losses.size());
        double s = 0.0;
        for (int i = (int)losses.size() - kk; i < (int)losses.size(); i++) s += losses[(size_t)i];
        res.last_loss = s / kk;
    }
    return res;
}
