// densify_check.cpp — adaptive density control (clone / split / prune / opacity reset) correctness.
// 1) unit checks of prune_gaussians / reset_opacity / densify_step bookkeeping
// 2) end-to-end: a 6-blob target initialised from only 3 Gaussians cannot be fitted well without
//    densification; with densify enabled the count grows and the final loss must beat the
//    no-densify baseline.
#include "../src/densify.h"
#include "../src/pipeline.h"
#include "../src/train_core.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static Camera make_cam(int W, int H) {
    Camera c;
    c.width = W; c.height = H;
    c.fx = 1.3f * W; c.fy = 1.3f * W; c.cx = 0.5f * W; c.cy = 0.5f * H;
    for (int i = 0; i < 9; i++) c.R[i] = (i % 4 == 0) ? 1.f : 0.f;
    c.t[2] = 6.f;
    return c;
}

int main() {
    int fails = 0;

    // ---- 1) unit checks ----
    {
        Gaussians g;
        g.alloc(4, 1);
        // g0: fine; g1: opacity 0.001 (prune); g2: huge scale (prune); g3: opaque, big screen grad
        g.opacity_logit[0] = 2.f; g.opacity_logit[1] = -6.9f; g.opacity_logit[2] = 2.f; g.opacity_logit[3] = 2.f;
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 3; k++) g.log_scale[3 * i + k] = std::log(0.1f);
        g.log_scale[3 * 2 + 0] = std::log(5.f);  // > 0.1 * extent(=1)
        DensifyConfig cfg;  // defaults: min_opacity 0.005, max_scale_frac 0.1, percent_dense 0.01
        DensifyStats st = prune_gaussians(g, 1.0f, cfg);
        std::printf("prune unit: before=%d after=%d pruned=%d (expect 4->2, 2)\n", st.before, st.after, st.pruned);
        if (st.after != 2 || st.pruned != 2 || g.n != 2) fails++;

        // reset_opacity
        int nreset = reset_opacity(g, 0.01f);
        for (int i = 0; i < g.n; i++)
            if (std::fabs(sigmoidf_(g.opacity_logit[i]) - 0.01f) > 1e-5f) fails++;
        std::printf("reset_opacity: n=%d\n", nreset);

        // densify_step: gaussians with grad > threshold should clone (scale small) or split (scale large)
        Gaussians h;
        h.alloc(3, 1);
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 3; k++) h.log_scale[3 * i + k] = std::log(0.05f);
        for (int i = 0; i < 3; i++) h.opacity_logit[i] = 2.f;
        // make h1 split-worthy (scale 0.05 > percent_dense*extent = 0.01*1)
        std::vector<float> stat = {1e-3f, 1e-3f, 0.f};  // g2 below threshold
        DensifyConfig d2;
        d2.grad_threshold = 2e-4f;
        d2.percent_dense = 0.01f;
        d2.max_gaussians = 100;
        std::mt19937 rng(5);
        DensifyStats s2 = densify_step(h, stat, 1.0f, d2, rng);
        std::printf("densify unit: before=%d after=%d cloned=%d split=%d pruned=%d\n", s2.before, s2.after, s2.cloned,
                    s2.split, s2.pruned);
        // g0,g1 (grad 1e-3 > thresh, scale 0.05 > 0.01*1) -> split each (1 -> 2 children); g2 keep
        if (s2.split != 2 || s2.cloned != 0 || s2.pruned != 0 || s2.after != 5 || h.n != 5) fails++;
        std::printf(fails == 0 ? "[unit] OK\n" : "[unit] FAIL\n");
    }

    // ---- 2) end-to-end ----
    // Target: a 3x3 grid of small coloured Gaussians. Initial model: only 3 gray Gaussians.
    // Without densification 3 Gaussians cannot cover 9 separate blobs; with clone/split enabled
    // the population must grow and reach a clearly lower loss.
    const int W = 48, H = 40;
    Camera cam = make_cam(W, H);
    const int GTN = 9;
    Gaussians gt;
    gt.alloc(GTN, 0);
    for (int i = 0; i < GTN; i++) {
        const float gx = (float)(i % 3 - 1) * 0.30f;
        const float gy = (float)(i / 3 - 1) * 0.26f;
        gt.mean[3 * i + 0] = gx;
        gt.mean[3 * i + 1] = gy;
        gt.mean[3 * i + 2] = 0.04f * ((i % 3) - 1);
        for (int k = 0; k < 3; k++) gt.log_scale[3 * i + k] = std::log(0.085f);
        gt.quat[4 * i + 0] = 1.f;
        gt.opacity_logit[i] = 1.5f;
        // 9 distinct colours
        const float r = (float)(i % 3) / 2.f, gch = (float)((i / 3) % 3) / 2.f, bl = (float)((i + i / 3) % 3) / 2.f;
        gt.f_dc[3 * i + 0] = (0.15f + 0.75f * r - 0.5f) / SH_C0;
        gt.f_dc[3 * i + 1] = (0.15f + 0.75f * gch - 0.5f) / SH_C0;
        gt.f_dc[3 * i + 2] = (0.15f + 0.75f * bl - 0.5f) / SH_C0;
    }
    std::vector<float> target((size_t)W * H * 3);
    {
        Projection pj;
        build_proj(gt, cam, pj);
        raster_forward_cpu(pj, W, H, target.data());
    }
    // initial points: 3 blobs (indices 0, 4, 8), gray
    const int subset[3] = {0, 4, 8};
    std::vector<float> xyz(3 * 3), rgb(3 * 3, 0.5f);
    for (int k = 0; k < 3; k++) {
        xyz[3 * k + 0] = gt.mean[3 * subset[k] + 0];
        xyz[3 * k + 1] = gt.mean[3 * subset[k] + 1];
        xyz[3 * k + 2] = gt.mean[3 * subset[k] + 2];
    }

    auto run = [&](bool densify, TrainResult& out) {
        Gaussians g;
        init_from_points(g, xyz, rgb, 1.0f, 11, 0);
        // start small (blob-sized) and semi-transparent so splits can migrate to uncovered blobs
        for (int i = 0; i < g.n; i++) {
            for (int k = 0; k < 3; k++) g.log_scale[3 * i + k] = std::log(0.09f);
            g.opacity_logit[i] = 0.5f;
        }
        TrainConfig cfg;
        cfg.iterations = 240;
        cfg.lr_xyz = 2.2e-3f; cfg.lr_fdc = 6.0e-3f; cfg.lr_opacity = 0.04f; cfg.lr_scale = 0.012f; cfg.lr_quat = 2e-3f;
        cfg.seed = 3; cfg.verbose = false; cfg.log_every = 1000;
        cfg.loss.ssim_weight = 0.0f;
        cfg.densify.enabled = densify;
        cfg.densify.from_iter = 20;
        cfg.densify.until_iter = 180;
        cfg.densify.interval = 20;
        cfg.densify.grad_threshold = 2e-4f;
        cfg.densify.percent_dense = 0.05f;   // 0.05 * extent(~0.6) = 0.03 < 0.09 -> split
        cfg.densify.max_gaussians = 64;
        cfg.densify.min_opacity = 0.005f;
        cfg.densify.max_scale_frac = 0.4f;
        cfg.threads = 1;
        const std::vector<Camera> cams(1, cam);
        const std::vector<std::vector<float>> images(1, target);
        out = train_loop(g, cams, images, cfg, kBackendCpu);
    };

    TrainResult off, on;
    run(false, off);
    run(true, on);
    std::printf("no-densify: last_loss=%.6f gaussians=%d->%d\n", off.last_loss, off.gaussians_initial, off.gaussians_final);
    std::printf("densify   : last_loss=%.6f gaussians=%d->%d events=%d cloned=%d split=%d pruned=%d\n", on.last_loss,
                on.gaussians_initial, on.gaussians_final, on.densify_events, on.total_cloned, on.total_split,
                on.total_pruned);
    std::printf("densify gain: %.1f%% lower loss than no-densify\n", 100.0 * (1.0 - on.last_loss / off.last_loss));

    bool ok = true;
    if (on.iterations_done != 240 || off.iterations_done != 240) ok = false;
    if (on.gaussians_final <= on.gaussians_initial) ok = false;
    if (on.total_cloned + on.total_split == 0) ok = false;
    if (on.last_loss >= 0.85 * off.last_loss) ok = false;
    if (on.gaussians_final >= 64 + 8) ok = false;  // cap respected during densify
    if (on.gaussians_final != on.gaussians_initial + on.total_cloned + on.total_split - on.total_pruned) ok = false;
    std::printf(ok ? "DENSIFY_CHECK PASS\n" : "DENSIFY_CHECK FAIL\n");
    return (ok && fails == 0) ? 0 : 1;
}