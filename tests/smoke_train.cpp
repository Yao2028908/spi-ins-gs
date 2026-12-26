// smoke_train.cpp — end-to-end CPU training smoke test on a synthetic in-memory scene (v0.2 API).
// 1) build a "ground-truth" scene of 6 coloured Gaussians, render it (forward-only) as the target image
// 2) initialise a degraded copy (jittered positions, gray colours, wrong scales/opacity) via init_from_points
// 3) run train_loop (Adam + L1) and require the loss to drop substantially
#include "../src/pipeline.h"
#include "../src/train_core.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    const int W = 40, H = 30;
    Camera cam;
    cam.width = W; cam.height = H;
    cam.fx = 1.3f * W; cam.fy = 1.3f * W;
    cam.cx = 0.5f * W; cam.cy = 0.5f * H;
    for (int i = 0; i < 9; i++) cam.R[i] = (i % 4 == 0) ? 1.f : 0.f;  // identity
    cam.t[0] = 0.f; cam.t[1] = 0.f; cam.t[2] = 6.f;

    const int N = 6;
    Gaussians gt;
    gt.alloc(N, 0);
    struct Def { float x, y, r, g, b; };
    const Def defs[N] = {
        {-0.36f, -0.18f, 0.85f, 0.20f, 0.20f},
        {-0.12f, 0.12f, 0.20f, 0.80f, 0.25f},
        {0.10f, -0.14f, 0.20f, 0.30f, 0.85f},
        {0.34f, 0.16f, 0.85f, 0.80f, 0.20f},
        {0.00f, 0.02f, 0.75f, 0.25f, 0.80f},
        {0.24f, -0.22f, 0.15f, 0.80f, 0.80f},
    };
    std::vector<float> xyz(N * 3), rgb(N * 3);
    for (int i = 0; i < N; i++) {
        gt.mean[3 * i + 0] = defs[i].x;
        gt.mean[3 * i + 1] = defs[i].y;
        gt.mean[3 * i + 2] = 0.05f * ((i % 3) - 1);
        for (int k = 0; k < 3; k++) gt.log_scale[3 * i + k] = std::log(0.17f);
        gt.quat[4 * i + 0] = 1.f;
        gt.quat[4 * i + 1] = 0.1f * ((i % 2) ? 1.f : -1.f);
        gt.quat[4 * i + 2] = 0.05f * ((i % 3) - 1);
        gt.quat[4 * i + 3] = 0.f;
        gt.opacity_logit[i] = 1.2f;
        gt.f_dc[3 * i + 0] = (defs[i].r - 0.5f) / SH_C0;
        gt.f_dc[3 * i + 1] = (defs[i].g - 0.5f) / SH_C0;
        gt.f_dc[3 * i + 2] = (defs[i].b - 0.5f) / SH_C0;
    }
    std::vector<float> target((size_t)W * H * 3);
    {
        Projection pj;
        build_proj(gt, cam, pj);
        raster_forward_cpu(pj, W, H, target.data());
    }
    std::printf("target rendered\n");

    // degraded initialisation: jittered positions, gray colours, wrong scale/opacity
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> jit(-0.035f, 0.035f);
    for (int i = 0; i < N; i++) {
        xyz[3 * i + 0] = gt.mean[3 * i + 0] + jit(rng);
        xyz[3 * i + 1] = gt.mean[3 * i + 1] + jit(rng);
        xyz[3 * i + 2] = gt.mean[3 * i + 2];
        rgb[3 * i + 0] = rgb[3 * i + 1] = rgb[3 * i + 2] = 0.5f;
    }
    Gaussians g;
    init_from_points(g, xyz, rgb, 1.9f, 7, 0);  // larger scales than GT
    for (int i = 0; i < N; i++) g.opacity_logit[i] = 0.f;  // 0.5 vs GT 0.77

    TrainConfig cfg;
    cfg.iterations = 250;
    cfg.lr_xyz = 2.0e-3f;   // toy scene: larger than the 3DGS default to converge in 250 iters
    cfg.lr_fdc = 6.0e-3f;
    cfg.lr_opacity = 0.04f;
    cfg.lr_scale = 0.012f;
    cfg.lr_quat = 2.0e-3f;
    cfg.log_every = 50;
    cfg.verbose = true;
    cfg.loss.ssim_weight = 0.0f;
    cfg.threads = 1;

    const std::vector<Camera> cams(1, cam);
    const std::vector<std::vector<float>> images(1, target);
    TrainResult res = train_loop(g, cams, images, cfg, kBackendCpu);

    std::printf("smoke: first_loss=%.6f  last_loss=%.6f  iters=%d  time=%.2fs\n",
                res.first_loss, res.last_loss, res.iterations_done, res.seconds);
    const bool ok = (res.iterations_done == cfg.iterations) && std::isfinite(res.last_loss) &&
                    (res.last_loss < 0.35 * res.first_loss) && (res.last_loss < 0.03);
    std::printf(ok ? "SMOKE PASS (loss dropped %.1f%%)\n" : "SMOKE FAIL\n",
                100.0 * (1.0 - res.last_loss / std::max(1e-12, res.first_loss)));
    return ok ? 0 : 1;
}