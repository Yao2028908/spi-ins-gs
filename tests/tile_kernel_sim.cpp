// tile_kernel_sim.cpp — runs the *actual* tiled CUDA kernels (raster_kernel_tile_forward/backward in
// src/raster_kernel.cuh) thread-by-thread on the CPU (IGS_CUDA_SIM shims) and diffs against the
// tiled CPU rasterizer: forward render (bitwise), loss, gradients (bitwise with 1 CPU thread).
#include "../src/pipeline.h"

#define IGS_CUDA_SIM 1
#include "../src/raster_kernel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    const int W = 67, H = 53, N = 48;
    Camera cam{};
    cam.width = W; cam.height = H;
    cam.fx = 1.2f * W; cam.fy = 1.2f * W; cam.cx = 0.5f * W; cam.cy = 0.5f * H;
    for (int i = 0; i < 9; i++) cam.R[i] = 0.f;
    cam.R[0] = 1; cam.R[4] = 1; cam.R[8] = 1;
    cam.t[2] = 3.5f;
    const float yaw = 0.15f; cam.R[0] = std::cos(yaw); cam.R[2] = std::sin(yaw); cam.R[6] = -std::sin(yaw); cam.R[8] = std::cos(yaw);

    Gaussians g; g.alloc(N, 3);
    std::mt19937 rng(424242u); std::uniform_real_distribution<float> u(-1.f, 1.f);
    const int rest = g.rest_count();
    for (int i = 0; i < N; i++) {
        g.mean[3*i] = 1.1f * u(rng); g.mean[3*i+1] = 0.9f * u(rng); g.mean[3*i+2] = 0.6f * u(rng);
        for (int k = 0; k < 3; k++) g.log_scale[3*i+k] = std::log(0.05f + 0.03f * std::fabs(u(rng)));
        g.quat[4*i] = 1.f; for (int k = 1; k < 4; k++) g.quat[4*i+k] = 0.3f * u(rng);
        g.opacity_logit[i] = 0.5f * u(rng);
        for (int k = 0; k < 3; k++) g.f_dc[3*i+k] = 0.4f * u(rng);
        for (int k = 0; k < rest; k++) g.f_rest[(size_t)i*rest+k] = 0.08f * u(rng);
    }
    std::vector<float> gt((size_t)W*H*3); std::uniform_real_distribution<float> ug(0.1f, 0.9f);
    for (auto& v : gt) v = ug(rng);
    LossConfig lc; lc.ssim_weight = 0.25f;

    int fails = 0;
    for (int sweep = 0; sweep < 2; sweep++) {
        // sweep 0: production heuristics; sweep 1: smooth mode -> host uses naive path on CPU, but the
        // tile kernel itself is only defined for smooth=0 (bbox culling on). Only sweep 0 checks tiles.
        if (sweep == 1) break;
        g_igs_smooth = false;
        g_igs_threads = 1;
        std::vector<float> out_cpu((size_t)W*H*3);
        Grads gcpu;
        const double loss_cpu = raster_step(kBackendCpu, g, cam, gt.data(), out_cpu.data(), &gcpu, lc);

        Projection pj; build_proj(g, cam, pj);
        const int n = N;
        std::vector<float> mx(n), my(n), cA(n), cB(n), cC(n), rad(n), op(n), r0(n), r1(n), r2(n);
        for (int i = 0; i < n; i++) {
            mx[i] = pj.proj[i].mx; my[i] = pj.proj[i].my;
            cA[i] = pj.proj[i].conic[0]; cB[i] = pj.proj[i].conic[1]; cC[i] = pj.proj[i].conic[2];
            rad[i] = pj.proj[i].radius; op[i] = pj.proj[i].opacity;
            r0[i] = pj.proj[i].color[0]; r1[i] = pj.proj[i].color[1]; r2[i] = pj.proj[i].color[2];
        }
        const std::vector<int>& toff = pj.tiles.offsets;
        const std::vector<int>& tgid = pj.tiles.gid;
        const int tiles_x = pj.tiles.tiles_x;

        blockDim.x = 256; blockDim.y = 1; blockDim.z = 1;
        const int npix = W * H;
        std::vector<float> out_sim((size_t)W*H*3, 0.f);
        for (int idx = 0; idx < npix; idx++) {
            threadIdx.x = idx % 256; blockIdx.x = idx / 256;
            raster_kernel_tile_forward(W, H, tiles_x, toff.data(), tgid.data(), mx.data(), my.data(), cA.data(),
                                       cB.data(), cC.data(), rad.data(), op.data(), r0.data(), r1.data(), r2.data(),
                                       0, out_sim.data());
        }
        std::vector<float> d_out((size_t)W*H*3);
        const double loss_sim = compute_loss(out_sim.data(), gt.data(), W, H, lc, d_out.data());
        std::vector<float> dcol(N*3, 0.f), dop(N, 0.f), dm2d(N*2, 0.f), dconic(N*3, 0.f), dm2d_abs(N*2, 0.f);
    std::vector<unsigned char> hit(N, 0);
        for (int idx = 0; idx < npix; idx++) {
            threadIdx.x = idx % 256; blockIdx.x = idx / 256;
            raster_kernel_tile_backward(W, H, tiles_x, toff.data(), tgid.data(), mx.data(), my.data(), cA.data(),
                                        cB.data(), cC.data(), rad.data(), op.data(), r0.data(), r1.data(), r2.data(),
                                        0, d_out.data(), dcol.data(), dop.data(), dm2d.data(), dconic.data(), dm2d_abs.data(),
                                        hit.data());
        }
        Grads gsim;
        chain_grads(g, cam, pj, dcol, dop, dm2d, dconic, gsim, &dm2d_abs, &hit);

        double img_diff = 0.0;
        for (size_t i = 0; i < out_cpu.size(); i++) img_diff = std::max(img_diff, (double)std::fabs(out_cpu[i] - out_sim[i]));
        const double loss_diff = std::fabs(loss_cpu - loss_sim);
        double worst = 0.0;
        auto cmp = [&](const char* nm, const std::vector<float>& a, const std::vector<float>& b) {
            double m = 0.0;
            for (size_t i = 0; i < a.size(); i++) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
            std::printf("    %-11s max_abs=%.3e\n", nm, m);
            return m;
        };
        std::printf("== tiled CUDA kernels (CPU-sim) vs tiled CPU backend ==\n");
        std::printf("  loss cpu=%.8f sim=%.8f diff=%.3e\n", loss_cpu, loss_sim, loss_diff);
        std::printf("  image max abs diff = %.3e\n", img_diff);
        worst = std::max(worst, cmp("mean", gcpu.mean, gsim.mean));
        worst = std::max(worst, cmp("log_scale", gcpu.log_scale, gsim.log_scale));
        worst = std::max(worst, cmp("quat", gcpu.quat, gsim.quat));
        worst = std::max(worst, cmp("opacity", gcpu.opacity_logit, gsim.opacity_logit));
        worst = std::max(worst, cmp("f_dc", gcpu.f_dc, gsim.f_dc));
        worst = std::max(worst, cmp("f_rest", gcpu.f_rest, gsim.f_rest));
        const bool ok = (img_diff == 0.0) && (loss_diff == 0.0) && (worst == 0.0);
        std::printf("  -> %s\n", ok ? "PASS (bitwise)" : "FAIL");
        if (!ok) fails++;
    }
    std::printf(fails == 0 ? "TILE_KERNEL_SIM PASS (tiled CUDA kernel math == tiled CPU backend)\n" : "TILE_KERNEL_SIM FAIL\n");
    return fails == 0 ? 0 : 1;
}
