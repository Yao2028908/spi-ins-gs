// cuda_kernel_sim.cpp — runs the *actual* CUDA kernel source (src/raster_kernel.cuh) thread-by-thread
// on the CPU (IGS_CUDA_SIM shims) and diffs its render / loss / gradients against the CPU reference
// rasterizer (raster_cpu.cpp). Gives numerical confidence in the CUDA kernels without a GPU.
// Exercises the v0.2 split kernels: forward kernel -> host loss (L1 + D-SSIM) -> backward kernel,
// with SH degree 3 colors and both smooth=0 (production heuristics) and smooth=1 paths.
#include "../src/pipeline.h"

#define IGS_CUDA_SIM 1
#include "../src/raster_kernel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static Camera make_cam(int W, int H) {
    Camera c;
    c.width = W; c.height = H;
    c.fx = 1.15f * W; c.fy = 1.15f * W;
    c.cx = 0.5f * W; c.cy = 0.5f * H;
    const float yaw = 0.18f, pitch = -0.09f;
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
    float Ry[9] = {cy, 0, sy, 0, 1, 0, -sy, 0, cy};
    float Rx[9] = {1, 0, 0, 0, cp, -sp, 0, sp, cp};
    float R[9];
    mm3(Ry, Rx, R);
    for (int i = 0; i < 9; i++) c.R[i] = R[i];
    c.t[0] = 0.1f; c.t[1] = -0.05f; c.t[2] = 5.0f;
    return c;
}

static int run_case(const char* name, int smooth_flag, float ssim_weight) {
    const int W = 44, H = 32, N = 9;
    Camera cam = make_cam(W, H);
    Gaussians g;
    g.alloc(N, 3);
    const int rest = g.rest_count();
    std::mt19937 rng(20261226u);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (int i = 0; i < N; i++) {
        g.mean[3 * i + 0] = 0.35f * u(rng);
        g.mean[3 * i + 1] = 0.3f * u(rng);
        g.mean[3 * i + 2] = 0.25f * u(rng);
        for (int k = 0; k < 3; k++) g.log_scale[3 * i + k] = std::log(0.20f) + 0.3f * u(rng);
        g.quat[4 * i + 0] = 1.f;
        for (int k = 1; k < 4; k++) g.quat[4 * i + k] = 0.25f * u(rng);
        g.opacity_logit[i] = 0.6f * u(rng);
        for (int k = 0; k < 3; k++) g.f_dc[3 * i + k] = 0.5f * u(rng);
        for (int k = 0; k < rest; k++) g.f_rest[(size_t)i * rest + k] = 0.12f * u(rng);
    }
    std::vector<float> gt((size_t)W * H * 3);
    std::uniform_real_distribution<float> ug(0.15f, 0.85f);
    for (auto& v : gt) v = ug(rng);

    LossConfig lc;
    lc.ssim_weight = ssim_weight;

    // ---- CPU reference ----
    g_igs_smooth = (smooth_flag != 0);
    g_igs_threads = 1;
    std::vector<float> out_cpu((size_t)W * H * 3);
    Grads gcpu;
    double loss_cpu = raster_step(kBackendCpu, g, cam, gt.data(), out_cpu.data(), &gcpu, lc);

    // ---- simulated CUDA kernels ----
    Projection pj;
    build_proj(g, cam, pj);
    std::vector<float> mx(N), my(N), cA(N), cB(N), cC(N), rad(N), op(N), r0(N), r1(N), r2(N);
    std::vector<unsigned char> valid(N);
    for (int i = 0; i < N; i++) {
        mx[i] = pj.proj[i].mx; my[i] = pj.proj[i].my;
        cA[i] = pj.proj[i].conic[0]; cB[i] = pj.proj[i].conic[1]; cC[i] = pj.proj[i].conic[2];
        rad[i] = pj.proj[i].radius; op[i] = pj.proj[i].opacity;
        r0[i] = pj.proj[i].color[0]; r1[i] = pj.proj[i].color[1]; r2[i] = pj.proj[i].color[2];
        valid[i] = (unsigned char)pj.proj[i].valid;
    }
    std::vector<int> order = pj.order;

    blockDim.x = 256; blockDim.y = 1; blockDim.z = 1;
    const int npix = W * H;
    std::vector<float> out_sim((size_t)W * H * 3, 0.f);
    for (int idx = 0; idx < npix; idx++) {
        threadIdx.x = idx % 256; threadIdx.y = 0; threadIdx.z = 0;
        blockIdx.x = idx / 256; blockIdx.y = 0; blockIdx.z = 0;
        raster_kernel_forward(W, H, N, order.data(), mx.data(), my.data(), cA.data(), cB.data(), cC.data(),
                              rad.data(), op.data(), r0.data(), r1.data(), r2.data(), valid.data(), smooth_flag,
                              out_sim.data());
    }
    std::vector<float> d_out((size_t)W * H * 3);
    const double loss_sim = compute_loss(out_sim.data(), gt.data(), W, H, lc, d_out.data());
    std::vector<float> dcol(N * 3, 0.f), dop(N, 0.f), dm2d(N * 2, 0.f), dconic(N * 3, 0.f), dm2d_abs(N * 2, 0.f);
    std::vector<unsigned char> hit(N, 0);
    for (int idx = 0; idx < npix; idx++) {
        threadIdx.x = idx % 256; threadIdx.y = 0; threadIdx.z = 0;
        blockIdx.x = idx / 256; blockIdx.y = 0; blockIdx.z = 0;
        raster_kernel_backward(W, H, N, order.data(), mx.data(), my.data(), cA.data(), cB.data(), cC.data(),
                               rad.data(), op.data(), r0.data(), r1.data(), r2.data(), valid.data(), smooth_flag,
                               d_out.data(), dcol.data(), dop.data(), dm2d.data(), dconic.data(), dm2d_abs.data(),
                               hit.data());
    }
    Grads gsim;
    chain_grads(g, cam, pj, dcol, dop, dm2d, dconic, gsim, &dm2d_abs, &hit);

    double img_diff = 0.0;
    for (size_t i = 0; i < out_cpu.size(); i++) img_diff = std::max(img_diff, (double)std::fabs(out_cpu[i] - out_sim[i]));
    const double loss_diff = std::fabs(loss_cpu - loss_sim);
    auto cmp = [&](const char* nm, const std::vector<float>& a, const std::vector<float>& b) {
        double max_abs = 0.0;
        for (size_t i = 0; i < a.size(); i++) max_abs = std::max(max_abs, std::fabs((double)a[i] - (double)b[i]));
        std::printf("    %-11s max_abs=%.3e\n", nm, max_abs);
        return max_abs;
    };
    std::printf("== %s (smooth=%d ssim=%.2f) ==\n", name, smooth_flag, ssim_weight);
    std::printf("  loss cpu=%.8f sim=%.8f diff=%.3e\n", loss_cpu, loss_sim, loss_diff);
    std::printf("  image max abs diff = %.3e\n", img_diff);
    double worst = 0.0;
    worst = std::max(worst, cmp("mean", gcpu.mean, gsim.mean));
    worst = std::max(worst, cmp("log_scale", gcpu.log_scale, gsim.log_scale));
    worst = std::max(worst, cmp("quat", gcpu.quat, gsim.quat));
    worst = std::max(worst, cmp("opacity", gcpu.opacity_logit, gsim.opacity_logit));
    worst = std::max(worst, cmp("f_dc", gcpu.f_dc, gsim.f_dc));
    worst = std::max(worst, cmp("f_rest", gcpu.f_rest, gsim.f_rest));
    const bool ok = (img_diff == 0.0) && (loss_diff == 0.0) && (worst < 1e-6);
    std::printf("  -> %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    int fails = 0;
    fails += run_case("production heuristics + L1/D-SSIM", 0, 0.3f);
    fails += run_case("smooth mode, L1 only", 1, 0.0f);
    g_igs_smooth = false;
    std::printf(fails == 0 ? "KERNEL_SIM PASS (CUDA kernel math == CPU reference)\n" : "KERNEL_SIM FAIL\n");
    return fails == 0 ? 0 : 1;
}