// threads_equiv.cpp — multi-thread CPU rasterizer must match the single-thread reference:
// forward is bit-identical per pixel; backward differs only by float summation order.
#include "../src/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static Camera make_cam(int W, int H) {
    Camera c;
    c.width = W; c.height = H;
    c.fx = 1.2f * W; c.fy = 1.2f * W; c.cx = 0.5f * W; c.cy = 0.5f * H;
    const float yaw = 0.18f, pitch = -0.1f;
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
    float Ry[9] = {cy, 0, sy, 0, 1, 0, -sy, 0, cy}, Rx[9] = {1, 0, 0, 0, cp, -sp, 0, sp, cp}, R[9];
    mm3(Ry, Rx, R);
    for (int i = 0; i < 9; i++) c.R[i] = R[i];
    c.t[0] = 0.05f; c.t[1] = -0.03f; c.t[2] = 6.0f;
    return c;
}

int main() {
    const int W = 44, H = 32, N = 8;
    Camera cam = make_cam(W, H);
    std::mt19937 rng(20261226u);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    Gaussians g;
    g.alloc(N, 3);
    const int rest = g.rest_count();
    for (int i = 0; i < N; i++) {
        g.mean[3 * i + 0] = 0.32f * u(rng);
        g.mean[3 * i + 1] = 0.28f * u(rng);
        g.mean[3 * i + 2] = 0.22f * u(rng);
        for (int k = 0; k < 3; k++) g.log_scale[3 * i + k] = std::log(0.15f) + 0.25f * u(rng);
        g.quat[4 * i + 0] = 1.f;
        for (int k = 1; k < 4; k++) g.quat[4 * i + k] = 0.2f * u(rng);
        g.opacity_logit[i] = 0.8f + 0.4f * u(rng);
        for (int k = 0; k < 3; k++) g.f_dc[3 * i + k] = 0.5f * u(rng);
        for (int k = 0; k < rest; k++) g.f_rest[(size_t)i * rest + k] = 0.2f * u(rng);
    }
    std::vector<float> gt((size_t)W * H * 3);
    std::uniform_real_distribution<float> ug(0.15f, 0.85f);
    for (auto& v : gt) v = ug(rng);
    LossConfig lc;
    lc.ssim_weight = 0.2f;

    g_igs_smooth = false;
    std::vector<float> out1((size_t)W * H * 3), outN((size_t)W * H * 3);
    Grads g1, gN;
    g_igs_threads = 1;
    double l1 = raster_step(kBackendCpu, g, cam, gt.data(), out1.data(), &g1, lc);
    g_igs_threads = 0;  // auto = hardware_concurrency
    double lN = raster_step(kBackendCpu, g, cam, gt.data(), outN.data(), &gN, lc);
    g_igs_threads = 4;
    std::vector<float> out4((size_t)W * H * 3);
    Grads g4;
    double l4 = raster_step(kBackendCpu, g, cam, gt.data(), out4.data(), &g4, lc);

    double img_diff4 = 0.0, img_diffN = 0.0;
    for (size_t i = 0; i < out1.size(); i++) {
        img_diff4 = std::max(img_diff4, (double)std::fabs(out1[i] - out4[i]));
        img_diffN = std::max(img_diffN, (double)std::fabs(out1[i] - outN[i]));
    }
    auto gdiff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0;
        for (size_t i = 0; i < a.size(); i++) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
        return m;
    };
    double gd4 = std::max({gdiff(g1.mean, g4.mean), gdiff(g1.log_scale, g4.log_scale), gdiff(g1.quat, g4.quat),
                           gdiff(g1.opacity_logit, g4.opacity_logit), gdiff(g1.f_dc, g4.f_dc),
                           gdiff(g1.f_rest, g4.f_rest)});
    double gdN = std::max({gdiff(g1.mean, gN.mean), gdiff(g1.log_scale, gN.log_scale), gdiff(g1.quat, gN.quat),
                           gdiff(g1.opacity_logit, gN.opacity_logit), gdiff(g1.f_dc, gN.f_dc),
                           gdiff(g1.f_rest, gN.f_rest)});
    std::printf("loss: 1t=%.9f 4t=%.9f auto=%.9f\n", l1, l4, lN);
    std::printf("forward max abs diff: 4t=%.3e auto=%.3e\n", img_diff4, img_diffN);
    std::printf("grads   max abs diff: 4t=%.3e auto=%.3e\n", gd4, gdN);

    const bool ok = img_diff4 == 0.0 && img_diffN == 0.0 && std::fabs(l1 - l4) < 1e-12 && std::fabs(l1 - lN) < 1e-12 &&
                    gd4 < 1e-6 && gdN < 1e-6;
    std::printf(ok ? "THREADS_EQUIV PASS\n" : "THREADS_EQUIV FAIL\n");
    g_igs_threads = 1;
    return ok ? 0 : 1;
}