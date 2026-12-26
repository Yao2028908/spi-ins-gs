// bench.cpp — 合成场景前向+反向+loss 的吞吐基准（仅供参考，不是正式性能承诺）。
// 用法: ./bin/bench [threads=0(auto)] [W=320] [H=240] [N=5000] [ref]
//   `ref` 用旧的全局扫描参考后端（kBackendCpuRef）做对照；默认走瓦片后端（kBackendCpu）。
#include "pipeline.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 0;
    const int W = argc > 2 ? std::atoi(argv[2]) : 320;
    const int H = argc > 3 ? std::atoi(argv[3]) : 240;
    const int N = argc > 4 ? std::atoi(argv[4]) : 5000;
    const bool ref = argc > 5 && std::string(argv[5]) == "ref";
    const RenderBackend& be = ref ? kBackendCpuRef : kBackendCpu;
    Camera cam{};
    cam.width = W; cam.height = H;
    cam.fx = 1.1f * W; cam.fy = 1.1f * W; cam.cx = W / 2.f; cam.cy = H / 2.f;
    cam.R[0] = 1; cam.R[4] = 1; cam.R[8] = 1; cam.t[2] = 2.0f;
    Gaussians g; g.alloc(N, 3);
    std::mt19937 rng(1); std::uniform_real_distribution<float> u(-1.f, 1.f);
    const size_t rest = g.f_rest.size() / (size_t)N;
    for (int i = 0; i < N; i++) {
        g.mean[3*i] = 0.8f*u(rng); g.mean[3*i+1] = 0.6f*u(rng); g.mean[3*i+2] = 0.5f*u(rng);
        for (int k = 0; k < 3; k++) g.log_scale[3*i+k] = std::log(0.03f) + 0.3f*u(rng);
        g.quat[4*i] = 1.f; g.opacity_logit[i] = 0.3f;
        for (int k = 0; k < 3; k++) g.f_dc[3*i+k] = 0.4f*u(rng);
        for (size_t k = 0; k < rest; k++) g.f_rest[(size_t)i*rest + k] = 0.05f*u(rng);
    }
    std::vector<float> gt((size_t)W*H*3, 0.5f), out((size_t)W*H*3);
    Grads gr; LossConfig lc; lc.ssim_weight = 0.2f;
    g_igs_threads = threads;
    raster_step(be, g, cam, gt.data(), out.data(), nullptr, lc); // 预热
    const int iters = 3;
    auto t0 = std::chrono::steady_clock::now();
    double loss = 0;
    for (int it = 0; it < iters; it++) loss = raster_step(be, g, cam, gt.data(), out.data(), &gr, lc);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::printf("bench[%s]: %dx%d, N=%d, threads=%d, SH3, fwd+bwd+loss(L1+0.2SSIM) = %.1f ms/iter (%.2f it/s), loss=%.4f\n",
                be.name, W, H, N, threads, ms, 1000.0/ms, loss);
    return 0;
}
