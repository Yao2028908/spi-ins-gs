// bench_ops.cpp — 逐算子 CUDA 基准：直接驱动 GpuUpstreamSession::view_step 的真实热路径。
//
// 用法: ./bin/bench_ops [W=1920] [H=1080] [N=200000] [views=30] [deg=3] [wall]
//   * 每个 view = 一次完整训练步（project -> depth sort -> tile binning -> forward -> loss ->
//     backward -> chain -> stats），与 Elias 训练时完全一致。
//   * 想拿到分阶段耗时，设置 IGS_PROFILE=1（必要时 IGS_PROFILE_EVERY=N）。
//   * 末尾的 `wall` 参数打印纯墙钟吞吐（不含 cudaEvent 开销）。
// 场景：随机椭球高斯云 + 单相机（fx=fy=1.1W），gt 为随机噪声图，因此 loss 数值无意义，只看速度。
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "igs.h"
#include "raster.h"
#include "structure.h"
#include "train_cuda.h"
#include "upstream.h"

int main(int argc, char** argv) {
    const int W = argc > 1 ? std::atoi(argv[1]) : 1920;
    const int H = argc > 2 ? std::atoi(argv[2]) : 1080;
    const int N = argc > 3 ? std::atoi(argv[3]) : 200000;
    const int views = argc > 4 ? std::atoi(argv[4]) : 30;
    const int deg = argc > 5 ? std::atoi(argv[5]) : 3;

    Gaussians g;
    g.alloc(N, deg);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (int i = 0; i < N; i++) {
        g.mean[3 * i + 0] = 2.5f * u(rng);
        g.mean[3 * i + 1] = 1.5f * u(rng);
        g.mean[3 * i + 2] = 1.5f * u(rng);
        for (int k = 0; k < 3; k++) g.log_scale[3 * i + k] = std::log(0.02f) + 0.25f * u(rng);
        g.quat[4 * i + 0] = 1.f;
        g.opacity_logit[i] = 0.5f;
        for (int k = 0; k < 3; k++) g.f_dc[3 * i + k] = 0.4f * u(rng);
        const size_t rest = (size_t)g.rest_count();
        for (size_t k = 0; k < rest; k++) g.f_rest[(size_t)i * rest + k] = 0.02f * u(rng);
    }

    Camera cam{};
    cam.width = W;
    cam.height = H;
    cam.fx = 1.1f * (float)W;
    cam.fy = 1.1f * (float)W;
    cam.cx = 0.5f * (float)W;
    cam.cy = 0.5f * (float)H;
    cam.R[0] = 1.f; cam.R[4] = 1.f; cam.R[8] = 1.f;
    cam.t[0] = 0.f; cam.t[1] = 0.f; cam.t[2] = 2.5f;

    std::vector<float> gt((size_t)W * H * 3);
    for (auto& v : gt) v = 0.5f + 0.1f * u(rng);

    UpstreamOpts o;
    UpstreamAdam adam;
    adam.init(g, o);
    UpstreamDensifyStats stats;
    stats.resize(N);

    double sink = 0.0;
    {
        GpuUpstreamSession sess(o);
        sess.upload(g, adam, stats);
        const float pgs = pixel_gradient_scale(W * H);
        // warmup
        for (int v = 0; v < 3; v++)
            sink += sess.view_step(g, cam, gt.data(), deg, 0.2f, 6.0f, 1.f, true, pgs, nullptr);
        cudaDeviceSynchronize();
        auto t0 = std::chrono::steady_clock::now();
        for (int v = 0; v < views; v++)
            sink += sess.view_step(g, cam, gt.data(), deg, 0.2f, 6.0f, 1.f, true, pgs, nullptr);
        cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)views;
        std::printf("bench_ops: %dx%d  N=%d  deg=%d  views=%d  ->  %.3f ms/view  (%.1f views/s)\n", W, H, N, deg,
                    views, ms, 1000.0 / ms);
    }
    std::printf("(sink=%.6f)\n", sink);
    return 0;
}
