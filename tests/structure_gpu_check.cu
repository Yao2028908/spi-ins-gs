// structure_gpu_check.cu — parity + timing check: compute_structure_tensor (CPU) vs compute_structure_tensor_cuda.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef IGS_WITH_CUDA
#include "structure.h"

int g_igs_threads = 8;  // defined in main.cpp for the real binary; stub for this test

static void fill_test_image(std::vector<float>& img, int H, int W, int seed) {
    img.assign((size_t)H * W * 3, 0.f);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            const float fx = (float)x / (float)W, fy = (float)y / (float)H;
            float v = 0.5f + 0.25f * std::sin(6.2831853f * (3.f * fx + 2.f * fy + 0.13f * seed));
            v += 0.15f * std::cos(6.2831853f * (11.f * fx - 7.f * fy));
            if (x > W / 4 && x < W / 2 && y > H / 5 && y < H / 2) v += 0.35f;  // hard edge block
            if ((x / 5 + y / 3 + seed) % 7 == 0) v -= 0.12f;                   // texture stripes
            for (int c = 0; c < 3; c++) img[((size_t)y * W + x) * 3 + c] = std::fmin(1.f, std::fmax(0.f, v + 0.03f * c));
        }
    }
}

int main() {
    struct Case { int H, W; };
    const Case cases[] = {{80, 96}, {210, 160}, {480, 640}, {840, 1297}};
    bool all_ok = true;
    for (const Case& c : cases) {
        const int H = c.H, W = c.W;
        std::vector<float> img;
        fill_test_image(img, H, W, 1);
        StructureTensorMap cu, gpu;
        std::string e1, e2;
        const bool ok1 = compute_structure_tensor(img.data(), H, W, cu, &e1);
        const bool ok2 = compute_structure_tensor_cuda(img.data(), H, W, gpu, &e2);
        if (!ok1 || !ok2) {
            std::printf("FAIL %dx%d cpu=%d(%s) gpu=%d(%s)\n", H, W, (int)ok1, e1.c_str(), (int)ok2, e2.c_str());
            all_ok = false;
            continue;
        }
        double max_abs = 0.0, max_val = 0.0, sum_sq = 0.0;
        for (size_t i = 0; i < cu.f.size(); i++) {
            const double d = std::fabs((double)cu.f[i] - (double)gpu.f[i]);
            max_abs = std::max(max_abs, d);
            max_val = std::max(max_val, (double)std::fabs(cu.f[i]));
            sum_sq += d * d;
        }
        const double rms = std::sqrt(sum_sq / (double)cu.f.size());
        const double rel = max_abs / (max_val + 1e-9);
        const bool pass = rel < 2e-4 || max_abs < 2e-4;
        std::printf("%s %4dx%-4d  max_abs=%.3e  rms=%.3e  max_val=%.4f  rel=%.3e\n", pass ? "PASS" : "FAIL", H, W, max_abs,
                    rms, max_val, rel);
        if (!pass) all_ok = false;
    }
    // timing on the Mip-NeRF360 garden _4 resolution
    {
        const int H = 840, W = 1297;
        std::vector<float> img;
        fill_test_image(img, H, W, 2);
        StructureTensorMap m;
        for (int i = 0; i < 2; i++) compute_structure_tensor_cuda(img.data(), H, W, m, nullptr);  // warm-up
        clock_t t0 = clock();
        const int reps = 5;
        for (int i = 0; i < reps; i++) compute_structure_tensor_cuda(img.data(), H, W, m, nullptr);
        const double sec = (double)(clock() - t0) / CLOCKS_PER_SEC / reps;
        std::printf("garden_4 %dx%d CUDA: %.4f s/cam  -> 161 cams ~ %.2f s\n", H, W, sec, sec * 161);
    }
    std::printf("%s\n", all_ok ? "structure_gpu_check: ALL PASS" : "structure_gpu_check: FAILED");
    return all_ok ? 0 : 1;
}
#else
int main() {
    std::printf("structure_gpu_check: built without IGS_WITH_CUDA (skip)\n");
    return 0;
}
#endif