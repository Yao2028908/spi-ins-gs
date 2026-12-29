// Numerical check: fused SMEM loss vs the legacy multi-kernel loss chain.
// Compares both the scalar loss and the full d_img gradient on random inputs,
// including a non-multiple-of-16 resolution.  Build: make bin/loss_check
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "loss_cuda.h"

int main(int argc, char** argv) {
    const int W = argc > 1 ? atoi(argv[1]) : 63, H = argc > 2 ? atoi(argv[2]) : 41;
    const float ld = argc > 3 ? (float)atof(argv[3]) : 0.2f, ll2 = argc > 4 ? (float)atof(argv[4]) : 6.0f;
    const size_t np = (size_t)W * H;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> U(0.f, 1.f), U2(0.f, 2.f);
    std::vector<float> img(np * 3), gt(np * 3);
    for (size_t i = 0; i < np; i++)
        for (int c = 0; c < 3; c++) {
            img[i * 3 + c] = U2(rng);              // rendered may exceed 1 slightly
            gt[i * 3 + c] = 0.1f + 0.9f * U(rng);  // gt in [0.1,1]
        }
    float *d_img, *d_gt, *d1, *d2;
    cudaMalloc(&d_img, np * 3 * 4);
    cudaMalloc(&d_gt, np * 3 * 4);
    cudaMalloc(&d1, np * 3 * 4);
    cudaMalloc(&d2, np * 3 * 4);
    cudaMemcpy(d_img, img.data(), np * 3 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gt, gt.data(), np * 3 * 4, cudaMemcpyHostToDevice);
    cudaMemset(d1, 0, np * 3 * 4);
    cudaMemset(d2, 0, np * 3 * 4);

    const double lf = upstream_loss_cuda(d_img, d_gt, W, H, ld, ll2, d1, false);
    const double lg = upstream_loss_cuda(d_img, d_gt, W, H, ld, ll2, d2, true);
    std::vector<float> g1(np * 3), g2(np * 3);
    cudaMemcpy(g1.data(), d1, np * 3 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g2.data(), d2, np * 3 * 4, cudaMemcpyDeviceToHost);

    double mx = 0, mean = 0;
    int argmax = -1;
    for (size_t i = 0; i < np * 3; i++) {
        const double e = std::fabs((double)g1[i] - (double)g2[i]);
        mean += e;
        if (e > mx) {
            mx = e;
            argmax = (int)i;
        }
    }
    mean /= (double)(np * 3);
    double gmax = 0;
    for (size_t i = 0; i < np * 3; i++) gmax = std::fmax(gmax, std::fabs((double)g2[i]));
    std::printf("res %dx%d  lambda_dssim=%.3f lambda_l2=%.3f\n", W, H, ld, ll2);
    std::printf("loss   fused=%.9f legacy=%.9f  reldiff=%.3e\n", lf, lg, std::fabs(lf - lg) / std::fabs(lg));
    std::printf("d_img  maxabs=%.3e at %d  meanabs=%.3e  (|g|max=%.3e, rel=%.3e)\n", mx, argmax, mean, gmax,
                gmax > 0 ? mx / gmax : 0.0);

    // timing at 1080p and 4K
    const int sizes[2][2] = {{1920, 1080}, {3840, 2160}};
    for (int s = 0; s < 2; s++) {
        const int BW = sizes[s][0], BH = sizes[s][1];
        const size_t bn = (size_t)BW * BH * 3;
        std::vector<float> bi(bn), bg(bn);
        for (auto& v : bi) v = 0.3f + 0.5f * U(rng);
        for (auto& v : bg) v = 0.3f + 0.5f * U(rng);
        float *bimg, *bgt, *bd;
        cudaMalloc(&bimg, bn * 4);
        cudaMalloc(&bgt, bn * 4);
        cudaMalloc(&bd, bn * 4);
        cudaMemcpy(bimg, bi.data(), bn * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(bgt, bg.data(), bn * 4, cudaMemcpyHostToDevice);
        for (int legacy = 0; legacy < 2; legacy++) {
            for (int i = 0; i < 5; i++) upstream_loss_cuda(bimg, bgt, BW, BH, 0.2f, 6.f, bd, legacy != 0);
            cudaDeviceSynchronize();
            const int R = 30;
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < R; i++) upstream_loss_cuda(bimg, bgt, BW, BH, 0.2f, 6.f, bd, legacy != 0);
            cudaDeviceSynchronize();
            auto t1 = std::chrono::high_resolution_clock::now();
            std::printf("%dx%d %s: %.3f ms/view\n", BW, BH, legacy ? "legacy" : "fused ",
                        std::chrono::duration<double, std::milli>(t1 - t0).count() / R);
        }
        cudaFree(bimg);
        cudaFree(bgt);
        cudaFree(bd);
    }
    return 0;
}
