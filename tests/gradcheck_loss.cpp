// gradcheck_loss.cpp — finite-difference check of D-SSIM (and combined L1+D-SSIM) image gradients.
// The float32 implementation is compared against an independent double-precision reference SSIM
// evaluated by central differences (float-precision finite differences are dominated by round-off).
#include "../src/loss.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// independent double-precision reference: 1 - mean SSIM, 11x11 gaussian (sigma 1.5), valid conv
static double ref_dssim(const std::vector<double>& img, const std::vector<double>& gt, int W, int H) {
    const int ws = 11, wo = W - ws + 1, ho = H - ws + 1;
    double k[11], ks = 0;
    for (int i = 0; i < ws; i++) {
        const double d = i - 0.5 * (ws - 1);
        k[i] = std::exp(-0.5 * (d / 1.5) * (d / 1.5));
        ks += k[i];
    }
    for (int i = 0; i < ws; i++) k[i] /= ks;
    const double C1 = 0.01 * 0.01, C2 = 0.03 * 0.03;
    double ssum = 0;
    for (int c = 0; c < 3; c++) {
        auto conv = [&](int oy, int ox, auto f) {
            double acc = 0;
            for (int i = 0; i < ws; i++)
                for (int j = 0; j < ws; j++) acc += k[i] * k[j] * f(((oy + i) * W + (ox + j)) * 3 + c);
            return acc;
        };
        for (int oy = 0; oy < ho; oy++)
            for (int ox = 0; ox < wo; ox++) {
                double mx = conv(oy, ox, [&](size_t p) { return img[p]; });
                double my = conv(oy, ox, [&](size_t p) { return gt[p]; });
                double ex2 = conv(oy, ox, [&](size_t p) { return img[p] * img[p]; });
                double ey2 = conv(oy, ox, [&](size_t p) { return gt[p] * gt[p]; });
                double exy = conv(oy, ox, [&](size_t p) { return img[p] * gt[p]; });
                double sx = ex2 - mx * mx, sy = ey2 - my * my, sxy = exy - mx * my;
                double A = 2 * mx * my + C1, B = 2 * sxy + C2, C = mx * mx + my * my + C1, D = sx + sy + C2;
                ssum += (A * B) / (C * D);
            }
    }
    return 1.0 - ssum / ((double)wo * ho * 3.0);
}

int main() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    const int W = 26, H = 22;
    const size_t n = (size_t)W * H * 3;
    std::vector<float> img(n), gt(n);
    for (size_t i = 0; i < n; i++) {
        img[i] = 0.35f + 0.3f * u(rng);
        gt[i] = 0.35f + 0.3f * u(rng);
    }
    int fails = 0;

    // 1) value check against double reference
    std::vector<float> d(n);
    LossConfig pure; pure.ssim_weight = 1.f;
    const double lf = compute_loss(img.data(), gt.data(), W, H, pure, d.data());
    std::vector<double> imgd(img.begin(), img.end()), gtd(gt.begin(), gt.end());
    const double ld = ref_dssim(imgd, gtd, W, H);
    std::printf("dssim value: impl=%.8f ref=%.8f diff=%.2e\n", lf, ld, std::fabs(lf - ld));
    if (std::fabs(lf - ld) > 2e-5) fails++;

    // 2) gradient check vs double-reference central differences
    const float h = 5e-4f;
    double max_err = 0, max_rel = 0;
    int checked = 0;
    for (int t = 0; t < 150; t++) {
        const int i = (int)(rng() % n);
        std::vector<double> ip = imgd, im = imgd;
        ip[i] += h; im[i] -= h;
        const double num = (ref_dssim(ip, gtd, W, H) - ref_dssim(im, gtd, W, H)) / (2.0 * h);
        const double ana = (double)d[i];
        const double err = std::fabs(num - ana);
        const double rel = err / std::max(1e-7, std::max(std::fabs(num), std::fabs(ana)));
        max_err = std::max(max_err, err);
        max_rel = std::max(max_rel, rel);
        checked++;
        if (err > 5e-6 && rel > 5e-3) {
            fails++;
            if (fails < 8) std::printf("MISMATCH i=%d ana=%.6e num=%.6e rel=%.2e\n", i, ana, num, rel);
        }
    }
    std::printf("dssim grad: checked=%d max_abs=%.2e max_rel=%.2e\n", checked, max_err, max_rel);

    // 3) combined L1 + D-SSIM: gradient of L1 part is exact, D-SSIM part scales linearly
    {
        LossConfig lc; lc.ssim_weight = 0.3f;
        std::vector<float> dcomb(n), dl1(n), ds(n);
        compute_loss(img.data(), gt.data(), W, H, lc, dcomb.data());
        l1_loss(img.data(), gt.data(), W, H, dl1.data());
        dssim_loss(img.data(), gt.data(), W, H, ds.data());
        double me = 0;
        for (size_t i = 0; i < n; i++) {
            const double exp = 0.7 * dl1[i] + 0.3 * ds[i];
            me = std::max(me, std::fabs(exp - dcomb[i]));
        }
        std::printf("combined d_img consistency max_abs=%.2e\n", me);
        if (me > 1e-8) fails++;
    }
    // 4) identical images -> D-SSIM ~ 0
    {
        std::vector<float> dz(n);
        const double v = compute_loss(gt.data(), gt.data(), W, H, pure, dz.data());
        std::printf("dssim(img==gt) = %.3e (expect ~0)\n", v);
        if (std::fabs(v) > 1e-5) fails++;
    }
    std::printf(fails == 0 ? "GRADCHECK_LOSS PASS\n" : "GRADCHECK_LOSS FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}