// gradcheck_loss_up.cpp — v0.4: validates upstream_loss() (InstantGS loss.cu) against an independent
// double-precision reference (naive 3x3 zero-padded convolution, explicit chain rule) and against
// central finite differences of the scalar loss.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "loss.h"

static const double kSigma = 1.5;
static double w3(int k) {  // Gaussian weight at offset k in {-1,0,1}, truncated & renormalized
    const double g = std::exp(-(double)(k * k) / (2.0 * kSigma * kSigma));
    const double s = std::exp(-1.0 / (2.0 * kSigma * kSigma));
    return g / (1.0 + 2.0 * s);
}

// naive 3x3 zero-padded correlation of one channel plane (double)
static void conv_ref(const std::vector<double>& in, int W, int H, std::vector<double>& out) {
    out.assign((size_t)W * H, 0.0);
    const double wk[3] = {w3(-1), w3(0), w3(1)};
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            double a = 0.0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    const int yy = y + dy, xx = x + dx;
                    if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;  // zero padding
                    a += wk[dy + 1] * wk[dx + 1] * in[(size_t)yy * W + xx];
                }
            out[(size_t)y * W + x] = a;
        }
}

// double reference implementation of the upstream InstantGS loss + analytic gradient
static double upstream_loss_ref(const std::vector<float>& img, const std::vector<float>& gt, int W, int H,
                                double lambda_dssim, double lambda_l2, std::vector<double>* grad) {
    const size_t np = (size_t)W * H, n3 = np * 3;
    const double Ntot = (double)n3;
    const double C1 = 0.01 * 0.01, C2 = 0.03 * 0.03;
    if (grad) grad->assign(n3, 0.0);
    double l1s = 0, l2s = 0, ssims = 0;
    for (int c = 0; c < 3; c++) {
        std::vector<double> x(np), y(np), xx(np), yy(np), xy(np);
        for (size_t p = 0; p < np; p++) {
            x[p] = img[p * 3 + c]; y[p] = gt[p * 3 + c];
            xx[p] = x[p] * x[p]; yy[p] = y[p] * y[p]; xy[p] = x[p] * y[p];
        }
        std::vector<double> mux, muy, ex2, ey2, exy;
        conv_ref(x, W, H, mux); conv_ref(y, W, H, muy);
        conv_ref(xx, W, H, ex2); conv_ref(yy, W, H, ey2); conv_ref(xy, W, H, exy);
        std::vector<double> dmux(np), dmuy(np), dex2(np), dey2(np), dexy(np);
        for (size_t p = 0; p < np; p++) {
            const double diff = x[p] - y[p];
            l1s += std::fabs(diff);
            l2s += diff * diff;
            if (grad) (*grad)[p * 3 + c] += (1.0 - lambda_dssim) / Ntot * (diff > 0 ? 1.0 : (diff < 0 ? -1.0 : 0.0)) +
                                            2.0 * lambda_l2 / Ntot * diff;
            const double A = 2 * mux[p] * muy[p] + C1;
            const double B = 2 * (exy[p] - mux[p] * muy[p]) + C2;
            const double C = mux[p] * mux[p] + muy[p] * muy[p] + C1;
            const double D = (ex2[p] - mux[p] * mux[p]) + (ey2[p] - muy[p] * muy[p]) + C2;
            ssims += A * B / (C * D);
            if (grad) {
                const double gs = -lambda_dssim / Ntot;
                const double dA = gs * B / (C * D);
                const double dB = gs * A / (C * D);
                const double dC = -gs * A * B / (C * C * D);
                const double dD = -gs * A * B / (C * D * D);
                dmux[p] = dA * 2 * muy[p] - dB * 2 * muy[p] + dC * 2 * mux[p] - dD * 2 * mux[p];
                dmuy[p] = dA * 2 * mux[p] - dB * 2 * mux[p] + dC * 2 * muy[p] - dD * 2 * muy[p];
                dex2[p] = dD; dey2[p] = dD; dexy[p] = 2.0 * dB;  // B = 2*(exy - mx*my) + C2
            }
        }
        if (grad) {  // adjoint of a symmetric zero-padded conv is the same conv
            std::vector<double> amux, aex2, aexy;
            conv_ref(dmux, W, H, amux); conv_ref(dex2, W, H, aex2); conv_ref(dexy, W, H, aexy);
            for (size_t p = 0; p < np; p++)
                (*grad)[p * 3 + c] += amux[p] + 2.0 * x[p] * aex2[p] + y[p] * aexy[p];
        }
    }
    const double l1 = l1s / Ntot, l2 = l2s / Ntot, ssim = ssims / Ntot;
    return (1.0 - lambda_dssim) * l1 + lambda_dssim * (1.0 - ssim) + lambda_l2 * l2;
}

int main() {
    int fails = 0;
    // weight check: separability normalization equals the constants used in loss.cpp
    {
        const double w0 = w3(-1), w1 = w3(0);
        const double e0 = std::fabs(w0 - 0.307801329123), e1 = std::fabs(w1 - 0.384397341753);
        std::printf("[check] gaussian weights: w(-1)=%.12f w(0)=%.12f  (2*w0+w1=%.12f)\n", w0, w1, 2 * w0 + w1);
        if (e0 > 1e-11 || e1 > 1e-11 || std::fabs(2 * w0 + w1 - 1.0) > 1e-12) { std::printf("FAIL weights\n"); fails++; }
    }

    struct Case { int W, H; double ld, l2; };
    const Case cases[] = {{7, 5, 0.2, 6.0}, {11, 11, 0.2, 6.0}, {13, 9, 0.0, 0.0}, {5, 4, 0.5, 2.5}, {1, 1, 0.2, 6.0}, {4, 1, 0.2, 6.0}};
    for (const Case& cs : cases) {
        const int W = cs.W, H = cs.H;
        const size_t n = (size_t)W * H * 3;
        std::mt19937 rng(1234 + W * 31 + H);
        std::uniform_real_distribution<float> unif(0.f, 1.f);
        std::vector<float> img(n), gt(n);
        for (size_t i = 0; i < n; i++) { img[i] = unif(rng); gt[i] = unif(rng); }
        // GT close-ish to img half the time (like a fit in progress)
        for (size_t i = 0; i < n; i += 3) gt[i] = std::fmin(1.f, std::fmax(0.f, img[i] + 0.1f * (unif(rng) - 0.5f)));

        std::vector<double> ref_grad;
        const double ref = upstream_loss_ref(img, gt, W, H, cs.ld, cs.l2, &ref_grad);
        std::vector<float> grad(n);
        const double val = upstream_loss(img.data(), gt.data(), W, H, (float)cs.ld, (float)cs.l2, grad.data());
        const double val_null = upstream_loss(img.data(), gt.data(), W, H, (float)cs.ld, (float)cs.l2, nullptr);
        // dispatch through compute_loss(mode 1)
        LossConfig lc; lc.mode = 1; lc.upstream_dssim = (float)cs.ld; lc.l2_weight = (float)cs.l2;
        std::vector<float> grad2(n);
        const double val2 = compute_loss(img.data(), gt.data(), W, H, lc, grad2.data());

        double maxg = 0, maxref = 0, maxdiff = 0;
        for (size_t i = 0; i < n; i++) {
            maxref = std::max(maxref, std::fabs(ref_grad[i]));
            maxg = std::max(maxg, (double)std::fabs(grad[i]));
            maxdiff = std::max(maxdiff, std::fabs((double)grad[i] - ref_grad[i]));
        }
        // central finite differences on a few pixels against the double-precision reference
        // (perturbing the float32 function itself is too noisy: ~1e-7 loss noise / 2h dominates small grads)
        double maxfd = 0;
        const float h = 1e-3f;
        const size_t probes[] = {0, n / 2, n - 1, (n / 3)};
        for (size_t pi = 0; pi < 4; pi++) {
            const size_t idx = probes[pi] % n;
            const float orig = img[idx];
            img[idx] = orig + h; const double lp = upstream_loss_ref(img, gt, W, H, cs.ld, cs.l2, nullptr);
            img[idx] = orig - h; const double lm = upstream_loss_ref(img, gt, W, H, cs.ld, cs.l2, nullptr);
            img[idx] = orig;
            const double fd = (lp - lm) / (2.0 * (double)h);
            maxfd = std::max(maxfd, std::fabs(fd - (double)grad[idx]));
        }
        std::printf("[case %2dx%-2d ld=%.2f l2=%.1f] loss=%.8f ref=%.8f |diff|=%.2e  max|g|=%.3e max|refg|=%.3e "
                    "max|g-ref|=%.2e  max|fd-g|=%.2e\n",
                    W, H, cs.ld, cs.l2, val, ref, std::fabs(val - ref), maxg, maxref, maxdiff, maxfd);
        if (std::fabs(val - ref) > 1e-6) { std::printf("FAIL value\n"); fails++; }
        if (std::fabs(val_null - val) > 0) { std::printf("FAIL null-grad value differs\n"); fails++; }
        if (std::fabs(val2 - val) > 1e-12) { std::printf("FAIL compute_loss dispatch\n"); fails++; }
        const double gtol = 2e-5 * std::max(1.0, maxref);
        if (maxdiff > gtol) { std::printf("FAIL gradient (tol %.2e)\n", gtol); fails++; }
        if (maxfd > 2e-3 * std::max(1.0, maxref)) { std::printf("FAIL finite difference\n"); fails++; }
        for (size_t i = 0; i < n; i++)
            if (grad[i] != grad2[i]) { std::printf("FAIL compute_loss grad differs\n"); fails++; break; }
    }
    // perfect match: loss == 0. Note: the SSIM map is NOT stationary at img == gt when the local
    // variance is near zero (SSIM can exceed 1 by a first-order term ~ (C-D)/D^2), so the upstream
    // loss has a non-zero gradient there; only the value is checked (gradient checked above).
    {
        std::vector<float> a(12 * 8 * 3, 0.5f), g(12 * 8 * 3);
        const double v = upstream_loss(a.data(), a.data(), 12, 8, 0.2f, 6.0f, g.data());
        std::vector<double> rg;
        const double rv = upstream_loss_ref(a, a, 12, 8, 0.2, 6.0, &rg);
        double maxdiff = 0; for (size_t i = 0; i < g.size(); i++) maxdiff = std::max(maxdiff, std::fabs((double)g[i] - rg[i]));
        std::printf("[check] identical images: loss=%.3e ref=%.3e max|g-refg|=%.2e\n", v, rv, maxdiff);
        if (v > 1e-7 || std::fabs(v - rv) > 1e-7 || maxdiff > 1e-5) { std::printf("FAIL identical\n"); fails++; }
    }
    if (fails == 0) std::printf("ALL PASS (gradcheck_loss_up)\n");
    return fails ? 1 : 0;
}