// loss.cpp — L1 and D-SSIM losses with analytic gradients w.r.t. the rendered image.
//
// v0.3 performance notes:
//   * the 11x11 Gaussian window is separable (rank-1): E[.] is computed with a horizontal + vertical
//     11-tap pass (22 taps instead of 121) and the adjoint is applied in reverse order.
//   * the three colour channels are independent -> processed in parallel with up to 3 worker threads
//     (g_igs_threads; 1 = fully serial).
//   * the value / gradient mathematics is unchanged; tests/gradcheck_loss.cpp still diffs it against
//     an independent double-precision 2-D reference.
#include "loss.h"

#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

#include "raster.h"   // g_igs_threads (defined here, shared with the CPU rasterizer)

int g_igs_threads = 1;

double l1_loss(const float* img, const float* gt, int W, int H, float* d_img) {
    const size_t n = (size_t)W * H * 3;
    double s = 0.0;
    const float inv = 1.f / (float)n;
    for (size_t i = 0; i < n; i++) {
        const float diff = img[i] - gt[i];
        s += std::fabs(diff);
        if (d_img) d_img[i] = (diff > 0.f ? 1.f : (diff < 0.f ? -1.f : 0.f)) * inv;
    }
    return s / (double)n;
}

// ---------------------------------------------------------------------------
// D-SSIM
// ---------------------------------------------------------------------------
static void gauss_window11(float* k) {
    const int ws = 11;
    const double sigma = 1.5, c = 0.5 * (ws - 1);
    double s = 0.0;
    for (int i = 0; i < ws; i++) {
        k[i] = (float)std::exp(-0.5 * ((i - c) / sigma) * ((i - c) / sigma));
        s += k[i];
    }
    for (int i = 0; i < ws; i++) k[i] = (float)(k[i] / s);
}

// Separable valid correlation of an interleaved RGB buffer at channel c with the 11-tap kernel k:
//   out[oy*wo+ox] = sum_i k[i] * sum_j k[j] * in[((oy+i)*W + ox+j)*3 + c]
// tmp: scratch of W*wo floats (full-height horizontal pass), out: ho*wo floats.
static void conv_valid_sep(const float* in3, int W, int H, int c, const float* k, float* tmp, float* out) {
    const int ws = 11, ho = H - ws + 1, wo = W - ws + 1;
    for (int y = 0; y < H; y++) {
        const float* row = in3 + ((size_t)y * W) * 3 + c;
        float* t = tmp + (size_t)y * wo;
        for (int ox = 0; ox < wo; ox++) {
            float acc = 0.f;
            const float* p = row + (size_t)ox * 3;
            for (int j = 0; j < ws; j++) acc += k[j] * p[j * 3];
            t[ox] = acc;
        }
    }
    for (int oy = 0; oy < ho; oy++) {
        const float* r0 = tmp + (size_t)oy * wo;
        float* o = out + (size_t)oy * wo;
        for (int ox = 0; ox < wo; ox++) {
            float acc = 0.f;
            for (int i = 0; i < ws; i++) acc += k[i] * r0[(size_t)i * wo + ox];
            o[ox] = acc;
        }
    }
}

// Adjoint of conv_valid_sep: accumulates into interleaved RGB buffer g_in3 at channel c.
// tmp: scratch of W*wo floats.
static void conv_adj_add_sep(const float* g_out, int W, int H, int c, const float* k, float* tmp, float* g_in3) {
    const int ws = 11, ho = H - ws + 1, wo = W - ws + 1;
    std::fill(tmp, tmp + (size_t)W * wo, 0.f);
    // vertical adjoint: tmp[oy+i][ox] += k[i] * g_out[oy][ox]
    for (int oy = 0; oy < ho; oy++) {
        const float* g = g_out + (size_t)oy * wo;
        for (int i = 0; i < ws; i++) {
            float* t = tmp + (size_t)(oy + i) * wo;
            const float ki = k[i];
            for (int ox = 0; ox < wo; ox++) t[ox] += ki * g[ox];
        }
    }
    // horizontal adjoint: g_in3[(y*W + ox + j)*3 + c] += k[j] * tmp[y][ox]
    for (int y = 0; y < H; y++) {
        const float* t = tmp + (size_t)y * wo;
        float* row = g_in3 + ((size_t)y * W) * 3 + c;
        for (int ox = 0; ox < wo; ox++) {
            const float v = t[ox];
            if (v == 0.f) continue;
            float* p = row + (size_t)ox * 3;
            for (int j = 0; j < ws; j++) p[j * 3] += k[j] * v;
        }
    }
}

double dssim_loss(const float* img, const float* gt, int W, int H, float* d_img) {
    const size_t n3 = (size_t)W * H * 3;
    if (W < 11 || H < 11) {
        if (d_img) for (size_t i = 0; i < n3; i++) d_img[i] = 0.f;
        return 0.0;
    }
    float k[11];
    gauss_window11(k);
    const int ws = 11, wo = W - ws + 1, ho = H - ws + 1;
    const size_t m = (size_t)wo * ho;
    const float C1 = 0.01f * 0.01f, C2 = 0.03f * 0.03f;
    const double Ntot = (double)m * 3.0;
    const float gSSIM = (float)(-1.0 / Ntot);  // d(1 - mean SSIM)/d(ssim_map)

    std::vector<float> gx(n3, 0.f);  // accumulated dL/dimg

    // one channel: independent buffers, writes only gx[p*3+c]
    auto run_channel = [&](int c) -> double {
        std::vector<float> mux(m), muy(m), ex2(m), exy(m), ey2(m);
        std::vector<float> d_mux(m), d_sx(m), d_sxy(m);
        std::vector<float> bufA(n3), bufB(n3), tmp((size_t)W * wo);
        double ssim_sum = 0.0;

        conv_valid_sep(img, W, H, c, k, tmp.data(), mux.data());
        conv_valid_sep(gt, W, H, c, k, tmp.data(), muy.data());

        for (size_t p = 0; p < (size_t)W * H; p++) {
            const float x = img[p * 3 + c], y = gt[p * 3 + c];
            bufA[p * 3 + c] = x * x;
            bufB[p * 3 + c] = x * y;
        }
        conv_valid_sep(bufA.data(), W, H, c, k, tmp.data(), ex2.data());
        conv_valid_sep(bufB.data(), W, H, c, k, tmp.data(), exy.data());

        std::fill(bufA.begin(), bufA.end(), 0.f);
        for (size_t p = 0; p < (size_t)W * H; p++) {
            const float y = gt[p * 3 + c];
            bufA[p * 3 + c] = y * y;
        }
        conv_valid_sep(bufA.data(), W, H, c, k, tmp.data(), ey2.data());

        for (size_t p = 0; p < m; p++) {
            const float mx = mux[p], my = muy[p];
            const float Sx = ex2[p] - mx * mx;
            const float Sy = ey2[p] - my * my;
            const float Sxy = exy[p] - mx * my;
            const float A = 2.f * mx * my + C1;
            const float B = 2.f * Sxy + C2;
            const float C = mx * mx + my * my + C1;
            const float D = Sx + Sy + C2;
            const float invCD = 1.f / (C * D);
            ssim_sum += (double)(A * B * invCD);

            const float dm_dA = gSSIM * B * invCD;
            const float dm_dB = gSSIM * A * invCD;
            const float dm_dC = -gSSIM * A * B / (C * C * D);
            const float dm_dD = -gSSIM * A * B / (C * D * D);
            const float d_mx = dm_dA * 2.f * my + dm_dC * 2.f * mx;
            const float d_Sxy = dm_dB * 2.f;
            const float d_Sx = dm_dD;
            d_mux[p] = d_mx - my * d_Sxy - 2.f * mx * d_Sx;
            d_sx[p] = d_Sx;
            d_sxy[p] = d_Sxy;
        }

        std::fill(bufA.begin(), bufA.end(), 0.f);
        conv_adj_add_sep(d_sxy.data(), W, H, c, k, tmp.data(), bufA.data());
        std::fill(bufB.begin(), bufB.end(), 0.f);
        conv_adj_add_sep(d_sx.data(), W, H, c, k, tmp.data(), bufB.data());
        for (size_t p = 0; p < (size_t)W * H; p++) {
            const float x = img[p * 3 + c], y = gt[p * 3 + c];
            gx[p * 3 + c] += bufA[p * 3 + c] * y + bufB[p * 3 + c] * 2.f * x;
        }
        std::fill(bufA.begin(), bufA.end(), 0.f);
        conv_adj_add_sep(d_mux.data(), W, H, c, k, tmp.data(), bufA.data());
        for (size_t p = 0; p < (size_t)W * H; p++) gx[p * 3 + c] += bufA[p * 3 + c];
        return ssim_sum;
    };

    int nt = g_igs_threads;
    if (nt <= 0) nt = (int)std::thread::hardware_concurrency();
    if (nt > 3) nt = 3;
    if (nt < 1) nt = 1;
    double ssim_sum = 0.0;
    if (nt == 1) {
        for (int c = 0; c < 3; c++) ssim_sum += run_channel(c);
    } else {
        std::vector<double> partial((size_t)nt, 0.0);
        std::vector<std::thread> th;
        th.reserve((size_t)nt);
        for (int t = 0; t < nt; t++) {
            th.emplace_back([&, t]() {
                double s = 0.0;
                for (int c = t; c < 3; c += nt) s += run_channel(c);
                partial[(size_t)t] = s;
            });
        }
        for (auto& x : th) x.join();
        for (int t = 0; t < nt; t++) ssim_sum += partial[(size_t)t];
    }

    if (d_img) for (size_t i = 0; i < n3; i++) d_img[i] = gx[i];
    return 1.0 - ssim_sum / Ntot;
}

// ---------------------------------------------------------------------------
// upstream InstantGS loss (v0.4) — InstantGS e2a14b9 instantgs/training/loss.cu
// ---------------------------------------------------------------------------
// 3-tap separable Gaussian sigma=1.5 truncated at +-1 (loss.cu `weight(k)`):
//   w(0) = w(2) = 0.307801329123, w(1) = 0.384397341753  (2*edge + center = 1)
static const float kUpW0 = 0.307801329123f;
static const float kUpW1 = 0.384397341753f;

// Zero-padded separable 3-tap correlation of one W*H channel plane. The kernel is symmetric, so the
// operator is self-adjoint (the adjoint of the 3x3 zero-padded conv is the same 3x3 conv).
// `tmp` is W*H scratch, `out` is W*H.
static void conv3_sep(const float* in, int W, int H, float* tmp, float* out) {
    for (int y = 0; y < H; y++) {
        const float* r = in + (size_t)y * W;
        float* t = tmp + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            float a = kUpW1 * r[x];
            if (x > 0) a += kUpW0 * r[x - 1];
            if (x + 1 < W) a += kUpW0 * r[x + 1];
            t[x] = a;
        }
    }
    for (int y = 0; y < H; y++) {
        const float* t1 = tmp + (size_t)y * W;
        const float* t0 = tmp + (size_t)(y > 0 ? y - 1 : y) * W;
        const float* t2 = tmp + (size_t)(y + 1 < H ? y + 1 : y) * W;
        float* o = out + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            float a = kUpW1 * t1[x];
            if (y > 0) a += kUpW0 * t0[x];
            if (y + 1 < H) a += kUpW0 * t2[x];
            o[x] = a;
        }
    }
}

double upstream_loss(const float* img, const float* gt, int W, int H, float lambda_dssim, float lambda_l2,
                     float* d_img) {
    const size_t np = (size_t)W * H, n3 = np * 3;
    const double Ntot = (double)n3;
    const float C1 = 0.01f * 0.01f, C2 = 0.03f * 0.03f;
    const float l1w = 1.f - lambda_dssim;
    const float g_l1 = (float)(l1w / Ntot);
    const float g_l2 = (float)(2.0 * (double)lambda_l2 / Ntot);
    const float g_ssim = (float)(-lambda_dssim / Ntot);
    if (d_img) for (size_t i = 0; i < n3; i++) d_img[i] = 0.f;

    double l1_sum = 0.0, l2_sum = 0.0, ssim_sum = 0.0;
    std::vector<float> x(np), y(np), px(np), mux(np), muy(np), ex2(np), ey2(np), exy(np), tmp(np);
    std::vector<float> d_mux(np), d_muy(np), d_ex2(np), d_ey2(np), d_exy(np), a1(np), a2(np);
    for (int c = 0; c < 3; c++) {
        for (size_t p = 0; p < np; p++) { x[p] = img[p * 3 + c]; y[p] = gt[p * 3 + c]; }
        conv3_sep(x.data(), W, H, tmp.data(), mux.data());
        conv3_sep(y.data(), W, H, tmp.data(), muy.data());
        for (size_t p = 0; p < np; p++) px[p] = x[p] * x[p];
        conv3_sep(px.data(), W, H, tmp.data(), ex2.data());
        for (size_t p = 0; p < np; p++) px[p] = y[p] * y[p];
        conv3_sep(px.data(), W, H, tmp.data(), ey2.data());
        for (size_t p = 0; p < np; p++) px[p] = x[p] * y[p];
        conv3_sep(px.data(), W, H, tmp.data(), exy.data());

        for (size_t p = 0; p < np; p++) {
            const float diff = x[p] - y[p];
            l1_sum += (double)std::fabs(diff);
            l2_sum += (double)diff * (double)diff;
            if (d_img) d_img[p * 3 + c] += g_l1 * (diff > 0.f ? 1.f : (diff < 0.f ? -1.f : 0.f)) + g_l2 * diff;

            const float mx = mux[p], my = muy[p];
            const float A = 2.f * mx * my + C1;
            const float B = 2.f * (exy[p] - mx * my) + C2;
            const float C = mx * mx + my * my + C1;
            const float D = (ex2[p] - mx * mx) + (ey2[p] - my * my) + C2;
            const float invCD = 1.f / (C * D);
            ssim_sum += (double)(A * B * invCD);

            const float dA = g_ssim * B * invCD;
            const float dB = g_ssim * A * invCD;
            const float dC = -g_ssim * A * B / (C * C * D);
            const float dD = -g_ssim * A * B / (C * D * D);
            d_mux[p] = dA * 2.f * my - dB * 2.f * my + dC * 2.f * mx - dD * 2.f * mx;
            d_muy[p] = dA * 2.f * mx - dB * 2.f * mx + dC * 2.f * my - dD * 2.f * my;
            d_ex2[p] = dD;        // D = (ex2 - mx^2) + (ey2 - my^2) + C2  -> dD/dex2 = 1
            d_ey2[p] = dD;
            d_exy[p] = 2.f * dB;  // B = 2*(exy - mx*my) + C2              -> dB/dexy = 2
        }
        if (d_img) {
            conv3_sep(d_mux.data(), W, H, tmp.data(), a1.data());
            conv3_sep(d_ex2.data(), W, H, tmp.data(), a2.data());
            for (size_t p = 0; p < np; p++) d_img[p * 3 + c] += a1[p] + 2.f * x[p] * a2[p];
            conv3_sep(d_exy.data(), W, H, tmp.data(), a1.data());
            for (size_t p = 0; p < np; p++) d_img[p * 3 + c] += y[p] * a1[p];
        }
    }
    const double l1 = l1_sum / Ntot, l2 = l2_sum / Ntot, ssim = ssim_sum / Ntot;
    return (1.0 - (double)lambda_dssim) * l1 + (double)lambda_dssim * (1.0 - ssim) + (double)lambda_l2 * l2;
}

double compute_loss(const float* img, const float* gt, int W, int H, const LossConfig& lc, float* d_img) {
    if (lc.mode == 1) return upstream_loss(img, gt, W, H, lc.upstream_dssim, lc.l2_weight, d_img);
    if (lc.ssim_weight <= 0.f) return l1_loss(img, gt, W, H, d_img);
    const size_t n = (size_t)W * H * 3;
    std::vector<float> dl1(n), ds(n);
    const double l1 = l1_loss(img, gt, W, H, dl1.data());
    const double ds_val = dssim_loss(img, gt, W, H, ds.data());
    const float w = std::min(1.f, std::max(0.f, lc.ssim_weight));
    for (size_t i = 0; i < n; i++) d_img[i] = (1.f - w) * dl1[i] + w * ds[i];
    return (1.0 - w) * l1 + w * ds_val;
}
