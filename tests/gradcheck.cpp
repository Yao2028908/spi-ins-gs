// gradcheck.cpp — finite-difference verification of the v0.2 analytic gradients (CPU backend).
// Checks every parameter group: mean(3), log_scale(3), quat(4), opacity_logit(1), f_dc(3), f_rest(3*(N-1)).
// Runs mixed configurations: SH degree 0..3 and L1-only / L1+D-SSIM loss.
#include "../src/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static bool g_eq_mode = false;    // EQUIRECTANGULAR camera (COLMAP model 17) instead of pinhole
static bool g_fish_mode = false;  // OPENCV_FISHEYE camera (COLMAP model 5)

static Camera make_cam(int W, int H) {
    Camera c;
    c.width = W; c.height = H;
    if (g_eq_mode) {
        c.model = 17;                 // EQUIRECTANGULAR: params are (W,H), no focal
    } else if (g_fish_mode) {
        c.model = 5;                  // OPENCV_FISHEYE, focal ratio from the Insta360 capture
        c.fx = 0.27f * W; c.fy = 0.27f * W;
        c.cx = W * 0.5f; c.cy = H * 0.5f;
        c.k[0] = 0.0307f; c.k[1] = 0.0062f; c.k[2] = -0.00076f; c.k[3] = -0.00082f;
    } else {
        c.fx = 1.2f * W; c.fy = 1.2f * W;
        c.cx = W * 0.5f; c.cy = H * 0.5f;
    }
    const float yaw = 0.21f, pitch = -0.12f, roll = 0.05f;
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float cr = std::cos(roll), sr = std::sin(roll);
    float Ry[9] = {cy, 0, sy, 0, 1, 0, -sy, 0, cy};
    float Rx[9] = {1, 0, 0, 0, cp, -sp, 0, sp, cp};
    float Rz[9] = {cr, -sr, 0, sr, cr, 0, 0, 0, 1};
    float t1[9], R[9];
    mm3(Rz, Ry, t1);
    mm3(t1, Rx, R);
    for (int i = 0; i < 9; i++) c.R[i] = R[i];
    if (g_eq_mode)        { c.t[0] = 0.0f; c.t[1] = 0.0f; c.t[2] = 0.0f; }
    else if (g_fish_mode) { c.t[0] = 0.0f; c.t[1] = 0.0f; c.t[2] = 6.0f; }
    else                  { c.t[0] = 0.0f; c.t[1] = 0.0f; c.t[2] = 6.0f; }
    return c;
}

static Gaussians make_gauss(int n, unsigned seed, int sh_degree) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    Gaussians g;
    g.alloc(n, sh_degree);
    // fisheye: keep every splat well inside the lens circle (theta < 25 deg) so the
    // finite-difference probe never straddles the circular FOV boundary.
    const float ms = g_eq_mode ? 2.5f : (g_fish_mode ? 1.2f : 0.30f);
    const float ls0 = g_eq_mode ? 0.6f : (g_fish_mode ? 0.35f : 0.16f);
    for (int i = 0; i < n; i++) {
        g.mean[3 * i + 0] = ms * u(rng);
        g.mean[3 * i + 1] = ms * u(rng);
        g.mean[3 * i + 2] = ms * u(rng);
        for (int k = 0; k < 3; k++) g.log_scale[3 * i + k] = std::log(ls0) + 0.25f * u(rng);
        for (int k = 0; k < 4; k++) g.quat[4 * i + k] = (k == 0 ? 1.f : 0.f) + 0.3f * u(rng);
        g.opacity_logit[i] = 0.35f * u(rng);
        for (int k = 0; k < 3; k++) g.f_dc[3 * i + k] = 0.6f * u(rng);
        for (size_t k = 0; k < g.f_rest.size() / (size_t)n; k++)
            g.f_rest[(size_t)i * (g.f_rest.size() / (size_t)n) + k] = 0.25f * u(rng);
    }
    return g;
}

struct Case {
    unsigned seed;
    int N;
    int sh_degree;
    float ssim_weight;
};

static std::vector<float>* group_ptr(Gaussians& g, int gr) {
    switch (gr) {
        case 0: return &g.mean;
        case 1: return &g.log_scale;
        case 2: return &g.quat;
        case 3: return &g.opacity_logit;
        case 4: return &g.f_dc;
        default: return &g.f_rest;
    }
}
static const std::vector<float>* group_cptr(const Grads& g, int gr) {
    switch (gr) {
        case 0: return &g.mean;
        case 1: return &g.log_scale;
        case 2: return &g.quat;
        case 3: return &g.opacity_logit;
        case 4: return &g.f_dc;
        default: return &g.f_rest;
    }
}
static const char* group_name(int gr) {
    static const char* names[6] = {"mean", "log_scale", "quat", "opacity_logit", "f_dc", "f_rest"};
    return names[gr];
}

static int run_case(const Case& tc) {
    const int W = (g_eq_mode || g_fish_mode) ? 256 : 40;
    const int H = g_eq_mode ? 128 : (g_fish_mode ? 256 : 30);
    Camera cam = make_cam(W, H);
    Gaussians base = make_gauss(tc.N, tc.seed, tc.sh_degree);
    LossConfig lc;
    lc.ssim_weight = tc.ssim_weight;
    std::printf("--- seed=%u N=%d sh=%d ssim_w=%.2f ---\n", tc.seed, tc.N, tc.sh_degree, tc.ssim_weight);

    std::vector<float> gt((size_t)W * H * 3);
    std::mt19937 rng(tc.seed * 7 + 5);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (auto& v : gt) v = 0.15f + 0.7f * u(rng);

    g_igs_smooth = true;  // disable non-differentiable heuristics
    g_igs_threads = 1;
    Grads grads;
    std::vector<float> out_img((size_t)W * H * 3);
    std::vector<int> base_order;
    // Evaluates the loss and records the front-to-back depth order. Alpha compositing is only
    // smooth while the depth order is fixed; if a perturbation swaps two Gaussians' depth the loss
    // legitimately jumps, so such probes are detected and reported separately instead of compared.
    auto eval = [&](Gaussians& g, Grads* gr, std::vector<int>* ord) {
        Projection pj;
        build_proj(g, cam, pj);
        kBackendCpu.forward(pj, W, H, out_img.data());
        std::vector<float> d_out((size_t)W * H * 3);
        const double loss = compute_loss(out_img.data(), gt.data(), W, H, lc, d_out.data());
        if (gr) kBackendCpu.backward(g, cam, pj, d_out.data(), *gr);
        if (ord) *ord = pj.order;
        return loss;
    };
    double loss = eval(base, &grads, &base_order);
    std::printf("loss = %.6f  (N=%d, %dx%d, params=%zu)\n", loss, tc.N, W, H, grads.mean.size());

    const float eps = 2e-4f;
    double worst_rel = 0.0;
    int worst_gr = -1, bad = 0, total = 0, order_skips = 0;

    for (int gr = 0; gr <= 5; gr++) {
        std::vector<float>& params = *group_ptr(base, gr);
        const std::vector<float>& ap = *group_cptr(grads, gr);
        if (params.empty()) { std::printf("%-14s (none)\n", group_name(gr)); continue; }
        // limit the number of checked entries for large arrays (sample deterministically)
        const int max_check = 120;
        const int stride = (int)std::max<size_t>(1, params.size() / max_check);
        double grp_max_rel = 0.0, grp_max_abs = 0.0;
        for (size_t k = 0; k < params.size(); k += stride) {
            const float orig = params[k];
            std::vector<int> ordp, ordm;
            params[k] = orig + eps;
            double lp = eval(base, nullptr, &ordp);
            params[k] = orig - eps;
            double lm = eval(base, nullptr, &ordm);
            params[k] = orig;
            if (ordp != base_order || ordm != base_order) { order_skips++; continue; }
            const double num = (lp - lm) / (2.0 * (double)eps);
            const double ana = (double)ap[k];
            const double abs_err = std::fabs(num - ana);
            const double rel_err = abs_err / std::max(1e-6, std::max(std::fabs(num), std::fabs(ana)));
            grp_max_rel = std::max(grp_max_rel, rel_err);
            grp_max_abs = std::max(grp_max_abs, abs_err);
            total++;
            if (rel_err > 1e-2 && abs_err > 1e-5) {
                bad++;
                if (rel_err > worst_rel) { worst_rel = rel_err; worst_gr = gr; }
                if (bad <= 24)
                    std::printf("  MISMATCH %s[%zu]: analytic=%.6e numeric=%.6e rel=%.3e\n", group_name(gr), k,
                                ana, num, rel_err);
            }
        }
        std::printf("%-14s max_rel=%.3e  max_abs=%.3e  (checked=%zu)\n", group_name(gr), grp_max_rel,
                    grp_max_abs, (params.size() + stride - 1) / stride);
    }

    if (order_skips) std::printf("(%d probes skipped: depth-order swap under perturbation)\n", order_skips);
    if (bad == 0) {
        std::printf("PASS (%d params checked)\n", total);
        return 0;
    }
    std::printf("FAIL (%d/%d mismatches; worst group=%s rel=%.3e)\n", bad, total, group_name(worst_gr), worst_rel);
    return 1;
}

int main(int argc, char** argv) {
    if (argc > 1 && argv[1][0] == 'e') { g_eq_mode = true; std::printf("MODE: equirectangular (COLMAP 17)\n"); }
    if (argc > 1 && argv[1][0] == 'f') { g_fish_mode = true; std::printf("MODE: opencv-fisheye (COLMAP 5)\n"); }
    std::vector<Case> cases = {
        {1234u, 1, 0, 0.0f},   // baseline: SH0, L1
        {7u, 2, 1, 0.0f},      // SH1
        {2026u, 3, 2, 0.3f},   // SH2 + D-SSIM
        {31337u, 4, 3, 0.2f},  // SH3 + D-SSIM (3DGS default weight)
        {555u, 5, 3, 0.0f},    // SH3, L1 only
    };
    int fails = 0;
    for (const Case& tc : cases) fails += run_case(tc);
    if (fails == 0) {
        std::printf("GRADCHECK PASS (%zu cases)\n", cases.size());
        return 0;
    }
    std::printf("GRADCHECK FAIL (%d/%zu cases)\n", fails, cases.size());
    return 1;
}