// igs.h — shared data structures for instantgs-native (torch-free C++/CUDA 3DGS trainer)
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// SH degree-0 constant C0 = 1/(2*sqrt(pi))
static constexpr float SH_C0 = 0.28209479177387814f;

static inline int sh_coeffs(int degree) { const int d = degree + 1; return d * d; }          // per channel
static inline int sh_rest_count(int degree) { return 3 * (sh_coeffs(degree) - 1); }           // per gaussian

struct Gaussians {
    int n = 0;
    int sh_degree = 0;
    std::vector<float> mean;           // n*3  world-space centers
    std::vector<float> log_scale;      // n*3  log of axis scales
    std::vector<float> quat;           // n*4  (w,x,y,z), unnormalized (normalized in forward)
    std::vector<float> opacity_logit;  // n    logit(opacity)
    std::vector<float> f_dc;           // n*3  SH band-0 coefficients
    // f_rest layout (per gaussian): channel-major like 3DGS's point_cloud.ply f_rest_* order:
    //   [R coeffs 1..shN-1][G coeffs 1..shN-1][B coeffs 1..shN-1]
    std::vector<float> f_rest;         // n * sh_rest_count(sh_degree)

    int rest_count() const { return sh_rest_count(sh_degree); }

    void alloc(int n_, int sh_degree_ = 0) {
        n = n_;
        sh_degree = sh_degree_;
        mean.assign((size_t)n * 3, 0.f);
        log_scale.assign((size_t)n * 3, 0.f);
        quat.assign((size_t)n * 4, 0.f);
        opacity_logit.assign(n, 0.f);
        f_dc.assign((size_t)n * 3, 0.f);
        f_rest.assign((size_t)n * rest_count(), 0.f);
    }
};

// Reduce the SH degree in place (drop bands above new_deg, re-pack f_rest into the channel-major
// layout of the new degree). No-op when new_deg >= sh_degree.
static inline void truncate_sh(Gaussians& g, int new_deg) {
    if (new_deg < 0) new_deg = 0;
    if (new_deg > 3) new_deg = 3;
    if (new_deg >= g.sh_degree) return;
    const int oldN = sh_coeffs(g.sh_degree), newN = sh_coeffs(new_deg);
    const int oldRest = 3 * (oldN - 1), newRest = 3 * (newN - 1);
    std::vector<float> nr((size_t)g.n * newRest, 0.f);
    for (int i = 0; i < g.n; i++)
        for (int c = 0; c < 3; c++)
            for (int k = 1; k < newN; k++)
                nr[(size_t)i * newRest + (size_t)c * (newN - 1) + (k - 1)] =
                    g.f_rest[(size_t)i * oldRest + (size_t)c * (oldN - 1) + (k - 1)];
    g.f_rest.swap(nr);
    g.sh_degree = new_deg;
}

// Grow or shrink the stored SH degree (v0.4): re-packs f_rest into the channel-major layout of
// new_deg. Growing zero-fills the new coefficients; shrinking is identical to truncate_sh().
static inline void resize_sh_degree(Gaussians& g, int new_deg) {
    if (new_deg < 0) new_deg = 0;
    if (new_deg > 3) new_deg = 3;
    if (new_deg == g.sh_degree) return;
    if (new_deg < g.sh_degree) { truncate_sh(g, new_deg); return; }
    const int oldN = sh_coeffs(g.sh_degree), newN = sh_coeffs(new_deg);
    const int oldRest = 3 * (oldN - 1), newRest = 3 * (newN - 1);
    std::vector<float> nr((size_t)g.n * newRest, 0.f);
    for (int i = 0; i < g.n; i++)
        for (int c = 0; c < 3; c++)
            for (int k = 1; k < oldN; k++)
                nr[(size_t)i * newRest + (size_t)c * (newN - 1) + (k - 1)] =
                    g.f_rest[(size_t)i * oldRest + (size_t)c * (oldN - 1) + (k - 1)];
    g.f_rest.swap(nr);
    g.sh_degree = new_deg;
}

struct Grads {
    std::vector<float> mean, log_scale, quat, opacity_logit, f_dc, f_rest;
    // dL/d(mean2D) per gaussian: 2 floats each. Used by densification (screenspace gradient norm).
    std::vector<float> m2d;
    // Per-pixel |contribution| summed before the 2D mean-gradient reduction (v0.4, upstream "abs grad"):
    // m2d = sum_pixels dL_pixel/d(mean2D); m2d_abs = sum_pixels |dL_pixel/d(mean2D)| componentwise.
    // So |m2d| <= |m2d_abs| and r = |m2d| / |m2d_abs| is the gradient-consistency ratio used by
    // InstantGS's long-axis densify score.
    std::vector<float> m2d_abs;
    // v0.5: per-gaussian "hit" flag of the last backward = upstream kCov2DMaxTHit.  Set when the gaussian
    // contributes (alpha >= 1/255) at some pixel whose transmittance in front of it (T_before) > 0.9
    // (freq_transmittance_threshold), i.e. it is visibly in front of the opaque surface.
    std::vector<unsigned char> hit;
    void resize(const Gaussians& g) {
        mean.assign((size_t)g.n * 3, 0.f);
        log_scale.assign((size_t)g.n * 3, 0.f);
        quat.assign((size_t)g.n * 4, 0.f);
        opacity_logit.assign(g.n, 0.f);
        f_dc.assign((size_t)g.n * 3, 0.f);
        f_rest.assign((size_t)g.n * g.rest_count(), 0.f);
        m2d.assign((size_t)g.n * 2, 0.f);
        m2d_abs.assign((size_t)g.n * 2, 0.f);
        hit.assign(g.n, 0);
    }
    void zero(const Gaussians& g) {
        (void)g;
        std::fill(mean.begin(), mean.end(), 0.f);
        std::fill(log_scale.begin(), log_scale.end(), 0.f);
        std::fill(quat.begin(), quat.end(), 0.f);
        std::fill(opacity_logit.begin(), opacity_logit.end(), 0.f);
        std::fill(f_dc.begin(), f_dc.end(), 0.f);
        std::fill(f_rest.begin(), f_rest.end(), 0.f);
        std::fill(m2d.begin(), m2d.end(), 0.f);
        std::fill(m2d_abs.begin(), m2d_abs.end(), 0.f);
        std::fill(hit.begin(), hit.end(), (unsigned char)0);
    }
};

// logit(p) (clamped away from 0/1)
static inline float logitf_(float p) {
    if (p < 1e-6f) p = 1e-6f;
    if (p > 1.f - 1e-6f) p = 1.f - 1e-6f;
    return std::log(p / (1.f - p));
}

struct Camera {
    int width = 0, height = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;   // pinhole (COLMAP pixel convention)
    int model = 1;                          // COLMAP camera model id; 17 = EQUIRECTANGULAR, 5 = OPENCV_FISHEYE
    float k[4] = {0, 0, 0, 0};              // OPENCV_FISHEYE radial coefficients k1..k4
    float R[9];                             // world->camera rotation (row-major)
    float t[3];                             // world->camera translation
};

// True for camera models whose projection is not a plain perspective divide.
static inline bool cam_is_wide(int model) { return model == 5 || model == 17; }

struct ProjGauss {
    float mx = 0, my = 0, z = 0;   // pixel mean, camera-space depth
    float conic[3] = {0, 0, 0};     // A,B,C of  power = -0.5*(A dx^2 + 2B dx dy + C dy^2)
    float cov[3] = {0, 0, 0};       // v0.5: raw Sigma2D entries (xx, xy, yy) before inversion (freq statistics)
    float radius = 0;               // bbox half-size in pixels
    float opacity = 0;              // sigmoid(opacity_logit)
    float color[3] = {0, 0, 0};     // SH -> rgb (unclamped)
    int valid = 0;
};

// ---- small math helpers ------------------------------------------------------
static inline float sigmoidf_(float x) { return 1.f / (1.f + std::exp(-x)); }

// rotation matrix from quaternion (w,x,y,z) (normalized inside)
static inline void quat_to_R(const float q[4], float R[9]) {
    float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-12f) n = 1e-12f;
    float w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z);     R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y);     R[7] = 2 * (y * z + w * x);     R[8] = 1 - 2 * (x * x + y * y);
}

// 3x3 matmul helpers (row-major, 9 floats): C = A*B, C = A*B^T, C = A^T*B
static inline void mm3(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}
static inline void mm3_ABt(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[3 * i] * B[3 * j] + A[3 * i + 1] * B[3 * j + 1] + A[3 * i + 2] * B[3 * j + 2];
}
static inline void mm3_AtB(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[i] * B[3 * j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j];
}