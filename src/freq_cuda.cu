// freq_cuda.cu — device port of upstream_freq_stats_view() (upstream statistics_kernels.cu).
// The host version walks every gaussian on a thread pool and samples the structure-tensor map 28 times
// per gaussian (random access, cache-hostile). It is pure per-gaussian math whose outputs are private
// per-gaussian slots, so it maps 1:1 onto one thread per gaussian with no atomics and no reduction.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

#include "freq_cuda.h"

namespace {

__device__ __forceinline__ uint32_t pcg_hash(uint32_t in) {
    const uint32_t state = in * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float hash_uniform(uint32_t h) { return (float)(h >> 8) * 5.9604644775390625e-8f; }

__device__ __forceinline__ void hash_normal2(uint32_t s0, uint32_t s1, uint32_t idx, float& ex, float& ey) {
    const uint32_t h1 = pcg_hash(idx ^ s0);
    const uint32_t h2 = pcg_hash(idx ^ s1);
    const float u1 = 1.f - hash_uniform(h1);
    const float u2 = hash_uniform(h2);
    const float r = sqrtf(-2.f * logf(u1));
    const float a = 6.28318530717958647692f * u2;
    ex = r * cosf(a);
    ey = r * sinf(a);
}

__device__ __forceinline__ float clampd(float v, float lo, float hi) { return fminf(hi, fmaxf(lo, v)); }

// upstream st_sample_frequency(): bilinear tap on the single-channel frequency map, plus 1e-5 floor.
__device__ __forceinline__ float st_sample_d(const float* f, int H, int W, float px, float py) {
    const float fx0 = floorf(px), fy0 = floorf(py);
    const int x0 = (int)fx0, y0 = (int)fy0;
    const float wx1 = px - fx0, wy1 = py - fy0;
    float v = 0.f;
    for (int dy = 0; dy <= 1; dy++) {
        const int yy = y0 + dy;
        if (yy < 0 || yy >= H) continue;
        const float wy = dy ? wy1 : 1.f - wy1;
        for (int dx = 0; dx <= 1; dx++) {
            const int xx = x0 + dx;
            if (xx < 0 || xx >= W) continue;
            const float w = wy * (dx ? wx1 : 1.f - wx1);
            v += w * f[(size_t)yy * (size_t)W + xx];
        }
    }
    return v + 1e-5f;
}

__device__ __forceinline__ void quat_to_Rd(const float* q, float* R) {
    float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-12f) n = 1e-12f;
    const float w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z);     R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y);     R[7] = 2 * (y * z + w * x);     R[8] = 1 - 2 * (x * x + y * y);
}

// upstream projectedAxisLengthSq()
__device__ __forceinline__ float proj_axis_sq(const float Rt[9], const float scale[3], int j, float J00, float J02,
                                              float J11, float J12) {
    const float axx = Rt[0 * 3 + j] * scale[j];
    const float axy = Rt[1 * 3 + j] * scale[j];
    const float axz = Rt[2 * 3 + j] * scale[j];
    const float u = J00 * axx + J02 * axz;
    const float v = J11 * axy + J12 * axz;
    return u * u + v * v + 1e-8f;
}

// upstream viewRotation(): Rt = R_view * Rl
__device__ __forceinline__ void view_rot_d(const float* Rv, const float* Rl, float* Rt) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            Rt[i * 3 + j] = Rv[i * 3 + 0] * Rl[j] + Rv[i * 3 + 1] * Rl[3 + j] + Rv[i * 3 + 2] * Rl[6 + j];
}

// upstream imageGradMagnitude(): sum_c |dL/dpixel_c| bilinear (zero padded) at (px, py).
__device__ __forceinline__ float grad_mag_d(const float* d, int W, int H, float px, float py) {
    const float fx0 = floorf(px), fy0 = floorf(py);
    const int x0 = (int)fx0, y0 = (int)fy0;
    const float wx1 = px - fx0, wy1 = py - fy0;
    float g = 0.f;
    for (int dy = 0; dy <= 1; dy++) {
        const int yy = y0 + dy;
        if (yy < 0 || yy >= H) continue;
        const float wy = dy ? wy1 : 1.f - wy1;
        for (int dx = 0; dx <= 1; dx++) {
            const int xx = x0 + dx;
            if (xx < 0 || xx >= W) continue;
            const float w = wy * (dx ? wx1 : 1.f - wx1);
            const size_t b = ((size_t)yy * (size_t)W + (size_t)xx) * 3;
            g += w * (fabsf(d[b]) + fabsf(d[b + 1]) + fabsf(d[b + 2]));
        }
    }
    return g;
}

__device__ __forceinline__ void sat_inc(unsigned short* p) {
    if (*p < 0xffff) ++(*p);
}

__global__ void k_freq_stats(const FreqStatsDevArgs a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    if (!a.valid[i]) return;
    if ((a.hit[i] & 2) == 0) return;  // bit 1: T_before > kCov2DMaxTHit
    const float op = 1.f / (1.f + expf(-a.opac[i]));
    if (!(op > a.freq_opacity_threshold)) return;
    const float gx = a.dm2d[(size_t)i * 2 + 0] * a.pgs_view;
    const float gy = a.dm2d[(size_t)i * 2 + 1] * a.pgs_view;
    if (!(gx * gx + gy * gy > a.grad_thr2)) return;

    const float pmx = a.mx[i], pmy = a.my[i], depth = a.zz[i];
    float Rl[9], Rt[9];
    quat_to_Rd(&a.quat[(size_t)i * 4], Rl);
    view_rot_d(a.Rv, Rl, Rt);  // Rt = R_view * Rl: both the main tap and the probe offsets live in this frame
    const float scale[3] = {expf(a.lscale[(size_t)i * 3 + 0]), expf(a.lscale[(size_t)i * 3 + 1]),
                            expf(a.lscale[(size_t)i * 3 + 2])};

    float ex, ey;
    hash_normal2(a.seed0, a.seed1, (uint32_t)i, ex, ey);
    const float L11 = sqrtf(fmaxf(a.cov0[i], 1e-6f));
    const float L21 = a.cov1[i] / L11;
    const float L22 = sqrtf(fmaxf(a.cov2[i] - L21 * L21, 1e-6f));
    const float sx = L11 * ex + pmx;
    const float sy = pmy + (L21 * ex + L22 * ey);
    const float inv_wl_min = st_sample_d(a.stf, a.stH, a.stW, sx, sy);

    const float x_z = (pmx - a.t.cx) * a.t.inv_fx, y_z = (pmy - a.t.cy) * a.t.inv_fy;
    const float inv_z = 1.f / depth;
    const float J00 = a.t.fx * inv_z, J02 = -J00 * clampd(x_z, -a.t.limx, a.t.limx);
    const float J11 = a.t.fy * inv_z, J12 = -J11 * clampd(y_z, -a.t.limy, a.t.limy);
    float a2[3];
    for (int j = 0; j < 3; j++) a2[j] = proj_axis_sq(Rt, scale, j, J00, J02, J11, J12);

    sat_inc(&a.view_count[i]);
    const float max_a2 = fmaxf(a2[0], fmaxf(a2[1], a2[2]));
    for (int j = 0; j < 3; j++) {
        const float eta = sqrtf(a2[j]) * inv_wl_min;
        int k;
        if (!(eta < 4e9f)) {
            k = 65535;
        } else {
            k = (int)ceilf(sqrtf(fmaxf(eta, 1.f)));
            if (k > 65535) k = 65535;
            if (k < 0) k = 0;
        }
        unsigned short* sk = &a.split_k[(size_t)i * 3 + j];
        if (k > (int)(*sk)) *sk = (unsigned short)k;
    }
    const float eta_max = sqrtf(max_a2) * inv_wl_min;
    if (eta_max > a.eta_hi) {
        sat_inc(&a.eta_high[i]);
    } else if (eta_max <= a.eta_lo) {
        sat_inc(&a.eta_low[i]);
    }

    if (!a.probes) return;
    const float vec_x = (pmx - a.t.cx) * (depth * a.t.inv_fx);
    const float vec_y = (pmy - a.t.cy) * (depth * a.t.inv_fy);
    for (int pid = 0; pid < 27; pid++) {
        const int gxi = (pid / 9) - 1;
        const int gyi = ((pid / 3) % 3) - 1;
        const int gzi = (pid % 3) - 1;
        const float lx = (float)gxi * a.probe_radius * scale[0];
        const float ly = (float)gyi * a.probe_radius * scale[1];
        const float lz = (float)gzi * a.probe_radius * scale[2];
        const float pcx = vec_x + (Rt[0] * lx + Rt[1] * ly + Rt[2] * lz);
        const float pcy = vec_y + (Rt[3] * lx + Rt[4] * ly + Rt[5] * lz);
        const float pcz = depth + (Rt[6] * lx + Rt[7] * ly + Rt[8] * lz);
        if (!(pcz > 0.2f)) continue;
        const float inv_pcz = 1.f / pcz;
        const float pcx_z = pcx * inv_pcz, pcy_z = pcy * inv_pcz;
        const float sxp = a.t.fx * pcx_z + a.t.cx;
        const float syp = a.t.fy * pcy_z + a.t.cy;
        if (sxp < 0.f || sxp >= (float)a.stW || syp < 0.f || syp >= (float)a.stH) continue;

        const float inv_pwl = st_sample_d(a.stf, a.stH, a.stW, sxp, syp);
        const float pJ00 = a.t.fx * inv_pcz, pJ02 = -pJ00 * clampd(pcx_z, -a.t.limx, a.t.limx);
        const float pJ11 = a.t.fy * inv_pcz, pJ12 = -pJ11 * clampd(pcy_z, -a.t.limy, a.t.limy);
        float a_max = 0.f;
        for (int j = 0; j < 3; j++) a_max = fmaxf(a_max, proj_axis_sq(Rt, scale, j, pJ00, pJ02, pJ11, pJ12));
        const float p_eta_max = sqrtf(a_max) * inv_pwl;
        const size_t out = (size_t)i * 27 + (size_t)pid;
        sat_inc(&a.probe_seen[out]);
        if (p_eta_max > a.eta_hi) sat_inc(&a.probe_high[out]);
        const float gm = grad_mag_d(a.dout, a.W, a.H, sxp, syp);
        a.probe_lossgrad[out] += gm * a.pgs_view * a.t.grad_scale;
    }
}

}  // namespace

bool freq_stats_view_cuda(const FreqStatsDevArgs& a, const char** err) {
    if (a.n <= 0) return true;
    const int blocks = (a.n + 255) / 256;
    k_freq_stats<<<blocks, 256>>>(a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        if (err) *err = cudaGetErrorString(e);
        return false;
    }
    return true;
}
