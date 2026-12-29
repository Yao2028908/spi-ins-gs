// structure_densify.cpp — v0.5: InstantGS structure-tensor densification (CPU port)
//
// Mirrors upstream InstantGS (e2a14b9):
//   instantgs/training/densification/statistics_kernels.{h,cu}   -> upstream_freq_stats_view()
//   instantgs/training/densification/densification_kernels.cu     -> probe_keep_bits(), kept_child_count(),
//                                                                    kept_cell_flat(), structure selection, clone / split
//   instantgs/training/densification/densification.cpp            -> MarkOptimizerPruneCUDA / densifyAndPrune flow
//
// Deviations from upstream (all documented in README v0.5):
//   * fp16 / __approxf intrinsics -> exact float32 math (the structure tensor map is float32, upstream __half)
//   * optimizer moments are stored in float32 (upstream quantises m/v into 16-bit words + shared exponents);
//     moments_zeroed_step is tracked exactly via the per-element AdamVec step counter t
//   * PCG hash + Box-Muller identical; camera batch sequence differs (std::mt19937 vs python), so the seed
//     hashes (step * 8 + batch index) differ
//   * gaussians are kept in original index order (upstream re-sorts survivors in Morton order)
//   * split grid overflow (k == 65535 or cells > INT_MAX) skips that parent with a warning instead of
//     TORCH_CHECK; a capacity guard (o.capacity) skips the whole densify instead of growing storage
#include "upstream.h"
#include "structure.h"  // parallel_for_strided
#include "raster.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>

// ---------------------------------------------------------------------------
// pcg hash + gaussian noise (upstream statistics_kernels.cu)
// ---------------------------------------------------------------------------
static inline uint32_t pcg_hash(uint32_t in) {
    const uint32_t state = in * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
static inline float hash_uniform(uint32_t h) { return (float)(h >> 8) * 5.9604644775390625e-8f; }  // 2^-24
static inline void hash_normal2(uint32_t seed0, uint32_t seed1, uint32_t idx, float& ex, float& ey) {
    const uint32_t h1 = pcg_hash(idx ^ seed0);
    const uint32_t h2 = pcg_hash(idx ^ seed1);
    const float u1 = 1.f - hash_uniform(h1);
    const float u2 = hash_uniform(h2);
    const float r = std::sqrt(-2.f * std::log(u1));
    const float a = 6.28318530717958647692f * u2;
    ex = r * std::cos(a);
    ey = r * std::sin(a);
}

void freq_seed_hash(uint64_t seed, uint32_t& h0, uint32_t& h1) {
    const uint32_t low = (uint32_t)seed;
    const uint32_t high = (uint32_t)(seed >> 32);
    h0 = pcg_hash(low);
    h1 = pcg_hash(low ^ 0x9e3779b9u ^ pcg_hash(high));
}

void UpstreamFreqStats::resize(int n) {
    if ((int)view_count.size() == n) { clear(); return; }
    view_count.assign((size_t)n, 0);
    eta_high.assign((size_t)n, 0);
    eta_low.assign((size_t)n, 0);
    split_k.assign((size_t)n * 3, 0);
    probe_seen.assign((size_t)n * kProbeCells, 0);
    probe_high.assign((size_t)n * kProbeCells, 0);
    probe_lossgrad.assign((size_t)n * kProbeCells, 0.f);
}
void UpstreamFreqStats::grow(int n) {
    if (n <= size()) return;
    view_count.resize((size_t)n, 0);
    eta_high.resize((size_t)n, 0);
    eta_low.resize((size_t)n, 0);
    split_k.resize((size_t)n * 3, 0);
    probe_seen.resize((size_t)n * kProbeCells, 0);
    probe_high.resize((size_t)n * kProbeCells, 0);
    probe_lossgrad.resize((size_t)n * kProbeCells, 0.f);
}

void UpstreamFreqStats::clear() {
    std::fill(view_count.begin(), view_count.end(), (unsigned short)0);
    std::fill(eta_high.begin(), eta_high.end(), (unsigned short)0);
    std::fill(eta_low.begin(), eta_low.end(), (unsigned short)0);
    std::fill(split_k.begin(), split_k.end(), (unsigned short)0);
    std::fill(probe_seen.begin(), probe_seen.end(), (unsigned short)0);
    std::fill(probe_high.begin(), probe_high.end(), (unsigned short)0);
    std::fill(probe_lossgrad.begin(), probe_lossgrad.end(), 0.f);
}

namespace {

// upstream statistics_kernels.cu: freqCameraTerms()
struct FreqTerms {
    float cx = 0, cy = 0, limx = 0, limy = 0, fx = 0, fy = 0, inv_fx = 0, inv_fy = 0, grad_scale = 0;
};

FreqTerms make_freq_terms(const Camera& full_cam, const StructureTensorMap& st) {
    FreqTerms t;
    const int width = st.W, height = st.H;  // upstream: st_W / st_H of the full-res structure-tensor map
    const float tan_fovx = (float)full_cam.width / (2.f * full_cam.fx);
    const float tan_fovy = (float)full_cam.height / (2.f * full_cam.fy);
    t.cx = ((float)width - 1.f) * 0.5f;
    t.cy = ((float)height - 1.f) * 0.5f;
    t.limx = 1.3f * tan_fovx;  // kFrustumGuard
    t.limy = 1.3f * tan_fovy;
    t.fx = (float)width / (2.f * tan_fovx);
    t.fy = (float)height / (2.f * tan_fovy);
    t.inv_fx = 1.f / t.fx;
    t.inv_fy = 1.f / t.fy;
    t.grad_scale = pixel_grad_scale_for(width, height);
    return t;
}

inline float clampf(float v, float lo, float hi) { return std::fmin(hi, std::fmax(lo, v)); }

// upstream projectedAxisLengthSq()
inline float projected_axis_length_sq(const float Rt[9], const float scale[3], int j, float J00, float J02,
                                      float J11, float J12) {
    const float axx = Rt[0 * 3 + j] * scale[j];
    const float axy = Rt[1 * 3 + j] * scale[j];
    const float axz = Rt[2 * 3 + j] * scale[j];
    const float u = J00 * axx + J02 * axz;
    const float v = J11 * axy + J12 * axz;
    return u * u + v * v + 1e-8f;
}

// upstream viewRotation(): Rt = R_view * Rl
inline void view_rotation(const float R_view[9], const float Rl[9], float Rt[9]) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            Rt[i * 3 + j] = R_view[i * 3 + 0] * Rl[j] + R_view[i * 3 + 1] * Rl[3 + j] + R_view[i * 3 + 2] * Rl[6 + j];
}

// upstream imageGradMagnitude(): sum_c |dL/dpixel_c| sampled bilinear (zero-padded) at (px, py).
float image_grad_magnitude(const float* d_out, int W, int H, float px, float py) {
    const float fx0 = std::floor(px), fy0 = std::floor(py);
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
            const size_t base = ((size_t)yy * W + xx) * 3;
            g += w * (std::fabs(d_out[base + 0]) + std::fabs(d_out[base + 1]) + std::fabs(d_out[base + 2]));
        }
    }
    return g;
}

}  // namespace

// ---------------------------------------------------------------------------
// upstream UpdateFreqStatsCUDA (one view)
// ---------------------------------------------------------------------------
void upstream_freq_stats_view(const Gaussians& g, const Camera& full_cam, const FreqViewData& vd,
                              const StructureTensorMap& st, const UpstreamOpts& o, UpstreamFreqStats& fs,
                              bool probes) {
    const int n = g.n;
    if (!st.ok() || n <= 0) return;
    if (fs.size() < n) fs.grow(n);  // grow only (new gaussians start zeroed); callers clear at events
    if (fs.size() != n || (int)vd.proj.size() != n) return;

    const int W = vd.W, H = vd.H;
    const int stW = st.W, stH = st.H;
    const float pgs_view = pixel_gradient_scale(W * H);  // upstream backward: gradient_scale = views * pgs
    const FreqTerms t = make_freq_terms(full_cam, st);
    const float freq_grad_threshold = 0.1f * o.structure_grad_threshold;  // upstream interface/training.cpp
    const float grad_thr2 = freq_grad_threshold * freq_grad_threshold;
    const float eta_hi = o.eta_high_threshold, eta_lo = o.eta_low_threshold;
    const int rest = g.rest_count();
    (void)rest;

    parallel_for_strided(n, [&](int i) {
        const ProjGauss& p = vd.proj[i];
        if (!p.valid) return;
        if ((vd.hit[(size_t)i] & 2) == 0) return;  // cov2D_depth[kCov2DMaxTHit] == 0 (bit 1: T_before > gate)
        const float op = 1.f / (1.f + std::exp(-g.opacity_logit[i]));
        if (!(op > o.freq_opacity_threshold)) return;
        const float gx = vd.m2d[(size_t)i * 2 + 0] * pgs_view;
        const float gy = vd.m2d[(size_t)i * 2 + 1] * pgs_view;
        if (!(gx * gx + gy * gy > grad_thr2)) return;

        const float mx = p.mx, my = p.my, depth = p.z;
        float Rl[9];
        quat_to_R(&g.quat[(size_t)i * 4], Rl);
        const float scale[3] = {std::exp(g.log_scale[(size_t)i * 3 + 0]), std::exp(g.log_scale[(size_t)i * 3 + 1]),
                                std::exp(g.log_scale[(size_t)i * 3 + 2])};

        float ex, ey;
        hash_normal2(vd.seed0, vd.seed1, (uint32_t)i, ex, ey);
        const float L11 = std::sqrt(std::fmax(p.cov[0], 1e-6f));
        const float L21 = p.cov[1] / L11;
        const float L22 = std::sqrt(std::fmax(p.cov[2] - L21 * L21, 1e-6f));
        const float sx = L11 * ex + mx;
        const float sy = my + (L21 * ex + L22 * ey);
        const float inv_wavelength_min = st_sample_frequency(st, sx, sy);

        const float x_z = (mx - t.cx) * t.inv_fx, y_z = (my - t.cy) * t.inv_fy;
        const float inv_z = 1.f / depth;
        const float J00 = t.fx * inv_z, J02 = -J00 * clampf(x_z, -t.limx, t.limx);
        const float J11 = t.fy * inv_z, J12 = -J11 * clampf(y_z, -t.limy, t.limy);
        float Rt[9];
        view_rotation(full_cam.R, Rl, Rt);
        float a2[3];
        for (int j = 0; j < 3; j++) a2[j] = projected_axis_length_sq(Rt, scale, j, J00, J02, J11, J12);

        if (fs.view_count[i] < 0xffff) fs.view_count[i]++;
        const float max_a2 = std::fmax(a2[0], std::fmax(a2[1], a2[2]));
        for (int j = 0; j < 3; j++) {
            const float eta = std::sqrt(a2[j]) * inv_wavelength_min;
            int k;
            if (!(eta < 4e9f)) {
                k = 65535;
            } else {
                k = (int)std::ceil(std::sqrt(std::fmax(eta, 1.f)));
                if (k > 65535) k = 65535;
                if (k < 0) k = 0;
            }
            unsigned short& sk = fs.split_k[(size_t)i * 3 + j];
            if (k > (int)sk) sk = (unsigned short)k;
        }
        const float eta_max = std::sqrt(max_a2) * inv_wavelength_min;
        if (eta_max > eta_hi) {
            if (fs.eta_high[i] < 0xffff) fs.eta_high[i]++;
        } else if (eta_max <= eta_lo) {
            if (fs.eta_low[i] < 0xffff) fs.eta_low[i]++;
        }

        if (!probes) return;
        const float vec_x = (mx - t.cx) * (depth * t.inv_fx);
        const float vec_y = (my - t.cy) * (depth * t.inv_fy);
        for (int pid = 0; pid < UpstreamFreqStats::kProbeCells; pid++) {
            const int gxi = (pid / 9) - 1;         // probeCellX(pid) - 1
            const int gyi = ((pid / 3) % 3) - 1;   // probeCellY(pid) - 1
            const int gzi = (pid % 3) - 1;         // probeCellZ(pid) - 1
            const float lx = (float)gxi * o.probe_radius * scale[0];
            const float ly = (float)gyi * o.probe_radius * scale[1];
            const float lz = (float)gzi * o.probe_radius * scale[2];
            const float pcx = vec_x + (Rt[0] * lx + Rt[1] * ly + Rt[2] * lz);
            const float pcy = vec_y + (Rt[3] * lx + Rt[4] * ly + Rt[5] * lz);
            const float pcz = depth + (Rt[6] * lx + Rt[7] * ly + Rt[8] * lz);
            if (!(pcz > 0.2f)) continue;  // kNearPlane
            const float inv_pcz = 1.f / pcz;
            const float pcx_z = pcx * inv_pcz, pcy_z = pcy * inv_pcz;
            const float sxp = t.fx * pcx_z + t.cx;
            const float syp = t.fy * pcy_z + t.cy;
            if (sxp < 0.f || sxp >= (float)stW || syp < 0.f || syp >= (float)stH) continue;

            const float inv_pwavelength_min = st_sample_frequency(st, sxp, syp);
            const float pJ00 = t.fx * inv_pcz, pJ02 = -pJ00 * clampf(pcx_z, -t.limx, t.limx);
            const float pJ11 = t.fy * inv_pcz, pJ12 = -pJ11 * clampf(pcy_z, -t.limy, t.limy);
            float a_max = 0.f;
            for (int j = 0; j < 3; j++)
                a_max = std::fmax(a_max, projected_axis_length_sq(Rt, scale, j, pJ00, pJ02, pJ11, pJ12));
            const float p_eta_max = std::sqrt(a_max) * inv_pwavelength_min;
            const size_t out = (size_t)i * UpstreamFreqStats::kProbeCells + (size_t)pid;
            if (fs.probe_seen[out] < 0xffff) fs.probe_seen[out]++;
            if (p_eta_max > eta_hi && fs.probe_high[out] < 0xffff) fs.probe_high[out]++;
            // upstream stores the pixel gradient pre-scaled by pgs_view; lossgrad sums grad_mag * grad_scale
            const float grad_mag = image_grad_magnitude(vd.d_out.data(), W, H, sxp, syp);
            fs.probe_lossgrad[out] += grad_mag * pgs_view * t.grad_scale;
        }
    });
}

// ---------------------------------------------------------------------------
// probe helpers (upstream densification_kernels.cu)
// ---------------------------------------------------------------------------
namespace {
inline int probe_cell_x(int id) { return id / 9; }
inline int probe_cell_y(int id) { return (id / 3) % 3; }
inline int probe_cell_z(int id) { return id % 3; }
// ProbeAxisPartition: cells = {children >> 1, children & 1, children >> 1}
inline int axis_cell(int children, int cell) { return cell == 1 ? (children & 1) : (children >> 1); }
}  // namespace

bool probe_keep_bits(const unsigned short* seen, const unsigned short* high, const float* lossgrad,
                     float split_ratio_threshold, float loss_ratio_threshold, uint32_t& bits) {
    constexpr int kCells = UpstreamFreqStats::kProbeCells;
    constexpr float kLossEps = 1e-12f;  // kProbeLossEpsilon
    float grad_sum = 0.f, seen_cells = 0.f;
    for (int j = 0; j < kCells; j++) {
        const float s = (float)seen[j];
        if (s > 0.f) {
            grad_sum += lossgrad[j] / std::fmax(s, 1.f);
            seen_cells += 1.f;
        }
    }
    const float mean_lossgrad = grad_sum / std::fmax(seen_cells, 1.f);
    const float inv_mean = 1.f / std::fmax(mean_lossgrad, kLossEps);
    bits = 0u;
    for (int j = 0; j < kCells; j++) {
        const float s = (float)seen[j];
        const float inv_seen = 1.f / std::fmax(s, 1.f);
        const float raw_score = (float)high[j] * inv_seen;
        const bool base_keep = (s > 0.f) && (raw_score > split_ratio_threshold);
        const float loss_rel = (mean_lossgrad > kLossEps) ? (lossgrad[j] * inv_seen) * inv_mean : 1.f;
        if (base_keep && (loss_rel >= loss_ratio_threshold)) bits |= 1u << j;
    }
    return bits != 0u;
}

int kept_child_count(uint32_t keep_bits, int kx, int ky, int kz) {
    long long kept = 0;
    for (int id = 0; id < UpstreamFreqStats::kProbeCells; id++) {
        if (!((keep_bits >> id) & 1u)) continue;
        kept += (long long)axis_cell(kx, probe_cell_x(id)) * (long long)axis_cell(ky, probe_cell_y(id)) *
                (long long)axis_cell(kz, probe_cell_z(id));
    }
    return (int)kept;
}

int kept_cell_flat(uint32_t keep_bits, int kx, int ky, int kz, int r) {
    int line[9], slab[3];
    for (int cx = 0; cx < 3; cx++) {
        slab[cx] = 0;
        for (int cy = 0; cy < 3; cy++) {
            int kept = 0;
            for (int cz = 0; cz < 3; cz++)
                if ((keep_bits >> (9 * cx + 3 * cy + cz)) & 1u) kept += axis_cell(kz, cz);
            line[3 * cx + cy] = kept;
            slab[cx] += kept * axis_cell(ky, cy);
        }
    }
    int cx = 0, ix = 0;
    while (r >= axis_cell(kx, cx) * slab[cx]) {
        r -= axis_cell(kx, cx) * slab[cx];
        ix += axis_cell(kx, cx);
        ++cx;
    }
    ix += r / slab[cx];
    r %= slab[cx];
    int cy = 0, iy = 0;
    while (r >= axis_cell(ky, cy) * line[3 * cx + cy]) {
        r -= axis_cell(ky, cy) * line[3 * cx + cy];
        iy += axis_cell(ky, cy);
        ++cy;
    }
    iy += r / line[3 * cx + cy];
    r %= line[3 * cx + cy];
    int cz = 0, iz = 0;
    for (;;) {
        const int width = ((keep_bits >> (9 * cx + 3 * cy + cz)) & 1u) ? axis_cell(kz, cz) : 0;
        if (r < width) break;
        r -= width;
        iz += axis_cell(kz, cz);
        ++cz;
    }
    iz += r;
    return (ix * ky + iy) * kz + iz;
}

// ---------------------------------------------------------------------------
// structure densify event body
// ---------------------------------------------------------------------------
namespace {

// append a copy of gaussian `src` (clone: full parameter copy, upstream densifyAndCloneCUDA)
void append_clone(Gaussians& g, int src) {
    const int n = g.n;
    const int rest = g.rest_count();
    g.mean.resize((size_t)(n + 1) * 3);
    g.log_scale.resize((size_t)(n + 1) * 3);
    g.quat.resize((size_t)(n + 1) * 4);
    g.opacity_logit.resize(n + 1);
    g.f_dc.resize((size_t)(n + 1) * 3);
    g.f_rest.resize((size_t)(n + 1) * rest);
    std::memcpy(&g.mean[(size_t)n * 3], &g.mean[(size_t)src * 3], sizeof(float) * 3);
    std::memcpy(&g.log_scale[(size_t)n * 3], &g.log_scale[(size_t)src * 3], sizeof(float) * 3);
    std::memcpy(&g.quat[(size_t)n * 4], &g.quat[(size_t)src * 4], sizeof(float) * 4);
    g.opacity_logit[n] = g.opacity_logit[src];
    std::memcpy(&g.f_dc[(size_t)n * 3], &g.f_dc[(size_t)src * 3], sizeof(float) * 3);
    if (rest > 0) std::memcpy(&g.f_rest[(size_t)n * rest], &g.f_rest[(size_t)src * rest], sizeof(float) * rest);
    g.n = n + 1;
}

// writeAnalyticSplitChild: one grid-split child of parent pidx at flat cell index `flat` in [0, kx*ky*kz)
void append_split_child(Gaussians& g, int pidx, int flat, int kx, int ky, int kz, const UpstreamOpts& o) {
    const int n = g.n;
    const int rest = g.rest_count();
    g.mean.resize((size_t)(n + 1) * 3);
    g.log_scale.resize((size_t)(n + 1) * 3);
    g.quat.resize((size_t)(n + 1) * 4);
    g.opacity_logit.resize(n + 1);
    g.f_dc.resize((size_t)(n + 1) * 3);
    g.f_rest.resize((size_t)(n + 1) * rest);

    const int iz = flat % kz;
    const int iy = (flat / kz) % ky;
    const int ix = flat / (ky * kz);
    const float gx = (float)ix - (float)(kx - 1) * 0.5f;
    const float gy = (float)iy - (float)(ky - 1) * 0.5f;
    const float gz = (float)iz - (float)(kz - 1) * 0.5f;
    const float raw0 = g.log_scale[(size_t)pidx * 3 + 0], raw1 = g.log_scale[(size_t)pidx * 3 + 1],
                raw2 = g.log_scale[(size_t)pidx * 3 + 2];
    const float pw = o.structure_child_scale_power;
    g.log_scale[(size_t)n * 3 + 0] = raw0 - pw * std::log((float)kx);
    g.log_scale[(size_t)n * 3 + 1] = raw1 - pw * std::log((float)ky);
    g.log_scale[(size_t)n * 3 + 2] = raw2 - pw * std::log((float)kz);
    const float sq12 = 3.4641016151377544f;  // sqrt(12)
    const float lx = sq12 * gx * std::exp(raw0) / (float)kx;
    const float ly = sq12 * gy * std::exp(raw1) / (float)ky;
    const float lz = sq12 * gz * std::exp(raw2) / (float)kz;
    float R[9];
    quat_to_R(&g.quat[(size_t)pidx * 4], R);
    for (int k = 0; k < 3; k++) {
        g.mean[(size_t)n * 3 + k] = g.mean[(size_t)pidx * 3 + k] + (R[k * 3 + 0] * lx + R[k * 3 + 1] * ly + R[k * 3 + 2] * lz);
        g.f_dc[(size_t)n * 3 + k] = g.f_dc[(size_t)pidx * 3 + k];
    }
    for (int k = 0; k < 4; k++) g.quat[(size_t)n * 4 + k] = g.quat[(size_t)pidx * 4 + k];
    // childOpacityLogit: scale == 1 returns the parent logit unchanged
    g.opacity_logit[n] = o.structure_child_opacity_scale == 1.f
                             ? g.opacity_logit[pidx]
                             : logitf_(std::fmin(std::fmax(sigmoidf_(g.opacity_logit[pidx]) * o.structure_child_opacity_scale,
                                                            1e-7f),
                                                 1.f - 1e-7f));
    if (rest > 0) std::memcpy(&g.f_rest[(size_t)n * rest], &g.f_rest[(size_t)pidx * rest], sizeof(float) * rest);
    g.n = n + 1;
}

}  // namespace

void upstream_structure_densify(Gaussians& g, const UpstreamOpts& o, UpstreamAdam& adam, UpstreamDensifyStats* stats,
                                UpstreamFreqStats* freq, UpstreamEventResult& res) {
    // IGS_EVENTPROF=1 -> per-stage wall clock for the density event (host side).
    static int evprof = -1;
    if (evprof < 0) {
        const char* e = std::getenv("IGS_EVENTPROF");
        evprof = (e && e[0] == '1') ? 1 : 0;
    }
    double ep_t = 0.0, ep_sel = 0.0, ep_opt = 0.0, ep_plan = 0.0, ep_app = 0.0, ep_cmp = 0.0;
    auto ep_now = []() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    if (evprof) ep_t = ep_now();
    const int n0 = g.n;
    if (n0 <= 0) return;
    const float dense_thr = o.percent_dense * o.spatial_lr_scale;
    const bool probes_on = o.probe_split_ratio_threshold > 0.f;
    const bool opt_prune_on = o.optimizer_prune_fraction > 0.f;
    const bool have_stats = stats && (int)stats->accum.size() == n0;
    const bool have_freq = freq && freq->size() == n0;

    std::vector<unsigned char> clone_mask((size_t)n0, 0), split_mask((size_t)n0, 0), prune_mask((size_t)n0, 0),
        protected_mask((size_t)n0, 0);

    // ---- structureDensifySelectCUDA ----
    for (int i = 0; i < n0; i++) {
        float grads = 0.f, grads_abs = 0.f;
        if (have_stats && stats->denom[i] != 0) {
            grads = stats->accum[i] / (float)stats->denom[i];
            grads_abs = stats->accum_abs[i] / (float)stats->denom[i];
        }
        const bool clone_grad_high = std::fabs(grads) >= o.structure_grad_threshold;
        const bool abs_high = std::fabs(grads_abs) >= o.structure_grad_abs_threshold;
        const bool ratio_grad_high = std::fabs(grads) >= o.split_ratio_grad_threshold;
        const float vc = have_freq ? (float)freq->view_count[i] : 0.f;
        const bool valid = vc > 0.f;
        const float high_ratio = valid ? (float)freq->eta_high[i] / vc : 0.f;
        const float low_ratio = valid ? (float)freq->eta_low[i] / vc : 0.f;
        const bool high_ratio_and_grad = (high_ratio > o.split_ratio_threshold) && ratio_grad_high;
        const float max_scale = std::exp(std::fmax(g.log_scale[(size_t)i * 3 + 0],
                                                   std::fmax(g.log_scale[(size_t)i * 3 + 1], g.log_scale[(size_t)i * 3 + 2])));
        const bool is_small = max_scale <= dense_thr;
        const bool is_large = !is_small;
        const bool important = vc > o.importance_score_threshold;
        const bool clone = important && is_small && (high_ratio_and_grad || clone_grad_high);
        const bool split = important && is_large && (high_ratio_and_grad || abs_high);
        const bool ever_vis = have_stats ? (stats->ever_visible.size() == (size_t)n0 ? stats->ever_visible[i] != 0 : true)
                                         : true;
        prune_mask[i] = ((low_ratio > o.prune_ratio_threshold) && valid) || !ever_vis;
        clone_mask[i] = clone;
        split_mask[i] = split;
        protected_mask[i] = high_ratio_and_grad || clone || split;
    }
    (void)opt_prune_on;
    if (evprof) {
        const double t = ep_now();
        ep_sel = t - ep_t;
        ep_t = t;
    }

    // ---- optimizer-score prune (MarkOptimizerPruneCUDA / OptimizerPruneKey) ----
    if (opt_prune_on) {
        constexpr float kDenominatorFloor = 1e-6f;
        constexpr float kExcludeBelow = 0.05f;  // prune_min_opacity
        const int max_remove = std::min((int)((double)n0 * (double)o.optimizer_prune_fraction), n0 - 1);
        if (max_remove > 0) {
            const AdamVec& op_slot = adam.slot[3];
            std::vector<std::pair<float, int>> cand;
            cand.reserve((size_t)n0);
            for (int i = 0; i < n0; i++) {
                if (prune_mask[i] || protected_mask[i]) continue;
                const float op = sigmoidf_(g.opacity_logit[i]);
                if (op < kExcludeBelow) continue;
                const size_t k = (size_t)i;
                float moment = 0.f;
                if (k < op_slot.v.size() && k < op_slot.t.size() && op_slot.t[k] > 0) {
                    const float bc2 = 1.f - std::pow(op_slot.b2, (float)op_slot.t[k]);
                    moment = bc2 > 0.f ? op_slot.v[k] / bc2 : 0.f;
                }
                if (!(moment > 0.f)) continue;
                const float one_minus = 1.f - op;
                const float denom = std::fmax(one_minus * one_minus, kDenominatorFloor);
                cand.emplace_back(moment / denom, i);
            }
            if ((int)cand.size() > max_remove) {
                // (score, index) is a total order, so the top-max_remove set and its order are unique:
                // nth_element + sorting just that prefix equals the full stable_sort (25 ms -> 12 ms).
                auto less = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                    if (a.first != b.first) return a.first < b.first;
                    return a.second < b.second;
                };
                std::nth_element(cand.begin(), cand.begin() + max_remove, cand.end(), less);
                std::sort(cand.begin(), cand.begin() + max_remove, less);
                for (int j = 0; j < max_remove; j++) {
                    prune_mask[(size_t)cand[(size_t)j].second] = 1;
                    res.optimizer_pruned++;
                }
            } else {
                for (auto& c : cand) {
                    prune_mask[(size_t)c.second] = 1;
                    res.optimizer_pruned++;
                }
            }
        }
    }

    if (evprof) {
        const double t = ep_now();
        ep_opt = t - ep_t;
        ep_t = t;
    }
    // ---- planSplitGrid: k per axis + overflow flag ----
    std::vector<int> gain((size_t)n0, 0);  // children per split parent (0 = not a split parent / skipped)
    std::vector<uint32_t> keep_bits_arr((size_t)n0, 0);
    std::vector<unsigned short> k_arr((size_t)n0 * 3, 0);
    int k_clone = 0;
    for (int i = 0; i < n0; i++) if (clone_mask[i]) k_clone++;
    long long k_total = 0;
    bool grid_flag = false;
    for (int i = 0; i < n0; i++) {
        if (!split_mask[i]) continue;
        int k[3];
        bool saturated = false;
        for (int c = 0; c < 3; c++) {
            k[c] = have_freq ? std::max((int)freq->split_k[(size_t)i * 3 + c], 1) : 1;
            saturated |= (k[c] == 65535);
            k_arr[(size_t)i * 3 + c] = (unsigned short)k[c];
        }
        const long long cells = (long long)k[0] * (long long)k[1] * (long long)k[2];
        if (saturated || cells > (long long)std::numeric_limits<int>::max()) {
            grid_flag = true;  // upstream: TORCH_CHECK failure; here: skip this parent with a warning
            continue;
        }
        int repeats;
        if (probes_on && have_freq) {
            uint32_t bits = 0;
            const size_t base = (size_t)i * UpstreamFreqStats::kProbeCells;
            probe_keep_bits(&freq->probe_seen[base], &freq->probe_high[base], &freq->probe_lossgrad[base],
                            o.probe_split_ratio_threshold, o.probe_loss_ratio_threshold, bits);
            keep_bits_arr[(size_t)i] = bits;
            repeats = bits ? kept_child_count(bits, k[0], k[1], k[2]) : 0;
        } else {
            repeats = (int)cells;
        }
        // if the kept cells produce no children, the parent still gets its children via full range guards
        if (repeats <= 0) { gain[(size_t)i] = 0; continue; }
        gain[(size_t)i] = repeats;
        k_total += repeats;
    }
    if (grid_flag) {
        res.structure_skipped_grid = true;
        std::fprintf(stderr, "[upstream] warning: structure split grid overflow (split_k == 65535 or cells > INT_MAX), parent(s) skipped\n");
    }

    // ---- capacity guard (upstream grows its storage; here: skip the densify with a warning) ----
    const long long fresh = (long long)k_clone + k_total;
    const bool fits = (long long)n0 + fresh <= (long long)o.capacity;
    if (!fits) {
        res.structure_skipped_capacity = true;
        std::fprintf(stderr, "[upstream] warning: structure densify skipped: %lld new gaussians exceed capacity %d (n=%d)\n",
                     fresh, o.capacity, n0);
        return;
    }

    if (evprof) {
        const double t = ep_now();
        ep_plan = t - ep_t;
        ep_t = t;
    }
    // ---- execute: clones first (appended in index order), then split children ----
    for (int i = 0; i < n0; i++) {
        if (!clone_mask[i]) continue;
        append_clone(g, i);
        res.structure_clones++;
    }
    std::vector<unsigned char> parents_with_children((size_t)n0, 0);
    for (int i = 0; i < n0; i++) {
        const int repeats = gain[(size_t)i];
        if (repeats <= 0) continue;
        const int kx = k_arr[(size_t)i * 3 + 0], ky = k_arr[(size_t)i * 3 + 1], kz = k_arr[(size_t)i * 3 + 2];
        const uint32_t bits = keep_bits_arr[(size_t)i];
        const bool use_bits = probes_on && have_freq;
        for (int r = 0; r < repeats; r++) {
            const int flat = use_bits ? kept_cell_flat(bits, kx, ky, kz, r) : r;
            append_split_child(g, i, flat, kx, ky, kz, o);
            res.structure_splits++;
        }
        parents_with_children[(size_t)i] = 1;
    }
    // grow Adam once: new gaussians start with fresh moments (m = v = 0, t = 0)
    if (g.n > n0) adam.grow(g);

    if (evprof) {
        const double t = ep_now();
        ep_app = t - ep_t;
        ep_t = t;
    }
    // ---- markSurvivors (StructureEventGaussians) ----
    const int live = g.n;
    std::vector<int> keep;
    keep.reserve((size_t)live);
    {
        // The predicate is a sigmoid + up to three exps per gaussian (~70 ms serial at 420k rows).
        // Evaluate it in parallel, then compact the index list with one cheap serial pass.
        std::vector<unsigned char> keep_flag((size_t)live, 0);
        const bool scale_gate = o.prune_max_scale > 0.f;
        parallel_for_strided(live, [&](int i) {
            bool drop = false;
            if (sigmoidf_(g.opacity_logit[(size_t)i]) < o.prune_min_opacity) drop = true;
            if (!drop && scale_gate) {
                const float ms = std::exp(std::fmax(g.log_scale[(size_t)i * 3 + 0],
                                                    std::fmax(g.log_scale[(size_t)i * 3 + 1],
                                                              g.log_scale[(size_t)i * 3 + 2])));
                if (ms > o.prune_max_scale) drop = true;
            }
            if (!drop && i < n0 && (prune_mask[(size_t)i] || parents_with_children[(size_t)i])) drop = true;
            keep_flag[(size_t)i] = drop ? 0 : 1;
        });
        for (int i = 0; i < live; i++)
            if (keep_flag[(size_t)i]) keep.push_back(i);
    }
    const int removed = live - (int)keep.size();
    res.structure_pruned = removed;
    res.pruned += removed;
    if (removed > 0) {
        if ((int)keep.size() == 0) {
            // never drop every gaussian (upstream keeps at least one; capacity guard above makes this unreachable
            // for normal inputs, but be defensive)
            keep.push_back(0);
            res.structure_pruned--;
            res.pruned--;
        }
        upstream_compact_all(g, keep, adam, stats, freq);
    }
    if (evprof) {
        ep_cmp = ep_now() - ep_t;
        std::fprintf(stderr,
                     "[evprof] n0=%d select=%.1f optprune=%.1f plan=%.1f append=%.1f compact=%.1f ms\n", n0, ep_sel * 1e3,
                     ep_opt * 1e3, ep_plan * 1e3, ep_app * 1e3, ep_cmp * 1e3);
    }
}
