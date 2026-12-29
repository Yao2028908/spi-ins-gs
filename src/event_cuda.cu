// event_cuda.cu — device-resident density event for the upstream (InstantGS) schedule.
//
// Numerically a one-to-one port of
//   upstream_structure_densify()  (select -> optimizer prune -> planSplitGrid -> append ->
//                                  markSurvivors -> compact)
//   upstream_apply_event()        (structure / long_axis / reset / prune branches, in that order)
// but every array it touches is already resident in VRAM, so the event is a kernel sequence instead of
// download -> serial host maths -> upload. Only counters and the final state go back to the host.
#include "event_cuda.h"

#ifdef IGS_WITH_CUDA

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <algorithm>

// IGS_EVENT_GPU_DEBUG=1 makes every stage block, so an async fault is attributed to the kernel that
// raised it instead of surfacing at the next synchronising call.
static cudaError_t ev_check(int line) {
    static const int dbg = []() {
        const char* e = std::getenv("IGS_EVENT_GPU_DEBUG");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    if (!dbg) return cudaPeekAtLastError();
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) std::fprintf(stderr, "[evdbg] event_cuda.cu:%d -> %s\n", line,
                                        cudaGetErrorString(e));
    return e;
}

namespace {

// ---------------------------------------------------------------------------
// option block (the UpstreamOpts fields a density event reads)
// ---------------------------------------------------------------------------
struct EvCfg {
    float structure_grad_threshold, structure_grad_abs_threshold, split_ratio_grad_threshold;
    float split_ratio_threshold, importance_score_threshold, prune_ratio_threshold;
    float percent_dense, spatial_lr_scale;
    float optimizer_prune_fraction, prune_min_opacity, prune_max_scale;
    float probe_split_ratio_threshold, probe_loss_ratio_threshold;
    float densify_grad_abs_threshold, densify_grad_consistency_mult;
    float densify_child_shrink, densify_child_offset, densify_child_opacity_scale;
    float structure_child_scale_power, structure_child_opacity_scale, structure_opacity_ceiling;
    float opacity_reset_decay, densify_prune_min_opacity;
    float adam_b2;
    int capacity;
};

// device mirror of upstream sigmoidf_ / logitf_
__device__ __forceinline__ float d_sig(float x) { return (float)(1.0 / (1.0 + exp(-(double)x))); }
__device__ __forceinline__ float d_logit(float s) {
    const float c = fminf(fmaxf(s, 1e-7f), 1.f - 1e-7f);
    return logf(c / (1.f - c));
}
__device__ __forceinline__ float d_cap_op(float logit, float ceiling) { return d_logit(fminf(d_sig(logit), ceiling)); }
__device__ __forceinline__ float d_decay_op(float logit, float decay) { return d_logit(d_sig(logit) * decay); }

// quat_to_rot (upstream.cpp): quaternion = (w, x, y, z), row-major 3x3
__device__ __forceinline__ void d_quat_R(const float* q, float* R) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1.f - 2.f * (y * y + z * z);
    R[1] = 2.f * (x * y - w * z);
    R[2] = 2.f * (x * z + w * y);
    R[3] = 2.f * (x * y + w * z);
    R[4] = 1.f - 2.f * (x * x + z * z);
    R[5] = 2.f * (y * z - w * x);
    R[6] = 2.f * (x * z - w * y);
    R[7] = 2.f * (y * z + w * x);
    R[8] = 1.f - 2.f * (x * x + y * y);
}

// ---- probe helpers (upstream densification_kernels.cu) ----
__device__ __forceinline__ int pr_x(int id) { return id / 9; }
__device__ __forceinline__ int pr_y(int id) { return (id / 3) % 3; }
__device__ __forceinline__ int pr_z(int id) { return id % 3; }
__device__ __forceinline__ int pr_axis_cell(int children, int cell) {
    return cell == 1 ? (children & 1) : (children >> 1);
}

// probe_keep_bits: 27-bit keep mask of probe cells for one split parent
__device__ __forceinline__ unsigned d_keep_bits(const unsigned short* seen, const unsigned short* high,
                                                const float* lossgrad, float split_thr, float loss_thr) {
    constexpr int kCells = 27;
    constexpr float kEps = 1e-12f;
    float grad_sum = 0.f, seen_cells = 0.f;
    for (int j = 0; j < kCells; j++) {
        const float s = (float)seen[j];
        if (s > 0.f) {
            grad_sum += lossgrad[j] / fmaxf(s, 1.f);
            seen_cells += 1.f;
        }
    }
    const float mean_lossgrad = grad_sum / fmaxf(seen_cells, 1.f);
    const float inv_mean = 1.f / fmaxf(mean_lossgrad, kEps);
    unsigned bits = 0u;
    for (int j = 0; j < kCells; j++) {
        const float s = (float)seen[j];
        const float inv_seen = 1.f / fmaxf(s, 1.f);
        const float raw_score = (float)high[j] * inv_seen;
        const bool base_keep = (s > 0.f) && (raw_score > split_thr);
        const float loss_rel = (mean_lossgrad > kEps) ? (lossgrad[j] * inv_seen) * inv_mean : 1.f;
        if (base_keep && (loss_rel >= loss_thr)) bits |= 1u << j;
    }
    return bits;
}

__device__ __forceinline__ int d_kept_count(unsigned bits, int kx, int ky, int kz) {
    long long kept = 0;
    for (int id = 0; id < 27; id++) {
        if (!((bits >> id) & 1u)) continue;
        kept += (long long)pr_axis_cell(kx, pr_x(id)) * (long long)pr_axis_cell(ky, pr_y(id)) *
                (long long)pr_axis_cell(kz, pr_z(id));
    }
    return (int)kept;
}

__device__ __forceinline__ int d_cell_flat(unsigned bits, int kx, int ky, int kz, int r) {
    int line[9], slab[3];
    for (int cx = 0; cx < 3; cx++) {
        slab[cx] = 0;
        for (int cy = 0; cy < 3; cy++) {
            int kept = 0;
            for (int cz = 0; cz < 3; cz++)
                if ((bits >> (9 * cx + 3 * cy + cz)) & 1u) kept += pr_axis_cell(kz, cz);
            line[3 * cx + cy] = kept;
            slab[cx] += kept * pr_axis_cell(ky, cy);
        }
    }
    int cx = 0, ix = 0;
    while (r >= pr_axis_cell(kx, cx) * slab[cx]) {
        r -= pr_axis_cell(kx, cx) * slab[cx];
        ix += pr_axis_cell(kx, cx);
        ++cx;
    }
    ix += r / slab[cx];
    r %= slab[cx];
    int cy = 0, iy = 0;
    while (r >= pr_axis_cell(ky, cy) * line[3 * cx + cy]) {
        r -= pr_axis_cell(ky, cy) * line[3 * cx + cy];
        iy += pr_axis_cell(ky, cy);
        ++cy;
    }
    iy += r / line[3 * cx + cy];
    r %= line[3 * cx + cy];
    int cz = 0, iz = 0;
    for (;;) {
        const int width = ((bits >> (9 * cx + 3 * cy + cz)) & 1u) ? pr_axis_cell(kz, cz) : 0;
        if (r < width) break;
        r -= width;
        iz += pr_axis_cell(kz, cz);
        ++cz;
    }
    iz += r;
    return (ix * ky + iy) * kz + iz;
}

// ascending-order-preserving float -> uint32 (radix sort key for the optimizer prune)
__device__ __forceinline__ unsigned d_f2ord(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------

// structureDensifySelectCUDA
__global__ void k_select(EvCfg c, int n0, const float* lscale, const float* sacc, const float* saccabs,
                         const int* sden, const unsigned char* sever, int nfreq, const unsigned short* f_vc,
                         const unsigned short* f_eh, const unsigned short* f_el, const unsigned short* f_sk,
                         const unsigned short* f_ps, const unsigned short* f_ph, const float* f_plg,
                         unsigned char* clone, unsigned char* split, unsigned char* prune, unsigned char* prot,
                         int* gain, unsigned short* karr, unsigned* keepbits, int* n_clone, int* n_children,
                         int* grid_flag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0) return;
    const bool have_freq = (nfreq == n0);
    const float dense_thr = c.percent_dense * c.spatial_lr_scale;

    float grads = 0.f, grads_abs = 0.f;
    if (sden[i] != 0) {
        grads = sacc[i] / (float)sden[i];
        grads_abs = saccabs[i] / (float)sden[i];
    }
    const bool clone_grad_high = fabsf(grads) >= c.structure_grad_threshold;
    const bool abs_high = fabsf(grads_abs) >= c.structure_grad_abs_threshold;
    const bool ratio_grad_high = fabsf(grads) >= c.split_ratio_grad_threshold;
    const float vc = have_freq ? (float)f_vc[i] : 0.f;
    const bool valid = vc > 0.f;
    const float high_ratio = valid ? (float)f_eh[i] / vc : 0.f;
    const float low_ratio = valid ? (float)f_el[i] / vc : 0.f;
    const bool high_ratio_and_grad = (high_ratio > c.split_ratio_threshold) && ratio_grad_high;
    const float max_scale = expf(fmaxf(lscale[i * 3 + 0], fmaxf(lscale[i * 3 + 1], lscale[i * 3 + 2])));
    const bool is_small = max_scale <= dense_thr;
    const bool important = vc > c.importance_score_threshold;
    const bool is_clone = important && is_small && (high_ratio_and_grad || clone_grad_high);
    const bool is_split = important && !is_small && (high_ratio_and_grad || abs_high);
    const bool ever_vis = sever ? (sever[i] != 0) : true;
    prune[i] = (unsigned char)(((low_ratio > c.prune_ratio_threshold) && valid) || !ever_vis);
    clone[i] = (unsigned char)is_clone;
    split[i] = (unsigned char)is_split;
    prot[i] = (unsigned char)(high_ratio_and_grad || is_clone || is_split);
    if (is_clone) atomicAdd(n_clone, 1);

    int g = 0;
    unsigned bits = 0u;
    if (is_split) {
        int k[3];
        bool saturated = false;
        for (int a = 0; a < 3; a++) {
            k[a] = have_freq ? max((int)f_sk[i * 3 + a], 1) : 1;
            saturated |= (k[a] == 65535);
            karr[i * 3 + a] = (unsigned short)k[a];
        }
        const long long cells = (long long)k[0] * (long long)k[1] * (long long)k[2];
        if (saturated || cells > (long long)INT_MAX) {
            atomicOr(grid_flag, 1);  // upstream TORCH_CHECK failure: this parent is skipped
        } else {
            int repeats;
            if (c.probe_split_ratio_threshold > 0.f && have_freq) {
                const size_t base = (size_t)i * 27;
                bits = d_keep_bits(f_ps + base, f_ph + base, f_plg + base, c.probe_split_ratio_threshold,
                                   c.probe_loss_ratio_threshold);
                repeats = bits ? d_kept_count(bits, k[0], k[1], k[2]) : 0;
            } else {
                repeats = (int)cells;
            }
            if (repeats > 0) {
                g = repeats;
                atomicAdd(n_children, repeats);
            }
        }
    }
    gain[i] = g;
    keepbits[i] = bits;
}

// MarkOptimizerPruneCUDA key: Adam-v moment of the opacity slot over (1 - opacity)^2
__global__ void k_opt_score(EvCfg c, int n0, const float* opac, const float* av3, const int* at3,
                            const unsigned char* prune, const unsigned char* prot, float* score, unsigned* key) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0) return;
    float s = FLT_MAX;
    if (!prune[i] && !prot[i]) {
        const float op = d_sig(opac[i]);
        if (op >= 0.05f) {  // kExcludeBelow
            float moment = 0.f;
            if (at3[i] > 0) {
                const float bc2 = 1.f - powf(c.adam_b2, (float)at3[i]);
                moment = bc2 > 0.f ? av3[i] / bc2 : 0.f;
            }
            if (moment > 0.f) {
                const float om = 1.f - op;
                s = moment / fmaxf(om * om, 1e-6f);
            }
        }
    }
    score[i] = s;
    key[i] = d_f2ord(s);
}

__global__ void k_mark_pruned(int n0, int max_remove, const float* score, const int* order, unsigned char* prune,
                              int* removed) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n0 || k >= max_remove) return;
    const int i = order[k];
    if (score[i] >= FLT_MAX) return;  // non-candidates sort to the tail
    prune[i] = 1;
    atomicAdd(removed, 1);
}

__device__ __forceinline__ float d_long_axis_score(float accum, float accum_abs, int denom, float eps) {
    const float inv = denom != 0 ? 1.f / (float)denom : 0.f;
    const float grads = denom != 0 ? accum * inv : 0.f;
    const float grads_abs = denom != 0 ? accum_abs * inv : 0.f;
    const float r = fminf(1.f, fmaxf(0.f, (grads + eps) / (grads_abs + eps)));
    const float x = 1.f - r;
    const float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
    return fabsf(grads_abs) * (0.8f + 25.f * ((x8 * x4) * (x2 * x)));
}

__global__ void k_long_axis_mask(float thr, int n0, const float* sacc, const float* saccabs, const int* sden,
                                 unsigned char* pmask, int* n_parents) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0) return;
    const float s = d_long_axis_score(sacc[i], saccabs[i], sden[i], 1e-8f);  // upstream ratio_epsilon
    const int keep = (s >= thr) ? 1 : 0;
    pmask[i] = (unsigned char)keep;
    if (keep) atomicAdd(n_parents, 1);
}

__global__ void k_mask_to_i32(const unsigned char* src, int* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] ? 1 : 0;
}

__global__ void k_iota(int* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

// densifyAndCloneCUDA: full parameter copy, fresh Adam moments, zeroed stats
// long-axis split is capped by the gaussian budget (InstantGS maxGaussians): keep only the
// first `room` parents in index order, so the result does not depend on scheduling.
__global__ void k_clamp_mask(const unsigned char* pmask, const int* off, unsigned char* out, int room, int n0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0) return;
    out[i] = (pmask[i] && off[i] < room) ? (unsigned char)1 : (unsigned char)0;
}

struct EvPtrs {
    float* am[6];
    float* av[6];
    int* at[6];
    int stride[6];
};

__global__ void k_append_clone(int n0, int rest, float* mean, float* lscale, float* quat, float* opac, float* fdc,
                               float* frest, const EvPtrs* P, float* sacc,
                               float* saccabs, int* sden, unsigned char* sever, int nfreq, unsigned short* f_vc,
                               unsigned short* f_eh, unsigned short* f_el, unsigned short* f_sk,
                               unsigned short* f_ps, unsigned short* f_ph, float* f_plg, const unsigned char* clone,
                               const int* off, int base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0 || !clone[i]) return;
    const int d = base + off[i];
    for (int k = 0; k < 3; k++) {
        mean[d * 3 + k] = mean[i * 3 + k];
        lscale[d * 3 + k] = lscale[i * 3 + k];
        fdc[d * 3 + k] = fdc[i * 3 + k];
    }
    for (int k = 0; k < 4; k++) quat[d * 4 + k] = quat[i * 4 + k];
    opac[d] = opac[i];
    for (int k = 0; k < rest; k++) frest[d * rest + k] = frest[i * rest + k];
    for (int s = 0; s < 6; s++) {
        const int w = P->stride[s];
        for (int k = 0; k < w; k++) {
            P->am[s][d * w + k] = 0.f;
            P->av[s][d * w + k] = 0.f;
            P->at[s][d * w + k] = 0;
        }
    }
    sacc[d] = 0.f;
    saccabs[d] = 0.f;
    sden[d] = 0;
    sever[d] = 0;
    if (nfreq > 0) {
        f_vc[d] = 0;
        f_eh[d] = 0;
        f_el[d] = 0;
        for (int k = 0; k < 3; k++) f_sk[d * 3 + k] = 0;
        for (int k = 0; k < 27; k++) {
            f_ps[d * 27 + k] = 0;
            f_ph[d * 27 + k] = 0;
            f_plg[d * 27 + k] = 0.f;
        }
    }
}

// writeAnalyticSplitChild: grid-split children of one parent, cells gated by the probe keep bits
__global__ void k_append_children(EvCfg c, int n0, int rest, float* mean, float* lscale, float* quat, float* opac,
                                  float* fdc, float* frest, const EvPtrs* P,
                                  float* sacc, float* saccabs, int* sden, unsigned char* sever, int nfreq,
                                  unsigned short* f_vc, unsigned short* f_eh, unsigned short* f_el,
                                  unsigned short* f_sk, unsigned short* f_ps, unsigned short* f_ph, float* f_plg,
                                  const int* gain, const int* off, const unsigned short* karr,
                                  const unsigned* keepbits, unsigned char* pwc, int base, int use_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0) return;
    const int repeats = gain[i];
    if (repeats <= 0) return;
    pwc[i] = 1;  // parents_with_children
    const int kx = karr[i * 3 + 0], ky = karr[i * 3 + 1], kz = karr[i * 3 + 2];
    const unsigned bits = use_bits ? keepbits[i] : 0u;
    const float raw0 = lscale[i * 3 + 0], raw1 = lscale[i * 3 + 1], raw2 = lscale[i * 3 + 2];
    const float pw = c.structure_child_scale_power;
    const float sq12 = 3.4641016151377544f;
    float R[9];
    d_quat_R(quat + i * 4, R);
    const float newsc0 = raw0 - pw * logf((float)kx);
    const float newsc1 = raw1 - pw * logf((float)ky);
    const float newsc2 = raw2 - pw * logf((float)kz);
    const float e0 = expf(raw0) / (float)kx;
    const float e1 = expf(raw1) / (float)ky;
    const float e2 = expf(raw2) / (float)kz;
    const float child_op = (c.structure_child_opacity_scale == 1.f)
                               ? opac[i]
                               : d_logit(fminf(fmaxf(d_sig(opac[i]) * c.structure_child_opacity_scale, 1e-7f),
                                               1.f - 1e-7f));
    const float p0 = mean[i * 3 + 0], p1 = mean[i * 3 + 1], p2 = mean[i * 3 + 2];
    const float dc0 = fdc[i * 3 + 0], dc1 = fdc[i * 3 + 1], dc2 = fdc[i * 3 + 2];
    const float q0 = quat[i * 4 + 0], q1 = quat[i * 4 + 1], q2 = quat[i * 4 + 2], q3 = quat[i * 4 + 3];
    for (int r = 0; r < repeats; r++) {
        const int flat = use_bits ? d_cell_flat(bits, kx, ky, kz, r) : r;
        const int d = base + off[i] + r;
        const int iz = flat % kz;
        const int iy = (flat / kz) % ky;
        const int ix = flat / (ky * kz);
        const float gx = (float)ix - (float)(kx - 1) * 0.5f;
        const float gy = (float)iy - (float)(ky - 1) * 0.5f;
        const float gz = (float)iz - (float)(kz - 1) * 0.5f;
        const float lx = sq12 * gx * e0;
        const float ly = sq12 * gy * e1;
        const float lz = sq12 * gz * e2;
        mean[d * 3 + 0] = p0 + (R[0] * lx + R[1] * ly + R[2] * lz);
        mean[d * 3 + 1] = p1 + (R[3] * lx + R[4] * ly + R[5] * lz);
        mean[d * 3 + 2] = p2 + (R[6] * lx + R[7] * ly + R[8] * lz);
        lscale[d * 3 + 0] = newsc0;
        lscale[d * 3 + 1] = newsc1;
        lscale[d * 3 + 2] = newsc2;
        fdc[d * 3 + 0] = dc0;
        fdc[d * 3 + 1] = dc1;
        fdc[d * 3 + 2] = dc2;
        quat[d * 4 + 0] = q0;
        quat[d * 4 + 1] = q1;
        quat[d * 4 + 2] = q2;
        quat[d * 4 + 3] = q3;
        opac[d] = child_op;
        for (int k = 0; k < rest; k++) frest[d * rest + k] = frest[i * rest + k];
        for (int s = 0; s < 6; s++) {
            const int w = P->stride[s];
            for (int k = 0; k < w; k++) {
                P->am[s][d * w + k] = 0.f;
                P->av[s][d * w + k] = 0.f;
                P->at[s][d * w + k] = 0;
            }
        }
        sacc[d] = 0.f;
        saccabs[d] = 0.f;
        sden[d] = 0;
        sever[d] = 0;
        if (nfreq > 0) {
            f_vc[d] = 0;
            f_eh[d] = 0;
            f_el[d] = 0;
            for (int k = 0; k < 3; k++) f_sk[d * 3 + k] = 0;
            for (int k = 0; k < 27; k++) {
                f_ps[d * 27 + k] = 0;
                f_ph[d * 27 + k] = 0;
                f_plg[d * 27 + k] = 0.f;
            }
        }
    }
}

// longAxisSplitCUDA: parent shifts along its longest axis, the child lands opposite, both moments reset
__global__ void k_append_longaxis(EvCfg c, int n0, int rest, float* mean, float* lscale, float* quat, float* opac,
                                  float* fdc, float* frest, const EvPtrs* P,
                                  float* sacc, float* saccabs, int* sden, unsigned char* sever, int nfreq,
                                  unsigned short* f_vc, unsigned short* f_eh, unsigned short* f_el,
                                  unsigned short* f_sk, unsigned short* f_ps, unsigned short* f_ph, float* f_plg,
                                  const unsigned char* pmask, const int* off, int base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0 || !pmask[i]) return;
    const int d = base + off[i];
    const float sc0 = lscale[i * 3 + 0], sc1 = lscale[i * 3 + 1], sc2 = lscale[i * 3 + 2];
    int axis = 0;
    float max_raw = sc0;
    if (sc1 > max_raw) {
        max_raw = sc1;
        axis = 1;
    }
    if (sc2 > max_raw) {
        max_raw = sc2;
        axis = 2;
    }
    const float shrink = c.densify_child_shrink;
    const float log_long = logf(fmaxf(1.f - shrink, 1e-6f));
    const float log_other = 0.5f * logf(fmaxf(1.f - shrink * shrink, 1e-6f));
    const float op = d_logit(fminf(fmaxf(d_sig(opac[i]), 1e-7f), 1.f - 1e-7f) * c.densify_child_opacity_scale);
    float R[9];
    d_quat_R(quat + i * 4, R);
    const float dir0 = R[0 * 3 + axis], dir1 = R[1 * 3 + axis], dir2 = R[2 * 3 + axis];
    const float nod = expf(max_raw) * c.densify_child_offset;
    const float p0 = mean[i * 3 + 0], p1 = mean[i * 3 + 1], p2 = mean[i * 3 + 2];
    mean[i * 3 + 0] = p0 + dir0 * nod;
    mean[i * 3 + 1] = p1 + dir1 * nod;
    mean[i * 3 + 2] = p2 + dir2 * nod;
    mean[d * 3 + 0] = p0 - dir0 * nod;
    mean[d * 3 + 1] = p1 - dir1 * nod;
    mean[d * 3 + 2] = p2 - dir2 * nod;
    const float ns0 = sc0 + (axis == 0 ? log_long : log_other);
    const float ns1 = sc1 + (axis == 1 ? log_long : log_other);
    const float ns2 = sc2 + (axis == 2 ? log_long : log_other);
    for (int k = 0; k < 3; k++) {
        fdc[d * 3 + k] = fdc[i * 3 + k];
    }
    lscale[i * 3 + 0] = ns0;
    lscale[i * 3 + 1] = ns1;
    lscale[i * 3 + 2] = ns2;
    lscale[d * 3 + 0] = ns0;
    lscale[d * 3 + 1] = ns1;
    lscale[d * 3 + 2] = ns2;
    for (int k = 0; k < 4; k++) quat[d * 4 + k] = quat[i * 4 + k];
    opac[i] = op;
    opac[d] = op;
    for (int k = 0; k < rest; k++) frest[d * rest + k] = frest[i * rest + k];
    // child starts fresh, parent's moments are reset (upstream resets both)
    for (int s = 0; s < 6; s++) {
        const int w = P->stride[s];
        for (int k = 0; k < w; k++) {
            P->am[s][d * w + k] = 0.f;
            P->av[s][d * w + k] = 0.f;
            P->at[s][d * w + k] = 0;
            P->am[s][i * w + k] = 0.f;
            P->av[s][i * w + k] = 0.f;
            P->at[s][i * w + k] = 0;
        }
    }
    sacc[d] = 0.f;
    saccabs[d] = 0.f;
    sden[d] = 0;
    sever[d] = 0;
    if (nfreq > 0) {
        f_vc[d] = 0;
        f_eh[d] = 0;
        f_el[d] = 0;
        for (int k = 0; k < 3; k++) f_sk[d * 3 + k] = 0;
        for (int k = 0; k < 27; k++) {
            f_ps[d * 27 + k] = 0;
            f_ph[d * 27 + k] = 0;
            f_plg[d * 27 + k] = 0.f;
        }
    }
}

// survivor mask of a structure event (StructureEventGaussians)
__global__ void k_keep_struct(float min_op, float max_scale, int live, int n0, const float* opac, const float* lscale,
                             const unsigned char* prune, const unsigned char* pwc, int* keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= live) return;
    bool drop = false;
    if (d_sig(opac[i]) < min_op) drop = true;
    if (!drop && max_scale > 0.f) {
        const float ms = expf(fmaxf(lscale[i * 3 + 0], fmaxf(lscale[i * 3 + 1], lscale[i * 3 + 2])));
        if (ms > max_scale) drop = true;
    }
    if (!drop && i < n0 && (prune[i] || pwc[i])) drop = true;
    keep[i] = drop ? 0 : 1;
}

// survivor mask of the plain opacity prune (also used for the post-long-axis prune)
__global__ void k_keep_prune(float min_op, float max_scale, int live, const float* opac, const float* lscale,
                             int* keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= live) return;
    bool drop = d_sig(opac[i]) < min_op;
    if (!drop && max_scale > 0.f) {
        const float ms = expf(fmaxf(lscale[i * 3 + 0], fmaxf(lscale[i * 3 + 1], lscale[i * 3 + 2])));
        if (ms > max_scale) drop = true;
    }
    keep[i] = drop ? 0 : 1;
}

__global__ void k_scatter_idx(int live, const int* keep, const int* off, int* idx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= live) return;
    if (keep[i]) idx[off[i]] = i;
}

template <typename T>
__global__ void k_gather_rows(T* dst, const T* src, const int* idx, int m, int st) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m) return;
    const int s = idx[k];
    for (int q = 0; q < st; q++) dst[k * st + q] = src[s * st + q];
}

__global__ void k_cap_opacity(int n, float* opac, float ceiling, int* capped) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c = d_cap_op(opac[i], ceiling);
    if (c != opac[i]) {
        opac[i] = c;
        atomicAdd(capped, 1);
    }
}

__global__ void k_decay_opacity(int n, float* opac, float decay) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    opac[i] = d_decay_op(opac[i], decay);
}

// ---------------------------------------------------------------------------
// host scratch, allocated once per event and reused by every stage
// ---------------------------------------------------------------------------
struct Scratch {
    unsigned char *clone = nullptr, *split = nullptr, *prune = nullptr, *prot = nullptr, *pwc = nullptr;
    int *gain = nullptr, *coff = nullptr, *koff = nullptr, *poff = nullptr, *f32a = nullptr;
    int *keep = nullptr, *koff2 = nullptr, *idx = nullptr, *counters = nullptr, *order = nullptr, *order2 = nullptr;
    unsigned short* karr = nullptr;
    unsigned *keepbits = nullptr, *key = nullptr, *key2 = nullptr;
    float* score = nullptr;
    EvPtrs* dptrs = nullptr;
    int rows = 0;
    void* scantmp = nullptr;
    size_t scantmp_cap = 0;
    void* sorttmp = nullptr;
    size_t sorttmp_cap = 0;

    bool ensure(int n) {
        if (n <= rows && counters) return true;
        release();
        const size_t nb = (size_t)n;
        bool ok = true;
        ok = ok && cudaMalloc((void**)&clone, nb) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&split, nb) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&prune, nb) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&prot, nb) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&pwc, nb) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&gain, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&coff, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&koff, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&poff, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&f32a, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&keep, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&koff2, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&idx, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&karr, nb * 3 * sizeof(unsigned short)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&keepbits, nb * sizeof(unsigned)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&score, nb * sizeof(float)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&key, nb * sizeof(unsigned)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&order, nb * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&counters, 8 * sizeof(int)) == cudaSuccess;
        ok = ok && cudaMalloc((void**)&dptrs, sizeof(EvPtrs)) == cudaSuccess;
        if (!ok) {
            release();
            return false;
        }
        rows = n;
        return true;
    }
    bool upload_ptrs(const IgsEventDeviceState& st) {
        EvPtrs h{};
        for (int s = 0; s < 6; s++) {
            h.am[s] = st.am[s];
            h.av[s] = st.av[s];
            h.at[s] = st.at[s];
            h.stride[s] = st.stride[s];
        }
        return cudaMemcpy(dptrs, &h, sizeof(EvPtrs), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    void release() {
        cudaFree(clone); cudaFree(split); cudaFree(prune); cudaFree(prot); cudaFree(pwc);
        cudaFree(gain); cudaFree(coff); cudaFree(koff); cudaFree(poff); cudaFree(f32a);
        cudaFree(keep); cudaFree(koff2); cudaFree(idx); cudaFree(karr); cudaFree(keepbits);
        cudaFree(score); cudaFree(key); cudaFree(key2); cudaFree(order); cudaFree(order2); cudaFree(counters);
        if (dptrs) cudaFree(dptrs);
        if (scantmp) cudaFree(scantmp);
        if (sorttmp) cudaFree(sorttmp);
        clone = split = prune = prot = pwc = nullptr;
        gain = coff = koff = poff = f32a = nullptr;
        keep = koff2 = idx = counters = nullptr;
        order = order2 = nullptr;
        karr = nullptr;
        keepbits = nullptr;
        score = nullptr;
        key = key2 = nullptr;
        dptrs = nullptr;
        scantmp = nullptr;
        scantmp_cap = 0;
        sorttmp = nullptr;
        sorttmp_cap = 0;
        rows = 0;
    }
    ~Scratch() { release(); }
};

// exclusive prefix sum over an int buffer; total = sum of the inputs
bool scan_excl(Scratch& s, const int* in, int* out, int n, int* total) {
    size_t bytes = 0;
    if (cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n) != cudaSuccess) return false;
    if (bytes > s.scantmp_cap) {
        if (s.scantmp) cudaFree(s.scantmp);
        s.scantmp = nullptr;
        s.scantmp_cap = 0;
        if (cudaMalloc(&s.scantmp, bytes) != cudaSuccess) return false;
        s.scantmp_cap = bytes;
    }
    if (cub::DeviceScan::ExclusiveSum(s.scantmp, bytes, in, out, n) != cudaSuccess) return false;
    int last_flag = 0, last_off = 0;
    if (cudaMemcpy(&last_flag, in + (n - 1), sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (cudaMemcpy(&last_off, out + (n - 1), sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    *total = last_off + last_flag;
    return true;
}

// dst[k] = src[idx[k]] for one array; goes through a temporary because the compaction is in place
// (dst k <= src idx[k], so a direct in-place gather would race between warps).
bool gather_rows(void* dst, const void* src, const int* idx, int m, int st, size_t esize) {
    if (m <= 0 || st <= 0) return true;
    const size_t bytes = (size_t)m * st * esize;
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, bytes) != cudaSuccess) return false;
    const int nb = (m + 255) / 256;
    bool ok = true;
    switch (esize) {
        case 1:
            k_gather_rows<unsigned char><<<nb, 256>>>((unsigned char*)tmp, (const unsigned char*)src, idx, m, st);
            ok = ev_check(__LINE__) == cudaSuccess;
            break;
        case 2:
            k_gather_rows<unsigned short><<<nb, 256>>>((unsigned short*)tmp, (const unsigned short*)src, idx, m, st);
            ok = ev_check(__LINE__) == cudaSuccess;
            break;
        case 4:
            k_gather_rows<float><<<nb, 256>>>((float*)tmp, (const float*)src, idx, m, st);
            ok = ev_check(__LINE__) == cudaSuccess;
            break;
        default:
            ok = false;
            break;
    }
    if (ok) ok = cudaMemcpy(dst, tmp, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
    cudaFree(tmp);
    return ok;
}

// compact the live rows down to the survivors in idx (increasing source order)
bool compact_to(IgsEventDeviceState& st, Scratch& s, int m, int compact_freq) {
    if (m <= 0) return false;
    if (!gather_rows(st.mean, st.mean, s.idx, m, 3, 4)) return false;
    if (!gather_rows(st.lscale, st.lscale, s.idx, m, 3, 4)) return false;
    if (!gather_rows(st.quat, st.quat, s.idx, m, 4, 4)) return false;
    if (!gather_rows(st.opac, st.opac, s.idx, m, 1, 4)) return false;
    if (!gather_rows(st.fdc, st.fdc, s.idx, m, 3, 4)) return false;
    if (st.rest > 0 && !gather_rows(st.frest, st.frest, s.idx, m, st.rest, 4)) return false;
    for (int a = 0; a < 6; a++) {
        const int w = st.stride[a];
        if (w <= 0) continue;
        if (!gather_rows(st.am[a], st.am[a], s.idx, m, w, 4)) return false;
        if (!gather_rows(st.av[a], st.av[a], s.idx, m, w, 4)) return false;
        if (!gather_rows(st.at[a], st.at[a], s.idx, m, w, 4)) return false;
    }
    if (!gather_rows(st.sacc, st.sacc, s.idx, m, 1, 4)) return false;
    if (!gather_rows(st.saccabs, st.saccabs, s.idx, m, 1, 4)) return false;
    if (!gather_rows(st.sden, st.sden, s.idx, m, 1, 4)) return false;
    if (!gather_rows(st.sever, st.sever, s.idx, m, 1, 1)) return false;
    if (compact_freq && st.nfreq > 0) {
        if (!gather_rows(st.f_vc, st.f_vc, s.idx, m, 1, 2)) return false;
        if (!gather_rows(st.f_eh, st.f_eh, s.idx, m, 1, 2)) return false;
        if (!gather_rows(st.f_el, st.f_el, s.idx, m, 1, 2)) return false;
        if (!gather_rows(st.f_sk, st.f_sk, s.idx, m, 3, 2)) return false;
        if (!gather_rows(st.f_ps, st.f_ps, s.idx, m, 27, 2)) return false;
        if (!gather_rows(st.f_ph, st.f_ph, s.idx, m, 27, 2)) return false;
        if (!gather_rows(st.f_plg, st.f_plg, s.idx, m, 27, 4)) return false;
        st.nfreq = m;
    }
    st.n = m;
    return true;
}

// build idx[] from a keep mask, then drop the rows that are not kept
bool compact_by_mask(IgsEventDeviceState& st, Scratch& s, int live, int compact_freq, int* removed_out,
                     const char** err) {
    int kept = 0;
    if (!scan_excl(s, s.keep, s.koff2, live, &kept)) {
        *err = "event: keep scan failed";
        return false;
    }
    if (kept == live) {
        *removed_out = 0;
        return true;
    }
    if (kept <= 0) {
        *err = "event: survivor set empty";
        return false;
    }
    const int nb = (live + 255) / 256;
    k_scatter_idx<<<nb, 256>>>(live, s.keep, s.koff2, s.idx);
    if (ev_check(__LINE__) != cudaSuccess) {
        *err = "event: scatter idx failed";
        return false;
    }
    if (!compact_to(st, s, kept, compact_freq)) {
        *err = "event: compact gather failed";
        return false;
    }
    *removed_out = live - kept;
    return true;
}

bool zero_adam(IgsEventDeviceState& st) {
    const int n = st.n;
    for (int a = 0; a < 6; a++) {
        const int w = st.stride[a];
        if (w <= 0) continue;
        if (cudaMemsetAsync(st.am[a], 0, sizeof(float) * (size_t)n * w) != cudaSuccess) return false;
        if (cudaMemsetAsync(st.av[a], 0, sizeof(float) * (size_t)n * w) != cudaSuccess) return false;
        if (cudaMemsetAsync(st.at[a], 0, sizeof(int) * (size_t)n * w) != cudaSuccess) return false;
    }
    return true;
}

// UpstreamDensifyStats::resize(n): zeroed, sized to n
bool zero_stats(IgsEventDeviceState& st) {
    const size_t n = (size_t)st.n;
    if (cudaMemsetAsync(st.sacc, 0, sizeof(float) * n) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.saccabs, 0, sizeof(float) * n) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.sden, 0, sizeof(int) * n) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.sever, 0, n) != cudaSuccess) return false;
    return true;
}

// UpstreamFreqStats::resize(n): zeroed at every structure event
bool zero_freq(IgsEventDeviceState& st) {
    const size_t n = (size_t)st.n;
    if (st.nfreq <= 0 || !st.f_vc) return true;
    if (cudaMemsetAsync(st.f_vc, 0, sizeof(unsigned short) * n) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.f_eh, 0, sizeof(unsigned short) * n) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.f_el, 0, sizeof(unsigned short) * n) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.f_sk, 0, sizeof(unsigned short) * n * 3) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.f_ps, 0, sizeof(unsigned short) * n * 27) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.f_ph, 0, sizeof(unsigned short) * n * 27) != cudaSuccess) return false;
    if (cudaMemsetAsync(st.f_plg, 0, sizeof(float) * n * 27) != cudaSuccess) return false;
    st.nfreq = st.n;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------
bool igs_event_cuda(IgsEventDeviceState* stp, const UpstreamOpts& o, const UpstreamPlan& pl, int iteration,
                    UpstreamEventResult* res, const char** err, int* need_out) {
    if (need_out) *need_out = 0;
    const char* local = "";
    if (!err) err = &local;
    if (!stp || !res) {
        *err = "event: null state";
        return false;
    }
    if (iteration < 0 || iteration >= (int)pl.event.size()) {
        *err = "event: iteration outside the plan";
        return false;
    }
    const auto& ev = pl.event[iteration];
    IgsEventDeviceState& st = *stp;
    if (st.n <= 0) return true;
    if (st.rest > 0 && st.stride[5] != st.rest) {
        *err = "event: f_rest stride mismatch";
        return false;
    }

    EvCfg c{};
    c.structure_grad_threshold = o.structure_grad_threshold;
    c.structure_grad_abs_threshold = o.structure_grad_abs_threshold;
    c.split_ratio_grad_threshold = o.split_ratio_grad_threshold;
    c.split_ratio_threshold = o.split_ratio_threshold;
    c.importance_score_threshold = o.importance_score_threshold;
    c.prune_ratio_threshold = o.prune_ratio_threshold;
    c.percent_dense = o.percent_dense;
    c.spatial_lr_scale = o.spatial_lr_scale;
    c.optimizer_prune_fraction = o.optimizer_prune_fraction;
    c.prune_min_opacity = o.prune_min_opacity;
    c.prune_max_scale = o.prune_max_scale;
    c.probe_split_ratio_threshold = o.probe_split_ratio_threshold;
    c.probe_loss_ratio_threshold = o.probe_loss_ratio_threshold;
    c.densify_grad_abs_threshold = o.densify_grad_abs_threshold;
    c.densify_grad_consistency_mult = o.densify_grad_consistency_mult;
    c.densify_child_shrink = o.densify_child_shrink;
    c.densify_child_offset = o.densify_child_offset;
    c.densify_child_opacity_scale = o.densify_child_opacity_scale;
    c.structure_child_scale_power = o.structure_child_scale_power;
    c.structure_child_opacity_scale = o.structure_child_opacity_scale;
    c.structure_opacity_ceiling = o.structure_opacity_ceiling;
    c.opacity_reset_decay = o.opacity_reset_decay;
    c.densify_prune_min_opacity = o.densify_prune_min_opacity;
    c.adam_b2 = o.adam_beta2;
    c.capacity = o.capacity;

    const int rows_needed = (st.cap > st.n) ? st.cap : st.n + 1;
    Scratch s;
    if (!s.ensure(rows_needed)) {
        *err = "event: scratch alloc failed";
        return false;
    }

    if (!s.upload_ptrs(st)) {
        *err = "event: device pointer table upload failed";
        return false;
    }
    const int n0 = st.n;
    const int nb0 = (n0 + 255) / 256;
    int cnt[8] = {0};

    // ------------------------------------------------------------------
    // structure
    // ------------------------------------------------------------------
    if (ev.structure) {
        if (cudaMemsetAsync(s.clone, 0, (size_t)n0) != cudaSuccess ||
            cudaMemsetAsync(s.split, 0, (size_t)n0) != cudaSuccess ||
            cudaMemsetAsync(s.prune, 0, (size_t)n0) != cudaSuccess ||
            cudaMemsetAsync(s.prot, 0, (size_t)n0) != cudaSuccess ||
            cudaMemsetAsync(s.pwc, 0, (size_t)n0) != cudaSuccess ||
            cudaMemsetAsync(s.gain, 0, sizeof(int) * (size_t)n0) != cudaSuccess ||
            cudaMemsetAsync(s.keepbits, 0, sizeof(unsigned) * (size_t)n0) != cudaSuccess ||
            cudaMemsetAsync(s.counters, 0, 8 * sizeof(int)) != cudaSuccess) {
            *err = "event: scratch memset failed";
            return false;
        }
        k_select<<<nb0, 256>>>(c, n0, st.lscale, st.sacc, st.saccabs, st.sden, st.sever, st.nfreq, st.f_vc, st.f_eh,
                               st.f_el, st.f_sk, st.f_ps, st.f_ph, st.f_plg, s.clone, s.split, s.prune, s.prot,
                               s.gain, s.karr, s.keepbits, s.counters + 0, s.counters + 1, s.counters + 3);
        if (ev_check(__LINE__) != cudaSuccess) {
            *err = "event: k_select failed";
            return false;
        }

        // optimizer-score prune
        const int max_remove = std::min((int)((double)n0 * (double)c.optimizer_prune_fraction), n0 - 1);
        if (c.optimizer_prune_fraction > 0.f && max_remove > 0) {
            k_opt_score<<<nb0, 256>>>(c, n0, st.opac, st.av[3], st.at[3], s.prune, s.prot, s.score, s.key);
            if (ev_check(__LINE__) != cudaSuccess) {
                *err = "event: k_opt_score failed";
                return false;
            }
            size_t n0s = (size_t)n0;
            if (!s.key2 && cudaMalloc((void**)&s.key2, sizeof(unsigned) * n0s) != cudaSuccess) {
                *err = "event: sort key buffer alloc failed";
                return false;
            }
            if (!s.order2 && cudaMalloc((void**)&s.order2, sizeof(int) * n0s) != cudaSuccess) {
                *err = "event: sort value buffer alloc failed";
                return false;
            }
            int nb = (n0 + 255) / 256;
            k_iota<<<nb, 256>>>(s.order, n0);
            if (ev_check(__LINE__) != cudaSuccess) {
                *err = "event: k_iota failed";
                return false;
            }
            size_t bytes = 0;
            if (cub::DeviceRadixSort::SortPairs(nullptr, bytes, s.key, s.key2, s.order, s.order2, n0) != cudaSuccess) {
                *err = "event: sort size query failed";
                return false;
            }
            if (bytes > s.sorttmp_cap) {
                if (s.sorttmp) cudaFree(s.sorttmp);
                s.sorttmp = nullptr;
                s.sorttmp_cap = 0;
                if (cudaMalloc(&s.sorttmp, bytes) != cudaSuccess) {
                    *err = "event: sort temp alloc failed";
                    return false;
                }
                s.sorttmp_cap = bytes;
            }
            // stable ascending radix sort: equal keys keep their input order, which reproduces the host
            // (score, index) tie-break exactly
            if (cub::DeviceRadixSort::SortPairs(s.sorttmp, bytes, s.key, s.key2, s.order, s.order2, n0) !=
                cudaSuccess) {
                *err = "event: radix sort failed";
                return false;
            }
            const int mb = (max_remove + 255) / 256;
            k_mark_pruned<<<mb, 256>>>(n0, max_remove, s.score, s.order2, s.prune, s.counters + 2);
            if (ev_check(__LINE__) != cudaSuccess) {
                *err = "event: k_mark_pruned failed";
                return false;
            }
        }

        if (cudaMemcpy(cnt, s.counters, 4 * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            *err = "event: counter readback failed";
            return false;
        }
        const int k_clone = cnt[0];
        const int k_children = cnt[1];
        res->optimizer_pruned = cnt[2];
        res->structure_skipped_grid = cnt[3] != 0;

        const long long fresh = (long long)k_clone + (long long)k_children;
        bool densify = true;
        if ((long long)n0 + fresh > (long long)c.capacity) {
            densify = false;
            res->structure_skipped_capacity = true;
        }
        if (densify && fresh > 0 && (long long)n0 + fresh > (long long)st.cap) {
            if (need_out) *need_out = (int)((long long)n0 + fresh);
            *err = "event: need growth";
            return false;
        }

        if (densify && fresh > 0) {
            if (k_clone > 0) {
                k_mask_to_i32<<<nb0, 256>>>(s.clone, s.f32a, n0);
                if (ev_check(__LINE__) != cudaSuccess) {
                    *err = "event: clone mask convert failed";
                    return false;
                }
                int total = 0;
                if (!scan_excl(s, s.f32a, s.coff, n0, &total) || total != k_clone) {
                    *err = "event: clone offset scan mismatch";
                    return false;
                }
                k_append_clone<<<nb0, 256>>>(n0, st.rest, st.mean, st.lscale, st.quat, st.opac, st.fdc, st.frest,
                                             s.dptrs, st.sacc, st.saccabs, st.sden,
                                             st.sever, st.nfreq, st.f_vc, st.f_eh, st.f_el, st.f_sk, st.f_ps,
                                             st.f_ph, st.f_plg, s.clone, s.coff, n0);
                if (ev_check(__LINE__) != cudaSuccess) {
                    *err = "event: k_append_clone failed";
                    return false;
                }
                res->structure_clones = k_clone;
            }
            if (k_children > 0) {
                int total = 0;
                if (!scan_excl(s, s.gain, s.koff, n0, &total) || total != k_children) {
                    *err = "event: child offset scan mismatch";
                    return false;
                }
                const int use_bits = (c.probe_split_ratio_threshold > 0.f && st.nfreq == n0) ? 1 : 0;
                k_append_children<<<nb0, 256>>>(c, n0, st.rest, st.mean, st.lscale, st.quat, st.opac, st.fdc, st.frest,
                                                s.dptrs, st.sacc, st.saccabs, st.sden,
                                                st.sever, st.nfreq, st.f_vc, st.f_eh, st.f_el, st.f_sk, st.f_ps,
                                                st.f_ph, st.f_plg, s.gain, s.koff, s.karr, s.keepbits, s.pwc,
                                                n0 + k_clone, use_bits);
                if (ev_check(__LINE__) != cudaSuccess) {
                    *err = "event: k_append_children failed";
                    return false;
                }
                res->structure_splits = k_children;
            }
            st.n = n0 + k_clone + k_children;

            // markSurvivors + compact
            const int live = st.n;
            const int nbl = (live + 255) / 256;
            k_keep_struct<<<nbl, 256>>>(c.prune_min_opacity, c.prune_max_scale, live, n0, st.opac, st.lscale, s.prune,
                                        s.pwc, s.keep);
            if (ev_check(__LINE__) != cudaSuccess) {
                *err = "event: k_keep_struct failed";
                return false;
            }
            int removed = 0;
            if (!compact_by_mask(st, s, live, 1, &removed, err)) return false;
            res->structure_pruned = removed;
            res->pruned += removed;
        }

        // opacity cap (whole live set)
        if (cudaMemsetAsync(s.counters, 0, sizeof(int)) != cudaSuccess) {
            *err = "event: counter reset failed";
            return false;
        }
        {
            const int n = st.n;
            const int nb = (n + 255) / 256;
            k_cap_opacity<<<nb, 256>>>(n, st.opac, c.structure_opacity_ceiling, s.counters);
            if (ev_check(__LINE__) != cudaSuccess) {
                *err = "event: k_cap_opacity failed";
                return false;
            }
            if (cudaMemcpy(&res->capped, s.counters, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
                *err = "event: capped readback failed";
                return false;
            }
        }
        if (!zero_adam(st)) {
            *err = "event: adam clear failed";
            return false;
        }
        if (!zero_stats(st) || !zero_freq(st)) {
            *err = "event: stats/freq clear failed";
            return false;
        }
        // The host also runs the Morton reorder here. It only permutes rows, so the gaussian set and all
        // values are identical; skipping it keeps the event on the device.
    }

    // ------------------------------------------------------------------
    // long-axis split
    // ------------------------------------------------------------------
    if (ev.long_axis) {
        if (cudaMemsetAsync(s.split, 0, (size_t)st.n) != cudaSuccess ||
            cudaMemsetAsync(s.counters, 0, sizeof(int)) != cudaSuccess) {
            *err = "event: long axis scratch memset failed";
            return false;
        }
        {
            const int n = st.n;
            const int nb = (n + 255) / 256;
            const float thr = c.densify_grad_abs_threshold * c.densify_grad_consistency_mult;
            k_long_axis_mask<<<nb, 256>>>(thr, n, st.sacc, st.saccabs, st.sden, s.split, s.counters);
            if (ev_check(__LINE__) != cudaSuccess) {
                *err = "event: k_long_axis_mask failed";
                return false;
            }
        }
        int n_parents = 0;
        if (cudaMemcpy(&n_parents, s.counters, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            *err = "event: long axis parent readback failed";
            return false;
        }
        res->split_parents = n_parents;
        if (n_parents > 0) {
            const int n = st.n;
            const int nb = (n + 255) / 256;
            const unsigned char* mask = s.split;
            k_mask_to_i32<<<nb, 256>>>(mask, s.f32a, n);
            if (ev_check(__LINE__) != cudaSuccess) {
                *err = "event: long axis mask convert failed";
                return false;
            }
            int total = 0;
            if (!scan_excl(s, s.f32a, s.poff, n, &total) || total != n_parents) {
                *err = "event: long axis offset scan mismatch";
                return false;
            }
            // gaussian budget: a long-axis split may not push n past capacity
            int room = (c.capacity > 0) ? c.capacity - st.n : n_parents;
            if (room < 0) room = 0;
            if (room < n_parents) {
                if (cudaMemsetAsync(s.prune, 0, (size_t)n) != cudaSuccess) {
                    *err = "event: clamp mask clear failed";
                    return false;
                }
                k_clamp_mask<<<nb, 256>>>(mask, s.poff, s.prune, room, n);
                k_mask_to_i32<<<nb, 256>>>(s.prune, s.f32a, n);
                if (ev_check(__LINE__) != cudaSuccess) {
                    *err = "event: long axis clamp failed";
                    return false;
                }
                int clamped = 0;
                if (!scan_excl(s, s.f32a, s.poff, n, &clamped) || clamped != room) {
                    *err = "event: long axis clamp scan mismatch";
                    return false;
                }
                mask = s.prune;
                n_parents = room;
                res->split_parents = room;
            }
            if (n_parents <= 0) {
                if (!zero_stats(st)) {
                    *err = "event: long axis stats clear failed";
                    return false;
                }
            } else {
                if ((long long)st.n + n_parents > (long long)st.cap) {
                    if (need_out) *need_out = st.n + n_parents;
                    *err = "event: need growth";
                    return false;
                }
                k_append_longaxis<<<nb, 256>>>(c, n, st.rest, st.mean, st.lscale, st.quat, st.opac, st.fdc, st.frest,
                                              s.dptrs, st.sacc, st.saccabs, st.sden, st.sever,
                                              st.nfreq, st.f_vc, st.f_eh, st.f_el, st.f_sk, st.f_ps, st.f_ph, st.f_plg,
                                              mask, s.poff, n);
                if (ev_check(__LINE__) != cudaSuccess) {
                    *err = "event: k_append_longaxis failed";
                    return false;
                }
                st.n = n + n_parents;
                if (st.nfreq > 0) st.nfreq = st.n;  // freq->grow: children start zeroed (written above)
            }
        }
        // UpstreamDensifyStats::resize(n): all zero, sized to the post-split count
        if (!zero_stats(st)) {
            *err = "event: long axis stats clear failed";
            return false;
        }
    }

    // ------------------------------------------------------------------
    // opacity reset
    // ------------------------------------------------------------------
    if (ev.reset) {
        const int n = st.n;
        const int nb = (n + 255) / 256;
        k_decay_opacity<<<nb, 256>>>(n, st.opac, c.opacity_reset_decay);
        if (ev_check(__LINE__) != cudaSuccess) {
            *err = "event: k_decay_opacity failed";
            return false;
        }
        if (!zero_adam(st)) {
            *err = "event: reset adam clear failed";
            return false;
        }
        res->reset = true;
    }

    // ------------------------------------------------------------------
    // opacity prune: structure/prune events use prune_min_opacity,
    // long-axis events use densify_prune_min_opacity
    // ------------------------------------------------------------------
    if (ev.prune || ev.structure) {
        const int live = st.n;
        const int nbl = (live + 255) / 256;
        k_keep_prune<<<nbl, 256>>>(c.prune_min_opacity, c.prune_max_scale, live, st.opac, st.lscale, s.keep);
        if (ev_check(__LINE__) != cudaSuccess) {
            *err = "event: k_keep_prune failed";
            return false;
        }
        int removed = 0;
        if (!compact_by_mask(st, s, live, 1, &removed, err)) return false;
        res->pruned += removed;
    }
    if (ev.long_axis) {
        const int live = st.n;
        const int nbl = (live + 255) / 256;
        k_keep_prune<<<nbl, 256>>>(c.densify_prune_min_opacity, c.prune_max_scale, live, st.opac, st.lscale,
                                   s.keep);
        if (ev_check(__LINE__) != cudaSuccess) {
            *err = "event: k_keep_prune (densify) failed";
            return false;
        }
        int removed = 0;
        if (!compact_by_mask(st, s, live, 1, &removed, err)) return false;
        res->pruned += removed;
    }

    res->kept = st.n;
    if (ev_check(__LINE__) != cudaSuccess) {
        *err = "event: trailing cuda error";
        return false;
    }
    return true;
}

#endif  // IGS_WITH_CUDA
