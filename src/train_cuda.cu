// train_cuda.cu — device-resident upstream training step (torch-free InstantGS port).
// Per view everything runs on the GPU: projection + SH color, depth sort (cub radix),
// tile binning (cub radix), tiled forward, upstream loss (L1 + zero-pad SSIM3 + L2) with
// its image gradient, tiled backward, the parameter chain rule, densify stats and Adam.
// Host gaussians / Adam / stats are only synced at freq / log / event boundaries.
// The math mirrors raster_cpu.cpp::build_proj / chain_grads and loss.cpp::upstream_loss.
#include "train_cuda.h"
#ifdef IGS_WITH_CUDA

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "event_cuda.h"
#include "freq_cuda.h"
#include "loss.h"
#include "loss_cuda.h"
#include "raster_bwd_chunk.cuh"  // transposed chunk-parallel backward (fast path)
#include "raster_rec.cuh"  // IGS_RASTER_REC_PATCH: AoS records + chunked SMEM accumulation
// IGS_RASTER_REC=0 restores the pre-record rasterizer (A/B and reference comparisons).
static inline bool igs_rec_enabled() {
    static int m = -1;
    if (m < 0) {
        const char* e = std::getenv("IGS_RASTER_REC");
        // default OFF: on this dataset (stop~363 slots/pixel) the warp-per-warp reduction costs more
        // than the chunk kernel's field-split reduction; enable with IGS_RASTER_REC=1
        m = (e && e[0] == '1') ? 1 : 0;
    }
    return m != 0;
}
#include "raster_bwd_smem.cuh"  // tiled backward with per-tile SMEM reduction          // fused SMEM upstream loss (L1 + SSIM3 + L2)
#include "raster_kernel.cuh"  // tiled pixel forward / backward (shared with raster_cuda.cu)

static bool tck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "[train_cuda] %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// ---- optional per-stage GPU profiler (IGS_PROFILE=1) -----------------------
// Records cudaEvents at stage boundaries and prints ms/view averaged over
// IGS_PROFILE_EVERY views (default 25). Zero cost when IGS_PROFILE is unset.
struct StageProf {
    static constexpr int kMaxStages = 16;
    bool on = false;
    const char* name[kMaxStages] = {};
    cudaEvent_t ev[kMaxStages + 1] = {};
    double acc[kMaxStages] = {};
    long views = 0;
    int nstages = 0;
    long every = 25;

    void init(const char* const* names, int n) {
        const char* en = std::getenv("IGS_PROFILE");
        on = en != nullptr && en[0] != '0';
        nstages = n;
        if (const char* e = std::getenv("IGS_PROFILE_EVERY")) every = std::max(1, std::atoi(e));
        if (!on) return;
        for (int i = 0; i < n; i++) name[i] = names[i];
        for (int i = 0; i <= n; i++) cudaEventCreate(&ev[i]);
    }
    void mark(int i) { if (on) cudaEventRecord(ev[i]); }
    void report() {
        if (!on) return;
        cudaEventRecord(ev[nstages]);
        cudaEventSynchronize(ev[nstages]);
        for (int i = 0; i < nstages; i++) {
            float ms = 0.f;
            cudaEventElapsedTime(&ms, ev[i], ev[i + 1]);
            acc[i] += (double)ms;
        }
        views++;
        if (views % every == 0) {
            double tot = 0.0;
            for (int i = 0; i < nstages; i++) tot += acc[i];
            std::fprintf(stderr, "[prof] views=%ld  total=%.3f ms/view=%.3f |", views, tot, tot / (double)views);
            for (int i = 0; i < nstages; i++)
                std::fprintf(stderr, " %s=%.3f", name[i], acc[i] / (double)views);
            std::fprintf(stderr, "\n");
        }
    }
};

static StageProf g_prof;
static StageProf g_prof_adam;
static bool g_prof_init = false;
// stage order inside view_step
enum { kPProj = 0, kPSort, kPTcount, kPScan, kPFill, kPTSort, kPFwd, kPLoss, kPBwd, kPChain, kPStats, kPNSync };
static const char* const kStageNames[kPNSync] = {"project", "sort_depth", "tile_count", "tile_scan",
                                                 "tile_fill", "tile_sort", "forward",   "loss",
                                                 "backward", "chain",      "stats"};
static inline void prof_init_once() {
    if (g_prof_init) return;
    g_prof_init = true;
    g_prof.init(kStageNames, kPNSync);
    static const char* const adam_names[6] = {"adam_mean", "adam_lscale", "adam_quat",
                                               "adam_opac", "adam_fdc",  "adam_frest"};
    g_prof_adam.init(adam_names, 6);
}

// ---- device math helpers (mirror igs.h / sh.h host versions) ----------------
__device__ __forceinline__ void d_quat_to_R(const float* q, float* R) {
    float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-12f) n = 1e-12f;
    const float w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z);     R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y);     R[7] = 2 * (y * z + w * x);     R[8] = 1 - 2 * (x * x + y * y);
}
__device__ __forceinline__ void d_mm3(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
}
__device__ __forceinline__ void d_mm3_ABt(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[3 * i] * B[3 * j] + A[3 * i + 1] * B[3 * j + 1] + A[3 * i + 2] * B[3 * j + 2];
}
__device__ __forceinline__ void d_mm3_AtB(const float* A, const float* B, float* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = A[i] * B[3 * j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j];
}

__device__ __forceinline__ void d_sh_basis(const float* d, int degree, float* out) {
    const float x = d[0], y = d[1], z = d[2];
    out[0] = 0.28209479177387814f;
    if (degree == 0) return;
    const float C1 = 0.4886025119029199f;
    out[1] = -C1 * y; out[2] = C1 * z; out[3] = -C1 * x;
    if (degree == 1) return;
    const float C2_0 = 1.0925484305920792f, C2_1 = -1.0925484305920792f, C2_2 = 0.31539156525252005f,
                C2_3 = -1.0925484305920792f, C2_4 = 0.5462742152960396f;
    const float xx = x * x, yy = y * y, zz = z * z;
    out[4] = C2_0 * x * y; out[5] = C2_1 * y * z; out[6] = C2_2 * (2.f * zz - xx - yy);
    out[7] = C2_3 * x * z; out[8] = C2_4 * (xx - yy);
    if (degree == 2) return;
    const float C3_0 = -0.5900435899266435f, C3_1 = 2.890611442640554f, C3_2 = -0.4570457994644658f,
                C3_3 = 0.3731763325901154f, C3_4 = -0.4570457994644658f, C3_5 = 1.445305721320277f,
                C3_6 = -0.5900435899266435f;
    out[9] = C3_0 * y * (3.f * xx - yy);
    out[10] = C3_1 * x * y * z;
    out[11] = C3_2 * y * (4.f * zz - xx - yy);
    out[12] = C3_3 * z * (2.f * zz - 3.f * xx - 3.f * yy);
    out[13] = C3_4 * x * (4.f * zz - xx - yy);
    out[14] = C3_5 * z * (xx - yy);
    out[15] = C3_6 * x * (xx - 3.f * yy);
}

__device__ __forceinline__ void d_sh_basis_grad(const float* d, int degree, float* out, float* dY) {
    const float x = d[0], y = d[1], z = d[2];
    for (int k = 0; k < 48; k++) dY[k] = 0.f;
    d_sh_basis(d, degree, out);
    if (degree == 0) return;
    const float C1 = 0.4886025119029199f;
    dY[1 * 3 + 1] = -C1; dY[2 * 3 + 2] = C1; dY[3 * 3 + 0] = -C1;
    if (degree == 1) return;
    const float C2_0 = 1.0925484305920792f, C2_1 = -1.0925484305920792f, C2_2 = 0.31539156525252005f,
                C2_3 = -1.0925484305920792f, C2_4 = 0.5462742152960396f;
    dY[4 * 3 + 0] = C2_0 * y; dY[4 * 3 + 1] = C2_0 * x;
    dY[5 * 3 + 1] = C2_1 * z; dY[5 * 3 + 2] = C2_1 * y;
    dY[6 * 3 + 0] = -2.f * C2_2 * x; dY[6 * 3 + 1] = -2.f * C2_2 * y; dY[6 * 3 + 2] = 4.f * C2_2 * z;
    dY[7 * 3 + 0] = C2_3 * z; dY[7 * 3 + 2] = C2_3 * x;
    dY[8 * 3 + 0] = 2.f * C2_4 * x; dY[8 * 3 + 1] = -2.f * C2_4 * y;
    if (degree == 2) return;
    const float C3_0 = -0.5900435899266435f, C3_1 = 2.890611442640554f, C3_2 = -0.4570457994644658f,
                C3_3 = 0.3731763325901154f, C3_4 = -0.4570457994644658f, C3_5 = 1.445305721320277f,
                C3_6 = -0.5900435899266435f;
    const float xx = x * x, yy = y * y, zz = z * z;
    dY[9 * 3 + 0] = 6.f * C3_0 * x * y; dY[9 * 3 + 1] = 3.f * C3_0 * (xx - yy);
    dY[10 * 3 + 0] = C3_1 * y * z; dY[10 * 3 + 1] = C3_1 * x * z; dY[10 * 3 + 2] = C3_1 * x * y;
    dY[11 * 3 + 0] = -2.f * C3_2 * x * y; dY[11 * 3 + 1] = C3_2 * (4.f * zz - xx - 3.f * yy);
    dY[11 * 3 + 2] = 8.f * C3_2 * y * z;
    dY[12 * 3 + 0] = -6.f * C3_3 * x * z; dY[12 * 3 + 1] = -6.f * C3_3 * y * z;
    dY[12 * 3 + 2] = C3_3 * (6.f * zz - 3.f * xx - 3.f * yy);
    dY[13 * 3 + 0] = C3_4 * (4.f * zz - 3.f * xx - yy); dY[13 * 3 + 1] = -2.f * C3_4 * x * y;
    dY[13 * 3 + 2] = 8.f * C3_4 * x * z;
    dY[14 * 3 + 0] = 2.f * C3_5 * x * z; dY[14 * 3 + 1] = -2.f * C3_5 * y * z;
    dY[14 * 3 + 2] = C3_5 * (xx - yy);
    dY[15 * 3 + 0] = 3.f * C3_6 * (xx - yy); dY[15 * 3 + 1] = -6.f * C3_6 * x * y;
}

// ---- session state ----------------------------------------------------------
static inline bool igs_fwd_aux() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("IGS_FWD_AUX");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v != 0;
}

struct GpuUpstreamSession::Impl {
    int n = 0, rest = 0, cap_n = 0;
    // malloc'd rows for the parameter / Adam / stats / grad arrays. A device density event appends
    // children *before* it compacts, so the allocation must hold the densify capacity, not just n.
    int cap_hint = 0;
    int capf = 0;  // allocated rows of the frequency accumulators
    // per-view loss-sum slots (device): filled asynchronously, read back once per batch
    double* dloss = nullptr;
    int dloss_cap = 0;
    // async loss rings: pinned staging + one event per ring
    double* h_dloss = nullptr;
    cudaEvent_t lev[2] = {nullptr, nullptr};
    int lev_ready = 0;
    bool reserve_dloss(int k) {
        const int need = (k * 3 > 24) ? k * 3 : 24;  // at least the 2 x 4 slots of the async rings
        if (need <= dloss_cap) return true;
        if (dloss) { cudaFree(dloss); dloss = nullptr; dloss_cap = 0; }
        if (cudaMalloc((void**)&dloss, sizeof(double) * (size_t)(need > 0 ? need : 3)) != cudaSuccess) return false;
        dloss_cap = need;
        return true;
    }

    // ---- v0.6.2: device frequency / 27-probe accumulators -------------------
    // Layout mirrors UpstreamFreqStats; `nfreq` follows std::vector::resize semantics so the device
    // state stays equal to the host accumulator across density events (which change n).
    static constexpr int kMaxFreqSlots = 8;
    // Every view in a batch overwrites the shared projection buffers, so a frequency view needs its
    // own copy of the pre-Adam record. These are D2D copies (~41 B/gaussian); the host path instead
    // downloads the same data over PCIe. Params (opacity/quat/log_scale) are post-Adam and shared.
    struct FreqSlot {
        float* mx = nullptr;
        float* my = nullptr;
        float* zz = nullptr;
        float* c0 = nullptr;  // Sigma2D xx
        float* c1 = nullptr;  // Sigma2D xy
        float* c2 = nullptr;  // Sigma2D yy
        float* dm2d = nullptr;
        int* valid = nullptr;
        unsigned char* hit = nullptr;
        float* dout = nullptr;  // W*H*3 : this view's dL/dpixel
        int cap = 0, W = 0, H = 0, n = 0;
    };
    FreqSlot fslot[kMaxFreqSlots];
    int fslot_cursor = 0;
    int nfreq = 0;
    unsigned short* f_vc = nullptr;
    unsigned short* f_eh = nullptr;
    unsigned short* f_el = nullptr;
    unsigned short* f_sk = nullptr;
    unsigned short* f_ps = nullptr;
    unsigned short* f_ph = nullptr;
    float* f_plg = nullptr;
    std::vector<float*> st_d;  // per-camera structure-tensor map (uploaded once each)
    std::vector<int> st_dW, st_dH;

    void free_freq_slot(FreqSlot& f) {
        rel(f.mx); rel(f.my); rel(f.zz); rel(f.c0); rel(f.c1); rel(f.c2); rel(f.dm2d);
        rel(f.valid); rel(f.hit); rel(f.dout);
        f.cap = 0; f.W = 0; f.H = 0; f.n = 0;
    }
    bool reserve_freq_slot(int slot, int N, int W, int H) {
        FreqSlot& f = fslot[slot];
        const int need = W * H * 3;
        if (f.dout && need <= f.cap && N <= f.n) {
            f.W = W;
            f.H = H;
            f.n = N;
            return true;
        }
        free_freq_slot(f);
        bool ok = alloc(f.mx, (size_t)N) && alloc(f.my, (size_t)N) && alloc(f.zz, (size_t)N) &&
                  alloc(f.c0, (size_t)N) && alloc(f.c1, (size_t)N) && alloc(f.c2, (size_t)N) &&
                  alloc(f.dm2d, (size_t)N * 2) && alloc(f.valid, (size_t)N) && alloc(f.hit, (size_t)N) &&
                  alloc(f.dout, (size_t)need);
        if (!ok) {
            free_freq_slot(f);
            return false;
        }
        f.cap = need;
        f.W = W;
        f.H = H;
        f.n = N;
        return true;
    }
    // Grow or shrink the accumulators to n gaussians, keeping the first min(n, old) entries and zeroing
    // the rest -- exactly what std::vector::resize does on the host side.
    bool reserve_freq(int n, bool force = false) {
        if (n <= 0) return true;
        if (!force && n == nfreq && f_plg) return true;
        const int na = (cap_hint > n) ? cap_hint : n;  // headroom for event appends
        unsigned short *vc = nullptr, *eh = nullptr, *el = nullptr, *sk = nullptr, *ps = nullptr, *ph = nullptr;
        float* plg = nullptr;
        bool ok = alloc(vc, (size_t)na) && alloc(eh, (size_t)na) && alloc(el, (size_t)na) &&
                  alloc(sk, (size_t)na * 3) && alloc(ps, (size_t)na * 27) && alloc(ph, (size_t)na * 27) &&
                  alloc(plg, (size_t)na * 27);
        const int keep = (nfreq > 0) ? (n < nfreq ? n : nfreq) : 0;
        auto fill = [&](auto* dst, auto* src, size_t stride) {
            if (!ok) return;
            if (keep > 0 && src) {
                if (cudaMemcpyAsync(dst, src, sizeof(*dst) * (size_t)keep * stride, cudaMemcpyDeviceToDevice,
                                    0) != cudaSuccess) {
                    ok = false;
                    return;
                }
            }
            const size_t have = (size_t)keep * stride, total = (size_t)na * stride;
            if (total > have && cudaMemsetAsync(dst + have, 0, sizeof(*dst) * (total - have), 0) != cudaSuccess)
                ok = false;
        };
        fill(vc, f_vc, 1);
        fill(eh, f_eh, 1);
        fill(el, f_el, 1);
        fill(sk, f_sk, 3);
        fill(ps, f_ps, 27);
        fill(ph, f_ph, 27);
        fill(plg, f_plg, 27);
        if (!ok) {
            rel(vc); rel(eh); rel(el); rel(sk); rel(ps); rel(ph); rel(plg);
            return false;
        }
        rel(f_vc); rel(f_eh); rel(f_el); rel(f_sk); rel(f_ps); rel(f_ph); rel(f_plg);
        f_vc = vc; f_eh = eh; f_el = el; f_sk = sk; f_ps = ps; f_ph = ph; f_plg = plg;
        nfreq = n;
        capf = na;
        return true;
    }
    float b1 = 0.6f, b2 = 0.9985f, eps = 1e-8f;
    // parameters (device-authoritative between syncs)
    float *mean = nullptr, *lscale = nullptr, *quat = nullptr, *opac = nullptr, *fdc = nullptr, *frest = nullptr;
    // Adam per slot (strides 3,3,4,1,3,rest)
    float *am[6] = {}, *av[6] = {};
    int* at[6] = {};
    // densify stats
    float *sacc = nullptr, *saccabs = nullptr;
    int* sden = nullptr;
    unsigned char* sever = nullptr;
    // projection SoA
    float *mx = nullptr, *my = nullptr, *cA = nullptr, *cB = nullptr, *cC = nullptr;
    float *cov0 = nullptr, *cov1 = nullptr, *cov2 = nullptr;
    float *rad = nullptr, *op = nullptr, *r0 = nullptr, *r1 = nullptr, *r2 = nullptr, *zz = nullptr;
    int* valid = nullptr;
    // depth sort
    unsigned long long *skey = nullptr, *skey2 = nullptr;
    int *sval = nullptr, *sval2 = nullptr;  // sval2 = depth order
    void* sort_temp = nullptr;
    size_t sort_temp_cap = 0;
    // tiles
    int *tcnt = nullptr, *tcur = nullptr, *toff = nullptr;
    int tiles_cap = 0;
    int *bcnt = nullptr, *bcur = nullptr;  // band counters / band cursors (tile-major, nbands each)
    int bands_cap = 0, bands_cur = 0;
    unsigned long long *pkey = nullptr, *pkey2 = nullptr;
    int *pval = nullptr, *pval2 = nullptr;  // pval2 = tile_gid
    int pairs_cap = 0;
    void* tile_temp = nullptr;
    size_t tile_temp_cap = 0;
    void* scan_temp = nullptr;
    size_t scan_temp_cap = 0;
    // view buffers
    int pix_cap = 0;
    float *out = nullptr, *dout = nullptr, *gt = nullptr;
    // raster_rec path: per-pair AoS records and the per-pixel forward epilogue
    float4* rec = nullptr;
    float* tfin = nullptr;
    int* stopp = nullptr;
    int pix2_cap = 0;
    // backward accumulators
    float *dcol = nullptr, *dop = nullptr, *dm2d = nullptr, *dconic = nullptr, *dm2dabs = nullptr;
    unsigned char* hit = nullptr;
    // total parameter grads (scaled accumulation over the batch)
    float *gmean = nullptr, *gls = nullptr, *gquat = nullptr, *gopac = nullptr, *gdc = nullptr, *grest = nullptr;

    template <typename T>
    bool alloc(T*& p, size_t count) {
        return tck(cudaMalloc((void**)&p, sizeof(T) * (count > 0 ? count : 1)), "malloc");
    }
    template <typename T>
    void rel(T*& p) {
        if (p) cudaFree(p);
        p = nullptr;
    }
    // Grow every device array that is sized by the gaussian count, preserving the live rows.
    // Called from event_apply() when an event needs more rows than cap_n (the host path grows
    // its vectors on demand, so the device state has to keep up instead of aborting).
    template <class T>
    bool regrow_one(T*& arr, int rows_new, int rows_old, size_t stride) {
        if (rows_new <= 0) return true;
        T* np = nullptr;
        if (cudaMalloc((void**)&np, sizeof(T) * (size_t)rows_new * stride) != cudaSuccess) return false;
        const int keep = rows_old < rows_new ? rows_old : rows_new;
        if (arr && keep > 0 &&
            cudaMemcpy(np, arr, sizeof(T) * (size_t)keep * stride, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaFree(np);
            return false;
        }
        if (keep < rows_new) {
            T* dst = np + (size_t)keep * stride;
            if (cudaMemset(dst, 0, sizeof(T) * (size_t)(rows_new - keep) * stride) != cudaSuccess) {
                cudaFree(np);
                return false;
            }
        }
        if (arr) cudaFree(arr);
        arr = np;
        return true;
    }

    bool grow_to(int need) {
        if (need <= cap_n) return true;
        int cap_new = cap_n > 0 ? cap_n : need;
        while (cap_new < need) cap_new += (cap_new / 4 > 4096 ? cap_new / 4 : 4096);
        const int old = cap_n;
        const size_t r = (size_t)(rest > 0 ? rest : 1);
        const size_t stride[6] = {3, 3, 4, 1, 3, r};
        bool ok = regrow_one(mean, cap_new, old, 3) && regrow_one(lscale, cap_new, old, 3) &&
                  regrow_one(quat, cap_new, old, 4) && regrow_one(opac, cap_new, old, 1) &&
                  regrow_one(fdc, cap_new, old, 3) && regrow_one(frest, cap_new, old, r);
        for (int s = 0; s < 6 && ok; s++)
            ok = regrow_one(am[s], cap_new, old, stride[s]) && regrow_one(av[s], cap_new, old, stride[s]) &&
                 regrow_one(at[s], cap_new, old, stride[s]);
        ok = ok && regrow_one(sacc, cap_new, old, 1) && regrow_one(saccabs, cap_new, old, 1) &&
             regrow_one(sden, cap_new, old, 1) && regrow_one(sever, cap_new, old, 1);
        ok = ok && regrow_one(mx, cap_new, old, 1) && regrow_one(my, cap_new, old, 1) &&
             regrow_one(cA, cap_new, old, 1) && regrow_one(cB, cap_new, old, 1) &&
             regrow_one(cC, cap_new, old, 1) && regrow_one(cov0, cap_new, old, 1) &&
             regrow_one(cov1, cap_new, old, 1) && regrow_one(cov2, cap_new, old, 1) &&
             regrow_one(rad, cap_new, old, 1) && regrow_one(op, cap_new, old, 1) &&
             regrow_one(r0, cap_new, old, 1) && regrow_one(r1, cap_new, old, 1) &&
             regrow_one(r2, cap_new, old, 1) && regrow_one(zz, cap_new, old, 1) &&
             regrow_one(valid, cap_new, old, 1);
        ok = ok && regrow_one(skey, cap_new, old, 1) && regrow_one(skey2, cap_new, old, 1) &&
             regrow_one(sval, cap_new, old, 1) && regrow_one(sval2, cap_new, old, 1);
        ok = ok && regrow_one(dcol, cap_new, old, 3) && regrow_one(dop, cap_new, old, 1) &&
             regrow_one(dm2d, cap_new, old, 2) && regrow_one(dconic, cap_new, old, 3) &&
             regrow_one(dm2dabs, cap_new, old, 2) && regrow_one(hit, cap_new, old, 1);
        ok = ok && regrow_one(gmean, cap_new, old, 3) && regrow_one(gls, cap_new, old, 3) &&
             regrow_one(gquat, cap_new, old, 4) && regrow_one(gopac, cap_new, old, 1) &&
             regrow_one(gdc, cap_new, old, 3) && regrow_one(grest, cap_new, old, r);
        if (!ok) return false;
        cap_n = cap_new;
        cap_hint = cap_new;
        const int keep_f = nfreq;
        if (keep_f > 0 && !reserve_freq(keep_f, true)) return false;
        return true;
    }

    bool reserve_n(int nn, int rr) {
        if (nn <= cap_n && rr == rest && mean) {
            this->n = nn;
            return true;
        }
        rel(mean); rel(lscale); rel(quat); rel(opac); rel(fdc); rel(frest);
        for (int s = 0; s < 6; s++) { rel(am[s]); rel(av[s]); rel(at[s]); }
        rel(sacc); rel(saccabs); rel(sden); rel(sever);
        rel(mx); rel(my); rel(cA); rel(cB); rel(cC); rel(cov0); rel(cov1); rel(cov2);
        rel(rad); rel(op); rel(r0); rel(r1); rel(r2); rel(zz); rel(valid);
        rel(skey); rel(skey2); rel(sval); rel(sval2);
        rel(dcol); rel(dop); rel(dm2d); rel(dconic); rel(dm2dabs); rel(hit);
        rel(gmean); rel(gls); rel(gquat); rel(gopac); rel(gdc); rel(grest);
        const int pan = (cap_hint > nn) ? cap_hint : nn;
        const size_t n = (size_t)(pan > 0 ? pan : 1);
        const size_t r = (size_t)(rr > 0 ? rr : 1);
        bool ok = alloc(mean, n * 3) && alloc(lscale, n * 3) && alloc(quat, n * 4) && alloc(opac, n) &&
                  alloc(fdc, n * 3) && alloc(frest, n * r);
        const int stride[6] = {3, 3, 4, 1, 3, rr > 0 ? rr : 1};
        for (int s = 0; s < 6 && ok; s++)
            ok = alloc(am[s], n * stride[s]) && alloc(av[s], n * stride[s]) && alloc(at[s], n * stride[s]);
        ok = ok && alloc(sacc, n) && alloc(saccabs, n) && alloc(sden, n) && alloc(sever, n);
        ok = ok && alloc(mx, n) && alloc(my, n) && alloc(cA, n) && alloc(cB, n) && alloc(cC, n) &&
             alloc(cov0, n) && alloc(cov1, n) && alloc(cov2, n) && alloc(rad, n) && alloc(op, n) &&
             alloc(r0, n) && alloc(r1, n) && alloc(r2, n) && alloc(zz, n) && alloc(valid, n);
        ok = ok && alloc(skey, n) && alloc(skey2, n) && alloc(sval, n) && alloc(sval2, n);
        ok = ok && alloc(dcol, n * 3) && alloc(dop, n) && alloc(dm2d, n * 2) && alloc(dconic, n * 3) &&
             alloc(dm2dabs, n * 2) && alloc(hit, n);
        ok = ok && alloc(gmean, n * 3) && alloc(gls, n * 3) && alloc(gquat, n * 4) && alloc(gopac, n) &&
             alloc(gdc, n * 3) && alloc(grest, n * r);
        if (ok) { this->n = nn; rest = rr; cap_n = pan; }
        return ok;
    }
    // IGS_FWD_AUX: tensors the forward emits so the backward needs only one pass
    float* tbndf = nullptr;   // np * (IGS_AUX_NCH + 1): transmittance at each chunk boundary
    int* stpf = nullptr;      // np: last slot index this pixel consumed
    unsigned int* hff = nullptr;  // ntiles * IGS_AUX_CAP: per-slot hit mask
    int aux_pix_cap = 0, aux_tile_cap = 0;
    bool reserve_view(int W, int H) {
        const size_t np = (size_t)W * H;
        const int ntiles = ((W + 15) / 16) * ((H + 15) / 16);
        bool ok = true;
        if (np > (size_t)pix_cap || !out) {
            rel(out); rel(dout); rel(gt);
            rel(out); rel(dout); rel(gt);
            rel(tfin); rel(stopp);
            ok = alloc(out, np * 3) && alloc(dout, np * 3) && alloc(gt, np * 3);
            if (ok) pix_cap = (int)np;
        }
        if (np > (size_t)pix2_cap || !tfin) {
            rel(tfin); rel(stopp);
            ok = ok && alloc(tfin, np) && alloc(stopp, np);
            if (ok) pix2_cap = (int)np;
        }
        if (ntiles > tiles_cap || !tcnt) {
            rel(tcnt); rel(tcur); rel(toff);
            ok = ok && alloc(tcnt, ntiles) && alloc(tcur, ntiles) && alloc(toff, ntiles + 1);
            if (ok) tiles_cap = ntiles;
        }
        if (np > (size_t)aux_pix_cap || !tbndf) {
            rel(tbndf); rel(stpf);
            ok = ok && alloc(tbndf, np * (IGS_AUX_NCH + 1)) && alloc(stpf, np);
            if (ok) aux_pix_cap = (int)np;
        }
        if (ntiles > aux_tile_cap || !hff) {
            rel(hff);
            ok = ok && alloc(hff, (size_t)ntiles * IGS_AUX_CAP);
            if (ok) aux_tile_cap = ntiles;
        }
        return ok;
    }
    bool reserve_bands(int bands) {  // bands = ntiles * nbands
        if (bands <= bands_cap && bcnt) return true;
        rel(bcnt); rel(bcur);
        const size_t n = (size_t)(bands > 0 ? bands : 1);
        const bool ok = alloc(bcnt, n) && alloc(bcur, n);
        if (ok) bands_cap = bands;
        return ok;
    }
    bool reserve_pairs(int total) {
        if (total <= pairs_cap && pkey) return true;
        rel(pkey); rel(pkey2); rel(pval); rel(pval2);
        const size_t t = (size_t)(total > 0 ? total : 1);
        const bool ok = alloc(pkey, t) && alloc(pkey2, t) && alloc(pval, t) && alloc(pval2, t);
        const bool ok2 = alloc(rec, t * 3);
        if (!ok2) return false;
        if (ok) pairs_cap = total;
        return ok;
    }
    // ---- device-resident ground-truth image cache --------------------------------
    // The training loop revisits the same views for thousands of iterations. Uploading the
    // reference image from pageable host memory costs ~2.1 ms/view at 1200x1200 (17 MB), which
    // is ~18% of the per-view wall clock and leaves the GPU idle while the CPU drives the copy.
    // Cache each view's image in VRAM on first use; afterwards the loss kernel reads it directly
    // and the host is not touched at all.
    std::map<long long, float*> gt_cache;
    size_t gt_cache_bytes = 0, gt_cache_budget = 0;

    static long long gt_key(int view_id, int W, int H) {
        return ((long long)view_id << 40) | ((long long)W << 20) | (long long)H;
    }
    void gt_budget_init() {
        if (gt_cache_budget) return;
        size_t freemem = 0, totmem = 0;
        if (cudaMemGetInfo(&freemem, &totmem) != cudaSuccess) freemem = (size_t)2 << 30;
        gt_cache_budget = freemem / 5 * 2;  // at most 40% of the free VRAM at first use
        const char* e = std::getenv("IGS_GT_CACHE_MB");
        if (e && *e) {
            size_t mb = (size_t)std::atoll(e);
            if (mb * (size_t)(1 << 20) < gt_cache_budget) gt_cache_budget = mb * (size_t)(1 << 20);
        }
        if (gt_cache_bytes > gt_cache_budget) gt_cache_bytes = 0;
    }
    // returns a device pointer holding this view's reference image, or nullptr on failure
    const float* gt_fetch(int view_id, int W, int H, const float* host) {
        const size_t bytes = sizeof(float) * (size_t)W * (size_t)H * 3;
        static int cache_on = -1;
        if (cache_on < 0) { const char* e = std::getenv("IGS_GT_CACHE"); cache_on = (e && e[0] == '0') ? 0 : 1; }
        if (view_id < 0 || !cache_on) {  // no stable id / disabled: old blocking upload behaviour
            if (cudaMemcpy(gt, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
            return gt;
        }
        gt_budget_init();
        const long long k = gt_key(view_id, W, H);
        std::map<long long, float*>::iterator it = gt_cache.find(k);
        if (it != gt_cache.end()) return it->second;
        if (gt_cache_bytes + bytes > gt_cache_budget) {  // budget full: fall back, do not evict live data
            if (cudaMemcpy(gt, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
            return gt;
        }
        float* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        if (cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(p);
            return nullptr;
        }
        gt_cache[k] = p;
        gt_cache_bytes += bytes;
        return p;
    }

    bool reserve_temp(void*& p, size_t& cap, size_t bytes) {
        if (bytes <= cap && p) return true;
        if (p) cudaFree(p);
        p = nullptr;
        cap = 0;
        if (!tck(cudaMalloc(&p, bytes > 0 ? bytes : 1), "malloc(temp)")) return false;
        cap = bytes;
        return true;
    }
    void free_all() {
        rel(mean); rel(lscale); rel(quat); rel(opac); rel(fdc); rel(frest);
        for (int s = 0; s < 6; s++) { rel(am[s]); rel(av[s]); rel(at[s]); }
        rel(sacc); rel(saccabs); rel(sden); rel(sever);
        rel(mx); rel(my); rel(cA); rel(cB); rel(cC); rel(cov0); rel(cov1); rel(cov2);
        rel(rad); rel(op); rel(r0); rel(r1); rel(r2); rel(zz); rel(valid);
        rel(skey); rel(skey2); rel(sval); rel(sval2);
        rel(tcnt); rel(tcur); rel(toff); rel(pkey); rel(pkey2); rel(pval); rel(pval2);
        rel(bcnt); rel(bcur);
        rel(out); rel(dout); rel(gt);
        rel(dcol); rel(dop); rel(dm2d); rel(dconic); rel(dm2dabs); rel(hit);
        rel(gmean); rel(gls); rel(gquat); rel(gopac); rel(gdc); rel(grest);
        for (std::map<long long, float*>::iterator it = gt_cache.begin(); it != gt_cache.end(); ++it)
            cudaFree(it->second);
        gt_cache.clear();
        gt_cache_bytes = 0;
        if (sort_temp) cudaFree(sort_temp);
        if (tile_temp) cudaFree(tile_temp);
        if (scan_temp) cudaFree(scan_temp);
        sort_temp = tile_temp = scan_temp = nullptr;
    }
};

// ---- projection kernel (mirror of raster_cpu.cpp::build_proj) ----------------
__global__ void k_project(int N, int rest, int deg, Camera cam, float compact_mult, const float* mean,
                          const float* lscale, const float* quat, const float* opac, const float* fdc,
                          const float* frest, float* mx, float* my, float* cA, float* cB, float* cC, float* cov0,
                          float* cov1, float* cov2, float* rad, float* op, float* r0, float* r1, float* r2,
                          float* zout, int* valid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* Rc = cam.R;
    float C[3];
    for (int j = 0; j < 3; j++)
        C[j] = -(Rc[0 * 3 + j] * cam.t[0] + Rc[1 * 3 + j] * cam.t[1] + Rc[2 * 3 + j] * cam.t[2]);
    const int shN = (deg + 1) * (deg + 1);
    const float* mu = mean + (size_t)i * 3;
    const float X = Rc[0] * mu[0] + Rc[1] * mu[1] + Rc[2] * mu[2] + cam.t[0];
    const float Y = Rc[3] * mu[0] + Rc[4] * mu[1] + Rc[5] * mu[2] + cam.t[1];
    const float Z = Rc[6] * mu[0] + Rc[7] * mu[1] + Rc[8] * mu[2] + cam.t[2];

    float Yv[16];
    Yv[0] = 0.28209479177387814f;
    if (deg > 0) {
        float v[3] = {mu[0] - C[0], mu[1] - C[1], mu[2] - C[2]};
        const float len = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        const float inv = 1.f / fmaxf(len, 1e-8f);
        const float dir[3] = {v[0] * inv, v[1] * inv, v[2] * inv};
        d_sh_basis(dir, deg, Yv);
    }
    float col[3];
    for (int c = 0; c < 3; c++) {
        float v = Yv[0] * fdc[(size_t)i * 3 + c] + 0.5f;
        const size_t base = (size_t)i * rest + (size_t)c * (shN - 1);
        for (int k = 1; k < shN; k++) v += Yv[k] * frest[base + (k - 1)];
        col[c] = v;
    }
    r0[i] = col[0]; r1[i] = col[1]; r2[i] = col[2];
    const float opc = 1.f / (1.f + expf(-opac[i]));
    op[i] = opc;
    zout[i] = Z;
    valid[i] = 0;
    mx[i] = 0.f; my[i] = 0.f; rad[i] = 0.f;
    cA[i] = 0.f; cB[i] = 0.f; cC[i] = 0.f;
    cov0[i] = 0.f; cov1[i] = 0.f; cov2[i] = 0.f;
    if (Z <= 0.2f) return;

    const float invz = 1.f / Z, invz2 = invz * invz;
    mx[i] = cam.fx * X * invz + cam.cx;
    my[i] = cam.fy * Y * invz + cam.cy;

    float R[9];
    d_quat_to_R(quat + (size_t)i * 4, R);
    const float s[3] = {expf(lscale[(size_t)i * 3 + 0]), expf(lscale[(size_t)i * 3 + 1]),
                        expf(lscale[(size_t)i * 3 + 2])};
    float M[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) M[3 * r + c] = R[3 * r + c] * s[c];
    float S3[9];
    d_mm3_ABt(M, M, S3);
    float tmp[9], Sc[9];
    d_mm3(Rc, S3, tmp);
    d_mm3_ABt(tmp, Rc, Sc);
    const float J[6] = {cam.fx * invz, 0.f, -cam.fx * X * invz2, 0.f, cam.fy * invz, -cam.fy * Y * invz2};
    float JS[6];
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 3; b++)
            JS[3 * a + b] = J[3 * a + 0] * Sc[0 + b] + J[3 * a + 1] * Sc[3 + b] + J[3 * a + 2] * Sc[6 + b];
    const float a00 = JS[0] * J[0] + JS[1] * J[1] + JS[2] * J[2] + 0.3f;
    const float a01 = JS[0] * J[3] + JS[1] * J[4] + JS[2] * J[5];
    const float a11 = JS[3] * J[3] + JS[4] * J[4] + JS[5] * J[5] + 0.3f;
    const float det = a00 * a11 - a01 * a01;
    if (!(det > 1e-12f)) return;
    cA[i] = a11 / det; cB[i] = -a01 / det; cC[i] = a00 / det;
    cov0[i] = a00; cov1[i] = a01; cov2[i] = a11;
    const float mid = 0.5f * (a00 + a11);
    const float disc = sqrtf(fmaxf(0.f, 0.25f * (a00 - a11) * (a00 - a11) + a01 * a01));
    const float lmax = mid + disc;
    float rr;
    if (compact_mult != 1.0f) {
        const float qmax = opc > 1.f / 255.f ? fmaxf(compact_mult, 0.f) * 2.f * logf(opc * 255.f) : 0.f;
        rr = ceilf(sqrtf(fmaxf(lmax, 0.f) * qmax));
    } else {
        rr = ceilf(3.f * sqrtf(fmaxf(lmax, 0.f)));
    }
    const float rmax = (float)max(cam.width, cam.height);
    if (rr > rmax) rr = rmax;
    rad[i] = rr;
    valid[i] = 1;
}

__global__ void k_iota(int n, int* v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = i;
}

// depth key: valid first, then ascending z (monotone float->uint mapping); stable radix keeps ties
__global__ void k_sortkey(int n, const int* valid, const float* z, unsigned long long* keys) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned u = __float_as_uint(z[i]);
    u ^= (unsigned)((int)u >> 31) | 0x80000000u;
    keys[i] = ((unsigned long long)(valid[i] ? 0u : 1u) << 32) | u;
}

// tile binning — identical bbox rule to build_tile_grid / raster_cuda.cu
__global__ void k_tcount(int N, int tx_n, int ty_n, const float* mx, const float* my, const float* rad,
                         const int* valid, const int* order, int* counts) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N) return;
    const int i = order[k];
    if (!valid[i]) return;
    int x0 = (int)floorf((mx[i] - rad[i]) / 16.f), x1 = (int)floorf((mx[i] + rad[i]) / 16.f);
    int y0 = (int)floorf((my[i] - rad[i]) / 16.f), y1 = (int)floorf((my[i] + rad[i]) / 16.f);
    if (x1 < 0 || y1 < 0 || x0 >= tx_n || y0 >= ty_n) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > tx_n - 1) x1 = tx_n - 1;
    if (y1 > ty_n - 1) y1 = ty_n - 1;
    for (int ty = y0; ty <= y1; ty++)
        for (int tx = x0; tx <= x1; tx++) atomicAdd(&counts[ty * tx_n + tx], 1);
}
__global__ void k_tfill(int N, int tx_n, int ty_n, const float* mx, const float* my, const float* rad,
                        const int* valid, const int* order, const int* offs, int* cursor,
                        unsigned long long* keys, int* vals) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N) return;
    const int i = order[k];
    if (!valid[i]) return;
    int x0 = (int)floorf((mx[i] - rad[i]) / 16.f), x1 = (int)floorf((mx[i] + rad[i]) / 16.f);
    int y0 = (int)floorf((my[i] - rad[i]) / 16.f), y1 = (int)floorf((my[i] + rad[i]) / 16.f);
    if (x1 < 0 || y1 < 0 || x0 >= tx_n || y0 >= ty_n) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > tx_n - 1) x1 = tx_n - 1;
    if (y1 > ty_n - 1) y1 = ty_n - 1;
    for (int ty = y0; ty <= y1; ty++) {
        for (int tx = x0; tx <= x1; tx++) {
            const int t = ty * tx_n + tx;
            const int pos = offs[t] + atomicAdd(&cursor[t], 1);  // global scatter position
            keys[pos] = ((unsigned long long)(unsigned)t << 32) | (unsigned)k;
            vals[pos] = i;
        }
    }
}


// ---- band-prefix tile binning (no radix sort, no per-tile cursor contention) ----------------
// The old path scattered (tile<<32 | depth_rank) keys with an atomicAdd cursor per tile and then
// ran a 64-bit cub radix sort over every (tile, gaussian) pair: measured 1.13 ms scatter + 0.67 ms
// sort per 1200^2 view at 2.6M pairs. Both costs are structural, not tuning.
//
// New path: the gaussian loop index k is already dense and depth-sorted (order[k]), so a tile list
// is depth-ordered as long as the entries are bucketed by k / BND. Per-(tile, band) counters make
// the cursor atomic contention-free (~1.8 hits per counter instead of ~466 per tile), and the
// per-tile band offsets come from a per-tile scan, so no sort is needed at all.
__global__ void k_bcount(int N, int tx_n, int ty_n, const float* mx, const float* my, const float* rad,
                         const int* valid, const int* order, int inv_bnd, int nbands, int* __restrict__ cnt) {
    const int nt = tx_n * ty_n;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N) return;
    const int i = order[k];
    if (!valid[i]) return;
    int x0 = (int)floorf((mx[i] - rad[i]) / 16.f), x1 = (int)floorf((mx[i] + rad[i]) / 16.f);
    int y0 = (int)floorf((my[i] - rad[i]) / 16.f), y1 = (int)floorf((my[i] + rad[i]) / 16.f);
    if (x1 < 0 || y1 < 0 || x0 >= tx_n || y0 >= ty_n) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > tx_n - 1) x1 = tx_n - 1;
    if (y1 > ty_n - 1) y1 = ty_n - 1;
    const size_t bb = (size_t)(k >> inv_bnd) * (size_t)nt;
    for (int ty = y0; ty <= y1; ty++) {
        const size_t row = bb + (size_t)ty * tx_n;
        for (int tx = x0; tx <= x1; tx++) atomicAdd(&cnt[row + tx], 1);
    }
}

// per-tile exclusive scan over the bands; also writes the tile total into tcnt[tile]
__global__ void k_bscan(int ntiles, int nbands, int* __restrict__ cnt, int* __restrict__ boff,
                        int* __restrict__ tcnt) {
    const int t = blockIdx.x;
    if (t >= ntiles) return;
    __shared__ int buf[256];
    __shared__ int car;
    if (threadIdx.x == 0) car = 0;
    __syncthreads();
    for (int b0 = 0; b0 < nbands; b0 += 256) {
        const int j = b0 + (int)threadIdx.x;
        const int v = (j < nbands) ? cnt[(size_t)j * ntiles + t] : 0;
        buf[threadIdx.x] = v;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {  // Hillis-Steele inclusive scan of 256
            const int x = ((int)threadIdx.x >= off) ? buf[threadIdx.x - off] : 0;
            __syncthreads();
            buf[threadIdx.x] += x;
            __syncthreads();
        }
        if (j < nbands) boff[(size_t)j * ntiles + t] = buf[threadIdx.x] - v + car;
        __syncthreads();
        if (threadIdx.x == 255) car += buf[255];  // 256 is a power of two, so it is safe to use all lanes
        __syncthreads();
    }
    if (threadIdx.x == 0) tcnt[t] = car;
}

// add the per-tile global base (exclusive prefix over tiles) to every band offset
__global__ void k_badd(int ntiles, int nbands, const int* __restrict__ toff, int* __restrict__ boff) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = idx % ntiles, b = idx / ntiles;
    if (b >= nbands) return;
    boff[(size_t)b * ntiles + t] += toff[t];
}

__global__ void k_bfill(int N, int tx_n, int ty_n, const float* mx, const float* my, const float* rad,
                        const int* valid, const int* order, int inv_bnd, int nbands, const int* __restrict__ boff,
                        int* __restrict__ cur, int* __restrict__ gid) {
    const int nt = tx_n * ty_n;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N) return;
    const int i = order[k];
    if (!valid[i]) return;
    int x0 = (int)floorf((mx[i] - rad[i]) / 16.f), x1 = (int)floorf((mx[i] + rad[i]) / 16.f);
    int y0 = (int)floorf((my[i] - rad[i]) / 16.f), y1 = (int)floorf((my[i] + rad[i]) / 16.f);
    if (x1 < 0 || y1 < 0 || x0 >= tx_n || y0 >= ty_n) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > tx_n - 1) x1 = tx_n - 1;
    if (y1 > ty_n - 1) y1 = ty_n - 1;
    const size_t bb = (size_t)(k >> inv_bnd) * (size_t)nt;
    for (int ty = y0; ty <= y1; ty++) {
        const size_t row = bb + (size_t)ty * tx_n + (size_t)x0;
        for (int tx = 0, n = x1 - x0; tx <= n; tx++) {   // contiguous (tile,band) slots
            const size_t c = row + (size_t)tx;
            gid[boff[c] + atomicAdd(&cur[c], 1)] = i;
        }
    }
}

// ---- chain rule kernel (mirror raster_cpu.cpp::chain_grads, fused grads_add_scaled) ----
__global__ void k_chain(int N, int rest, int deg, Camera cam, float scale, const float* mean, const float* lscale,
                        const float* quat, const float* opac, const float* frest, const float* mx, const float* my,
                        const float* cA, const float* cB, const float* cC, const float* op, const int* valid,
                        const float* dcol, const float* dop, const float* dm2d, const float* dconic,
                        const unsigned char* hit, const float* dm2dabs, float* acc, float* accabs,
                        int* den, unsigned char* ever, float pgs, float* gmean,
                        float* gls, float* gquat, float* gopac, float* gdc, float* grest) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    // densify stats fused here: hit is independent of proj validity, so it must run before the early-out
    if (pgs > 0.f && (hit[i] & 1)) {
        const float gx = dm2d[(size_t)i * 2 + 0] * pgs, gy = dm2d[(size_t)i * 2 + 1] * pgs;
        const float ax = dm2dabs[(size_t)i * 2 + 0] * pgs, ay = dm2dabs[(size_t)i * 2 + 1] * pgs;
        acc[i] += sqrtf(gx * gx + gy * gy);
        accabs[i] += sqrtf(ax * ax + ay * ay);
        den[i] += 1;
        ever[i] = 1;
    }
    if (!valid[i]) return;  // totals were zeroed by the caller
    const float* Rc = cam.R;
    float C[3];
    for (int j = 0; j < 3; j++)
        C[j] = -(Rc[0 * 3 + j] * cam.t[0] + Rc[1 * 3 + j] * cam.t[1] + Rc[2 * 3 + j] * cam.t[2]);
    const int shN = (deg + 1) * (deg + 1);
    const float* mu = mean + (size_t)i * 3;

    float gdir[3] = {0.f, 0.f, 0.f};
    {
        float Yv[16], dY[48];
        if (deg > 0) {
            float v[3] = {mu[0] - C[0], mu[1] - C[1], mu[2] - C[2]};
            const float vlen = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            const float invlen = 1.f / fmaxf(vlen, 1e-8f);
            const float dir[3] = {v[0] * invlen, v[1] * invlen, v[2] * invlen};
            d_sh_basis_grad(dir, deg, Yv, dY);
        } else {
            Yv[0] = 0.28209479177387814f;
        }
        for (int c = 0; c < 3; c++) {
            const float dc = dcol[(size_t)i * 3 + c];
            gdc[(size_t)i * 3 + c] += scale * dc * 0.28209479177387814f;
            for (int k = 1; k < shN; k++) {
                const size_t rk = (size_t)i * rest + (size_t)c * (shN - 1) + (k - 1);
                grest[rk] += scale * dc * Yv[k];
                const float coeff = frest[rk];
                if (coeff != 0.f) {
                    gdir[0] += dc * coeff * dY[k * 3 + 0];
                    gdir[1] += dc * coeff * dY[k * 3 + 1];
                    gdir[2] += dc * coeff * dY[k * 3 + 2];
                }
            }
        }
    }
    gopac[i] += scale * dop[i] * op[i] * (1.f - op[i]);

    const float X = Rc[0] * mu[0] + Rc[1] * mu[1] + Rc[2] * mu[2] + cam.t[0];
    const float Y = Rc[3] * mu[0] + Rc[4] * mu[1] + Rc[5] * mu[2] + cam.t[1];
    const float Z = Rc[6] * mu[0] + Rc[7] * mu[1] + Rc[8] * mu[2] + cam.t[2];
    const float invz = 1.f / Z, invz2 = invz * invz, invz3 = invz2 * invz;
    const float J[6] = {cam.fx * invz, 0.f, -cam.fx * X * invz2, 0.f, cam.fy * invz, -cam.fy * Y * invz2};

    const float dmx = dm2d[(size_t)i * 2 + 0], dmy = dm2d[(size_t)i * 2 + 1];
    float dX = dmx * cam.fx * invz;
    float dYv = dmy * cam.fy * invz;
    float dZ = -(dmx * cam.fx * X + dmy * cam.fy * Y) * invz2;

    const float A = cA[i], B = cB[i], Cc = cC[i];
    const float dA = dconic[(size_t)i * 3 + 0], dB = dconic[(size_t)i * 3 + 1], dC = dconic[(size_t)i * 3 + 2];
    const float hB = 0.5f * dB;
    const float t00 = A * dA + B * hB, t01 = A * hB + B * dC;
    const float t10 = B * dA + Cc * hB, t11 = B * hB + Cc * dC;
    const float dS00 = -(t00 * A + t01 * B);
    const float dS01 = -(t00 * B + t01 * Cc);
    const float dS11 = -(t10 * B + t11 * Cc);

    float R[9];
    d_quat_to_R(quat + (size_t)i * 4, R);
    const float s[3] = {expf(lscale[(size_t)i * 3 + 0]), expf(lscale[(size_t)i * 3 + 1]),
                        expf(lscale[(size_t)i * 3 + 2])};
    float M[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) M[3 * r + c] = R[3 * r + c] * s[c];
    float S3[9];
    d_mm3_ABt(M, M, S3);
    float tmp[9], Sc[9];
    d_mm3(Rc, S3, tmp);
    d_mm3_ABt(tmp, Rc, Sc);

    float G[9];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            float v = 0.f;
            for (int m = 0; m < 2; m++)
                for (int nn = 0; nn < 2; nn++)
                    v += J[m * 3 + a] *
                         ((m == 0 && nn == 0) ? dS00 : (m == 0 && nn == 1) ? dS01 : (m == 1 && nn == 0) ? dS01 : dS11) *
                         J[nn * 3 + b];
            G[3 * a + b] = v;
        }
    {
        float JS[6];
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 3; b++)
                JS[3 * a + b] = J[3 * a + 0] * Sc[0 + b] + J[3 * a + 1] * Sc[3 + b] + J[3 * a + 2] * Sc[6 + b];
        const float dJ[3][6] = {
            {0.f, 0.f, -cam.fx * invz2, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f, 0.f, -cam.fy * invz2},
            {-cam.fx * invz2, 0.f, 2.f * cam.fx * X * invz3, 0.f, -cam.fy * invz2, 2.f * cam.fy * Y * invz3}};
        float contrib[3] = {0.f, 0.f, 0.f};
        for (int k = 0; k < 3; k++) {
            float AS[6];
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 3; b++)
                    AS[3 * a + b] = dJ[k][3 * a + 0] * Sc[0 + b] + dJ[k][3 * a + 1] * Sc[3 + b] +
                                    dJ[k][3 * a + 2] * Sc[6 + b];
            float q00 = 0.f, q01 = 0.f, q11 = 0.f;
            for (int n = 0; n < 3; n++) {
                q00 += AS[0 * 3 + n] * J[0 * 3 + n] + JS[0 * 3 + n] * dJ[k][0 * 3 + n];
                q01 += AS[0 * 3 + n] * J[1 * 3 + n] + JS[0 * 3 + n] * dJ[k][1 * 3 + n];
                q11 += AS[1 * 3 + n] * J[1 * 3 + n] + JS[1 * 3 + n] * dJ[k][1 * 3 + n];
            }
            contrib[k] = dS00 * q00 + 2.f * dS01 * q01 + dS11 * q11;
        }
        dX += contrib[0];
        dYv += contrib[1];
        dZ += contrib[2];
    }
    if (deg > 0) {
        const float vx = mu[0] - C[0], vy = mu[1] - C[1], vz = mu[2] - C[2];
        const float vlen = sqrtf(vx * vx + vy * vy + vz * vz);
        const float invlen = 1.f / fmaxf(vlen, 1e-8f);
        const float dir[3] = {vx * invlen, vy * invlen, vz * invlen};
        const float dd = gdir[0] * dir[0] + gdir[1] * dir[1] + gdir[2] * dir[2];
        const float g3[3] = {(gdir[0] - dir[0] * dd) * invlen, (gdir[1] - dir[1] * dd) * invlen,
                             (gdir[2] - dir[2] * dd) * invlen};
        dX += Rc[0] * g3[0] + Rc[1] * g3[1] + Rc[2] * g3[2];
        dYv += Rc[3] * g3[0] + Rc[4] * g3[1] + Rc[5] * g3[2];
        dZ += Rc[6] * g3[0] + Rc[7] * g3[1] + Rc[8] * g3[2];
    }
    gmean[(size_t)i * 3 + 0] += scale * (Rc[0] * dX + Rc[3] * dYv + Rc[6] * dZ);
    gmean[(size_t)i * 3 + 1] += scale * (Rc[1] * dX + Rc[4] * dYv + Rc[7] * dZ);
    gmean[(size_t)i * 3 + 2] += scale * (Rc[2] * dX + Rc[5] * dYv + Rc[8] * dZ);

    const float detK = A * Cc - B * B;
    if (!(detK > 1e-20f)) return;
    float G3[9];
    d_mm3_AtB(Rc, G, tmp);
    d_mm3(tmp, Rc, G3);
    float GM[9];
    d_mm3(G3, M, GM);
    for (int k = 0; k < 9; k++) GM[k] *= 2.f;
    for (int k = 0; k < 3; k++) {
        float ds = 0.f;
        for (int j = 0; j < 3; j++) ds += GM[3 * j + k] * R[3 * j + k];
        gls[(size_t)i * 3 + k] += scale * ds * s[k];
    }
    float dR[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) dR[3 * r + c] = GM[3 * r + c] * s[c];
    const float* pw = quat + (size_t)i * 4;
    float pn = sqrtf(pw[0] * pw[0] + pw[1] * pw[1] + pw[2] * pw[2] + pw[3] * pw[3]);
    if (pn < 1e-12f) pn = 1e-12f;
    const float w = pw[0] / pn, xq = pw[1] / pn, yq = pw[2] / pn, zq = pw[3] / pn;
    const float dRdw[9] = {0, -zq, yq, zq, 0, -xq, -yq, xq, 0};
    const float dRdx[9] = {0, yq, zq, yq, -2 * xq, -w, zq, w, -2 * xq};
    const float dRdy[9] = {-2 * yq, xq, w, xq, 0, zq, -w, zq, -2 * yq};
    const float dRdz[9] = {-2 * zq, -w, xq, w, -2 * zq, yq, xq, yq, 0};
    float dq[4] = {0, 0, 0, 0};
    for (int k = 0; k < 9; k++) {
        dq[0] += 2.f * dR[k] * dRdw[k];
        dq[1] += 2.f * dR[k] * dRdx[k];
        dq[2] += 2.f * dR[k] * dRdy[k];
        dq[3] += 2.f * dR[k] * dRdz[k];
    }
    const float q[4] = {w, xq, yq, zq};
    const float qdq = q[0] * dq[0] + q[1] * dq[1] + q[2] * dq[2] + q[3] * dq[3];
    for (int k = 0; k < 4; k++) gquat[(size_t)i * 4 + k] += scale * (dq[k] - q[k] * qdq) / pn;

}

// ---- densify stats (mirror train_core.cpp per-view stats loop) ---------------
__global__ void k_stats(int N, const float* dm2d, const float* dm2dabs, const unsigned char* hit, float pgs,
                        float* acc, float* accabs, int* den, unsigned char* ever) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if ((hit[i] & 1) == 0) return;
    const float gx = dm2d[(size_t)i * 2 + 0] * pgs, gy = dm2d[(size_t)i * 2 + 1] * pgs;
    const float ax = dm2dabs[(size_t)i * 2 + 0] * pgs, ay = dm2dabs[(size_t)i * 2 + 1] * pgs;
    acc[i] += sqrtf(gx * gx + gy * gy);
    accabs[i] += sqrtf(ax * ax + ay * ay);
    den[i] += 1;
    ever[i] = 1;
}

// ---- Adam (mirror optim.h::AdamVec::step_elem, per-element t) ----------------
__global__ void k_adam(int count, float* p, const float* g, float* m, float* v, int* t, float lr, float b1,
                       float b2, float eps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float gi = g[i];
    if (!isfinite(gi)) return;
    const int ti = ++t[i];
    m[i] = b1 * m[i] + (1.f - b1) * gi;
    v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
    const float bc1 = 1.f - powf(b1, (float)ti);
    const float bc2 = 1.f - powf(b2, (float)ti);
    p[i] -= lr * (m[i] / bc1) / (sqrtf(v[i] / bc2) + eps);
}
__global__ void k_clamp(int count, float* p, float hi) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && p[i] > hi) p[i] = hi;
}

// ---- session methods ---------------------------------------------------------
static inline int nblocks(int n) { return (n + 255) / 256; }

GpuUpstreamSession::GpuUpstreamSession(const UpstreamOpts& o) {
    p = new Impl();
    p->cap_hint = o.capacity > 0 ? o.capacity : 0;
}
GpuUpstreamSession::~GpuUpstreamSession() {
    p->free_all();
    delete p;
}

void GpuUpstreamSession::upload(const Gaussians& g, const UpstreamAdam& adam, const UpstreamDensifyStats& stats) {
    Impl& s = *p;
    if (!s.reserve_n(g.n, g.rest_count())) return;
    const size_t n = (size_t)g.n;
    if (n == 0) return;
    const size_t r = (size_t)g.rest_count();
    bool ok = tck(cudaMemcpy(s.mean, g.mean.data(), n * 3 * 4, cudaMemcpyHostToDevice), "up mean") &&
              tck(cudaMemcpy(s.lscale, g.log_scale.data(), n * 3 * 4, cudaMemcpyHostToDevice), "up lscale") &&
              tck(cudaMemcpy(s.quat, g.quat.data(), n * 4 * 4, cudaMemcpyHostToDevice), "up quat") &&
              tck(cudaMemcpy(s.opac, g.opacity_logit.data(), n * 4, cudaMemcpyHostToDevice), "up opac") &&
              tck(cudaMemcpy(s.fdc, g.f_dc.data(), n * 3 * 4, cudaMemcpyHostToDevice), "up fdc");
    if (r > 0) ok = ok && tck(cudaMemcpy(s.frest, g.f_rest.data(), n * r * 4, cudaMemcpyHostToDevice), "up frest");
    const std::vector<float>* pv[6] = {&g.mean, &g.log_scale, &g.quat, &g.opacity_logit, &g.f_dc, &g.f_rest};
    for (int k = 0; k < 6 && ok; k++) {
        const size_t cnt = pv[k]->size();
        if (cnt == 0) {
            ok = tck(cudaMemset(s.am[k], 0, 4), "am0") && tck(cudaMemset(s.av[k], 0, 4), "av0") &&
                 tck(cudaMemset(s.at[k], 0, 4), "at0");
            continue;
        }
        ok = tck(cudaMemcpy(s.am[k], adam.slot[k].m.data(), cnt * 4, cudaMemcpyHostToDevice), "up am") &&
             tck(cudaMemcpy(s.av[k], adam.slot[k].v.data(), cnt * 4, cudaMemcpyHostToDevice), "up av") &&
             tck(cudaMemcpy(s.at[k], adam.slot[k].t.data(), cnt * 4, cudaMemcpyHostToDevice), "up at");
    }
    s.b1 = adam.slot[0].b1;
    s.b2 = adam.slot[0].b2;
    s.eps = adam.slot[0].eps;
    if (ok && (int)stats.accum.size() == g.n) {
        ok = tck(cudaMemcpy(s.sacc, stats.accum.data(), n * 4, cudaMemcpyHostToDevice), "up sacc") &&
             tck(cudaMemcpy(s.saccabs, stats.accum_abs.data(), n * 4, cudaMemcpyHostToDevice), "up saccabs") &&
             tck(cudaMemcpy(s.sden, stats.denom.data(), n * 4, cudaMemcpyHostToDevice), "up sden") &&
             tck(cudaMemcpy(s.sever, stats.ever_visible.data(), n, cudaMemcpyHostToDevice), "up sever");
    }
    (void)ok;
}

void GpuUpstreamSession::download_params(Gaussians& g) {
    Impl& s = *p;
    const size_t n = (size_t)g.n;
    if (n == 0 || n > (size_t)s.cap_n) return;
    const size_t r = (size_t)g.rest_count();
    // The host copies are only synced on demand (log / host fallbacks / export), so size them here.
    const size_t u = n > 0 ? n : 1;
    if (g.mean.size() != u * 3) g.mean.resize(u * 3);
    if (g.log_scale.size() != u * 3) g.log_scale.resize(u * 3);
    if (g.quat.size() != u * 4) g.quat.resize(u * 4);
    if (g.opacity_logit.size() != u) g.opacity_logit.resize(u);
    if (g.f_dc.size() != u * 3) g.f_dc.resize(u * 3);
    if (g.f_rest.size() != u * r) g.f_rest.resize(u * r);
    cudaMemcpy(g.mean.data(), s.mean, n * 3 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g.log_scale.data(), s.lscale, n * 3 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g.quat.data(), s.quat, n * 4 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g.opacity_logit.data(), s.opac, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g.f_dc.data(), s.fdc, n * 3 * 4, cudaMemcpyDeviceToHost);
    if (r > 0) cudaMemcpy(g.f_rest.data(), s.frest, n * r * 4, cudaMemcpyDeviceToHost);
}

void GpuUpstreamSession::download(Gaussians& g, UpstreamAdam& adam, UpstreamDensifyStats& stats) {
    Impl& s = *p;
    download_params(g);
    const size_t n = (size_t)g.n;
    if (n == 0) return;
    const std::vector<float>* pv[6] = {&g.mean, &g.log_scale, &g.quat, &g.opacity_logit, &g.f_dc, &g.f_rest};
    for (int k = 0; k < 6; k++) {
        const size_t cnt = pv[k]->size();
        if (cnt == 0) continue;
        adam.slot[k].m.resize(cnt);
        adam.slot[k].v.resize(cnt);
        adam.slot[k].t.resize(cnt);
        cudaMemcpy(adam.slot[k].m.data(), s.am[k], cnt * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(adam.slot[k].v.data(), s.av[k], cnt * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(adam.slot[k].t.data(), s.at[k], cnt * 4, cudaMemcpyDeviceToHost);
    }
    if ((int)stats.accum.size() == g.n) {
        cudaMemcpy(stats.accum.data(), s.sacc, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(stats.accum_abs.data(), s.saccabs, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(stats.denom.data(), s.sden, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(stats.ever_visible.data(), s.sever, n, cudaMemcpyDeviceToHost);
    }
}

bool GpuUpstreamSession::flush_losses(int k, double* out3) {
    Impl& s = *p;
    if (k <= 0 || !out3) return true;
    if (!s.reserve_dloss(k)) return false;
    return tck(cudaMemcpy(out3, s.dloss, sizeof(double) * (size_t)k * 3, cudaMemcpyDeviceToHost), "flush losses");
}

bool GpuUpstreamSession::flush_losses_async(int ring, int k) {
    Impl& s = *p;
    if (k <= 0) return true;
    if (k > 4) k = 4;
    if (!s.reserve_dloss(k)) return false;
    if (!s.lev_ready) {
        if (cudaHostAlloc((void**)&s.h_dloss, sizeof(double) * 3 * 8, cudaHostAllocDefault) != cudaSuccess) return false;
        for (int i = 0; i < 2; i++)
            if (cudaEventCreateWithFlags(&s.lev[i], cudaEventDisableTiming) != cudaSuccess) return false;
        s.lev_ready = 1;
    }
    const int r = ring ? 1 : 0;
    const size_t base = (size_t)r * 12;
    if (!tck(cudaMemcpyAsync(s.h_dloss + base, s.dloss + base, sizeof(double) * 3 * (size_t)k,
                             cudaMemcpyDeviceToHost, 0), "loss async")) return false;
    return tck(cudaEventRecord(s.lev[r], 0), "loss event");
}

bool GpuUpstreamSession::flush_losses_wait(int ring, int k, double* out3) {
    Impl& s = *p;
    if (k <= 0 || !out3) return true;
    if (k > 4) k = 4;
    if (!s.lev_ready) return false;
    const int r = ring ? 1 : 0;
    if (!tck(cudaEventSynchronize(s.lev[r]), "loss event wait")) return false;
    std::memcpy(out3, s.h_dloss + (size_t)r * 12, sizeof(double) * 3 * (size_t)k);
    return true;
}

bool GpuUpstreamSession::event_apply(const UpstreamOpts& o, const UpstreamPlan& pl, int iteration, Gaussians& g,
                                    UpstreamAdam& adam, UpstreamDensifyStats& stats, UpstreamFreqStats& freq,
                                    UpstreamEventResult* res, const char** err) {
    Impl& s = *p;
    const char* local = "";
    if (!err) err = &local;
    if (s.n <= 0 || s.n != g.n) {
        *err = "device and host gaussian counts differ";
        return false;
    }
    IgsEventDeviceState st;
    auto build_state = [&]() {
        IgsEventDeviceState e;
        e.n = s.n;
        e.rest = s.rest;
        e.cap = s.cap_n;
        e.mean = s.mean;
        e.lscale = s.lscale;
        e.quat = s.quat;
        e.opac = s.opac;
        e.fdc = s.fdc;
        e.frest = s.frest;
        const int stride[6] = {3, 3, 4, 1, 3, s.rest};
        for (int k = 0; k < 6; k++) {
            e.am[k] = s.am[k];
            e.av[k] = s.av[k];
            e.at[k] = s.at[k];
            e.stride[k] = stride[k];
        }
        e.sacc = s.sacc;
        e.saccabs = s.saccabs;
        e.sden = s.sden;
        e.sever = s.sever;
        e.nfreq = s.nfreq;
        e.f_vc = s.f_vc;
        e.f_eh = s.f_eh;
        e.f_el = s.f_el;
        e.f_sk = s.f_sk;
        e.f_ps = s.f_ps;
        e.f_ph = s.f_ph;
        e.f_plg = s.f_plg;
        return e;
    };
    st = build_state();
    if (std::getenv("IGS_EVENT_GPU_DEBUG")) {
        float hb[8] = {0}, hc[8] = {0};
        int hd[8] = {0};
        const int q = s.n < 8 ? s.n : 8;
        cudaMemcpy(hb, s.sacc, sizeof(float) * (size_t)q, cudaMemcpyDeviceToHost);
        cudaMemcpy(hc, s.saccabs, sizeof(float) * (size_t)q, cudaMemcpyDeviceToHost);
        cudaMemcpy(hd, s.sden, sizeof(int) * (size_t)q, cudaMemcpyDeviceToHost);
        std::fprintf(stderr,
                     "[evdbg] ptrs mean=%p am5=%p at5=%p sacc=%p sden=%p sever=%p fvc=%p fps=%p fplg=%p capf=%d\n",
                     (void*)s.mean, (void*)s.am[5], (void*)s.at[5], (void*)s.sacc, (void*)s.sden, (void*)s.sever,
                     (void*)s.f_vc, (void*)s.f_ps, (void*)s.f_plg, s.capf);
        std::fprintf(stderr, "[evdbg] dev  n=%d cap_n=%d rest=%d nfreq=%d:", s.n, s.cap_n, s.rest, s.nfreq);
        for (int i = 0; i < q; i++) std::fprintf(stderr, " (%g,%g,%d)", hb[i], hc[i], hd[i]);
        std::fprintf(stderr, "\n");
    }
    int need = 0;
    bool ev_ok = igs_event_cuda(&st, o, pl, iteration, res, err, &need);
    for (int attempt = 0; !ev_ok && need > 0 && attempt < 6; attempt++) {
        if (!s.grow_to(need)) {
            *err = "device row growth failed";
            return false;
        }
        st = build_state();
        need = 0;
        ev_ok = igs_event_cuda(&st, o, pl, iteration, res, err, &need);
    }
    if (!ev_ok) return false;

    s.n = st.n;
    s.nfreq = st.nfreq;

    // Device-authoritative path: the host copies stay unsynced until something actually needs them
    // (the log line, a host fallback pass, or export). Both bulk copies together are ~120 MB of PCIe
    // traffic per event, which used to cost more than the event kernels themselves.
    // IGS_EVENT_MIRROR=1 restores the eager copy for A/B parity checks.
    static const bool mirror = []() {
        const char* e = std::getenv("IGS_EVENT_MIRROR");
        return e && e[0] == '1';
    }();
    const int nn = st.n;
    g.n = nn;
    // view_step() bails out with NaN when the host parameter arrays are not exactly n-sized, so the
    // sizes have to follow the count even though the values are only pulled on demand.
    const size_t un = (size_t)(nn > 0 ? nn : 1);
    g.mean.resize(un * 3);
    g.log_scale.resize(un * 3);
    g.quat.resize(un * 4);
    g.opacity_logit.resize(un);
    g.f_dc.resize(un * 3);
    g.f_rest.resize(un * (size_t)g.rest_count());
    stats.resize(nn);
    freq.resize(nn);
    if (!mirror) {
        // parity probe: same synchronisation point as the eager mirror, without the bulk copies
        static const bool synconly = []() {
            const char* e = std::getenv("IGS_EVENT_SYNC");
            return e && e[0] == '1';
        }();
        if (synconly) cudaDeviceSynchronize();
    }
    if (mirror) {
        download(g, adam, stats);
        if (!freq_to_host(freq)) {
            *err = "frequency readback failed";
            return false;
        }
    }
    return true;
}

void GpuUpstreamSession::zero_total_grads() {
    Impl& s = *p;
    const size_t n = (size_t)s.n;
    if (n == 0) return;
    const size_t r = (size_t)(s.rest > 0 ? s.rest : 1);
    cudaMemset(s.gmean, 0, n * 3 * 4);
    cudaMemset(s.gls, 0, n * 3 * 4);
    cudaMemset(s.gquat, 0, n * 4 * 4);
    cudaMemset(s.gopac, 0, n * 4);
    cudaMemset(s.gdc, 0, n * 3 * 4);
    cudaMemset(s.grest, 0, n * r * 4);
}

void GpuUpstreamSession::adam_step(const float lr[6], float max_scale) {
    Impl& s = *p;
    const int n = s.n;
    if (n == 0) return;
    cudaGetLastError();  // clear any sticky error from earlier stages so the check below is attributable
    float* params[6] = {s.mean, s.lscale, s.quat, s.opac, s.fdc, s.frest};
    float* grads[6] = {s.gmean, s.gls, s.gquat, s.gopac, s.gdc, s.grest};
    const int stride[6] = {3, 3, 4, 1, 3, s.rest};
    prof_init_once();
    g_prof_adam.mark(0);
    for (int k = 0; k < 6; k++) {
        if (stride[k] != 0) {
            const int count = n * stride[k];
            k_adam<<<nblocks(count), 256>>>(count, params[k], grads[k], s.am[k], s.av[k], s.at[k], lr[k], s.b1,
                                            s.b2, s.eps);
        }
        g_prof_adam.mark(k + 1);  // empty stage when this slot is absent
    }
    if (max_scale > 0.f) {
        const float hi = std::log(max_scale);
        k_clamp<<<nblocks(n * 3), 256>>>(n * 3, s.lscale, hi);
    }
    tck(cudaGetLastError(), "adam launch");
    g_prof_adam.report();
}

double GpuUpstreamSession::view_step(const Gaussians& g_host, const Camera& cam, const float* gt, int deg,
                                     float lambda_dssim, float lambda_l2, float scale, bool collect_stats,
                                     float pixel_grad_scale, FreqViewData* freq_out, int loss_slot,
                                     int view_id) {
    Impl& s = *p;
    // raster block size: 352 blocks at 300^2 leaves every SM at ~34% warp occupancy,
    // so a smaller block multiplies the block count (one thread still == one pixel).
    static int raster_bt = -1;
    if (raster_bt < 0) {
        const char* e = std::getenv("IGS_RASTER_THREADS");
        raster_bt = e ? std::atoi(e) : 128;
        if (raster_bt != 64 && raster_bt != 128 && raster_bt != 256 && raster_bt != 512) raster_bt = 128;
    }
    const int rbt = raster_bt;
    static int hostprof = -1;
    if (hostprof < 0) {
        const char* e = std::getenv("IGS_HOSTPROF");
        hostprof = (e && e[0] == '1') ? 1 : 0;
    }
    static long hp_views = 0;
    auto hp_now = []() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double hp_t = hostprof ? hp_now() : 0.0;
    auto hp_mark = [&](const char* tag) {
        if (!hostprof) return;
        cudaStreamSynchronize(0);
        const double t = hp_now();
        if (hp_views >= 100 && hp_views < 108)
            std::fprintf(stderr, "[hp] v%ld %-10s %.3f ms\n", hp_views, tag, (t - hp_t) * 1e3);
        hp_t = t;
    };
    const int N = s.n;
    const int W = cam.width, H = cam.height;
    const int np = W * H;
    if (!s.reserve_view(W, H)) return NAN;
    if ((int)g_host.mean.size() != N * 3) return NAN;
    const float compact_mult = g_igs_compact_box_mult;
    double view_loss = 0.0;
    prof_init_once();
    // reference image: served from the device cache after the first visit of this view
    const float* gtdev = s.gt_fetch(view_id, W, H, gt);
    if (!gtdev) return NAN;
    hp_mark("gt_upload");
    g_prof.mark(kPProj);

    // 1. projection + SH
    if (N > 0)
        k_project<<<nblocks(N), 256>>>(N, s.rest, deg, cam, compact_mult, s.mean, s.lscale, s.quat, s.opac, s.fdc,
                                       s.frest, s.mx, s.my, s.cA, s.cB, s.cC, s.cov0, s.cov1, s.cov2, s.rad, s.op,
                                       s.r0, s.r1, s.r2, s.zz, s.valid);
    g_prof.mark(kPSort);
    // 2. depth sort (valid first, ascending z; stable)
    if (N > 0) {
        k_iota<<<nblocks(N), 256>>>(N, s.sval);
        k_sortkey<<<nblocks(N), 256>>>(N, s.valid, s.zz, s.skey);
        size_t tb = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, tb, s.skey, s.skey2, s.sval, s.sval2, N, 0, 64);
        if (!s.reserve_temp(s.sort_temp, s.sort_temp_cap, tb)) return NAN;
        cub::DeviceRadixSort::SortPairs(s.sort_temp, tb, s.skey, s.skey2, s.sval, s.sval2, N, 0, 64);
    }
    const int* order = s.sval2;
    hp_mark("proj+sort");
    static int bin_prof = -1;
    if (bin_prof < 0) { const char* e = getenv("IGS_BIN_PROF"); bin_prof = (e && e[0] == '1') ? 1 : 0; }
    static int bin_seen = 0;
    const bool bin_dbg = bin_prof && bin_seen >= 100 && bin_seen < 102;
    ++bin_seen;
    static cudaEvent_t be0 = nullptr, be1 = nullptr;
    bool bin_timing = false;
    if (bin_dbg && !be0) { cudaEventCreate(&be0); cudaEventCreate(&be1); }
    auto bin_t0 = [&]() {
        if (!bin_dbg) return;
        bin_timing = true;
        cudaEventRecord(be0);
    };
    auto bin_t1 = [&](const char* tag) {
        if (!bin_timing) return;
        bin_timing = false;
        cudaEventRecord(be1);
        cudaEventSynchronize(be1);
        float bin_ms = 0.f;
        cudaEventElapsedTime(&bin_ms, be0, be1);
        std::fprintf(stderr, "[bin] %-12s %.3f ms\n", tag, bin_ms);
    };
    g_prof.mark(kPTcount);
    // 3. tile binning (device counts -> exclusive scan -> fill -> radix by (tile, depth rank))
    const int tx_n = (W + 15) / 16, ty_n = (H + 15) / 16, ntiles = tx_n * ty_n;
    int total = 0;
    if (N > 0 && ntiles > 0) {
        cudaMemset(s.tcnt, 0, sizeof(int) * (size_t)ntiles);
        bin_t0();
        k_tcount<<<nblocks(N), 256>>>(N, tx_n, ty_n, s.mx, s.my, s.rad, s.valid, order, s.tcnt);
        bin_t1("tcount");
        g_prof.mark(kPScan);
        bin_t0();
        cudaMemset(s.toff, 0, sizeof(int));
        size_t sb = 0;
        // NOTE: must be InclusiveSum. With ExclusiveSum into toff+1 the last slot
        // (toff[ntiles]) only holds sum(cnt[0..ntiles-2]), so `total` under-counted the last
        // tile and k_tfill wrote past the pair buffers (illegal memory access on scenes whose
        // bottom-right tile is non-empty).
        cub::DeviceScan::InclusiveSum(nullptr, sb, s.tcnt, s.toff + 1, ntiles);
        if (!s.reserve_temp(s.scan_temp, s.scan_temp_cap, sb)) return NAN;
        cub::DeviceScan::InclusiveSum(s.scan_temp, sb, s.tcnt, s.toff + 1, ntiles);
        cudaMemcpy(&total, s.toff + ntiles, sizeof(int), cudaMemcpyDeviceToHost);
        bin_t1("scan+memcpy");
        if (std::getenv("IGS_TILE_STATS")) {
            static int shown = 0;
            if (shown++ < 3) {
                std::vector<int> hc((size_t)ntiles);
                cudaMemcpy(hc.data(), s.tcnt, sizeof(int) * (size_t)ntiles, cudaMemcpyDeviceToHost);
                int mx = 0;
                long long sum = 0;
                for (int v : hc) { mx = v > mx ? v : mx; sum += v; }
                std::fprintf(stderr, "[tiles] ntiles=%d pairs=%d mean=%.1f max=%d\n", ntiles, total,
                             (double)sum / ntiles, mx);
            }
        }
        g_prof.mark(kPFill);
        if (total > 0) {
            if (!s.reserve_pairs(total)) return NAN;
            static int band_shift = -2;
            if (band_shift == -2) {
                const char* e = getenv("IGS_TILE_BAND");
                band_shift = e ? atoi(e) : 10;  // band = 2^shift depth ranks; 0 disables (old scatter+sort)
                if (band_shift < 0) band_shift = 0;
            }
            if (band_shift > 0) {
                const int nbands = (N >> band_shift) + 1;
                if (!s.reserve_bands((int)((size_t)ntiles * nbands))) return NAN;
                bin_t0();
                cudaMemset(s.bcnt, 0, sizeof(int) * (size_t)ntiles * nbands);
                k_bcount<<<nblocks(N), 256>>>(N, tx_n, ty_n, s.mx, s.my, s.rad, s.valid, order, band_shift, nbands,
                                              s.bcnt);
                bin_t1("memset+bcount");
                bin_t0();
                k_bscan<<<ntiles, 256>>>(ntiles, nbands, s.bcnt, s.bcnt, s.tcnt);
                bin_t1("bscan");
                // toff/total from the tcount+scan above stay valid: the band totals are the same sums,
                // so no second scan and no host round-trip (the per-view D2H sync is not free).
                const size_t nbo = (size_t)ntiles * (size_t)nbands;
                bin_t0();
                k_badd<<<(int)((nbo + 255) / 256), 256>>>(ntiles, nbands, s.toff, s.bcnt);
                cudaMemset(s.bcur, 0, sizeof(int) * nbo);
                bin_t1("badd+memset");
                bin_t0();
                k_bfill<<<nblocks(N), 256>>>(N, tx_n, ty_n, s.mx, s.my, s.rad, s.valid, order, band_shift, nbands,
                                             s.bcnt, s.bcur, s.pval2);
                bin_t1("bfill");
            } else {
                cudaMemset(s.tcur, 0, sizeof(int) * (size_t)ntiles);
                k_tfill<<<nblocks(N), 256>>>(N, tx_n, ty_n, s.mx, s.my, s.rad, s.valid, order, s.toff, s.tcur,
                                             s.pkey, s.pval);
                size_t tb = 0;
                cub::DeviceRadixSort::SortPairs(nullptr, tb, s.pkey, s.pkey2, s.pval, s.pval2, total, 0, 64);
                if (!s.reserve_temp(s.tile_temp, s.tile_temp_cap, tb)) return NAN;
                cub::DeviceRadixSort::SortPairs(s.tile_temp, tb, s.pkey, s.pkey2, s.pval, s.pval2, total, 0, 64);
            }
        }
    }
    hp_mark("tilebin");
    g_prof.mark(kPFwd);
    // 4. tiled forward
    if (total > 0) {
        // one block per 16x16 tile (whole block reads the same gaussian list -> broadcast loads);
        // IGS_FWD_LINEAR=1 falls back to the old linear-pixel launch for A/B
        static int fwd_blk = -1;
        if (fwd_blk < 0) {
            const char* e = std::getenv("IGS_FWD_LINEAR");
            fwd_blk = (e && *e == '1') ? 0 : 1;
        }
        if (igs_rec_enabled()) {
            igs_rec_pack_launch(total, s.pval2, s.mx, s.my, s.cA, s.cB, s.cC, s.rad, s.op, s.r0, s.r1, s.r2,
                                s.rec);
            igs_rec_fwd_launch(W, H, tx_n, s.toff, s.rec, s.out, s.tfin, s.stopp);
            if (std::getenv("IGS_REC_STATS")) {
                static int shown2 = 0;
                if (shown2++ < 2) {
                    std::vector<int> hs((size_t)np);
                    cudaMemcpy(hs.data(), s.stopp, sizeof(int) * (size_t)np, cudaMemcpyDeviceToHost);
                    std::vector<int> tmax((size_t)tx_n * (size_t)ty_n, 0);
                    long long sum = 0;
                    int mx = 0;
                    for (int yy = 0; yy < H; yy++)
                        for (int xx = 0; xx < W; xx++) {
                            const int v = hs[(size_t)yy * W + xx];
                            sum += v;
                            mx = v > mx ? v : mx;
                            int& tm = tmax[(size_t)(yy >> 4) * tx_n + (xx >> 4)];
                            tm = v > tm ? v : tm;
                        }
                    long long tsum = 0;
                    int tm2 = 0;
                    for (int v : tmax) { tsum += v; tm2 = v > tm2 ? v : tm2; }
                    std::fprintf(stderr, "[stop] px mean=%.1f max=%d | tile-max mean=%.1f max=%d n=%zu\n",
                                 (double)sum / np, mx, (double)tsum / tmax.size(), tm2, tmax.size());
                }
            }
        } else if (fwd_blk && igs_fwd_aux())
            raster_kernel_tile_forward_blk_aux<<<dim3((unsigned)tx_n, (unsigned)((H + 15) / 16)), 256>>>(
                W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB, s.cC, s.rad, s.op, s.r0, s.r1, s.r2, 0, s.out,
                s.tbndf, s.stpf, s.hff, IGS_AUX_CAP);
        else if (fwd_blk)
            raster_kernel_tile_forward_blk<<<dim3((unsigned)tx_n, (unsigned)((H + 15) / 16)), 256>>>(W, H, tx_n, s.toff, s.pval2, s.mx, s.my,
                                                                          s.cA, s.cB, s.cC, s.rad, s.op, s.r0, s.r1,
                                                                          s.r2, 0, s.out);
        else
            raster_kernel_tile_forward<<<(np + rbt - 1) / rbt, rbt>>>(W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB,
                                                             s.cC, s.rad, s.op, s.r0, s.r1, s.r2, 0, s.out);
    } else {
        cudaMemset(s.out, 0, sizeof(float) * (size_t)np * 3);
        if (igs_rec_enabled()) {  // no pair list: the backward epilogue must see stop == 0
            cudaMemset(s.tfin, 0, sizeof(float) * (size_t)np);
            cudaMemset(s.stopp, 0, sizeof(int) * (size_t)np);
        }
    }
    hp_mark("forward");
    g_prof.mark(kPLoss);
    // 5. upstream loss + image gradient
    // fused single-kernel loss: reads (out, gt), writes dout, returns the loss value
    {
        // launch only: the fp64 sums stay on the device and are copied into this view slot with an
        // async D2D copy, so the host stops waiting for the forward before launching the backward.
        const bool lg = std::getenv("IGS_LOSS_LEGACY") != nullptr;
        if (!upstream_loss_cuda_launch(s.out, gtdev, W, H, lambda_dssim, lambda_l2, s.dout, lg)) return NAN;
        if (!s.reserve_dloss(loss_slot + 1)) return NAN;
        cudaMemcpyAsync(s.dloss + (size_t)loss_slot * 3, upstream_loss_cuda_sums(), sizeof(double) * 3,
                        cudaMemcpyDeviceToDevice, 0);
        g_prof.mark(kPBwd);
        view_loss = 0.0;  // real value is produced by flush_losses() at the end of the batch
    }
    // 6. tiled backward
    if (N > 0) {
        cudaMemset(s.dcol, 0, sizeof(float) * (size_t)N * 3);
        cudaMemset(s.dop, 0, sizeof(float) * (size_t)N);
        cudaMemset(s.dm2d, 0, sizeof(float) * (size_t)N * 2);
        cudaMemset(s.dconic, 0, sizeof(float) * (size_t)N * 3);
        cudaMemset(s.dm2dabs, 0, sizeof(float) * (size_t)N * 2);
        cudaMemset(s.hit, 0, (size_t)N);
    }
    if (total > 0) {
        // Default = reference per-pixel backward. The SMEM-reduction variant
        // (src/raster_bwd_smem.cuh) is opt-in: it won +30% on an idle GPU at 1080p but lost at
        // 4K and under contention, see docs/perf-study-*.md.
        static int bwd_mode = -1;  // 0 = chunk-parallel (fast), 1 = reference, 2 = SMEM reduction
        if (bwd_mode < 0) {
            const char* ch = std::getenv("IGS_BWD_CHUNK");
            const char* sm = std::getenv("IGS_BWD_SMEM");
            bwd_mode = (ch && *ch == '0') ? 1 : ((sm && *sm == '1') ? 2 : 0);
        }
        if (igs_rec_enabled())
            igs_rec_bwd_launch(W, H, tx_n, s.toff, s.pval2, s.rec, s.dout, s.tfin, s.stopp, s.mx, s.my, s.cA,
                               s.cB, s.cC, s.rad, s.op, s.r0, s.r1, s.r2, s.dcol, s.dop, s.dm2d, s.dconic, s.dm2dabs,
                               s.hit);
        else if (bwd_mode == 1)
            raster_kernel_tile_backward<<<(np + rbt - 1) / rbt, rbt>>>(W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB,
                                                              s.cC, s.rad, s.op, s.r0, s.r1, s.r2, 0, s.dout,
                                                              s.dcol, s.dop, s.dm2d, s.dconic, s.dm2dabs, s.hit);
        else if (bwd_mode == 2)
            igs_tile_backward_smem_launch(W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB, s.cC, s.rad, s.op,
                                          s.r0, s.r1, s.r2, 0, s.dout, s.dcol, s.dop, s.dm2d, s.dconic, s.dm2dabs,
                                          s.hit);
        else if (igs_fwd_aux())
            if (getenv("IGS_STP_DUMP")) {
                static int n_dump = 0;
                if (n_dump++ < 1) {
                    const int n_toff = (int)((size_t)((W + 15) / 16) * ((H + 15) / 16) + 1);
                    std::vector<int> hst((size_t)np), hoff((size_t)n_toff);
                    cudaMemcpy(hst.data(), s.stpf, sizeof(int) * (size_t)np, cudaMemcpyDeviceToHost);
                    cudaMemcpy(hoff.data(), s.toff, sizeof(int) * (size_t)n_toff, cudaMemcpyDeviceToHost);
                    FILE* f = fopen("/root/stpf_dump.bin", "wb");
                    if (f) {
                        int hdr[6] = {np, W, H, n_toff, IGS_AUX_CAP, 0};
                        fwrite(hdr, sizeof(int), 6, f);
                        fwrite(hst.data(), sizeof(int), (size_t)np, f);
                        fwrite(hoff.data(), sizeof(int), (size_t)n_toff, f);
                        fclose(f);
                        std::printf("[dump] stpf %d px, %d tiles -> /root/stpf_dump.bin\n", np, n_toff - 1);
                    }
                }
                igs_tile_backward_chunk_launch_aux(W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB, s.cC, s.rad,
                                                   s.op, s.r0, s.r1, s.r2, 0, s.dout, s.dcol, s.dop, s.dm2d, s.dconic,
                                                   s.dm2dabs, s.hit, s.tbndf, s.stpf, s.hff);
            } else
                igs_tile_backward_chunk_launch_aux(W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB, s.cC, s.rad,
                                                   s.op, s.r0, s.r1, s.r2, 0, s.dout, s.dcol, s.dop, s.dm2d, s.dconic,
                                                   s.dm2dabs, s.hit, s.tbndf, s.stpf, s.hff);
        else
            igs_tile_backward_chunk_launch(W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB, s.cC, s.rad, s.op,
                                           s.r0, s.r1, s.r2, 0, s.dout, s.dcol, s.dop, s.dm2d, s.dconic, s.dm2dabs,
                                           s.hit);
    }
    hp_mark("backward");
    g_prof.mark(kPChain);
    // 7. chain rule -> scaled accumulation into the total parameter grads
    static int g_stats_sep = -1;
    if (g_stats_sep < 0) { const char* e = getenv("IGS_STATS_SEPARATE"); g_stats_sep = (e && e[0] == 49) ? 1 : 0; }
    if (N > 0)
        k_chain<<<nblocks(N), 256>>>(N, s.rest, deg, cam, scale, s.mean, s.lscale, s.quat, s.opac, s.frest, s.mx,
                                     s.my, s.cA, s.cB, s.cC, s.op, s.valid, s.dcol, s.dop, s.dm2d, s.dconic,
                                     s.hit, s.dm2dabs, s.sacc, s.saccabs, s.sden, s.sever,
                                     (g_stats_sep || !collect_stats) ? 0.f : pixel_grad_scale, s.gmean,
                                     s.gls, s.gquat, s.gopac, s.gdc, s.grest);
    g_prof.mark(kPStats);
    // 8. densify stats
    if (collect_stats && N > 0 && g_stats_sep)
        k_stats<<<nblocks(N), 256>>>(N, s.dm2d, s.dm2dabs, s.hit, pixel_grad_scale, s.sacc, s.saccabs, s.sden,
                                     s.sever);
    if (!tck(cudaGetLastError(), "view_step kernels")) return NAN;
    hp_mark("chain+stats");
    if (hostprof) hp_views++;
    // 9. optional download of the pre-Adam per-view state for the host frequency pass
    if (freq_out && N > 0) {
        FreqViewData& fv = *freq_out;
        fv.W = W;
        fv.H = H;
        fv.gpu_slot = -1;
        static int g_freq_gpu = -1;
        if (g_freq_gpu < 0) {
            const char* gf = std::getenv("IGS_FREQ_GPU");
            g_freq_gpu = (gf && gf[0] == '0') ? 0 : 1;  // default on; IGS_FREQ_GPU=0 restores the host pass
        }
        if (g_freq_gpu && np > 0 && s.dout) {
            // v0.6.2: keep only dL/dpixel on the device. Everything else the frequency pass needs is
            // already device-resident: the projection buffers hold this view's pre-Adam values and the
            // parameters are post-Adam by the time freq_stats() runs.
            const int slot = s.fslot_cursor++ % Impl::kMaxFreqSlots;
            if (!s.reserve_freq_slot(slot, N, W, H)) return NAN;
            Impl::FreqSlot& fq = s.fslot[slot];
            auto d2d = [&](auto* dst, const auto* src, size_t cnt) {
                return tck(cudaMemcpyAsync((void*)dst, (const void*)src, sizeof(*dst) * cnt,
                                           cudaMemcpyDeviceToDevice, 0), "freq d2d");
            };
            // The shared projection buffers are overwritten by the next view of this batch, so each
            // frequency view keeps its own pre-Adam record. D2D only -- nothing leaves the device.
            const bool okc = d2d(fq.mx, s.mx, (size_t)N) && d2d(fq.my, s.my, (size_t)N) &&
                             d2d(fq.zz, s.zz, (size_t)N) && d2d(fq.c0, s.cov0, (size_t)N) &&
                             d2d(fq.c1, s.cov1, (size_t)N) && d2d(fq.c2, s.cov2, (size_t)N) &&
                             d2d(fq.dm2d, s.dm2d, (size_t)N * 2) && d2d(fq.valid, s.valid, (size_t)N) &&
                             d2d(fq.hit, s.hit, (size_t)N) && d2d(fq.dout, s.dout, (size_t)np * 3);
            if (!okc) return NAN;
            fv.gpu_slot = slot;
        } else {
        fv.proj.assign((size_t)N, ProjGauss());
        fv.m2d.assign((size_t)N * 2, 0.f);
        fv.hit.assign((size_t)N, 0);
        fv.d_out.assign((size_t)np * 3, 0.f);
        std::vector<float> tmp((size_t)N);
        std::vector<int> vld((size_t)N);
        auto pull = [&](float* d, float* h) {
            cudaMemcpy(h, d, sizeof(float) * (size_t)N, cudaMemcpyDeviceToHost);
        };
        pull(s.mx, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].mx = tmp[i];
        pull(s.my, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].my = tmp[i];
        pull(s.zz, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].z = tmp[i];
        pull(s.cA, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].conic[0] = tmp[i];
        pull(s.cB, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].conic[1] = tmp[i];
        pull(s.cC, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].conic[2] = tmp[i];
        pull(s.cov0, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].cov[0] = tmp[i];
        pull(s.cov1, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].cov[1] = tmp[i];
        pull(s.cov2, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].cov[2] = tmp[i];
        pull(s.rad, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].radius = tmp[i];
        pull(s.op, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].opacity = tmp[i];
        pull(s.r0, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].color[0] = tmp[i];
        pull(s.r1, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].color[1] = tmp[i];
        pull(s.r2, tmp.data());
        for (int i = 0; i < N; i++) fv.proj[i].color[2] = tmp[i];
        cudaMemcpy(vld.data(), s.valid, sizeof(int) * (size_t)N, cudaMemcpyDeviceToHost);
        for (int i = 0; i < N; i++) fv.proj[i].valid = vld[i];
        cudaMemcpy(fv.m2d.data(), s.dm2d, sizeof(float) * (size_t)N * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(fv.hit.data(), s.hit, (size_t)N, cudaMemcpyDeviceToHost);
        cudaMemcpy(fv.d_out.data(), s.dout, sizeof(float) * (size_t)np * 3, cudaMemcpyDeviceToHost);
        }
    }
    // NOTE: no cudaDeviceSynchronize here. The per-view kernels stay queued and the batch is joined
    // once by flush_losses() plus the caller's event points. Removing it is what keeps the device fed
    // across views instead of draining the queue 1200 times per run.
    g_prof.report();
    if (std::getenv("IGS_GPU_DEBUG") && N > 0) {
        std::vector<int> vld((size_t)N);
        cudaMemcpy(vld.data(), s.valid, sizeof(int) * (size_t)N, cudaMemcpyDeviceToHost);
        int gv = 0;
        for (int i = 0; i < N; i++) gv += vld[i] ? 1 : 0;
        Projection pj;
        build_proj(g_host, cam, pj);
        int cv = 0;
        for (int i = 0; i < N; i++) cv += pj.proj[i].valid ? 1 : 0;
        std::vector<float> ho((size_t)np * 3);
        cudaMemcpy(ho.data(), s.out, sizeof(float) * (size_t)np * 3, cudaMemcpyDeviceToHost);
        LossConfig lc;
        lc.mode = 1;
        lc.upstream_dssim = lambda_dssim;
        lc.l2_weight = lambda_l2;
        const double hl = compute_loss(ho.data(), gt, W, H, lc, nullptr);
        double imgsum = 0;
        for (float v : ho) imgsum += v;
        int firstdiff = -1;
        for (int i = 0; i < N && firstdiff < 0; i++) {
            if (pj.proj[i].valid != vld[i]) firstdiff = i;
        }
        std::fprintf(stderr, "[gpudbg] valid gpu=%d cpu=%d tiles_total=%d imgsum=%.3f loss_gpu=%.6f loss_cpu=%.6f first_valid_diff=%d\n",
                     gv, cv, total, imgsum, view_loss, hl, firstdiff);
        if (firstdiff >= 0) {
            const int i = firstdiff;
            std::fprintf(stderr, "[gpudbg] i=%d cpu(valid=%d mx=%.3f my=%.3f z=%.3f rad=%.1f) gpu(valid=%d)\n", i,
                         pj.proj[i].valid, pj.proj[i].mx, pj.proj[i].my, pj.proj[i].z, pj.proj[i].radius, vld[i]);
            float hmx, hmy, hz;
            cudaMemcpy(&hmx, s.mx + i, 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(&hmy, s.my + i, 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(&hz, s.zz + i, 4, cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "[gpudbg] gpu mx=%.3f my=%.3f z=%.3f\n", hmx, hmy, hz);
        }
        // tile grid comparison against the host counting sort
        TileGrid tg;
        build_tile_grid(pj, W, H, tg);
        std::vector<int> horder((size_t)N), hoff((size_t)ntiles + 1), hgid((size_t)(total > 0 ? total : 1));
        cudaMemcpy(horder.data(), s.sval2, sizeof(int) * (size_t)N, cudaMemcpyDeviceToHost);
        cudaMemcpy(hoff.data(), s.toff, sizeof(int) * (size_t)(ntiles + 1), cudaMemcpyDeviceToHost);
        if (total > 0) cudaMemcpy(hgid.data(), s.pval2, sizeof(int) * (size_t)total, cudaMemcpyDeviceToHost);
        int od = -1, fd = -1, gd = -1;
        for (int i = 0; i < N && od < 0; i++)
            if (horder[i] != pj.order[i]) od = i;
        for (int t = 0; t <= ntiles && fd < 0; t++)
            if (hoff[t] != tg.offsets[t]) fd = t;
        const int ng = (int)tg.gid.size();
        for (int i = 0; i < std::min(ng, total) && gd < 0; i++)
            if (hgid[i] != tg.gid[i]) gd = i;
        std::fprintf(stderr, "[gpudbg] tiles gpu=%d cpu=%d order_diff=%d off_diff=%d gid_diff=%d\n", total, ng, od,
                     fd, gd);
        if (od >= 0)
            std::fprintf(stderr, "[gpudbg] order[%d] gpu=%d cpu=%d (zgpu? valid gpu=%d cpu=%d)\n", od, horder[od],
                         pj.order[od], vld[horder[od]], pj.proj[pj.order[od]].valid);
        if (fd >= 0) std::fprintf(stderr, "[gpudbg] off[%d] gpu=%d cpu=%d\n", fd, hoff[fd], tg.offsets[fd]);
        if (gd >= 0) std::fprintf(stderr, "[gpudbg] gid[%d] gpu=%d cpu=%d\n", gd, hgid[gd], tg.gid[gd]);
    }
    return view_loss;
}

// ---------------------------------------------------------------------------
// v0.6.2: device-side frequency / probe statistics (upstream UpdateFreqStatsCUDA)
// ---------------------------------------------------------------------------
bool GpuUpstreamSession::freq_device_mode() const { return p->nfreq > 0; }

bool GpuUpstreamSession::freq_stats(int slot, int ci, const Camera& cam, const StructureTensorMap& st,
                                    const UpstreamOpts& o, bool probes, uint32_t seed0, uint32_t seed1,
                                    const char** err) {
    Impl& s = *p;
    const int n = s.n;
    if (n <= 0 || !st.ok()) return true;
    if (slot < 0) return true;
    Impl::FreqSlot& fq = s.fslot[slot % Impl::kMaxFreqSlots];
    if (!fq.dout) return true;
    if (fq.n != n) return true;  // slot was filled for a different gaussian count (should not happen)
    if (!s.reserve_freq(n)) {
        if (err) *err = "freq reserve";
        return false;
    }

    // structure-tensor map: one upload per camera, re-uploaded only when the map changes
    if (ci < 0) ci = 0;
    if ((int)s.st_d.size() <= ci) {
        s.st_d.resize((size_t)ci + 1, nullptr);
        s.st_dW.resize((size_t)ci + 1, 0);
        s.st_dH.resize((size_t)ci + 1, 0);
    }
    if (!s.st_d[ci] || s.st_dW[ci] != st.W || s.st_dH[ci] != st.H) {
        if (s.st_d[ci]) cudaFree(s.st_d[ci]);
        s.st_d[ci] = nullptr;
        if (!tck(cudaMalloc((void**)&s.st_d[ci], sizeof(float) * st.f.size()), "freq st malloc")) return false;
        if (!tck(cudaMemcpy(s.st_d[ci], st.f.data(), sizeof(float) * st.f.size(), cudaMemcpyHostToDevice),
                  "freq st upload")) {
            cudaFree(s.st_d[ci]);
            s.st_d[ci] = nullptr;
            return false;
        }
        s.st_dW[ci] = st.W;
        s.st_dH[ci] = st.H;
    }

    FreqStatsDevArgs a;
    a.n = n;
    a.W = fq.W;
    a.H = fq.H;
    a.stW = st.W;
    a.stH = st.H;
    a.probes = probes ? 1 : 0;
    a.mx = fq.mx;
    a.my = fq.my;
    a.zz = fq.zz;
    a.cov0 = fq.c0;
    a.cov1 = fq.c1;
    a.cov2 = fq.c2;
    a.valid = fq.valid;
    a.hit = fq.hit;
    a.dm2d = fq.dm2d;
    a.dout = fq.dout;
    a.opac = s.opac;
    a.quat = s.quat;
    a.lscale = s.lscale;
    a.stf = s.st_d[ci];
    for (int i = 0; i < 9; i++) a.Rv[i] = cam.R[i];

    // upstream freqCameraTerms(): intrinsics come from the full-res camera + the structure-tensor size
    const float tan_fovx = (float)cam.width / (2.f * cam.fx);
    const float tan_fovy = (float)cam.height / (2.f * cam.fy);
    a.t.cx = ((float)st.W - 1.f) * 0.5f;
    a.t.cy = ((float)st.H - 1.f) * 0.5f;
    a.t.limx = 1.3f * tan_fovx;
    a.t.limy = 1.3f * tan_fovy;
    a.t.fx = (float)st.W / (2.f * tan_fovx);
    a.t.fy = (float)st.H / (2.f * tan_fovy);
    a.t.inv_fx = 1.f / a.t.fx;
    a.t.inv_fy = 1.f / a.t.fy;
    a.t.grad_scale = pixel_grad_scale_for(st.W, st.H);
    a.pgs_view = pixel_gradient_scale(fq.W * fq.H);
    const float freq_grad_threshold = 0.1f * o.structure_grad_threshold;
    a.grad_thr2 = freq_grad_threshold * freq_grad_threshold;
    a.eta_hi = o.eta_high_threshold;
    a.eta_lo = o.eta_low_threshold;
    a.probe_radius = o.probe_radius;
    a.freq_opacity_threshold = o.freq_opacity_threshold;
    a.seed0 = seed0;
    a.seed1 = seed1;

    a.view_count = s.f_vc;
    a.eta_high = s.f_eh;
    a.eta_low = s.f_el;
    a.split_k = s.f_sk;
    a.probe_seen = s.f_ps;
    a.probe_high = s.f_ph;
    a.probe_lossgrad = s.f_plg;
    return freq_stats_view_cuda(a, err);
}

bool GpuUpstreamSession::freq_to_host(UpstreamFreqStats& fs) {
    Impl& s = *p;
    if (s.nfreq <= 0) return true;
    const int n = s.nfreq;
    if ((int)fs.view_count.size() != n) fs.resize(n);
    bool ok = true;
    ok = ok && tck(cudaMemcpy(fs.view_count.data(), s.f_vc, sizeof(unsigned short) * (size_t)n,
                              cudaMemcpyDeviceToHost), "freq d2h vc");
    ok = ok && tck(cudaMemcpy(fs.eta_high.data(), s.f_eh, sizeof(unsigned short) * (size_t)n,
                              cudaMemcpyDeviceToHost), "freq d2h eh");
    ok = ok && tck(cudaMemcpy(fs.eta_low.data(), s.f_el, sizeof(unsigned short) * (size_t)n,
                              cudaMemcpyDeviceToHost), "freq d2h el");
    ok = ok && tck(cudaMemcpy(fs.split_k.data(), s.f_sk, sizeof(unsigned short) * (size_t)n * 3,
                              cudaMemcpyDeviceToHost), "freq d2h sk");
    ok = ok && tck(cudaMemcpy(fs.probe_seen.data(), s.f_ps, sizeof(unsigned short) * (size_t)n * 27,
                              cudaMemcpyDeviceToHost), "freq d2h ps");
    ok = ok && tck(cudaMemcpy(fs.probe_high.data(), s.f_ph, sizeof(unsigned short) * (size_t)n * 27,
                              cudaMemcpyDeviceToHost), "freq d2h ph");
    ok = ok && tck(cudaMemcpy(fs.probe_lossgrad.data(), s.f_plg, sizeof(float) * (size_t)n * 27,
                              cudaMemcpyDeviceToHost), "freq d2h plg");
    return ok;
}

#endif  // IGS_WITH_CUDA