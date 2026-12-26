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
#include <cstdlib>
#include <cstring>
#include <vector>

#include "loss.h"
#include "raster_kernel.cuh"  // tiled pixel forward / backward (shared with raster_cuda.cu)

static bool tck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "[train_cuda] %s: %s\n", what, cudaGetErrorString(e));
    return false;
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
struct GpuUpstreamSession::Impl {
    int n = 0, rest = 0, cap_n = 0;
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
    // loss planar scratch
    float *lx = nullptr, *ly = nullptr, *lmx = nullptr, *lmy = nullptr, *lex2 = nullptr, *ley2 = nullptr,
          *lexy = nullptr, *ltmp = nullptr, *ldmux = nullptr, *ldex2 = nullptr, *ldexy = nullptr, *la1 = nullptr,
          *la2 = nullptr;
    double* sums = nullptr;  // l1_sum, l2_sum, ssim_sum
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
    bool reserve_n(int nn, int rr) {
        if (nn <= cap_n && rr == rest && mean) return true;
        rel(mean); rel(lscale); rel(quat); rel(opac); rel(fdc); rel(frest);
        for (int s = 0; s < 6; s++) { rel(am[s]); rel(av[s]); rel(at[s]); }
        rel(sacc); rel(saccabs); rel(sden); rel(sever);
        rel(mx); rel(my); rel(cA); rel(cB); rel(cC); rel(cov0); rel(cov1); rel(cov2);
        rel(rad); rel(op); rel(r0); rel(r1); rel(r2); rel(zz); rel(valid);
        rel(skey); rel(skey2); rel(sval); rel(sval2);
        rel(dcol); rel(dop); rel(dm2d); rel(dconic); rel(dm2dabs); rel(hit);
        rel(gmean); rel(gls); rel(gquat); rel(gopac); rel(gdc); rel(grest);
        const size_t n = (size_t)(nn > 0 ? nn : 1);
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
        if (ok) { this->n = nn; rest = rr; cap_n = nn; }
        return ok;
    }
    bool reserve_view(int W, int H) {
        const size_t np = (size_t)W * H;
        const int ntiles = ((W + 15) / 16) * ((H + 15) / 16);
        bool ok = true;
        if (np > (size_t)pix_cap || !out) {
            rel(out); rel(dout); rel(gt);
            rel(lx); rel(ly); rel(lmx); rel(lmy); rel(lex2); rel(ley2); rel(lexy); rel(ltmp);
            rel(ldmux); rel(ldex2); rel(ldexy); rel(la1); rel(la2); rel(sums);
            ok = alloc(out, np * 3) && alloc(dout, np * 3) && alloc(gt, np * 3);
            ok = ok && alloc(lx, np) && alloc(ly, np) && alloc(lmx, np) && alloc(lmy, np) && alloc(lex2, np) &&
                 alloc(ley2, np) && alloc(lexy, np) && alloc(ltmp, np) && alloc(ldmux, np) && alloc(ldex2, np) &&
                 alloc(ldexy, np) && alloc(la1, np) && alloc(la2, np) && alloc(sums, 3);
            if (ok) pix_cap = (int)np;
        }
        if (ntiles > tiles_cap || !tcnt) {
            rel(tcnt); rel(tcur); rel(toff);
            ok = ok && alloc(tcnt, ntiles) && alloc(tcur, ntiles) && alloc(toff, ntiles + 1);
            if (ok) tiles_cap = ntiles;
        }
        return ok;
    }
    bool reserve_pairs(int total) {
        if (total <= pairs_cap && pkey) return true;
        rel(pkey); rel(pkey2); rel(pval); rel(pval2);
        const size_t t = (size_t)(total > 0 ? total : 1);
        const bool ok = alloc(pkey, t) && alloc(pkey2, t) && alloc(pval, t) && alloc(pval2, t);
        if (ok) pairs_cap = total;
        return ok;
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
        rel(out); rel(dout); rel(gt);
        rel(lx); rel(ly); rel(lmx); rel(lmy); rel(lex2); rel(ley2); rel(lexy); rel(ltmp);
        rel(ldmux); rel(ldex2); rel(ldexy); rel(la1); rel(la2); rel(sums);
        rel(dcol); rel(dop); rel(dm2d); rel(dconic); rel(dm2dabs); rel(hit);
        rel(gmean); rel(gls); rel(gquat); rel(gopac); rel(gdc); rel(grest);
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

// ---- upstream loss kernels (mirror loss.cpp::upstream_loss) ------------------
static constexpr float kUpW0 = 0.307801329123f;
static constexpr float kUpW1 = 0.384397341753f;

__global__ void k_extract(int np, int c, const float* img, const float* gt, float* x, float* y) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= np) return;
    x[p] = img[(size_t)p * 3 + c];
    y[p] = gt[(size_t)p * 3 + c];
}
__global__ void k_prod(int np, const float* a, const float* b, float* o) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < np) o[p] = a[p] * b[p];
}
__global__ void k_conv3h(int W, int H, const float* in, float* out) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= W * H) return;
    const int x = p % W;
    float a = kUpW1 * in[p];
    if (x > 0) a += kUpW0 * in[p - 1];
    if (x + 1 < W) a += kUpW0 * in[p + 1];
    out[p] = a;
}
__global__ void k_conv3v(int W, int H, const float* in, float* out) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= W * H) return;
    const int y = p / W;
    float a = kUpW1 * in[p];
    if (y > 0) a += kUpW0 * in[p - W];
    if (y + 1 < H) a += kUpW0 * in[p + W];
    out[p] = a;
}
__global__ void k_loss_point(int np, int c, const float* x, const float* y, const float* mux, const float* muy,
                             const float* ex2, const float* ey2, const float* exy, float g_l1, float g_l2,
                             float g_ssim, float* dout, float* d_mux, float* d_ex2, float* d_exy, double* sums) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= np) return;
    const float C1 = 0.01f * 0.01f, C2 = 0.03f * 0.03f;
    const float diff = x[p] - y[p];
    atomicAdd(&sums[0], (double)fabsf(diff));
    atomicAdd(&sums[1], (double)diff * (double)diff);
    dout[(size_t)p * 3 + c] += g_l1 * (diff > 0.f ? 1.f : (diff < 0.f ? -1.f : 0.f)) + g_l2 * diff;
    const float mx = mux[p], my = muy[p];
    const float A = 2.f * mx * my + C1;
    const float B = 2.f * (exy[p] - mx * my) + C2;
    const float C = mx * mx + my * my + C1;
    const float D = (ex2[p] - mx * mx) + (ey2[p] - my * my) + C2;
    const float invCD = 1.f / (C * D);
    atomicAdd(&sums[2], (double)(A * B * invCD));
    const float dA = g_ssim * B * invCD;
    const float dB = g_ssim * A * invCD;
    const float dC = -g_ssim * A * B / (C * C * D);
    const float dD = -g_ssim * A * B / (C * D * D);
    d_mux[p] = dA * 2.f * my - dB * 2.f * my + dC * 2.f * mx - dD * 2.f * mx;
    d_ex2[p] = dD;
    d_exy[p] = 2.f * dB;
}
__global__ void k_loss_acc1(int np, int c, const float* x, const float* a1, const float* a2, float* dout) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < np) dout[(size_t)p * 3 + c] += a1[p] + 2.f * x[p] * a2[p];
}
__global__ void k_loss_acc2(int np, int c, const float* y, const float* a1, float* dout) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < np) dout[(size_t)p * 3 + c] += y[p] * a1[p];
}

// ---- chain rule kernel (mirror raster_cpu.cpp::chain_grads, fused grads_add_scaled) ----
__global__ void k_chain(int N, int rest, int deg, Camera cam, float scale, const float* mean, const float* lscale,
                        const float* quat, const float* opac, const float* frest, const float* mx, const float* my,
                        const float* cA, const float* cB, const float* cC, const float* op, const int* valid,
                        const float* dcol, const float* dop, const float* dm2d, const float* dconic, float* gmean,
                        float* gls, float* gquat, float* gopac, float* gdc, float* grest) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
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

GpuUpstreamSession::GpuUpstreamSession(const UpstreamOpts&) { p = new Impl(); }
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
    float* params[6] = {s.mean, s.lscale, s.quat, s.opac, s.fdc, s.frest};
    float* grads[6] = {s.gmean, s.gls, s.gquat, s.gopac, s.gdc, s.grest};
    const int stride[6] = {3, 3, 4, 1, 3, s.rest};
    for (int k = 0; k < 6; k++) {
        if (stride[k] == 0) continue;
        const int count = n * stride[k];
        k_adam<<<nblocks(count), 256>>>(count, params[k], grads[k], s.am[k], s.av[k], s.at[k], lr[k], s.b1, s.b2,
                                        s.eps);
    }
    if (max_scale > 0.f) {
        const float hi = std::log(max_scale);
        k_clamp<<<nblocks(n * 3), 256>>>(n * 3, s.lscale, hi);
    }
    tck(cudaGetLastError(), "adam launch");
}

double GpuUpstreamSession::view_step(const Gaussians& g_host, const Camera& cam, const float* gt, int deg,
                                     float lambda_dssim, float lambda_l2, float scale, bool collect_stats,
                                     float pixel_grad_scale, FreqViewData* freq_out) {
    Impl& s = *p;
    const int N = s.n;
    const int W = cam.width, H = cam.height;
    const int np = W * H;
    if (!s.reserve_view(W, H)) return NAN;
    if ((int)g_host.mean.size() != N * 3) return NAN;
    const float compact_mult = g_igs_compact_box_mult;

    // 1. projection + SH
    if (N > 0)
        k_project<<<nblocks(N), 256>>>(N, s.rest, deg, cam, compact_mult, s.mean, s.lscale, s.quat, s.opac, s.fdc,
                                       s.frest, s.mx, s.my, s.cA, s.cB, s.cC, s.cov0, s.cov1, s.cov2, s.rad, s.op,
                                       s.r0, s.r1, s.r2, s.zz, s.valid);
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
    // 3. tile binning (device counts -> exclusive scan -> fill -> radix by (tile, depth rank))
    const int tx_n = (W + 15) / 16, ty_n = (H + 15) / 16, ntiles = tx_n * ty_n;
    int total = 0;
    if (N > 0 && ntiles > 0) {
        cudaMemset(s.tcnt, 0, sizeof(int) * (size_t)ntiles);
        k_tcount<<<nblocks(N), 256>>>(N, tx_n, ty_n, s.mx, s.my, s.rad, s.valid, order, s.tcnt);
        cudaMemset(s.toff, 0, sizeof(int));
        size_t sb = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, sb, s.tcnt, s.toff + 1, ntiles);
        if (!s.reserve_temp(s.scan_temp, s.scan_temp_cap, sb)) return NAN;
        cub::DeviceScan::ExclusiveSum(s.scan_temp, sb, s.tcnt, s.toff + 1, ntiles);
        cudaMemcpy(&total, s.toff + ntiles, sizeof(int), cudaMemcpyDeviceToHost);
        if (total > 0) {
            if (!s.reserve_pairs(total)) return NAN;
            cudaMemset(s.tcur, 0, sizeof(int) * (size_t)ntiles);
            k_tfill<<<nblocks(N), 256>>>(N, tx_n, ty_n, s.mx, s.my, s.rad, s.valid, order, s.toff, s.tcur, s.pkey,
                                         s.pval);
            size_t tb = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, tb, s.pkey, s.pkey2, s.pval, s.pval2, total, 0, 64);
            if (!s.reserve_temp(s.tile_temp, s.tile_temp_cap, tb)) return NAN;
            cub::DeviceRadixSort::SortPairs(s.tile_temp, tb, s.pkey, s.pkey2, s.pval, s.pval2, total, 0, 64);
        }
    }
    // 4. tiled forward
    if (total > 0)
        raster_kernel_tile_forward<<<nblocks(np), 256>>>(W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB, s.cC,
                                                         s.rad, s.op, s.r0, s.r1, s.r2, 0, s.out);
    else
        cudaMemset(s.out, 0, sizeof(float) * (size_t)np * 3);
    // 5. upstream loss + image gradient
    tck(cudaMemcpy(s.gt, gt, sizeof(float) * (size_t)np * 3, cudaMemcpyHostToDevice), "up gt");
    cudaMemset(s.dout, 0, sizeof(float) * (size_t)np * 3);
    cudaMemset(s.sums, 0, sizeof(double) * 3);
    {
        const double Ntot = (double)np * 3.0;
        const float g_l1 = (float)((1.0 - (double)lambda_dssim) / Ntot);
        const float g_l2 = (float)(2.0 * (double)lambda_l2 / Ntot);
        const float g_ssim = (float)(-(double)lambda_dssim / Ntot);
        for (int c = 0; c < 3; c++) {
            k_extract<<<nblocks(np), 256>>>(np, c, s.out, s.gt, s.lx, s.ly);
            k_conv3h<<<nblocks(np), 256>>>(W, H, s.lx, s.ltmp);
            k_conv3v<<<nblocks(np), 256>>>(W, H, s.ltmp, s.lmx);
            k_conv3h<<<nblocks(np), 256>>>(W, H, s.ly, s.ltmp);
            k_conv3v<<<nblocks(np), 256>>>(W, H, s.ltmp, s.lmy);
            k_prod<<<nblocks(np), 256>>>(np, s.lx, s.lx, s.la1);
            k_conv3h<<<nblocks(np), 256>>>(W, H, s.la1, s.ltmp);
            k_conv3v<<<nblocks(np), 256>>>(W, H, s.ltmp, s.lex2);
            k_prod<<<nblocks(np), 256>>>(np, s.ly, s.ly, s.la1);
            k_conv3h<<<nblocks(np), 256>>>(W, H, s.la1, s.ltmp);
            k_conv3v<<<nblocks(np), 256>>>(W, H, s.ltmp, s.ley2);
            k_prod<<<nblocks(np), 256>>>(np, s.lx, s.ly, s.la1);
            k_conv3h<<<nblocks(np), 256>>>(W, H, s.la1, s.ltmp);
            k_conv3v<<<nblocks(np), 256>>>(W, H, s.ltmp, s.lexy);
            k_loss_point<<<nblocks(np), 256>>>(np, c, s.lx, s.ly, s.lmx, s.lmy, s.lex2, s.ley2, s.lexy, g_l1, g_l2,
                                               g_ssim, s.dout, s.ldmux, s.ldex2, s.ldexy, s.sums);
            k_conv3h<<<nblocks(np), 256>>>(W, H, s.ldmux, s.ltmp);
            k_conv3v<<<nblocks(np), 256>>>(W, H, s.ltmp, s.la1);
            k_conv3h<<<nblocks(np), 256>>>(W, H, s.ldex2, s.ltmp);
            k_conv3v<<<nblocks(np), 256>>>(W, H, s.ltmp, s.la2);
            k_loss_acc1<<<nblocks(np), 256>>>(np, c, s.lx, s.la1, s.la2, s.dout);
            k_conv3h<<<nblocks(np), 256>>>(W, H, s.ldexy, s.ltmp);
            k_conv3v<<<nblocks(np), 256>>>(W, H, s.ltmp, s.la1);
            k_loss_acc2<<<nblocks(np), 256>>>(np, c, s.ly, s.la1, s.dout);
        }
    }
    double hsums[3] = {0, 0, 0};
    tck(cudaMemcpy(hsums, s.sums, sizeof(double) * 3, cudaMemcpyDeviceToHost), "down sums");
    const double Ntot = (double)np * 3.0;
    const double loss = (1.0 - (double)lambda_dssim) * (hsums[0] / Ntot) +
                        (double)lambda_dssim * (1.0 - hsums[2] / Ntot) + (double)lambda_l2 * (hsums[1] / Ntot);
    // 6. tiled backward
    if (N > 0) {
        cudaMemset(s.dcol, 0, sizeof(float) * (size_t)N * 3);
        cudaMemset(s.dop, 0, sizeof(float) * (size_t)N);
        cudaMemset(s.dm2d, 0, sizeof(float) * (size_t)N * 2);
        cudaMemset(s.dconic, 0, sizeof(float) * (size_t)N * 3);
        cudaMemset(s.dm2dabs, 0, sizeof(float) * (size_t)N * 2);
        cudaMemset(s.hit, 0, (size_t)N);
    }
    if (total > 0)
        raster_kernel_tile_backward<<<nblocks(np), 256>>>(W, H, tx_n, s.toff, s.pval2, s.mx, s.my, s.cA, s.cB, s.cC,
                                                          s.rad, s.op, s.r0, s.r1, s.r2, 0, s.dout, s.dcol, s.dop,
                                                          s.dm2d, s.dconic, s.dm2dabs, s.hit);
    // 7. chain rule -> scaled accumulation into the total parameter grads
    if (N > 0)
        k_chain<<<nblocks(N), 256>>>(N, s.rest, deg, cam, scale, s.mean, s.lscale, s.quat, s.opac, s.frest, s.mx,
                                     s.my, s.cA, s.cB, s.cC, s.op, s.valid, s.dcol, s.dop, s.dm2d, s.dconic, s.gmean,
                                     s.gls, s.gquat, s.gopac, s.gdc, s.grest);
    // 8. densify stats
    if (collect_stats && N > 0)
        k_stats<<<nblocks(N), 256>>>(N, s.dm2d, s.dm2dabs, s.hit, pixel_grad_scale, s.sacc, s.saccabs, s.sden,
                                     s.sever);
    if (!tck(cudaGetLastError(), "view_step kernels")) return NAN;
    // 9. optional download of the pre-Adam per-view state for the host frequency pass
    if (freq_out && N > 0) {
        FreqViewData& fv = *freq_out;
        fv.W = W;
        fv.H = H;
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
    if (!tck(cudaDeviceSynchronize(), "view_step sync")) return NAN;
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
                     gv, cv, total, imgsum, loss, hl, firstdiff);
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
    return loss;
}

#endif  // IGS_WITH_CUDA