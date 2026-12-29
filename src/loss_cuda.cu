// loss_cuda.cu — upstream loss kernels (torch-free, no libtorch).
//
// Fused path (default): ONE kernel for the whole loss + image gradient.
//   block = 16x16 pixels, shared memory holds an 18x18 zero-padded halo per plane, so the
//   separable 3-tap correlation (InstantGS loss.cu weight(k)) runs out of SMEM instead of
//   bouncing 12 full-image scratch buffers through DRAM. Loss sums go through a warp/block
//   reduction and one fp64 atomic per block (the old pipeline did one fp64 atomic per pixel,
//   which is ~1/64 rate on consumer GPUs and dominated the stage).
//
// Legacy path (legacy=true): the previous 22-kernel-per-channel chain, kept for A/B tests.
#include "loss_cuda.h"

#ifdef IGS_WITH_CUDA

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

static bool lck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "[loss_cuda] %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

static constexpr float kUpW0 = 0.307801329123f;
static constexpr float kUpW1 = 0.384397341753f;
static constexpr int kTS = 16;                 // tile edge (pixels per block axis)
static constexpr int kPad = 2;                 // forward planes are blurred twice -> need a 2-px pad
static constexpr int kHalo = kTS + 2 * kPad;   // 20x20 per forward plane
static constexpr int kGH = kTS + 2;            // 18x18 per gradient plane (1-px neighbour ring only)
static constexpr int kFwdPlanes = 5;           // x, y, x*x, y*y, x*y
static constexpr int kGradPlanes = 3;          // d_mux, d_ex2, d_exy
static constexpr int kRing = 4 * kGH - 4;      // gradient-plane cells on the 18x18 border (68)

// separable 3-tap zero-padded correlation (InstantGS loss.cu weight(k)), stride ST, at (ix,iy)
template <int ST>
__device__ __forceinline__ float sep3(const float* __restrict__ P, int ix, int iy) {
    const float* r0 = P + (iy - 1) * ST;
    const float* r1 = P + iy * ST;
    const float* r2 = P + (iy + 1) * ST;
    const float a0 = kUpW0 * r0[ix - 1] + kUpW1 * r0[ix] + kUpW0 * r0[ix + 1];
    const float a1 = kUpW0 * r1[ix - 1] + kUpW1 * r1[ix] + kUpW0 * r1[ix + 1];
    const float a2 = kUpW0 * r2[ix - 1] + kUpW1 * r2[ix] + kUpW0 * r2[ix + 1];
    return kUpW0 * a0 + kUpW1 * a1 + kUpW0 * a2;
}

// d(SSIM3)/d(mux), d(SSIM3)/d(ex2), d(SSIM3)/d(exy) at forward-plane cell (ix,iy).
// (d_muy is never consumed: muy = blur(gt) does not depend on the render.)
__device__ __forceinline__ void grad_at(const float P[kFwdPlanes][kHalo][kHalo], int ix, int iy, float g_ssim,
                                        float& dmux, float& dex2, float& dexy, float& ssim_val) {
    const float C1 = 0.01f * 0.01f, C2 = 0.03f * 0.03f;
    const float mx = sep3<kHalo>(&P[0][0][0], ix, iy);
    const float my = sep3<kHalo>(&P[1][0][0], ix, iy);
    const float ex2 = sep3<kHalo>(&P[2][0][0], ix, iy);
    const float ey2 = sep3<kHalo>(&P[3][0][0], ix, iy);
    const float exy = sep3<kHalo>(&P[4][0][0], ix, iy);
    const float A = 2.f * mx * my + C1;
    const float B = 2.f * (exy - mx * my) + C2;
    const float C = mx * mx + my * my + C1;
    const float D = (ex2 - mx * mx) + (ey2 - my * my) + C2;
    const float invCD = 1.f / (C * D);
    ssim_val = A * B * invCD;
    const float dA = g_ssim * B * invCD;
    const float dB = g_ssim * A * invCD;
    const float dC = -g_ssim * A * B / (C * C * D);
    const float dD = -g_ssim * A * B / (C * D * D);
    dmux = dA * 2.f * my - dB * 2.f * my + dC * 2.f * mx - dD * 2.f * mx;
    dex2 = dD;
    dexy = 2.f * dB;
}

// ---- fused kernel ----------------------------------------------------------
// One kernel = loss + full image gradient. Per 16x16 tile:
//   1) stage 5 forward planes into SMEM with a 2-px zero pad,
//   2) this pixel: L1/L2 grad + SSIM3 grad (d_mux, d_ex2, d_exy),
//   3) the 1-px neighbour ring of the gradient plane is recomputed by 68 designated threads.
//      This is what makes the tile-local adjoint blur equal to the global zero-pad conv:
//      without it the blurred gradient at every tile border pixel misses the gradient of the
//      pixel in the adjacent tile (the old version zeroed that ring -> the corners leaked).
//   4) adjoint blur out of SMEM: d_img += blur(d_mux) + 2x*blur(d_ex2) + y*blur(d_exy).
// Loss sums: warp shuffle -> per-warp fp64 atomic into SMEM -> ONE fp64 atomic per block.
__global__ void __launch_bounds__(kTS * kTS)
k_loss_fused(int W, int H, const float* __restrict__ img, const float* __restrict__ gt, float g_l1, float g_l2,
             float g_ssim, float* __restrict__ dimg, double* __restrict__ sums) {
    __shared__ float P[kFwdPlanes][kHalo][kHalo];
    __shared__ float G[kGradPlanes][kGH][kGH];
    __shared__ double sred[3];

    const int tx = blockIdx.x, ty = blockIdx.y;
    const int px0 = tx * kTS, py0 = ty * kTS;
    const int lx = threadIdx.x, ly = threadIdx.y;  // 0..15
    const int tid = ly * kTS + lx;
    if (tid < 3) sred[tid] = 0.0;
    __syncthreads();

    float l1_acc = 0.f, l2_acc = 0.f, ssim_acc = 0.f;

    for (int c = 0; c < 3; c++) {
        // --- stage the 2-px padded forward planes (zero outside the image) ---
        for (int j = ly; j < kHalo; j += kTS) {
            const int yy = py0 + j - kPad;
            for (int i = lx; i < kHalo; i += kTS) {
                const int xx = px0 + i - kPad;
                float xv = 0.f, yv = 0.f;
                if ((unsigned)xx < (unsigned)W && (unsigned)yy < (unsigned)H) {
                    const size_t o = ((size_t)yy * W + xx) * 3 + c;
                    xv = img[o];
                    yv = gt[o];
                }
                P[0][j][i] = xv;
                P[1][j][i] = yv;
                P[2][j][i] = xv * xv;
                P[3][j][i] = yv * yv;
                P[4][j][i] = xv * yv;
            }
        }
        __syncthreads();

        const int ix = lx + kPad, iy = ly + kPad;  // forward-plane cell of this thread's pixel
        const bool inside = (px0 + lx) < W && (py0 + ly) < H;
        const float x = P[0][iy][ix];
        const float y = P[1][iy][ix];

        if (inside) {
            const float diff = x - y;
            l1_acc += fabsf(diff);
            l2_acc += diff * diff;
            const size_t o = ((size_t)(py0 + ly) * W + (px0 + lx)) * 3 + c;
            dimg[o] = g_l1 * (diff > 0.f ? 1.f : (diff < 0.f ? -1.f : 0.f)) + g_l2 * diff;
        }

        // this pixel's SSIM3 gradient -> gradient plane (cell = pixel index + 1)
        {
            float dm = 0.f, de = 0.f, dxy = 0.f, sv = 0.f;
            if (inside) {
                grad_at(P, ix, iy, g_ssim, dm, de, dxy, sv);
                ssim_acc += sv;
            }
            G[0][ly + 1][lx + 1] = dm;
            G[1][ly + 1][lx + 1] = de;
            G[2][ly + 1][lx + 1] = dxy;
        }
        // the 1-px border ring of the gradient plane: gradients of the neighbouring pixels that
        // live in adjacent tiles (or 0 when they fall outside the image)
        if (tid < kRing) {
            int gi, gj;
            const int r = tid;
            if (r < 2 * kGH) {                       // top / bottom edge, columns 0..17
                gj = (r < kGH) ? 0 : kGH - 1;
                gi = r - (gj ? kGH : 0);
            } else {                                 // left / right edge, rows 1..16
                const int q = r - 2 * kGH;
                gi = (q < kGH - 2) ? 0 : kGH - 1;
                gj = 1 + (q % (kGH - 2));
            }
            const int px = px0 + gi - 1, py = py0 + gj - 1;
            float dm = 0.f, de = 0.f, dxy = 0.f, sv = 0.f;
            if ((unsigned)px < (unsigned)W && (unsigned)py < (unsigned)H) grad_at(P, gi + 1, gj + 1, g_ssim, dm,
                                                                                 de, dxy, sv);
            G[0][gj][gi] = dm;
            G[1][gj][gi] = de;
            G[2][gj][gi] = dxy;
        }
        __syncthreads();

        if (inside) {
            const float a1 = sep3<kGH>(&G[0][0][0], lx + 1, ly + 1);  // blur(d_mux)
            const float a2 = sep3<kGH>(&G[1][0][0], lx + 1, ly + 1);  // blur(d_ex2)
            const float a3 = sep3<kGH>(&G[2][0][0], lx + 1, ly + 1);  // blur(d_exy)
            const size_t o = ((size_t)(py0 + ly) * W + (px0 + lx)) * 3 + c;
            dimg[o] += a1 + 2.f * x * a2 + y * a3;
        }
        __syncthreads();  // planes are reused for the next channel
    }

    // --- block reduction of the three loss sums (one fp64 atomic per block) ---
    for (int off = 8; off > 0; off >>= 1) {
        l1_acc += __shfl_down_sync(0xffffffffu, l1_acc, off);
        l2_acc += __shfl_down_sync(0xffffffffu, l2_acc, off);
        ssim_acc += __shfl_down_sync(0xffffffffu, ssim_acc, off);
    }
    if ((lx & 31) == 0) {
        atomicAdd(&sred[0], (double)l1_acc);
        atomicAdd(&sred[1], (double)l2_acc);
        atomicAdd(&sred[2], (double)ssim_acc);
    }
    __syncthreads();
    if (tid == 0) {
        atomicAdd(&sums[0], sred[0]);
        atomicAdd(&sums[1], sred[1]);
        atomicAdd(&sums[2], sred[2]);
    }
}

// ---- legacy per-kernel pipeline (A/B reference) -----------------------------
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

// ---- workspace -------------------------------------------------------------
namespace {
struct LossWs {
    float* legacy[13] = {};  // x,y,mux,muy,ex2,ey2,exy,tmp,dmux,dex2,dexy,a1,a2
    double* sums = nullptr;
    int cap = 0;

    void release() {
        for (auto& p : legacy) { if (p) cudaFree(p); p = nullptr; }
        if (sums) cudaFree(sums);
        sums = nullptr;
        cap = 0;
    }
    bool reserve(int np) {
        if (np <= cap && sums) return true;
        release();
        const size_t n = (size_t)(np > 0 ? np : 1);
        for (auto& p : legacy) {
            if (!lck(cudaMalloc((void**)&p, sizeof(float) * n), "malloc(loss)")) { release(); return false; }
        }
        if (!lck(cudaMalloc((void**)&sums, sizeof(double) * 3), "malloc(loss sums)")) { release(); return false; }
        cap = np;
        return true;
    }
};
LossWs g_lws;
}  // namespace

bool upstream_loss_cuda_launch(const float* d_img, const float* d_gt, int W, int H, float lambda_dssim,
                               float lambda_l2, float* d_dimg, bool legacy) {
    const size_t np = (size_t)W * H;
    const double Ntot = (double)np * 3.0;
    const float g_l1 = (float)((1.0 - (double)lambda_dssim) / Ntot);
    const float g_l2 = (float)(2.0 * (double)lambda_l2 / Ntot);
    const float g_ssim = (float)(-(double)lambda_dssim / Ntot);
    if (!g_lws.reserve((int)np)) return false;
    lck(cudaMemset(g_lws.sums, 0, sizeof(double) * 3), "memset sums");

    if (!legacy) {
        const dim3 block(kTS, kTS);
        const dim3 grid((W + kTS - 1) / kTS, (H + kTS - 1) / kTS);
        k_loss_fused<<<grid, block>>>(W, H, d_img, d_gt, g_l1, g_l2, g_ssim, d_dimg, g_lws.sums);
        if (!lck(cudaGetLastError(), "launch loss_fused")) return false;
    } else {
        float* x = g_lws.legacy[0]; float* y = g_lws.legacy[1]; float* mux = g_lws.legacy[2];
        float* muy = g_lws.legacy[3]; float* ex2 = g_lws.legacy[4]; float* ey2 = g_lws.legacy[5];
        float* exy = g_lws.legacy[6]; float* tmp = g_lws.legacy[7]; float* dmux = g_lws.legacy[8];
        float* dex2 = g_lws.legacy[9]; float* dexy = g_lws.legacy[10]; float* la1 = g_lws.legacy[11];
        float* la2 = g_lws.legacy[12];
        const int np_i = (int)np, nb = (np_i + 255) / 256;
        lck(cudaMemset(d_dimg, 0, sizeof(float) * np * 3), "memset dimg");
        for (int c = 0; c < 3; c++) {
            k_extract<<<nb, 256>>>(np_i, c, d_img, d_gt, x, y);
            k_conv3h<<<nb, 256>>>(W, H, x, tmp);
            k_conv3v<<<nb, 256>>>(W, H, tmp, mux);
            k_conv3h<<<nb, 256>>>(W, H, y, tmp);
            k_conv3v<<<nb, 256>>>(W, H, tmp, muy);
            k_prod<<<nb, 256>>>(np_i, x, x, la1);
            k_conv3h<<<nb, 256>>>(W, H, la1, tmp);
            k_conv3v<<<nb, 256>>>(W, H, tmp, ex2);
            k_prod<<<nb, 256>>>(np_i, y, y, la1);
            k_conv3h<<<nb, 256>>>(W, H, la1, tmp);
            k_conv3v<<<nb, 256>>>(W, H, tmp, ey2);
            k_prod<<<nb, 256>>>(np_i, x, y, la1);
            k_conv3h<<<nb, 256>>>(W, H, la1, tmp);
            k_conv3v<<<nb, 256>>>(W, H, tmp, exy);
            k_loss_point<<<nb, 256>>>(np_i, c, x, y, mux, muy, ex2, ey2, exy, g_l1, g_l2, g_ssim, d_dimg, dmux,
                                      dex2, dexy, g_lws.sums);
            k_conv3h<<<nb, 256>>>(W, H, dmux, tmp);
            k_conv3v<<<nb, 256>>>(W, H, tmp, la1);
            k_conv3h<<<nb, 256>>>(W, H, dex2, tmp);
            k_conv3v<<<nb, 256>>>(W, H, tmp, la2);
            k_loss_acc1<<<nb, 256>>>(np_i, c, x, la1, la2, d_dimg);
            k_conv3h<<<nb, 256>>>(W, H, dexy, tmp);
            k_conv3v<<<nb, 256>>>(W, H, tmp, la1);
            k_loss_acc2<<<nb, 256>>>(np_i, c, y, la1, d_dimg);
        }
        if (!lck(cudaGetLastError(), "launch loss legacy")) return false;
    }
    return true;
}

const double* upstream_loss_cuda_sums() { return g_lws.sums; }

double upstream_loss_cuda_finish(const double h[3], int W, int H, float lambda_dssim, float lambda_l2) {
    const double Ntot = (double)W * (double)H * 3.0;
    const double l1 = h[0] / Ntot, l2 = h[1] / Ntot, ssim = h[2] / Ntot;
    return (1.0 - (double)lambda_dssim) * l1 + (double)lambda_dssim * (1.0 - ssim) + (double)lambda_l2 * l2;
}

// Blocking wrapper: keeps the old signature for callers / A/B checks that want the scalar now.
double upstream_loss_cuda(const float* d_img, const float* d_gt, int W, int H, float lambda_dssim, float lambda_l2,
                          float* d_dimg, bool legacy) {
    if (!upstream_loss_cuda_launch(d_img, d_gt, W, H, lambda_dssim, lambda_l2, d_dimg, legacy)) return NAN;
    double h[3] = {0, 0, 0};
    if (!lck(cudaMemcpy(h, g_lws.sums, sizeof(double) * 3, cudaMemcpyDeviceToHost), "copy sums")) return NAN;
    return upstream_loss_cuda_finish(h, W, H, lambda_dssim, lambda_l2);
}

#endif  // IGS_WITH_CUDA
