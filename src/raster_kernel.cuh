// raster_kernel.cuh — device kernel code shared by:
//   * raster_cuda.cu  (nvcc build, __global__ kernels on GPU)
//   * tests/cuda_kernel_sim.cpp + tests/tile_kernel_sim.cpp (plain g++ build with -DIGS_CUDA_SIM:
//     runs the same code thread-by-thread on the CPU, so the CUDA math can be diffed against
//     raster_cpu.cpp without a GPU)
//
// v0.3: the per-pixel compositing math lives in two device-inline cores
//   igs_pixel_forward_core / igs_pixel_backward_full
// which take an explicit candidate index list (idx_list[kb..ke) + optional validity mask):
//   * naive kernels  : pass (order, 0, N, valid)            -> global depth scan, O(N) per pixel
//   * tiled kernels  : pass (tile_gid, off[t], off[t+1], 0) -> only gaussians binned to the pixel's
//                      16x16 tile (depth-sorted by build_tile_grid), O(avg gaussians per tile)
// Both share the exact same arithmetic, so the tiled kernels inherit the bit-level agreement that
// cuda_kernel_sim.cpp proves for the naive kernels.
#pragma once
#include <cmath>

#ifndef IGS_CUDA_SIM
#include <cuda_runtime.h>
#define IGS_DEVICE static __global__  // internal linkage: the header is included by several .cu TUs
#define IGS_DEVICE_FN __device__ __forceinline__
#else
// ---- CPU simulation shims ----
struct IgsDim3 { int x = 0, y = 0, z = 0; };
static IgsDim3 blockIdx, blockDim, threadIdx;
static inline void atomicAdd(float* p, float v) { *p += v; }
static inline void atomicOr(unsigned int* p, unsigned int v) { *p |= v; }
static inline void atomicAdd(double* p, double v) { *p += v; }
// minimal shims so the block-level kernels also compile in the CPU simulation builds
#define __shared__ static
static inline void __syncthreads() {}
#define IGS_DEVICE
#define IGS_DEVICE_FN inline
#endif

static const int kMaxStack = 96;  // max Gaussians blended per pixel in this kernel

// ---------------------------------------------------------------------------
// Per-pixel forward core: blends idx_list[kb..ke) into (o0,o1,o2), T tracked internally.
// ---------------------------------------------------------------------------
// Aux outputs the tiled backward needs instead of re-deriving them: the transmittance at every
// chunk boundary of the pixel's tile list, the stack stop index, and the per-tile per-slot occupancy
// words. Producing them here means the backward kernel runs ONE pass instead of a forward pass plus
// a reverse pass, and its serial transmittance chain is computed only once per view.
#ifndef IGS_AUX_C
#define IGS_AUX_C 2048                // must equal IGS_BWD_C
#define IGS_AUX_NCH 1                 // must equal IGS_BWD_NCH (IGS_BWD_CAP / IGS_BWD_C)
#define IGS_AUX_CAP (IGS_AUX_C * IGS_AUX_NCH)  // must equal IGS_BWD_CAP
#endif

struct IgsFwdAux {
    float* __restrict__ tbnd;       // [np * (IGS_AUX_NCH + 1)]
    int* __restrict__ stp;          // [np]
    unsigned int* __restrict__ hf;  // [ntiles * IGS_AUX_CAP]
    int hf_base;                    // tile * IGS_AUX_CAP
    int pix;                        // py * W + px
};

template <bool AUX>
IGS_DEVICE_FN void igs_pixel_forward_core_t(int px_i, int py_i, const int* __restrict__ idx_list, int kb, int ke,
                                            const unsigned char* __restrict__ valid,
                                            const float* __restrict__ mx, const float* __restrict__ my,
                                            const float* __restrict__ cA, const float* __restrict__ cB,
                                            const float* __restrict__ cC, const float* __restrict__ rad,
                                            const float* __restrict__ op,
                                            const float* __restrict__ r0, const float* __restrict__ r1,
                                            const float* __restrict__ r2, int smooth,
                                            float* o0_out, float* o1_out, float* o2_out,
                                            IgsFwdAux* __restrict__ aux) {
    const float px = (float)px_i + 0.5f, py = (float)py_i + 0.5f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, T = 1.f;
    int cnt = 0;
    int kdone = 0;  // slots of this pixel's list actually consumed (relative to kb)
    float* tb = nullptr;
    if (AUX) {
        tb = aux->tbnd + (size_t)aux->pix * (IGS_AUX_NCH + 1);
        for (int c = 0; c <= IGS_AUX_NCH; c++) tb[c] = 1.f;
        aux->stp[aux->pix] = ke;
    }
    for (int k = kb; k < ke; k++) {
        const int i = idx_list[k];
        if (valid && !valid[i]) break;
        float a;
        {
            const float dx = px - mx[i], dy = py - my[i];
            if (!smooth && (fabsf(dx) > rad[i] || fabsf(dy) > rad[i])) continue;
            const float power = -0.5f * (cA[i] * dx * dx + 2.f * cB[i] * dx * dy + cC[i] * dy * dy);
            if (power > 0.f) continue;
            a = op[i] * expf(power);
            if (!smooth) {
                if (a < 1.f / 255.f) continue;
                if (a > 0.99f) a = 0.99f;
            }
        }
        if (cnt >= kMaxStack) {  // keep forward and backward stacks identical
            if (AUX) aux->stp[aux->pix] = k;
            break;
        }
        cnt++;
        if (AUX && (k - kb) < IGS_AUX_CAP) {  // bit0 = this pixel accepted, bit1 = T still > 0.9
            atomicOr(&aux->hf[aux->hf_base + (k - kb)], 1u);
            if (T > 0.9f) atomicOr(&aux->hf[aux->hf_base + (k - kb)], 2u);
        }
        o0 += T * a * r0[i];
        o1 += T * a * r1[i];
        o2 += T * a * r2[i];
        T *= (1.f - a);
        kdone = k - kb + 1;
        if (AUX && (((k - kb + 1) & (IGS_AUX_C - 1)) == 0)) {
            const int cc = (k - kb + 1) / IGS_AUX_C;
            if (cc <= IGS_AUX_NCH) tb[cc] = T;
        }
        if (!smooth && T < 1e-4f) {
            if (AUX) aux->stp[aux->pix] = k + 1;
            break;
        }
    }
    if (AUX) {  // boundaries past where this pixel stopped hold the (frozen) chain tail
        for (int c = 1; c <= IGS_AUX_NCH; c++)
            if (c * IGS_AUX_C >= kdone) tb[c] = T;
    }
    *o0_out = o0;
    *o1_out = o1;
    *o2_out = o2;
}

IGS_DEVICE_FN void igs_pixel_forward_core(int px_i, int py_i, const int* __restrict__ idx_list, int kb, int ke,
                                          const unsigned char* __restrict__ valid,
                                          const float* __restrict__ mx, const float* __restrict__ my,
                                          const float* __restrict__ cA, const float* __restrict__ cB,
                                          const float* __restrict__ cC, const float* __restrict__ rad,
                                          const float* __restrict__ op,
                                          const float* __restrict__ r0, const float* __restrict__ r1,
                                          const float* __restrict__ r2, int smooth,
                                          float* o0_out, float* o1_out, float* o2_out) {
    igs_pixel_forward_core_t<false>(px_i, py_i, idx_list, kb, ke, valid, mx, my, cA, cB, cC, rad, op, r0, r1, r2,
                                    smooth, o0_out, o1_out, o2_out, (IgsFwdAux*)nullptr);
}

// ---------------------------------------------------------------------------
// Per-pixel backward core: rebuilds the same stack the forward pass blended and atomically
// accumulates per-Gaussian accumulators (dcol, dop, dm2d, dconic). Single implementation used by
// both the naive and the tiled kernels (`valid` = nullptr for tile lists).
// ---------------------------------------------------------------------------
IGS_DEVICE_FN void igs_pixel_backward_full(int W, int px_i, int py_i, const int* __restrict__ idx_list, int kb,
                                           int ke, const unsigned char* __restrict__ valid,
                                           const float* __restrict__ mx, const float* __restrict__ my,
                                           const float* __restrict__ cA, const float* __restrict__ cB,
                                           const float* __restrict__ cC, const float* __restrict__ rad,
                                           const float* __restrict__ op,
                                           const float* __restrict__ r0, const float* __restrict__ r1,
                                           const float* __restrict__ r2, int smooth,
                                           const float* __restrict__ d_out,
                                           float* __restrict__ dcol, float* __restrict__ dop,
                                           float* __restrict__ dm2d, float* __restrict__ dconic,
                                           float* __restrict__ dm2d_abs,
                                           unsigned char* __restrict__ hit) {
    const size_t base = ((size_t)py_i * (size_t)W + (size_t)px_i) * 3;
    const float d0 = d_out[base + 0], d1 = d_out[base + 1], d2 = d_out[base + 2];
    if (d0 == 0.f && d1 == 0.f && d2 == 0.f) return;
    const float px = (float)px_i + 0.5f, py = (float)py_i + 0.5f;

    int gid[kMaxStack];
    float alph[kMaxStack];
    float Tb[kMaxStack];
    int cnt = 0;

    // rebuild the exact same Gaussian stack the forward pass blended for this pixel
    float T = 1.f;
    for (int k = kb; k < ke; k++) {
        const int i = idx_list[k];
        if (valid && !valid[i]) break;
        const float dx = px - mx[i], dy = py - my[i];
        if (!smooth && (fabsf(dx) > rad[i] || fabsf(dy) > rad[i])) continue;
        const float power = -0.5f * (cA[i] * dx * dx + 2.f * cB[i] * dx * dy + cC[i] * dy * dy);
        if (power > 0.f) continue;
        float a = op[i] * expf(power);
        if (!smooth) {
            if (a < 1.f / 255.f) continue;
            if (a > 0.99f) a = 0.99f;
        }
        if (cnt >= kMaxStack) break;
        if (hit) hit[i] |= 1;  // v0.5: visible/contributing flag (bit 0)
        gid[cnt] = i;
        alph[cnt] = a;
        Tb[cnt] = T;
        cnt++;
        T *= (1.f - a);
        if (!smooth && T < 1e-4f) break;
    }

    float dT = 0.f;
    for (int t = cnt - 1; t >= 0; t--) {
        const int i = gid[t];
        const float a = alph[t], Tbefore = Tb[t];
        const float cdot = r0[i] * d0 + r1[i] * d1 + r2[i] * d2;
        atomicAdd(&dcol[3 * i + 0], Tbefore * a * d0);
        atomicAdd(&dcol[3 * i + 1], Tbefore * a * d1);
        atomicAdd(&dcol[3 * i + 2], Tbefore * a * d2);
        const float d_alpha = Tbefore * (cdot - dT);
        if (hit && Tbefore > 0.9f) hit[i] |= 2;  // upstream kCov2DMaxTHit (v0.5, bit 1)
        // T_i appears both in its own term T_i*a_i*c_i and in T_{i+1} = T_i*(1-a_i)
        dT = a * cdot + (1.f - a) * dT;
        const float dx = px - mx[i], dy = py - my[i];
        const float power = -0.5f * (cA[i] * dx * dx + 2.f * cB[i] * dx * dy + cC[i] * dy * dy);
        const float e = expf(power);
        const float ap = op[i] * e;
        if (smooth || ap < 0.99f) {
            atomicAdd(&dop[i], d_alpha * e);
            const float dpower = d_alpha * ap;
            atomicAdd(&dconic[3 * i + 0], dpower * (-0.5f * dx * dx));
            atomicAdd(&dconic[3 * i + 1], dpower * (-dx * dy));
            atomicAdd(&dconic[3 * i + 2], dpower * (-0.5f * dy * dy));
            const float gx2 = dpower * (cA[i] * dx + cB[i] * dy);
            const float gy2 = dpower * (cB[i] * dx + cC[i] * dy);
            atomicAdd(&dm2d[2 * i + 0], gx2);
            atomicAdd(&dm2d[2 * i + 1], gy2);
            if (dm2d_abs) {
                atomicAdd(&dm2d_abs[2 * i + 0], fabsf(gx2));
                atomicAdd(&dm2d_abs[2 * i + 1], fabsf(gy2));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Naive kernels (reference): scan the full global depth order per pixel.
// ---------------------------------------------------------------------------
IGS_DEVICE void raster_kernel_forward(int W, int H, int N, const int* __restrict__ order,
                                      const float* __restrict__ mx, const float* __restrict__ my,
                                      const float* __restrict__ cA, const float* __restrict__ cB,
                                      const float* __restrict__ cC,
                                      const float* __restrict__ rad, const float* __restrict__ op,
                                      const float* __restrict__ r0, const float* __restrict__ r1,
                                      const float* __restrict__ r2,
                                      const unsigned char* __restrict__ valid, int smooth,
                                      float* __restrict__ out_img) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;
    const int x = idx % W, y = idx / W;
    float o0, o1, o2;
    igs_pixel_forward_core(x, y, order, 0, N, valid, mx, my, cA, cB, cC, rad, op, r0, r1, r2, smooth, &o0, &o1,
                           &o2);
    const size_t base = (size_t)idx * 3;
    out_img[base + 0] = o0;
    out_img[base + 1] = o1;
    out_img[base + 2] = o2;
}

IGS_DEVICE void raster_kernel_backward(int W, int H, int N, const int* __restrict__ order,
                                       const float* __restrict__ mx, const float* __restrict__ my,
                                       const float* __restrict__ cA, const float* __restrict__ cB,
                                       const float* __restrict__ cC,
                                       const float* __restrict__ rad, const float* __restrict__ op,
                                       const float* __restrict__ r0, const float* __restrict__ r1,
                                       const float* __restrict__ r2,
                                       const unsigned char* __restrict__ valid, int smooth,
                                       const float* __restrict__ d_out,
                                       float* __restrict__ dcol, float* __restrict__ dop,
                                       float* __restrict__ dm2d, float* __restrict__ dconic,
                                       float* __restrict__ dm2d_abs, unsigned char* __restrict__ hit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;
    const int x = idx % W, y = idx / W;
    igs_pixel_backward_full(W, x, y, order, 0, N, valid, mx, my, cA, cB, cC, rad, op, r0, r1, r2, smooth, d_out,
                            dcol, dop, dm2d, dconic, dm2d_abs, hit);
}

// ---------------------------------------------------------------------------
// Tiled kernels: one thread per pixel; each pixel scans only its 16x16 tile's Gaussian list
// (tile_off[t] .. tile_off[t+1]) which build_tile_grid() already sorted front-to-back.
// Launched with the same flat pixel indexing as the naive kernels (threads = W*H).
// ---------------------------------------------------------------------------
IGS_DEVICE void raster_kernel_tile_forward(int W, int H, int tiles_x, const int* __restrict__ tile_off,
                                           const int* __restrict__ tile_gid,
                                           const float* __restrict__ mx, const float* __restrict__ my,
                                           const float* __restrict__ cA, const float* __restrict__ cB,
                                           const float* __restrict__ cC,
                                           const float* __restrict__ rad, const float* __restrict__ op,
                                           const float* __restrict__ r0, const float* __restrict__ r1,
                                           const float* __restrict__ r2, int smooth,
                                           float* __restrict__ out_img) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;
    const int x = idx % W, y = idx / W;
    const int tile = (y >> 4) * tiles_x + (x >> 4);
    const int kb = tile_off[tile], ke = tile_off[tile + 1];
    float o0, o1, o2;
    igs_pixel_forward_core(x, y, tile_gid, kb, ke, (const unsigned char*)0, mx, my, cA, cB, cC, rad, op, r0, r1,
                           r2, smooth, &o0, &o1, &o2);
    const size_t base = (size_t)idx * 3;
    out_img[base + 0] = o0;
    out_img[base + 1] = o1;
    out_img[base + 2] = o2;
}

// Same math as raster_kernel_tile_forward, but the block is laid out as one 16x16 tile instead of
// 256 consecutive linear pixels. The 256 pixels of a tile share one gaussian list, so every
// mx/my/cA/cB/cC/rad/op/colour load in the loop is now the same address for the whole block and is
// broadcast from L1 instead of being fetched per pixel (a linear block spans two tiles, so its warp
// alternates between two lists). Bitwise identical results, since only the thread->pixel mapping
// changes.
IGS_DEVICE void raster_kernel_tile_forward_blk(int W, int H, int tiles_x, const int* __restrict__ tile_off,
                                               const int* __restrict__ tile_gid, const float* __restrict__ mx,
                                               const float* __restrict__ my, const float* __restrict__ cA,
                                               const float* __restrict__ cB, const float* __restrict__ cC,
                                               const float* __restrict__ rad, const float* __restrict__ op,
                                               const float* __restrict__ r0, const float* __restrict__ r1,
                                               const float* __restrict__ r2, int smooth,
                                               float* __restrict__ out_img) {
    // 2-D grid so the tile index needs no integer div/mod (that alone cost ~5% at 4K)
    const int tile = blockIdx.y * tiles_x + blockIdx.x;
    const int lx = threadIdx.x & 15, ly = threadIdx.x >> 4;
    const int x = blockIdx.x * 16 + lx, y = blockIdx.y * 16 + ly;
    if (x >= W || y >= H) return;
    const int kb = tile_off[tile], ke = tile_off[tile + 1];
    float o0, o1, o2;
    igs_pixel_forward_core(x, y, tile_gid, kb, ke, (const unsigned char*)0, mx, my, cA, cB, cC, rad, op, r0, r1,
                           r2, smooth, &o0, &o1, &o2);
    const size_t base = ((size_t)y * (size_t)W + (size_t)x) * 3;
    out_img[base + 0] = o0;
    out_img[base + 1] = o1;
    out_img[base + 2] = o2;
}

// Same tiling as raster_kernel_tile_forward_blk, but also emits the auxiliary tensors that let
// raster_kernel_tile_backward_chunk skip its forward pass (see IgsFwdAux).
IGS_DEVICE void raster_kernel_tile_forward_blk_aux(int W, int H, int tiles_x, const int* __restrict__ tile_off,
                                                   const int* __restrict__ tile_gid,
                                                   const float* __restrict__ mx, const float* __restrict__ my,
                                                   const float* __restrict__ cA, const float* __restrict__ cB,
                                                   const float* __restrict__ cC, const float* __restrict__ rad,
                                                   const float* __restrict__ op, const float* __restrict__ r0,
                                                   const float* __restrict__ r1, const float* __restrict__ r2,
                                                   int smooth, float* __restrict__ out_img,
                                                   float* __restrict__ tbnd, int* __restrict__ stp,
                                                   unsigned int* __restrict__ hf, int hf_stride) {
    const int tile = blockIdx.y * tiles_x + blockIdx.x;
    const int lx = threadIdx.x & 15, ly = threadIdx.x >> 4;
    const int x = blockIdx.x * 16 + lx, y = blockIdx.y * 16 + ly;
    const int kb = tile_off[tile], ke = tile_off[tile + 1];
    // The hit mask is a per-tile OR across the 256 pixels of this block, so it is accumulated in
    // shared memory (one atomicOr per accepted slot per pixel, no global traffic) and flushed once.
    __shared__ unsigned int hsm[IGS_AUX_CAP];
    for (int s = threadIdx.x; s < IGS_AUX_CAP; s += 256) hsm[s] = 0u;
    __syncthreads();
    if (x < W && y < H) {
        IgsFwdAux aux;
        aux.tbnd = tbnd;
        aux.stp = stp;
        aux.hf = hsm;
        aux.hf_base = 0;
        aux.pix = y * W + x;
        float o0, o1, o2;
        igs_pixel_forward_core_t<true>(x, y, tile_gid, kb, ke, (const unsigned char*)0, mx, my, cA, cB, cC, rad, op,
                                       r0, r1, r2, smooth, &o0, &o1, &o2, &aux);
        const size_t base = ((size_t)y * (size_t)W + (size_t)x) * 3;
        out_img[base + 0] = o0;
        out_img[base + 1] = o1;
        out_img[base + 2] = o2;
    }
    __syncthreads();
    {
        unsigned int* hb = hf + (size_t)tile * (size_t)hf_stride;
        for (int s = threadIdx.x; s < IGS_AUX_CAP; s += 256) hb[s] = hsm[s];
    }
}

IGS_DEVICE void raster_kernel_tile_backward(int W, int H, int tiles_x, const int* __restrict__ tile_off,
                                            const int* __restrict__ tile_gid,
                                            const float* __restrict__ mx, const float* __restrict__ my,
                                            const float* __restrict__ cA, const float* __restrict__ cB,
                                            const float* __restrict__ cC,
                                            const float* __restrict__ rad, const float* __restrict__ op,
                                            const float* __restrict__ r0, const float* __restrict__ r1,
                                            const float* __restrict__ r2, int smooth,
                                            const float* __restrict__ d_out,
                                            float* __restrict__ dcol, float* __restrict__ dop,
                                            float* __restrict__ dm2d, float* __restrict__ dconic,
                                            float* __restrict__ dm2d_abs, unsigned char* __restrict__ hit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;
    const int x = idx % W, y = idx / W;
    const int tile = (y >> 4) * tiles_x + (x >> 4);
    const int kb = tile_off[tile], ke = tile_off[tile + 1];
    igs_pixel_backward_full(W, x, y, tile_gid, kb, ke, (const unsigned char*)0, mx, my, cA, cB, cC, rad, op, r0,
                            r1, r2, smooth, d_out, dcol, dop, dm2d, dconic, dm2d_abs, hit);
}