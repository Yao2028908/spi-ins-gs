// raster_rec.cuh — record-based (AoS) tile rasterizer: forward + backward, CUDA only.
//
// Why this exists (measured on RTX 4090 D, 1200x1200, batched 4 views, ~230k gaussians):
//   raster_kernel_tile_backward_chunk   8.28 ms/view   (66% of all GPU time)
//   raster_kernel_tile_forward_blk      1.71 ms/view
// The default chunk kernel already folds the 11 per-pixel partials across the block, so global
// atomics are only 11 per slot per tile — the cost is elsewhere: its transposed reduction needs TWO
// __syncthreads() per slot, i.e. ~80 block-wide barriers per tile, which serialises every warp. It
// also re-reads ten separate attribute arrays through a per-slot indirection (tile_gid[k]).
//
// This file keeps the proven numerical structure (exact forward product for T, chunk boundaries,
// reverse walk with T_after/(1-alpha) inside a chunk) and changes the three structural costs:
//
//   1. AoS records. k_pack_records builds one 48-byte record per pair slot (tile-contiguous), so the
//      inner loop issues three 16-byte vector loads broadcast to the whole block instead of ten
//      scalar indirect loads per (pixel, pair).
//
//   2. Barriers per chunk, not per slot. The 32 lanes of a warp reduce their 11 partials with
//      __shfl_down_sync and lane 0 adds into a per-chunk SMEM accumulator, so a 64-slot chunk needs
//      two barriers in total (clear, then flush) instead of 2*64. Global atomics per tile drop from
//      11*len*pixels to 11*len.
//
//   3. No per-pixel stack array. The reference spills 1152 B/thread to local memory (kMaxStack=96 x
//      3 arrays x 4 B). Here T lives in registers plus one SMEM row per chunk boundary.
//
// Numerics: __expf is used in pass 1 and pass 2 of the same slot, so alpha is bit-identical between
// them and T_before is a forward product divided back inside one chunk of IGS_REC_CH slots (the
// chunk kernel does the same over 256 slots and matches the reference to ~1e-6 relative). The only
// deviation from the reference is __expf vs expf (<=2 ulp), far below the loss noise.
//
// `smooth` (the debug path that disables every acceptance test) is not supported here: the caller
// must fall back to the reference kernels when it is set.
#pragma once

#ifndef IGS_CUDA_SIM

#include <cuda_runtime.h>

#include "raster_kernel.cuh"

#define IGS_REC_CH 64    // slots per accumulation chunk (one flush + two barriers per chunk)
#define IGS_REC_NC 8     // chunks handled here (512 slots); longer lists use the reference path
#define IGS_REC_F 11     // dcol[3] dop[1] dconic[3] dm2d[2] dm2d_abs[2]

// ---------------------------------------------------------------------------
// AoS record build: one 48-byte record per pair slot, tile-contiguous.
// ---------------------------------------------------------------------------
static __global__ void k_pack_records(int np, const int* __restrict__ gid, const float* __restrict__ mx,
                                      const float* __restrict__ my, const float* __restrict__ cA,
                                      const float* __restrict__ cB, const float* __restrict__ cC,
                                      const float* __restrict__ rad, const float* __restrict__ op,
                                      const float* __restrict__ r0, const float* __restrict__ r1,
                                      const float* __restrict__ r2, float4* __restrict__ rec) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= np) return;
    const int i = gid[k];
    float4* o = rec + (size_t)k * 3;
    o[0] = make_float4(mx[i], my[i], cA[i], cB[i]);
    o[1] = make_float4(cC[i], op[i], rad[i], 0.f);
    o[2] = make_float4(r0[i], r1[i], r2[i], 0.f);
}

// ---------------------------------------------------------------------------
// Forward: one block per 16x16 tile, one thread per pixel. Also writes, per pixel, the final
// transmittance and the number of pair slots consumed, so the backward pass can bound its scan to
// the accepted prefix instead of the whole tile list.
// ---------------------------------------------------------------------------
static __global__ void __launch_bounds__(256)
raster_kernel_fwd_rec(int W, int H, int tiles_x, const int* __restrict__ tile_off,
                      const float4* __restrict__ rec, float* __restrict__ out, float* __restrict__ tfin,
                      int* __restrict__ stopp) {
    const int tile = blockIdx.y * tiles_x + blockIdx.x;
    const int lx = threadIdx.x & 15, ly = threadIdx.x >> 4;
    const int x = blockIdx.x * 16 + lx, y = blockIdx.y * 16 + ly;
    if (x >= W || y >= H) return;
    const int kb = tile_off[tile], ke = tile_off[tile + 1];

    const float px = (float)x + 0.5f, py = (float)y + 0.5f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, T = 1.f;
    int cnt = 0, stop = ke - kb;
    for (int k = kb; k < ke; k++) {
        const float4* r = rec + (size_t)k * 3;
        const float4 a = __ldg(r), b = __ldg(r + 1), c = __ldg(r + 2);
        const float dx = px - a.x, dy = py - a.y;
        if (fabsf(dx) > b.z || fabsf(dy) > b.z) continue;
        const float power = -0.5f * (a.z * dx * dx + 2.f * a.w * dx * dy + b.x * dy * dy);
        if (power > 0.f) continue;
        float al = b.y * __expf(power);
        if (al < 1.f / 255.f) continue;
        if (al > 0.99f) al = 0.99f;
        if (cnt >= kMaxStack) {  // forward and backward must stop at the same slot
            stop = k - kb;
            break;
        }
        cnt++;
        o0 += T * al * c.x;
        o1 += T * al * c.y;
        o2 += T * al * c.z;
        T *= (1.f - al);
        if (T < 1e-4f) {
            stop = k + 1 - kb;
            break;
        }
    }
    const size_t p = (size_t)y * (size_t)W + (size_t)x;
    out[p * 3 + 0] = o0;
    out[p * 3 + 1] = o1;
    out[p * 3 + 2] = o2;
    tfin[p] = T;
    stopp[p] = stop;
}

// ---------------------------------------------------------------------------
// Backward: one block per 16x16 tile, one thread per pixel.
// ---------------------------------------------------------------------------
static __global__ void __launch_bounds__(256)
raster_kernel_bwd_rec(int W, int H, int tiles_x, const int* __restrict__ tile_off,
                      const int* __restrict__ tile_gid, const float4* __restrict__ rec,
                      const float* __restrict__ d_out, const float* __restrict__ tfin,
                      const int* __restrict__ stopp, const float* __restrict__ mx, const float* __restrict__ my,
                      const float* __restrict__ cA, const float* __restrict__ cB, const float* __restrict__ cC,
                      const float* __restrict__ rad, const float* __restrict__ op, const float* __restrict__ r0,
                      const float* __restrict__ r1, const float* __restrict__ r2, float* __restrict__ dcol,
                      float* __restrict__ dop, float* __restrict__ dm2d, float* __restrict__ dconic,
                      float* __restrict__ dm2d_abs, unsigned char* __restrict__ hit) {
    // Exact transmittance at every chunk boundary (forward product), then gradients walk the same
    // chunks in reverse, recovering T_before = T_after/(1-alpha) inside one chunk.
    __shared__ float Tbnd[IGS_REC_NC + 1][256];
    __shared__ float acc[IGS_REC_CH][IGS_REC_F];
    __shared__ unsigned int hf[IGS_REC_CH];
    __shared__ int s_stopmax;

    const int tile = blockIdx.y * tiles_x + blockIdx.x;
    const int lx = threadIdx.x & 15, ly = threadIdx.x >> 4;
    const int tid = ly * 16 + lx;
    const int x = blockIdx.x * 16 + lx, y = blockIdx.y * 16 + ly;
    const int kb = tile_off[tile], ke = tile_off[tile + 1];
    const bool inside = (x < W && y < H);

    float d0 = 0.f, d1 = 0.f, d2 = 0.f;
    int stop = 0;
    if (inside) {
        const size_t p = (size_t)y * (size_t)W + (size_t)x;
        d0 = d_out[p * 3 + 0];
        d1 = d_out[p * 3 + 1];
        d2 = d_out[p * 3 + 2];
        stop = stopp[p];
        if (d0 == 0.f && d1 == 0.f && d2 == 0.f) stop = 0;
    }
    const bool work = inside && stop > 0;

    if (tid == 0) s_stopmax = 0;
    __syncthreads();
    if (stop > 0) atomicMax(&s_stopmax, stop);
    __syncthreads();
    const int stopmax = s_stopmax;
    if (stopmax <= 0) return;
    if (stopmax > IGS_REC_CH * IGS_REC_NC) {  // very long tile list: reference behaviour for this tile
        if (inside)
            igs_pixel_backward_full(W, x, y, tile_gid, kb, ke, (const unsigned char*)0, mx, my, cA, cB, cC, rad, op,
                                    r0, r1, r2, 0, d_out, dcol, dop, dm2d, dconic, dm2d_abs, hit);
        return;
    }

    const float px = (float)x + 0.5f, py = (float)y + 0.5f;
    const unsigned lane = (unsigned)threadIdx.x & 31u;
    const int nch = (stopmax + IGS_REC_CH - 1) / IGS_REC_CH;

    // ---- pass 1: forward product, exact T at every chunk boundary --------------------------------
    if (work) {
        float T = 1.f;
        int cnt = 0;
        int done = nch;
        for (int c = 0; c < nch; c++) {
            const int c1 = min((c + 1) * IGS_REC_CH, stopmax);
            bool broke = false;
            for (int j = c * IGS_REC_CH; j < c1; j++) {
                if (j >= stop) continue;
                const float4* r = rec + (size_t)(kb + j) * 3;
                const float4 a = __ldg(r), b = __ldg(r + 1), c3 = __ldg(r + 2);
                const float dx = px - a.x, dy = py - a.y;
                if (fabsf(dx) > b.z || fabsf(dy) > b.z) continue;
                const float power = -0.5f * (a.z * dx * dx + 2.f * a.w * dx * dy + b.x * dy * dy);
                if (power > 0.f) continue;
                float al = b.y * __expf(power);
                if (al < 1.f / 255.f) continue;
                if (al > 0.99f) al = 0.99f;
                if (cnt >= kMaxStack) {
                    broke = true;
                    break;
                }
                cnt++;
                T *= (1.f - al);
                if (T < 1e-4f) {
                    broke = true;
                    break;
                }
            }
            Tbnd[c + 1][tid] = T;
            if (broke) {
                done = c + 1;
                break;
            }
        }
        for (int c = done + 1; c <= nch; c++) Tbnd[c][tid] = T;
    } else {
        for (int c = 0; c <= nch; c++) Tbnd[c][tid] = 1.f;
    }
    __syncthreads();

    // ---- pass 2: reverse, chunk by chunk -------------------------------------------------------
    float dT = 0.f;
    for (int c = nch - 1; c >= 0; c--) {
        const int c0 = c * IGS_REC_CH;
        const int c1 = min(c0 + IGS_REC_CH, stopmax);
        const int nsl = c1 - c0;
        for (int s = tid; s < nsl; s += 256) {
#pragma unroll
            for (int f = 0; f < IGS_REC_F; f++) acc[s][f] = 0.f;
            hf[s] = 0u;
        }
        __syncthreads();

        float Tr = Tbnd[c + 1][tid];
        for (int j = c1 - 1; j >= c0; j--) {
            float g[IGS_REC_F];
#pragma unroll
            for (int f = 0; f < IGS_REC_F; f++) g[f] = 0.f;
            bool acc_j = false, thit = false;
            if (work && j < stop) {
                const float4* r = rec + (size_t)(kb + j) * 3;
                const float4 a = __ldg(r), b = __ldg(r + 1), c3 = __ldg(r + 2);
                const float dx = px - a.x, dy = py - a.y;
                if (fabsf(dx) <= b.z && fabsf(dy) <= b.z) {
                    const float power = -0.5f * (a.z * dx * dx + 2.f * a.w * dx * dy + b.x * dy * dy);
                    if (power <= 0.f) {
                        const float e = __expf(power);
                        const float ap = b.y * e;
                        if (ap >= 1.f / 255.f) {
                            const float al = ap > 0.99f ? 0.99f : ap;
                            const float Tbefore = Tr / (1.f - al);  // T_after -> T_before
                            Tr = Tbefore;
                            acc_j = true;
                            thit = Tbefore > 0.9f;
                            const float cdot = c3.x * d0 + c3.y * d1 + c3.z * d2;
                            g[0] = Tbefore * al * d0;
                            g[1] = Tbefore * al * d1;
                            g[2] = Tbefore * al * d2;
                            const float d_alpha = Tbefore * (cdot - dT);
                            dT = al * cdot + (1.f - al) * dT;
                            if (ap < 0.99f) {
                                g[3] = d_alpha * e;
                                const float dpower = d_alpha * ap;
                                g[4] = dpower * (-0.5f * dx * dx);
                                g[5] = dpower * (-dx * dy);
                                g[6] = dpower * (-0.5f * dy * dy);
                                const float gx2 = dpower * (a.z * dx + a.w * dy);
                                const float gy2 = dpower * (a.w * dx + b.x * dy);
                                g[7] = gx2;
                                g[8] = gy2;
                                g[9] = fabsf(gx2);
                                g[10] = fabsf(gy2);
                            }
                        }
                    }
                }
            }
            // Warp reduction first: 256-way SMEM atomic conflicts become 8-way.
#ifdef IGS_REC_NOWARP
            if (acc_j) {
#pragma unroll
                for (int f = 0; f < IGS_REC_F; f++)
                    if (g[f] != 0.f) atomicAdd(&acc[j - c0][f], g[f]);
                atomicOr(&hf[j - c0], 1u | (thit ? 2u : 0u));
            }
#else
            if (__any_sync(0xffffffffu, acc_j)) {
                const unsigned b1 = __ballot_sync(0xffffffffu, acc_j);
                const unsigned b2 = __ballot_sync(0xffffffffu, acc_j && thit);
#pragma unroll
                for (int f = 0; f < IGS_REC_F; f++) {
                    float v = g[f];
                    v += __shfl_down_sync(0xffffffffu, v, 16);
                    v += __shfl_down_sync(0xffffffffu, v, 8);
                    v += __shfl_down_sync(0xffffffffu, v, 4);
                    v += __shfl_down_sync(0xffffffffu, v, 2);
                    v += __shfl_down_sync(0xffffffffu, v, 1);
                    if (lane == 0 && v != 0.f) atomicAdd(&acc[j - c0][f], v);
                }
                if (lane == 0) atomicOr(&hf[j - c0], (b1 ? 1u : 0u) | (b2 ? 2u : 0u));
            }
#endif
        }
        __syncthreads();

        // One flush per chunk: global atomics per tile drop from 11*len*pixels to 11*len.
        for (int s = tid; s < nsl; s += 256) {
            if (hf[s] == 0u) continue;
            const int i = tile_gid[kb + c0 + s];
            atomicAdd(&dcol[3 * i + 0], acc[s][0]);
            atomicAdd(&dcol[3 * i + 1], acc[s][1]);
            atomicAdd(&dcol[3 * i + 2], acc[s][2]);
            atomicAdd(&dop[i], acc[s][3]);
            atomicAdd(&dconic[3 * i + 0], acc[s][4]);
            atomicAdd(&dconic[3 * i + 1], acc[s][5]);
            atomicAdd(&dconic[3 * i + 2], acc[s][6]);
            atomicAdd(&dm2d[2 * i + 0], acc[s][7]);
            atomicAdd(&dm2d[2 * i + 1], acc[s][8]);
            if (dm2d_abs) {
                atomicAdd(&dm2d_abs[2 * i + 0], acc[s][9]);
                atomicAdd(&dm2d_abs[2 * i + 1], acc[s][10]);
            }
            if (hit) hit[i] |= (unsigned char)hf[s];
        }
        __syncthreads();
    }
}

// ---- launch helpers -------------------------------------------------------
static inline void igs_rec_pack_launch(int np, const int* gid, const float* mx, const float* my,
                                       const float* cA, const float* cB, const float* cC, const float* rad,
                                       const float* op, const float* r0, const float* r1, const float* r2,
                                       float4* rec) {
    if (np <= 0) return;
    k_pack_records<<<(np + 255) / 256, 256>>>(np, gid, mx, my, cA, cB, cC, rad, op, r0, r1, r2, rec);
}

static inline void igs_rec_fwd_launch(int W, int H, int tiles_x, const int* tile_off, const float4* rec,
                                      float* out, float* tfin, int* stopp) {
    const dim3 grid((unsigned)tiles_x, (unsigned)((H + 15) / 16));
    raster_kernel_fwd_rec<<<grid, 256>>>(W, H, tiles_x, tile_off, rec, out, tfin, stopp);
}

static inline void igs_rec_bwd_launch(int W, int H, int tiles_x, const int* tile_off, const int* tile_gid,
                                      const float4* rec, const float* d_out, const float* tfin, const int* stopp,
                                      const float* mx, const float* my, const float* cA, const float* cB,
                                      const float* cC, const float* rad, const float* op, const float* r0,
                                      const float* r1, const float* r2, float* dcol, float* dop, float* dm2d,
                                      float* dconic, float* dm2d_abs, unsigned char* hit) {
    const dim3 grid((unsigned)tiles_x, (unsigned)((H + 15) / 16));
    raster_kernel_bwd_rec<<<grid, 256>>>(W, H, tiles_x, tile_off, tile_gid, rec, d_out, tfin, stopp, mx, my, cA, cB,
                                         cC, rad, op, r0, r1, r2, dcol, dop, dm2d, dconic, dm2d_abs, hit);
}

#endif  // IGS_CUDA_SIM
