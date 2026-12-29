// raster_bwd_smem.cuh — tiled rasterizer backward with per-tile SMEM reduction (CUDA only).
//
// Why this exists (measured on RTX 4090 D, 1920x1080 / N=200k / 322 gaussians per tile):
//   the original per-pixel backward issues 11 global fp32 atomics per blended gaussian
//   (3 dcol + 1 dop + 3 dconic + 2 dm2d + 2 dm2d_abs). At ~322 blended gaussians/pixel that is
//   ~6.6e8 atomics per view, and every pixel of a 16x16 tile touches almost the same addresses,
//   so the L2 atomic pipeline saturates: 29.7 ms/view, of which 21.8 ms disappears when the
//   atomics are removed (ablation). expf recompute and the per-pixel stack cost ~nothing.
//
// Fix: one block per 16x16 tile, one thread per pixel, gradient accumulators live in SMEM and are
// indexed by the gaussian's slot in the tile list (slot = k - kb). A tile flushes once at the end,
// so global atomics drop by the tile-list length (~40x here) instead of once per pixel.
// The per-pixel math (stack, T chain, acceptance tests) is copied verbatim from
// igs_pixel_backward_full, so results differ only by fp32 summation order (the reference is an
// atomics scatter, i.e. already order-nondeterministic).
#pragma once
#include <cuda_runtime.h>

#include "raster_kernel.cuh"

#ifndef IGS_CUDA_SIM

#define IGS_BWD_FIELDS 11   // dcol[3] dop[1] dconic[3] dm2d[2] dm2d_abs[2]
#define IGS_BWD_CAP 896     // tile-list slots held in SMEM (~42 KB); longer lists use the ref path

static __global__ void __launch_bounds__(256)
raster_kernel_tile_backward_smem(int W, int H, int tiles_x, const int* __restrict__ tile_off,
                                 const int* __restrict__ tile_gid, const float* __restrict__ mx,
                                 const float* __restrict__ my, const float* __restrict__ cA,
                                 const float* __restrict__ cB, const float* __restrict__ cC,
                                 const float* __restrict__ rad, const float* __restrict__ op,
                                 const float* __restrict__ r0, const float* __restrict__ r1,
                                 const float* __restrict__ r2, int smooth, const float* __restrict__ d_out,
                                 float* __restrict__ dcol, float* __restrict__ dop, float* __restrict__ dm2d,
                                 float* __restrict__ dconic, float* __restrict__ dm2d_abs,
                                 unsigned char* __restrict__ hit) {
    __shared__ float acc[IGS_BWD_CAP][IGS_BWD_FIELDS];
    __shared__ unsigned int hf[IGS_BWD_CAP];  // bit0 = contributed, bit1 = upstream kCov2DMaxTHit

    const int tile = blockIdx.x;
    const int kb = tile_off[tile], ke = tile_off[tile + 1];
    const int len = ke - kb;
    const int lx = threadIdx.x, ly = threadIdx.y;  // 0..15
    const int tid = ly * 16 + lx;
    const int px_i = (tile % tiles_x) * 16 + lx;
    const int py_i = (tile / tiles_x) * 16 + ly;
    const bool inside = px_i < W && py_i < H;

    if (len > IGS_BWD_CAP) {  // rare oversized tile: keep the reference behaviour
        if (inside)
            igs_pixel_backward_full(W, px_i, py_i, tile_gid, kb, ke, (const unsigned char*)0, mx, my, cA, cB, cC,
                                    rad, op, r0, r1, r2, smooth, d_out, dcol, dop, dm2d, dconic, dm2d_abs, hit);
        return;
    }

    for (int s = tid; s < IGS_BWD_CAP; s += 256) {
#pragma unroll
        for (int f = 0; f < IGS_BWD_FIELDS; f++) acc[s][f] = 0.f;
        hf[s] = 0u;
    }
    __syncthreads();

    if (inside) {
        const size_t base = ((size_t)py_i * (size_t)W + (size_t)px_i) * 3;
        const float d0 = d_out[base + 0], d1 = d_out[base + 1], d2 = d_out[base + 2];
        if (d0 != 0.f || d1 != 0.f || d2 != 0.f) {
            const float px = (float)px_i + 0.5f, py = (float)py_i + 0.5f;

            // ---- pass 1 (forward): final transmittance, stack depth, where the loop stops ----
            // No per-pixel stack array is materialised: the reverse pass reconstructs
            // T_before = T_after / (1 - alpha) instead of reading a spilled 96-entry stack.
            float T = 1.f;
            int cnt = 0, stopk = ke;
            for (int k = kb; k < ke; k++) {
                const int i = tile_gid[k];
                const float dx = px - mx[i], dy = py - my[i];
                if (!smooth && (fabsf(dx) > rad[i] || fabsf(dy) > rad[i])) continue;
                const float power = -0.5f * (cA[i] * dx * dx + 2.f * cB[i] * dx * dy + cC[i] * dy * dy);
                if (power > 0.f) continue;
                float a = op[i] * expf(power);
                if (!smooth) {
                    if (a < 1.f / 255.f) continue;
                    if (a > 0.99f) a = 0.99f;
                }
                if (cnt >= kMaxStack) {
                    stopk = k;
                    break;
                }
                cnt++;
                if (hit) {
                    atomicOr(&hf[k - kb], 1u);
                    if (T > 0.9f) atomicOr(&hf[k - kb], 2u);  // upstream kCov2DMaxTHit
                }
                T *= (1.f - a);
                if (!smooth && T < 1e-4f) {
                    stopk = k + 1;
                    break;
                }
            }

            // ---- pass 2 (reverse): same accepted set, gradients ---------------------------------
            // `Tr` is T_after of the entry being processed; T_before is recovered by division,
            // which reproduces the forward product to within a rounding step.
            float Tr = T, dT = 0.f;
            for (int k = stopk - 1; k >= kb; k--) {
                const int i = tile_gid[k];
                const int slot = k - kb;
                const float dx = px - mx[i], dy = py - my[i];
                if (!smooth && (fabsf(dx) > rad[i] || fabsf(dy) > rad[i])) continue;
                const float power = -0.5f * (cA[i] * dx * dx + 2.f * cB[i] * dx * dy + cC[i] * dy * dy);
                if (power > 0.f) continue;
                const float e = expf(power);
                float a = op[i] * e;
                if (!smooth) {
                    if (a < 1.f / 255.f) continue;
                    if (a > 0.99f) a = 0.99f;
                }
                const float Tbefore = Tr / (1.f - a);
                Tr = Tbefore;
                const float cdot = r0[i] * d0 + r1[i] * d1 + r2[i] * d2;
                atomicAdd(&acc[slot][0], Tbefore * a * d0);
                atomicAdd(&acc[slot][1], Tbefore * a * d1);
                atomicAdd(&acc[slot][2], Tbefore * a * d2);
                const float d_alpha = Tbefore * (cdot - dT);
                dT = a * cdot + (1.f - a) * dT;
                const float ap = op[i] * e;
                if (smooth || ap < 0.99f) {
                    atomicAdd(&acc[slot][3], d_alpha * e);
                    const float dpower = d_alpha * ap;
                    atomicAdd(&acc[slot][4], dpower * (-0.5f * dx * dx));
                    atomicAdd(&acc[slot][5], dpower * (-dx * dy));
                    atomicAdd(&acc[slot][6], dpower * (-0.5f * dy * dy));
                    const float gx2 = dpower * (cA[i] * dx + cB[i] * dy);
                    const float gy2 = dpower * (cB[i] * dx + cC[i] * dy);
                    atomicAdd(&acc[slot][7], gx2);
                    atomicAdd(&acc[slot][8], gy2);
                    if (dm2d_abs) {
                        atomicAdd(&acc[slot][9], fabsf(gx2));
                        atomicAdd(&acc[slot][10], fabsf(gy2));
                    }
                }
            }
        }
    }
    __syncthreads();

    // one flush per tile: 11 atomics per list entry instead of 11 per (entry, pixel)
    for (int s = tid; s < len; s += 256) {
        const int i = tile_gid[kb + s];
        if (acc[s][0] != 0.f) atomicAdd(&dcol[3 * i + 0], acc[s][0]);
        if (acc[s][1] != 0.f) atomicAdd(&dcol[3 * i + 1], acc[s][1]);
        if (acc[s][2] != 0.f) atomicAdd(&dcol[3 * i + 2], acc[s][2]);
        if (acc[s][3] != 0.f) atomicAdd(&dop[i], acc[s][3]);
        if (acc[s][4] != 0.f) atomicAdd(&dconic[3 * i + 0], acc[s][4]);
        if (acc[s][5] != 0.f) atomicAdd(&dconic[3 * i + 1], acc[s][5]);
        if (acc[s][6] != 0.f) atomicAdd(&dconic[3 * i + 2], acc[s][6]);
        if (acc[s][7] != 0.f) atomicAdd(&dm2d[2 * i + 0], acc[s][7]);
        if (acc[s][8] != 0.f) atomicAdd(&dm2d[2 * i + 1], acc[s][8]);
        if (dm2d_abs) {
            if (acc[s][9] != 0.f) atomicAdd(&dm2d_abs[2 * i + 0], acc[s][9]);
            if (acc[s][10] != 0.f) atomicAdd(&dm2d_abs[2 * i + 1], acc[s][10]);
        }
        if (hit && hf[s] != 0u) hit[i] |= (unsigned char)hf[s];
    }
}

// Launch: one block per 16x16 tile.
static inline void igs_tile_backward_smem_launch(int W, int H, int tiles_x, const int* tile_off,
                                                 const int* tile_gid, const float* mx, const float* my,
                                                 const float* cA, const float* cB, const float* cC, const float* rad,
                                                 const float* op, const float* r0, const float* r1,
                                                 const float* r2, int smooth, const float* d_out, float* dcol,
                                                 float* dop, float* dm2d, float* dconic, float* dm2d_abs,
                                                 unsigned char* hit) {
    const dim3 grid(tiles_x * ((H + 15) / 16));
    const dim3 block(16, 16);
    raster_kernel_tile_backward_smem<<<grid, block>>>(W, H, tiles_x, tile_off, tile_gid, mx, my, cA, cB, cC, rad, op,
                                                      r0, r1, r2, smooth, d_out, dcol, dop, dm2d, dconic, dm2d_abs,
                                                      hit);
}

#endif  // IGS_CUDA_SIM
