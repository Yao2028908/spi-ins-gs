// raster_bwd_chunk.cuh — transposed (chunk-parallel) tiled rasterizer backward, CUDA only.
//
// Problem it solves (measured, RTX 4090 D, 1920x1080 / N=200k / 322 gaussians per tile):
//   the per-pixel backward emits 11 global fp32 atomics per blended gaussian
//   (3 dcol + 1 dop + 3 dconic + 2 dm2d + 2 dm2d_abs) -> ~6.6e8 atomics per view, and the 256
//   pixels of a tile hit the same addresses (same gaussian), so the L2 atomic pipeline saturates:
//   ablation shows 78% of the 29.7 ms stage disappears when the atomics are removed.
//   Reducing into SMEM per tile does not help either: shared-memory atomics serialise on the same
//   256-way bank conflict (measured 20.7 ms, worse than the reference at 4K).
//
// Fix: transpose the loop. The gaussian list of a tile is *shared* by all 256 pixels, so iterate
// the list chunk by chunk with all pixels stepping over the same slot at the same time:
//   * per (pixel, slot) contributions stay in registers,
//   * one warp tree-reduction (5 shuffles) folds the 11 fields of 32 pixels,
//   * only lane 0 of each of the 8 warps writes to global -> 8*11 = 88 atomics per slot instead of
//     256*11 = 2816, i.e. 32x fewer atomics, and no address is hit by more than 8 threads.
// Reverse order is required (the dL/dT chain runs backwards), so the forward transmittance of
// every pixel at every chunk boundary is cached in SMEM by a cheap forward pass first, and the
// per-entry T_before is recovered by T_after / (1 - alpha) instead of by a 96-entry stack.
//
// The per-entry acceptance tests, the T chain, the hit flags and the gradient formulas are the
// same ones as in igs_pixel_backward_full; results differ only by fp32 reassociation (and by the
// division above), which is the same order of nondeterminism the atomic scatter already had.
#pragma once

#include <cstdlib>
#include <cuda_runtime.h>

#include "raster_kernel.cuh"

#ifndef IGS_CUDA_SIM

#define IGS_BWD_CAP 2048    // max tile-list length handled here (longer lists use the ref path)
#define IGS_BWD_C 2048      // slots per chunk (single chunk = no boundary values); larger chunks -> fewer Tbnd rows -> SMEM for 2 sred buffers
#define IGS_BWD_NCH (IGS_BWD_CAP / IGS_BWD_C)
#define IGS_BWD_F 11
// #define IGS_EXT_VERIFY 1

// Build-time ablation switches (timing only; the results are wrong when any of them is set):
//   -DIGS_BWD_NOPASS1   skip the forward pass-1 (Tbnd := 1)
//   -DIGS_BWD_NOSHUFFLE skip the 5-shuffle warp reduction
//   -DIGS_BWD_NOATOMIC  skip the global atomic flush
//   -DIGS_BWD_LEGACY_SHUFFLE  use the old per-warp shuffle reduction instead of the transposed one
//   -DIGS_BWD_P1ONLY    run pass 1 only (no gradient work)
//   -DIGS_BWD_P2ONLY    run pass 2 only (mask forced to all-hit)
// They isolate where the stage time goes when no performance counters are available.

template <bool BALLOT, bool EXT>
static __global__ void __launch_bounds__(256)
raster_kernel_tile_backward_chunk(int W, int H, int tiles_x, const int* __restrict__ tile_off,
                                  const int* __restrict__ tile_gid, const float* __restrict__ mx,
                                  const float* __restrict__ my, const float* __restrict__ cA,
                                  const float* __restrict__ cB, const float* __restrict__ cC,
                                  const float* __restrict__ rad, const float* __restrict__ op,
                                  const float* __restrict__ r0, const float* __restrict__ r1,
                                  const float* __restrict__ r2, int smooth, const float* __restrict__ d_out,
                                  float* __restrict__ dcol, float* __restrict__ dop, float* __restrict__ dm2d,
                                  float* __restrict__ dconic, float* __restrict__ dm2d_abs,
                                  unsigned char* __restrict__ hit, const float* __restrict__ tbnd_ext,
                                  const int* __restrict__ stp_ext, const unsigned int* __restrict__ hf_ext) {
    static_assert(IGS_AUX_C == IGS_BWD_C && IGS_AUX_NCH == IGS_BWD_NCH && IGS_AUX_CAP == IGS_BWD_CAP,
                  "fwd aux layout must match the chunk kernel");
    __shared__ float Tbnd[IGS_BWD_NCH + 1][256];  // per-pixel T at each chunk boundary
    __shared__ unsigned int hf[IGS_BWD_CAP];      // per-slot hit flags (bit0 contrib, bit1 T>0.9)
#ifdef IGS_EXT_VERIFY
    __shared__ unsigned int hfv[IGS_BWD_CAP];
    __shared__ float Tbndv[IGS_BWD_NCH + 1][256];
    __shared__ int stpv[256];
#endif
#ifndef IGS_BWD_LEGACY_SHUFFLE
    __shared__ float sred[IGS_BWD_F][256];        // per-pixel partials, transposed for the reduction
#endif

    const int tile = blockIdx.x;
    const int kb = tile_off[tile], ke = tile_off[tile + 1];
    const int len = ke - kb;
    const int lx = threadIdx.x, ly = threadIdx.y;  // 0..15
    const int tid = ly * 16 + lx;
    const int px_i = (tile % tiles_x) * 16 + lx;
    const int py_i = (tile / tiles_x) * 16 + ly;
    const bool inside = px_i < W && py_i < H;

    if (len > IGS_BWD_CAP || smooth) {  // oversized list or the smooth (debug) path: reference kernel
        if (inside)
            igs_pixel_backward_full(W, px_i, py_i, tile_gid, kb, ke, (const unsigned char*)0, mx, my, cA, cB, cC,
                                    rad, op, r0, r1, r2, smooth, d_out, dcol, dop, dm2d, dconic, dm2d_abs, hit);
        return;
    }
    const int nchunk = (len + IGS_BWD_C - 1) / IGS_BWD_C;

    if (!EXT)
        for (int s = tid; s < IGS_BWD_CAP; s += 256) hf[s] = 0u;
#ifdef IGS_EXT_VERIFY
    for (int s = tid; s < IGS_BWD_CAP; s += 256) hf[s] = 0u;  // pass 1 reruns: start clean
#endif
    __syncthreads();  // hf is cleared cooperatively but written per-slot by all pixels

    const size_t base = ((size_t)py_i * (size_t)W + (size_t)px_i) * 3;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f;
    if (inside) {
        d0 = d_out[base + 0];
        d1 = d_out[base + 1];
        d2 = d_out[base + 2];
    }
    const float px = (float)px_i + 0.5f, py = (float)py_i + 0.5f;
    const bool work = inside && (d0 != 0.f || d1 != 0.f || d2 != 0.f);

    // ---------- pass 1 (forward): transmittance at every chunk boundary, break index, hit flags ----
    // The BALLOT variant keeps the per-pixel arithmetic bit-identical but makes the slot loop
    // block-uniform and lets one warp contribute a single word per slot, so the SMEM atomicOr count
    // drops 32x (it was 2 per accepted slot per pixel, all hammering the same address).
    int stp = kb;
#ifdef IGS_EXT_VERIFY
    const bool ext_mode = false;  // run pass 1, compare afterwards
#else
    const bool ext_mode = EXT;
#endif
    if (ext_mode) {
        // The forward already ran this pixel's transmittance chain and recorded everything pass 1
        // would produce: skip it entirely (no second cull/expf/T chain over the tile list).
        const int pix = inside ? (py_i * W + px_i) : 0;
        for (int s = tid; s < len; s += 256) hf[s] = hf_ext[(size_t)tile * IGS_BWD_CAP + s];
        for (int c = 0; c <= nchunk; c++) Tbnd[c][tid] = tbnd_ext[(size_t)pix * (IGS_BWD_NCH + 1) + c];
        stp = stp_ext[pix];
    } else if (BALLOT) {
        float T = 1.f;
        int cnt = 0;
        bool active = work;
        int rel_end = 0;
        stp = ke;
        for (int c = 0; c <= nchunk; c++) Tbnd[c][tid] = 1.f;
        for (int k = kb; k < ke; k++) {
            if (__all_sync(0xffffffffu, !active)) break;  // uniform across the warp -> safe exit
            const int i = tile_gid[k];
            const float dx = px - mx[i], dy = py - my[i];
            const bool nbr = !(fabsf(dx) > rad[i] || fabsf(dy) > rad[i]);   // `near` is a macro in windows.h
            float power = 0.f;
            if (active && nbr) power = -0.5f * (cA[i] * dx * dx + 2.f * cB[i] * dx * dy + cC[i] * dy * dy);
            float a = 0.f;
            bool acc = false;
            if (active && nbr && power <= 0.f) {
                a = op[i] * expf(power);
                if (a >= 1.f / 255.f) {
                    if (a > 0.99f) a = 0.99f;
                    if (cnt >= kMaxStack) {
                        stp = k;
                        active = false;
                    } else {
                        acc = true;
                    }
                }
            }
            const unsigned bal = __ballot_sync(0xffffffffu, acc);
            const unsigned bal2 = __ballot_sync(0xffffffffu, acc && T > 0.9f);
            if (acc) {
                cnt++;
                T *= (1.f - a);
                if (T < 1e-4f) {
                    stp = k + 1;
                    active = false;
                }
            }
            if ((tid & 31) == 0 && (bal | bal2) != 0u)
                atomicOr(&hf[k - kb], (bal != 0u ? 1u : 0u) | (bal2 != 0u ? 2u : 0u));
            const int rel = k - kb + 1;
            rel_end = rel;
            if ((rel & (IGS_BWD_C - 1)) == 0) {
                const int cc = rel / IGS_BWD_C;
                if (cc <= nchunk) Tbnd[cc][tid] = T;
            }
        }
        for (int c = 1; c <= nchunk; c++)
            if (c * IGS_BWD_C >= rel_end) Tbnd[c][tid] = T;  // boundaries past the stop hold the chain tail
    } else {
        stp = kb;  // (outer variable: pass 2 must see it)
    #if defined(IGS_BWD_NOPASS1) || defined(IGS_BWD_P2ONLY)
        for (int s2 = tid; s2 < len; s2 += 256) hf[s2] = 1u;
        for (int c = 0; c <= nchunk; c++) Tbnd[c][tid] = 1.f;
        stp = ke;
    #else
    #ifdef IGS_BWD_NOPASS1
        for (int c = 0; c <= nchunk; c++) Tbnd[c][tid] = 1.f;
    #else
        if (work) {
            float T = 1.f;
            int cnt = 0, wb = 0;
            stp = ke;
            for (int c = 0; c < nchunk; c++) {
                const int kend1 = min(kb + (c + 1) * IGS_BWD_C, ke);
                bool broke = false;
                for (int k = kb + c * IGS_BWD_C; k < kend1; k++) {
                    const int i = tile_gid[k];
                    const float dx = px - mx[i], dy = py - my[i];
                    if (fabsf(dx) > rad[i] || fabsf(dy) > rad[i]) continue;
                    const float power = -0.5f * (cA[i] * dx * dx + 2.f * cB[i] * dx * dy + cC[i] * dy * dy);
                    if (power > 0.f) continue;
                    float a = op[i] * expf(power);
                    if (a < 1.f / 255.f) continue;
                    if (a > 0.99f) a = 0.99f;
                    if (cnt >= kMaxStack) {
                        stp = k;
                        broke = true;
                        break;
                    }
                    cnt++;
                    // always record: bit0 doubles as the per-slot occupancy mask for pass 2
                    atomicOr(&hf[k - kb], 1u);
                    if (T > 0.9f) atomicOr(&hf[k - kb], 2u);
                    T *= (1.f - a);
                    if (T < 1e-4f) {
                        stp = k + 1;
                        broke = true;
                        break;
                    }
                }
                Tbnd[c + 1][tid] = T;
                wb = c + 1;
                if (broke) break;
            }
            for (int c = wb + 1; c <= nchunk; c++) Tbnd[c][tid] = T;  // pixels that broke early hold T
        } else {
            for (int c = 0; c <= nchunk; c++) Tbnd[c][tid] = 1.f;
        }
    #endif  // IGS_BWD_NOPASS1
    #endif  // IGS_BWD_NOPASS1 || IGS_BWD_P2ONLY
    }


    __syncthreads();  // pass-1 hit/occupancy mask must be complete before pass 2 reads it
#ifdef IGS_EXT_VERIFY
    if (EXT) {
        const int pix = inside ? (py_i * W + px_i) : 0;
        const int pb = pix * (IGS_BWD_NCH + 1);
        const int exts = stp_ext[pix];
        float extb[IGS_BWD_NCH + 1];
        for (int c = 0; c <= IGS_BWD_NCH; c++) extb[c] = tbnd_ext[pb + c];
        for (int s = tid; s < len; s += 256) hfv[s] = hf_ext[(size_t)tile * IGS_BWD_CAP + s];
        __syncthreads();
        if (work) {
            int bad = 0;
            for (int c = 1; c <= nchunk; c++) {
                const float a = extb[c], b = Tbnd[c][tid];
                if (fabsf(a - b) > 1e-4f * fmaxf(1.f, fabsf(b))) bad |= 1;
            }
            if (exts != stp) bad |= 2;
            int sfirst = -1, sdir = 0, sv = 0, sn = 0;
            for (int s = 0; s < len; s++)
                if (hfv[s] != hf[s]) {
                    sfirst = s; sv = hfv[s]; sn = hf[s];
                    sdir = ((sv & ~sn) ? 1 : 0) | ((sn & ~sv) ? 2 : 0);
                    bad |= 4;
                    break;
                }
            if (bad & 3)
                printf("[vfy] tile=%d pix=%d len=%d nch=%d bad=%d ext_stp=%d stp=%d tb_ext=%.6g tb=%.6g\n", tile,
                       pix, len, nchunk, bad, exts, stp, extb[nchunk], Tbnd[nchunk][tid]);
            if (bad & 4)
                printf("[hf] tile=%d pix=%d len=%d s=%d extword=%d p1word=%d dir=%d\n", tile, pix, len, sfirst, sv,
                       sn, sdir);
        }
        __syncthreads();
    }
#endif

    // ---------- pass 2 (reverse, chunk-parallel): one slot per step for all 256 pixels -------------
    // Every pixel keeps its own dT / T registers; the 11 partials are folded across the warp and
    // only lane 0 of each warp touches global memory, which removes the same-address contention.
    // note: every thread of the block must run this loop, even the ones that contribute nothing
    // (pixels outside the image / with d_out == 0): __shfl_down_sync(0xffffffff) requires the whole
    // warp to arrive, so the "no contribution" case is a zero register value, not an early exit.
    float dT = 0.f;
#ifndef IGS_BWD_P1ONLY
    for (int c = nchunk - 1; c >= 0; c--) {
        float Tr = Tbnd[c + 1][tid];
        const int ksta = kb + c * IGS_BWD_C;
        const int kend = min(kb + (c + 1) * IGS_BWD_C, ke);
        for (int k = kend - 1; k >= ksta; k--) {
            if (hf[k - kb] == 0u) continue;  // empty slot (uniform across the block, so skips are safe)
            float r[IGS_BWD_F];
#pragma unroll
            for (int f = 0; f < IGS_BWD_F; f++) r[f] = 0.f;
            if (work && k < stp) {
                const int i = tile_gid[k];
                const float dx = px - mx[i], dy = py - my[i];
                bool ok = !(fabsf(dx) > rad[i] || fabsf(dy) > rad[i]);
                if (ok) {
                    const float power = -0.5f * (cA[i] * dx * dx + 2.f * cB[i] * dx * dy + cC[i] * dy * dy);
                    ok = power <= 0.f;
                    if (ok) {
                        const float e = expf(power);
                        float a = op[i] * e;
                        ok = a >= 1.f / 255.f;
                        if (ok) {
                            if (a > 0.99f) a = 0.99f;
                            const float Tbefore = Tr / (1.f - a);
                            Tr = Tbefore;

                            const float cdot = r0[i] * d0 + r1[i] * d1 + r2[i] * d2;
                            r[0] = Tbefore * a * d0;
                            r[1] = Tbefore * a * d1;
                            r[2] = Tbefore * a * d2;
                            const float d_alpha = Tbefore * (cdot - dT);
                            dT = a * cdot + (1.f - a) * dT;
                            const float ap = op[i] * e;
                            if (ap < 0.99f) {
                                r[3] = d_alpha * e;
                                const float dpower = d_alpha * ap;
                                r[4] = dpower * (-0.5f * dx * dx);
                                r[5] = dpower * (-dx * dy);
                                r[6] = dpower * (-0.5f * dy * dy);
                                const float gx2 = dpower * (cA[i] * dx + cB[i] * dy);
                                const float gy2 = dpower * (cB[i] * dx + cC[i] * dy);
                                r[7] = gx2;
                                r[8] = gy2;
                                if (dm2d_abs) {
                                    r[9] = fabsf(gx2);
                                    r[10] = fabsf(gy2);
                                }
                            }
                        }
                    }
                }
            }
#ifdef IGS_BWD_NORED
            (void)0;  // timing-only ablation: skip staging + reduction + atomics
#else
#ifndef IGS_BWD_LEGACY_SHUFFLE
            // Transposed reduction: park the 11 partials in SMEM, then let the 8 warps of the block
            // split the 11 fields (1-2 fields each). Per slot that is 55 shuffles for the whole block
            // instead of 8*55, and 11 global atomics instead of 88. The buffer alternates between
            // slots, so slot k+1 can stage while slot k is still being read: one barrier per slot.
            // Two barriers per slot. A double-buffered variant that needs only one was measured
            // 13-16% SLOWER (dynamic SMEM index + the zero-staging test cost more than the barrier).
#pragma unroll
            for (int f = 0; f < IGS_BWD_F; f++) sred[f][tid] = r[f];
            __syncthreads();
            {
                const int wid2 = tid >> 5, lane2 = tid & 31;
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    const int f = wid2 + g * 8;
                    if (f < IGS_BWD_F) {
                        float sm = sred[f][lane2] + sred[f][lane2 + 32] + sred[f][lane2 + 64] +
                                   sred[f][lane2 + 96] + sred[f][lane2 + 128] + sred[f][lane2 + 160] +
                                   sred[f][lane2 + 192] + sred[f][lane2 + 224];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffffu, sm, off);
                        if (lane2 == 0 && sm != 0.f) {
                            const int i = tile_gid[k];
                            switch (f) {
                                case 0: atomicAdd(&dcol[3 * i + 0], sm); break;
                                case 1: atomicAdd(&dcol[3 * i + 1], sm); break;
                                case 2: atomicAdd(&dcol[3 * i + 2], sm); break;
                                case 3: atomicAdd(&dop[i], sm); break;
                                case 4: atomicAdd(&dconic[3 * i + 0], sm); break;
                                case 5: atomicAdd(&dconic[3 * i + 1], sm); break;
                                case 6: atomicAdd(&dconic[3 * i + 2], sm); break;
                                case 7: atomicAdd(&dm2d[2 * i + 0], sm); break;
                                case 8: atomicAdd(&dm2d[2 * i + 1], sm); break;
                                case 9:
                                    if (dm2d_abs) atomicAdd(&dm2d_abs[2 * i + 0], sm);
                                    break;
                                default:
                                    if (dm2d_abs) atomicAdd(&dm2d_abs[2 * i + 1], sm);
                                    break;
                            }
                        }
                    }
                }
            }
            __syncthreads();
#else
            // warp tree reduction of the 11 fields (32 pixels -> lane 0)
#ifndef IGS_BWD_NOSHUFFLE
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (int f = 0; f < IGS_BWD_F; f++) r[f] += __shfl_down_sync(0xffffffffu, r[f], off);
#endif
#ifndef IGS_BWD_NOATOMIC
            if ((tid & 31) == 0) {
                const int i = tile_gid[k];
                if (r[0] != 0.f) atomicAdd(&dcol[3 * i + 0], r[0]);
                if (r[1] != 0.f) atomicAdd(&dcol[3 * i + 1], r[1]);
                if (r[2] != 0.f) atomicAdd(&dcol[3 * i + 2], r[2]);
                if (r[3] != 0.f) atomicAdd(&dop[i], r[3]);
                if (r[4] != 0.f) atomicAdd(&dconic[3 * i + 0], r[4]);
                if (r[5] != 0.f) atomicAdd(&dconic[3 * i + 1], r[5]);
                if (r[6] != 0.f) atomicAdd(&dconic[3 * i + 2], r[6]);
                if (r[7] != 0.f) atomicAdd(&dm2d[2 * i + 0], r[7]);
                if (r[8] != 0.f) atomicAdd(&dm2d[2 * i + 1], r[8]);
                if (dm2d_abs) {
                    if (r[9] != 0.f) atomicAdd(&dm2d_abs[2 * i + 0], r[9]);
                    if (r[10] != 0.f) atomicAdd(&dm2d_abs[2 * i + 1], r[10]);
                }
            }
#endif  // IGS_BWD_NOSHUFFLE
#endif  // IGS_BWD_LEGACY_SHUFFLE
#endif  // IGS_BWD_NORED
        }
    }
#endif  // IGS_BWD_P1ONLY
    __syncthreads();
    if (hit)  // flush the per-slot hit flags once per tile
        for (int s = tid; s < len; s += 256)
            if (hf[s] != 0u) hit[tile_gid[kb + s]] |= (unsigned char)hf[s];
}

// Launch: one block per 16x16 tile.
static inline void igs_tile_backward_chunk_launch(int W, int H, int tiles_x, const int* tile_off,
                                                  const int* tile_gid, const float* mx, const float* my,
                                                  const float* cA, const float* cB, const float* cC, const float* rad,
                                                  const float* op, const float* r0, const float* r1,
                                                  const float* r2, int smooth, const float* d_out, float* dcol,
                                                  float* dop, float* dm2d, float* dconic, float* dm2d_abs,
                                                  unsigned char* hit) {
    static int ballot = -1;
    if (ballot < 0) {
        const char* e = getenv("IGS_BWD_BALLOT");
        // measured: the ballot variant is ~4% SLOWER on real data (uniform slot loop scans the whole
        // 363-slot list instead of stopping near i=30), so the original per-pixel path stays default.
        ballot = (e && e[0] == '1') ? 1 : 0;
    }
    const dim3 grid(tiles_x * ((H + 15) / 16));
    const dim3 block(16, 16);
    if (ballot)
        raster_kernel_tile_backward_chunk<true, false><<<grid, block>>>(
            W, H, tiles_x, tile_off, tile_gid, mx, my, cA, cB, cC, rad, op, r0, r1, r2, smooth, d_out, dcol, dop,
            dm2d, dconic, dm2d_abs, hit, (const float*)nullptr, (const int*)nullptr, (const unsigned int*)nullptr);
    else
        raster_kernel_tile_backward_chunk<false, false><<<grid, block>>>(
            W, H, tiles_x, tile_off, tile_gid, mx, my, cA, cB, cC, rad, op, r0, r1, r2, smooth, d_out, dcol, dop,
            dm2d, dconic, dm2d_abs, hit, (const float*)nullptr, (const int*)nullptr, (const unsigned int*)nullptr);
}


// Variant that consumes the forward's auxiliary tensors (single backward pass).
static inline void igs_tile_backward_chunk_launch_aux(int W, int H, int tiles_x, const int* tile_off,
                                                      const int* tile_gid, const float* mx, const float* my,
                                                      const float* cA, const float* cB, const float* cC,
                                                      const float* rad, const float* op, const float* r0,
                                                      const float* r1, const float* r2, int smooth,
                                                      const float* d_out, float* dcol, float* dop, float* dm2d,
                                                      float* dconic, float* dm2d_abs, unsigned char* hit,
                                                      const float* tbnd, const int* stp, const unsigned int* hf) {
    const dim3 grid(tiles_x * ((H + 15) / 16));
    const dim3 block(16, 16);
    raster_kernel_tile_backward_chunk<false, true><<<grid, block>>>(W, H, tiles_x, tile_off, tile_gid, mx, my, cA, cB,
                                                                   cC, rad, op, r0, r1, r2, smooth, d_out, dcol, dop,
                                                                   dm2d, dconic, dm2d_abs, hit, tbnd, stp, hf);
}

#endif  // IGS_CUDA_SIM
