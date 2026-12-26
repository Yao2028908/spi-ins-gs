// raster_cuda.cu — CUDA host glue for the differentiable 3DGS rasterizer (torch-free, no libtorch)
//
// v0.3:
//   * tiled kernels: each pixel scans only the Gaussians binned to its 16x16 tile
//     (tile_off / tile_gid built on the host by build_tile_grid — depth-sorted per tile).
//   * naive kernels kept as `*_cuda_ref` (global O(N) scan per pixel), used for g_igs_smooth
//     debugging and as a reference backend.
//   * persistent device workspace: all buffers are allocated once and grow on demand, so steady-state
//     training does zero cudaMalloc/cudaFree. Per-call traffic = scene upload (SoA) + d_out + render +
//     gradient read-back.
//   * g_igs_smooth disables bbox culling, which invalidates tile culling -> host automatically uses
//     the naive kernels in that mode.
// The kernel text lives in raster_kernel.cuh and is numerically cross-checked by
// tests/cuda_kernel_sim.cpp (naive) and tests/tile_kernel_sim.cpp (tiled) on the CPU.
#include "raster.h"

#ifdef IGS_WITH_CUDA

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <cmath>
#include <cstdio>
#include <vector>

#include "pipeline.h"
#include "raster_kernel.cuh"

static bool igs_cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[igs-cuda] %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Persistent device workspace (allocated once, grown on demand)
// ---------------------------------------------------------------------------
struct IgsWorkspace {
    // projected gaussian SoA (capacity capN gaussians)
    float *mx = nullptr, *my = nullptr, *cA = nullptr, *cB = nullptr, *cC = nullptr;
    float *rad = nullptr, *op = nullptr, *r0 = nullptr, *r1 = nullptr, *r2 = nullptr;
    unsigned char* valid = nullptr;
    int* order = nullptr;
    // per-gaussian gradient accumulators (capacity capN)
    float *dcol = nullptr, *dop = nullptr, *dm2d = nullptr, *dconic = nullptr, *dm2d_abs = nullptr;
    unsigned char* hit = nullptr;  // v0.5: per-gaussian "T_before > 0.9" hit flags (upstream kCov2DMaxTHit)
    // tile lists
    int* tile_off = nullptr;   // capacity capTiles ints
    int* tile_gid = nullptr;   // capacity capGid ints
    // GPU tile binning (cub::DeviceRadixSort over (tile << 32 | depth_order_index))
    int* tile_cnt = nullptr;        // ntiles counters
    int* tile_cursor = nullptr;     // ntiles scatter cursors
    int capTileCnt = 0;
    unsigned long long *keys = nullptr, *keys2 = nullptr;
    int *vals = nullptr, *vals2 = nullptr;
    size_t capPairsKey = 0, capPairsVal = 0;
    void* sort_temp = nullptr;
    size_t capSortTemp = 0;
    // cached GPU tile grid: forward and backward share the same Projection, so the radix sort runs once
    uint64_t grid_hash = 0;
    int grid_tiles = 0, grid_ngid = 0, grid_N = 0;
    // per-pixel buffers
    float *out = nullptr, *d_out = nullptr;
    int capN = 0, capTiles = 0, capGid = 0;
    size_t capOut = 0, capDout = 0;

    ~IgsWorkspace() { release(); }

    template <typename T>
    static void free_one(T*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    }
    void release_gauss() {
        free_one(mx); free_one(my); free_one(cA); free_one(cB); free_one(cC);
        free_one(rad); free_one(op); free_one(r0); free_one(r1); free_one(r2);
        free_one(valid); free_one(order);
        free_one(dcol); free_one(dop); free_one(dm2d); free_one(dconic); free_one(dm2d_abs);
        free_one(hit);
        capN = 0;
        grid_hash = 0; grid_ngid = 0;
    }
    void release() {
        release_gauss();
        free_one(tile_off); free_one(tile_gid);
        free_one(tile_cnt); free_one(tile_cursor);
        free_one(keys); free_one(keys2); free_one(vals); free_one(vals2);
        if (sort_temp) { cudaFree(sort_temp); sort_temp = nullptr; capSortTemp = 0; }
        free_one(out); free_one(d_out);
        capTiles = capGid = capTileCnt = 0;
        capPairsKey = capPairsVal = 0;
        capOut = capDout = 0;
    }

    // (re)allocate all gaussian-sized buffers to hold `need` gaussians
    bool reserve_gauss(int need) {
        if (need <= capN && mx) return true;
        const int cap = need > 0 ? need : 1;
        release_gauss();
        const size_t n = (size_t)cap;
        bool ok = igs_cuda_check(cudaMalloc((void**)&mx, sizeof(float) * n), "malloc(mx)") &&
                  igs_cuda_check(cudaMalloc((void**)&my, sizeof(float) * n), "malloc(my)") &&
                  igs_cuda_check(cudaMalloc((void**)&cA, sizeof(float) * n), "malloc(cA)") &&
                  igs_cuda_check(cudaMalloc((void**)&cB, sizeof(float) * n), "malloc(cB)") &&
                  igs_cuda_check(cudaMalloc((void**)&cC, sizeof(float) * n), "malloc(cC)") &&
                  igs_cuda_check(cudaMalloc((void**)&rad, sizeof(float) * n), "malloc(rad)") &&
                  igs_cuda_check(cudaMalloc((void**)&op, sizeof(float) * n), "malloc(op)") &&
                  igs_cuda_check(cudaMalloc((void**)&r0, sizeof(float) * n), "malloc(r0)") &&
                  igs_cuda_check(cudaMalloc((void**)&r1, sizeof(float) * n), "malloc(r1)") &&
                  igs_cuda_check(cudaMalloc((void**)&r2, sizeof(float) * n), "malloc(r2)") &&
                  igs_cuda_check(cudaMalloc((void**)&valid, n), "malloc(valid)") &&
                  igs_cuda_check(cudaMalloc((void**)&order, sizeof(int) * n), "malloc(order)") &&
                  igs_cuda_check(cudaMalloc((void**)&dcol, sizeof(float) * n * 3), "malloc(dcol)") &&
                  igs_cuda_check(cudaMalloc((void**)&dop, sizeof(float) * n), "malloc(dop)") &&
                  igs_cuda_check(cudaMalloc((void**)&dm2d, sizeof(float) * n * 2), "malloc(dm2d)") &&
                  igs_cuda_check(cudaMalloc((void**)&dconic, sizeof(float) * n * 3), "malloc(dconic)") &&
                  igs_cuda_check(cudaMalloc((void**)&dm2d_abs, sizeof(float) * n * 2), "malloc(dm2d_abs)") &&
                  igs_cuda_check(cudaMalloc((void**)&hit, n), "malloc(hit)");
        if (!ok) { release_gauss(); return false; }
        capN = cap;
        return true;
    }
    bool reserve_tiles(int need_off, int need_gid) {
        if (need_off > capTiles || !tile_off) {
            if (tile_off) { cudaFree(tile_off); tile_off = nullptr; capTiles = 0; }
            if (need_off > 0) {
                if (!igs_cuda_check(cudaMalloc((void**)&tile_off, sizeof(int) * (size_t)need_off), "malloc(tile_off)")) return false;
                capTiles = need_off;
            }
        }
        if (need_gid > capGid || !tile_gid) {
            if (tile_gid) { cudaFree(tile_gid); tile_gid = nullptr; capGid = 0; }
            if (need_gid > 0) {
                if (!igs_cuda_check(cudaMalloc((void**)&tile_gid, sizeof(int) * (size_t)need_gid), "malloc(tile_gid)")) return false;
                capGid = need_gid;
            }
        }
        return true;
    }
    bool reserve_tile_cnt(int need) {
        if (need <= capTileCnt && tile_cnt) return true;
        free_one(tile_cnt);
        free_one(tile_cursor);
        capTileCnt = 0;
        if (need <= 0) return true;
        if (!igs_cuda_check(cudaMalloc((void**)&tile_cnt, sizeof(int) * (size_t)need), "malloc(tile_cnt)")) return false;
        if (!igs_cuda_check(cudaMalloc((void**)&tile_cursor, sizeof(int) * (size_t)need), "malloc(tile_cursor)")) return false;
        capTileCnt = need;
        return true;
    }
    template <typename T>
    bool reserve_buf(T*& p, size_t& cap, size_t need, const char* what) {
        if (need <= cap && p) return true;
        free_one(p);
        cap = 0;
        const size_t n = need > 0 ? need : 1;
        if (!igs_cuda_check(cudaMalloc((void**)&p, sizeof(T) * n), what)) return false;
        cap = need;
        return true;
    }
    bool reserve_sort_temp(size_t bytes) {
        if (bytes <= capSortTemp && sort_temp) return true;
        if (sort_temp) { cudaFree(sort_temp); sort_temp = nullptr; capSortTemp = 0; }
        const size_t n = bytes > 0 ? bytes : 1;
        if (!igs_cuda_check(cudaMalloc(&sort_temp, n), "malloc(sort_temp)")) return false;
        capSortTemp = bytes;
        return true;
    }
    bool reserve_pix(float*& p, size_t& cap, size_t need, const char* what) {
        if (need <= cap && p) return true;
        if (p) { cudaFree(p); p = nullptr; cap = 0; }
        const size_t n = need > 0 ? need : 1;
        if (!igs_cuda_check(cudaMalloc((void**)&p, sizeof(float) * n), what)) return false;
        cap = need;
        return true;
    }
};

static IgsWorkspace g_ws;

// ---- GPU tile binning: identical bbox rule to raster_cpu.cpp::build_tile_grid (16x16 tiles, bbox
// [mx-rad, mx+rad] x [my-rad, my+rad] clipped to the grid). Pairs are sorted by (tile << 32 | k) so
// every tile list is depth ordered exactly like the host counting sort. ----
__global__ void k_tile_count(const float* __restrict__ mx, const float* __restrict__ my, const float* __restrict__ rad,
                             const unsigned char* __restrict__ valid, const int* __restrict__ order, int N, int tx_n,
                             int ty_n, int* __restrict__ counts) {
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
        int* row = counts + ty * tx_n;
        for (int tx = x0; tx <= x1; tx++) atomicAdd(&row[tx], 1);
    }
}

__global__ void k_tile_fill(const float* __restrict__ mx, const float* __restrict__ my, const float* __restrict__ rad,
                            const unsigned char* __restrict__ valid, const int* __restrict__ order, int N, int tx_n,
                            int ty_n, const int* __restrict__ offs, int* __restrict__ cursor,
                            unsigned long long* __restrict__ keys, int* __restrict__ vals) {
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
            const int pos = offs[t] + atomicAdd(&cursor[t], 1);  // global scatter position (per-tile base + local)
            keys[pos] = ((unsigned long long)(unsigned)t << 32) | (unsigned)k;
            vals[pos] = i;
        }
    }
}

static uint64_t fnv1a_bytes(uint64_t h, const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static bool upload_scene(const Projection& pj, int* out_ntiles, int* out_ngid) {
    const int N = (int)pj.proj.size();
    const int n = N > 0 ? N : 1;
    const TileGrid& tg = pj.tiles;
    const int ntiles = tg.tiles_x * tg.tiles_y;
    const int ngid = (int)tg.gid.size();
    if (out_ntiles) *out_ntiles = ntiles;
    if (out_ngid) *out_ngid = ngid;
    if (!g_ws.reserve_gauss(N) || !g_ws.reserve_tiles(ntiles + 1, ngid)) return false;
    IgsWorkspace& w = g_ws;

    std::vector<float> mx(n), my(n), cA(n), cB(n), cC(n), rad(n), op(n), r0(n), r1(n), r2(n);
    std::vector<unsigned char> valid(n, 0);
    for (int i = 0; i < N; i++) {
        const ProjGauss& p = pj.proj[i];
        mx[i] = p.mx; my[i] = p.my;
        cA[i] = p.conic[0]; cB[i] = p.conic[1]; cC[i] = p.conic[2];
        rad[i] = p.radius; op[i] = p.opacity;
        r0[i] = p.color[0]; r1[i] = p.color[1]; r2[i] = p.color[2];
        valid[i] = (unsigned char)p.valid;
    }
    const size_t bytes = sizeof(float) * (size_t)N;
    bool ok = igs_cuda_check(cudaMemcpy(w.mx, mx.data(), bytes, cudaMemcpyHostToDevice), "memcpy mx") &&
              igs_cuda_check(cudaMemcpy(w.my, my.data(), bytes, cudaMemcpyHostToDevice), "memcpy my") &&
              igs_cuda_check(cudaMemcpy(w.cA, cA.data(), bytes, cudaMemcpyHostToDevice), "memcpy cA") &&
              igs_cuda_check(cudaMemcpy(w.cB, cB.data(), bytes, cudaMemcpyHostToDevice), "memcpy cB") &&
              igs_cuda_check(cudaMemcpy(w.cC, cC.data(), bytes, cudaMemcpyHostToDevice), "memcpy cC") &&
              igs_cuda_check(cudaMemcpy(w.rad, rad.data(), bytes, cudaMemcpyHostToDevice), "memcpy rad") &&
              igs_cuda_check(cudaMemcpy(w.op, op.data(), bytes, cudaMemcpyHostToDevice), "memcpy op") &&
              igs_cuda_check(cudaMemcpy(w.r0, r0.data(), bytes, cudaMemcpyHostToDevice), "memcpy r0") &&
              igs_cuda_check(cudaMemcpy(w.r1, r1.data(), bytes, cudaMemcpyHostToDevice), "memcpy r1") &&
              igs_cuda_check(cudaMemcpy(w.r2, r2.data(), bytes, cudaMemcpyHostToDevice), "memcpy r2") &&
              igs_cuda_check(cudaMemcpy(w.valid, valid.data(), (size_t)n, cudaMemcpyHostToDevice), "memcpy valid") &&
              igs_cuda_check(cudaMemcpy(w.order, pj.order.data(), sizeof(int) * (size_t)N, cudaMemcpyHostToDevice),
                             "memcpy order");
    bool have_tiles = false;
    if (ok && ntiles > 0 && N > 0) {
        // fingerprint of everything the tile grid depends on (projected geometry + depth order)
        uint64_t h = 1469598103934665603ull;
        h = fnv1a_bytes(h, mx.data(), bytes);
        h = fnv1a_bytes(h, my.data(), bytes);
        h = fnv1a_bytes(h, rad.data(), bytes);
        h = fnv1a_bytes(h, valid.data(), (size_t)n);
        h = fnv1a_bytes(h, pj.order.data(), sizeof(int) * (size_t)N);
        h ^= (uint64_t)(ntiles * 1315423911u) + (uint64_t)N * 2654435761u;
        if (w.tile_off && w.grid_hash == h && w.grid_tiles == ntiles && w.grid_N == N) {
            have_tiles = true;
            if (out_ngid) *out_ngid = w.grid_ngid;
        }
        const int tx_n = tg.tiles_x, ty_n = tg.tiles_y;
        const int blocks = (N + 255) / 256;
        if (!have_tiles && w.reserve_tile_cnt(ntiles)) {
            ok = igs_cuda_check(cudaMemset(w.tile_cnt, 0, sizeof(int) * (size_t)ntiles), "memset tile_cnt") &&
                 igs_cuda_check(cudaMemset(w.tile_cursor, 0, sizeof(int) * (size_t)ntiles), "memset tile_cursor");
            if (ok) k_tile_count<<<blocks, 256>>>(w.mx, w.my, w.rad, w.valid, w.order, N, tx_n, ty_n, w.tile_cnt);
            ok = ok && igs_cuda_check(cudaGetLastError(), "launch tile_count");
            std::vector<int> cnt((size_t)ntiles);
            if (ok) ok = igs_cuda_check(cudaMemcpy(cnt.data(), w.tile_cnt, sizeof(int) * (size_t)ntiles, cudaMemcpyDeviceToHost), "copy tile_cnt");
            if (ok) {
                std::vector<int> off((size_t)ntiles + 1, 0);
                for (int t = 0; t < ntiles; t++) off[t + 1] = off[t] + cnt[(size_t)t];
                const size_t total = (size_t)off[(size_t)ntiles];
                const size_t kMaxPairs = (size_t)1 << 26;  // 67M pairs safety cap -> host fallback
                if (total == 0) {
                    ok = w.reserve_tiles(ntiles + 1, 0) &&
                         igs_cuda_check(cudaMemcpy(w.tile_off, off.data(), sizeof(int) * (size_t)(ntiles + 1), cudaMemcpyHostToDevice), "memcpy tile_off") &&
                         igs_cuda_check(cudaMemset(w.tile_cursor, 0, sizeof(int) * (size_t)ntiles), "memset tile_cursor");
                    have_tiles = ok;
                    if (out_ngid) *out_ngid = 0;
                    w.grid_hash = h; w.grid_tiles = ntiles; w.grid_N = N; w.grid_ngid = 0;
                } else if (total <= kMaxPairs) {
                    ok = w.reserve_tiles(ntiles + 1, (int)total) &&
                         w.reserve_buf(w.keys, w.capPairsKey, total, "malloc(keys)") &&
                         w.reserve_buf(w.keys2, w.capPairsKey, total, "malloc(keys2)") &&
                         w.reserve_buf(w.vals, w.capPairsVal, total, "malloc(vals)") &&
                         w.reserve_buf(w.vals2, w.capPairsVal, total, "malloc(vals2)");
                    if (ok) {
                        // scatter cursors are per-tile (start 0); the global base offset comes from tile_off
                        ok = igs_cuda_check(cudaMemset(w.tile_cursor, 0, sizeof(int) * (size_t)ntiles), "memset tile_cursor") &&
                             igs_cuda_check(cudaMemcpy(w.tile_off, off.data(), sizeof(int) * (size_t)(ntiles + 1),
                                                       cudaMemcpyHostToDevice), "memcpy tile_off(pre)");
                        if (ok) k_tile_fill<<<blocks, 256>>>(w.mx, w.my, w.rad, w.valid, w.order, N, tx_n, ty_n, w.tile_off, w.tile_cursor, w.keys, w.vals);
                        ok = ok && igs_cuda_check(cudaGetLastError(), "launch tile_fill");
                    }
                    if (ok) {
                        size_t temp_bytes = 0;
                        cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, w.keys, w.keys2, w.vals, w.vals2, (int)total, 0, 64);
                        ok = w.reserve_sort_temp(temp_bytes);
                        if (ok) {
                            cub::DeviceRadixSort::SortPairs(w.sort_temp, temp_bytes, w.keys, w.keys2, w.vals, w.vals2, (int)total, 0, 64);
                            ok = igs_cuda_check(cudaGetLastError(), "radix sort pairs");
                        }
                    }
                    if (ok) {
                        ok = igs_cuda_check(cudaMemcpy(w.tile_gid, w.vals2, sizeof(int) * total, cudaMemcpyDeviceToDevice), "copy tile_gid") &&
                             igs_cuda_check(cudaMemcpy(w.tile_off, off.data(), sizeof(int) * (size_t)(ntiles + 1), cudaMemcpyHostToDevice), "memcpy tile_off");
                        have_tiles = ok;
                        if (out_ngid) *out_ngid = (int)total;
                        if (ok) { w.grid_hash = h; w.grid_tiles = ntiles; w.grid_N = N; w.grid_ngid = (int)total; }
                    }
                }
            }
        }
    }
    // host-built grid fallback (cuda-ref / non-lazy Projection / error)
    if (!have_tiles && ok && ntiles > 0 && ngid > 0 && (int)tg.gid.size() > 0) {
        ok = igs_cuda_check(cudaMemcpy(w.tile_off, tg.offsets.data(), sizeof(int) * (size_t)(ntiles + 1),
                                       cudaMemcpyHostToDevice), "memcpy tile_off") &&
             igs_cuda_check(cudaMemcpy(w.tile_gid, tg.gid.data(), sizeof(int) * (size_t)ngid,
                                       cudaMemcpyHostToDevice), "memcpy tile_gid");
    }
    return ok;
}

static void raster_forward_cuda_impl(const Projection& pj, int W, int H, float* out_img, bool tiled) {
    const size_t npix3 = (size_t)W * H * 3;
    const bool use_tiles = tiled && !g_igs_smooth;  // smooth mode disables bbox culling -> global scan
    int ntiles = 0, ngid = 0;
    bool ok = upload_scene(pj, &ntiles, &ngid);
    if (ok) ok = g_ws.reserve_pix(g_ws.out, g_ws.capOut, npix3, "cudaMalloc(out)");
    if (ok) ok = igs_cuda_check(cudaMemset(g_ws.out, 0, sizeof(float) * npix3), "memset out");
    if (ok) {
        const int N = (int)pj.proj.size();
        IgsWorkspace& w = g_ws;
        const int npix = W * H, threads = 256, blocks = (npix + threads - 1) / threads;
        if (use_tiles && ntiles > 0) {
            raster_kernel_tile_forward<<<blocks, threads>>>(
                W, H, pj.tiles.tiles_x, w.tile_off, w.tile_gid, w.mx, w.my, w.cA, w.cB, w.cC, w.rad, w.op, w.r0,
                w.r1, w.r2, 0, w.out);
        } else {
            raster_kernel_forward<<<blocks, threads>>>(W, H, N, w.order, w.mx, w.my, w.cA, w.cB, w.cC, w.rad,
                                                       w.op, w.r0, w.r1, w.r2, w.valid, g_igs_smooth ? 1 : 0, w.out);
        }
        ok = igs_cuda_check(cudaGetLastError(), "launch forward") &&
             igs_cuda_check(cudaDeviceSynchronize(), "sync forward");
        if (ok) ok = igs_cuda_check(cudaMemcpy(out_img, w.out, sizeof(float) * npix3, cudaMemcpyDeviceToHost), "copy out");
    }
    if (!ok) {
        for (size_t i = 0; i < npix3; i++) out_img[i] = NAN;  // loss becomes NaN -> training loop stops cleanly
    }
}

void raster_forward_cuda(const Projection& pj, int W, int H, float* out_img) {
    raster_forward_cuda_impl(pj, W, H, out_img, true);
}
void raster_forward_cuda_ref(const Projection& pj, int W, int H, float* out_img) {
    raster_forward_cuda_impl(pj, W, H, out_img, false);
}

static void raster_backward_cuda_impl(const Gaussians& g, const Camera& cam, const Projection& pj,
                                      const float* d_out, Grads& grads, bool tiled) {
    const int N = g.n, W = cam.width, H = cam.height;
    const int n = N > 0 ? N : 1;
    const size_t npix3 = (size_t)W * H * 3;
    const bool use_tiles = tiled && !g_igs_smooth;
    int ntiles = 0, ngid = 0;
    bool ok = upload_scene(pj, &ntiles, &ngid);
    if (ok) ok = g_ws.reserve_pix(g_ws.d_out, g_ws.capDout, npix3, "cudaMalloc(d_out)");
    IgsWorkspace& w = g_ws;
    if (ok) {
        ok = igs_cuda_check(cudaMemcpy(w.d_out, d_out, sizeof(float) * npix3, cudaMemcpyHostToDevice), "memcpy d_out") &&
             igs_cuda_check(cudaMemset(w.dcol, 0, sizeof(float) * (size_t)n * 3), "memset dcol") &&
             igs_cuda_check(cudaMemset(w.dop, 0, sizeof(float) * (size_t)n), "memset dop") &&
             igs_cuda_check(cudaMemset(w.dm2d, 0, sizeof(float) * (size_t)n * 2), "memset dm2d") &&
             igs_cuda_check(cudaMemset(w.dconic, 0, sizeof(float) * (size_t)n * 3), "memset dconic") &&
             igs_cuda_check(cudaMemset(w.dm2d_abs, 0, sizeof(float) * (size_t)n * 2), "memset dm2d_abs") &&
             igs_cuda_check(cudaMemset(w.hit, 0, (size_t)n), "memset hit");
    }
    std::vector<float> hcol, hop, hm2d, hconic, hm2d_abs;
    std::vector<unsigned char> hhit;
    if (ok) {
        const int npix = W * H, threads = 256, blocks = (npix + threads - 1) / threads;
        if (use_tiles && ntiles > 0) {
            raster_kernel_tile_backward<<<blocks, threads>>>(
                W, H, pj.tiles.tiles_x, w.tile_off, w.tile_gid, w.mx, w.my, w.cA, w.cB, w.cC, w.rad, w.op, w.r0,
                w.r1, w.r2, 0, w.d_out, w.dcol, w.dop, w.dm2d, w.dconic, w.dm2d_abs, w.hit);
        } else {
            raster_kernel_backward<<<blocks, threads>>>(W, H, N, w.order, w.mx, w.my, w.cA, w.cB, w.cC, w.rad,
                                                        w.op, w.r0, w.r1, w.r2, w.valid, g_igs_smooth ? 1 : 0,
                                                        w.d_out, w.dcol, w.dop, w.dm2d, w.dconic, w.dm2d_abs, w.hit);
        }
        ok = igs_cuda_check(cudaGetLastError(), "launch backward") &&
             igs_cuda_check(cudaDeviceSynchronize(), "sync backward");
        if (ok) {
            hcol.resize((size_t)n * 3);
            hop.resize((size_t)n);
            hm2d.resize((size_t)n * 2);
            hconic.resize((size_t)n * 3);
            hm2d_abs.resize((size_t)n * 2);
            hhit.resize((size_t)n);
            ok = igs_cuda_check(cudaMemcpy(hcol.data(), w.dcol, sizeof(float) * (size_t)n * 3, cudaMemcpyDeviceToHost), "copy dcol") &&
                 igs_cuda_check(cudaMemcpy(hop.data(), w.dop, sizeof(float) * (size_t)n, cudaMemcpyDeviceToHost), "copy dop") &&
                 igs_cuda_check(cudaMemcpy(hm2d.data(), w.dm2d, sizeof(float) * (size_t)n * 2, cudaMemcpyDeviceToHost), "copy dm2d") &&
                 igs_cuda_check(cudaMemcpy(hconic.data(), w.dconic, sizeof(float) * (size_t)n * 3, cudaMemcpyDeviceToHost), "copy dconic") &&
                 igs_cuda_check(cudaMemcpy(hm2d_abs.data(), w.dm2d_abs, sizeof(float) * (size_t)n * 2, cudaMemcpyDeviceToHost), "copy dm2d_abs") &&
                 igs_cuda_check(cudaMemcpy(hhit.data(), w.hit, (size_t)n, cudaMemcpyDeviceToHost), "copy hit");
        }
    }
    if (!ok) {
        grads.resize(g);
        grads.zero(g);
        return;
    }
    chain_grads(g, cam, pj, hcol, hop, hm2d, hconic, grads, &hm2d_abs, &hhit);
}

void raster_backward_cuda(const Gaussians& g, const Camera& cam, const Projection& pj, const float* d_out,
                          Grads& grads) {
    raster_backward_cuda_impl(g, cam, pj, d_out, grads, true);
}
void raster_backward_cuda_ref(const Gaussians& g, const Camera& cam, const Projection& pj, const float* d_out,
                              Grads& grads) {
    raster_backward_cuda_impl(g, cam, pj, d_out, grads, false);
}

#endif  // IGS_WITH_CUDA