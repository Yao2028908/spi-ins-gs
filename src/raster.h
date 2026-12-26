// raster.h — differentiable 3DGS rasterizer (CPU tiled + CPU reference + optional CUDA kernels)
// v0.3: 16x16 tile binning (TileGrid) shared by the tiled CPU backend and the CUDA tiled kernels.
//       The naive O(W*H*N) CPU backend is kept as `*_ref` for bit-level cross-checks.
#pragma once
#include "igs.h"

static constexpr int IGS_TILE = 16;  // tile edge length in pixels (16x16 = 256 pixels/tile)

// Per-tile Gaussian lists. For tile t = ty * tiles_x + tx, entries
// gid[offsets[t] .. offsets[t+1]) are Gaussian indices in the same global depth order as
// Projection::order (front-to-back). A Gaussian is listed in every tile its pixel bbox
// [mx-rad, mx+rad] x [my-rad, my+rad] overlaps.
struct TileGrid {
    int tiles_x = 0, tiles_y = 0;
    std::vector<int> offsets;  // tiles_x * tiles_y + 1 entries (counting-sorted)
    std::vector<int> gid;
};

struct Projection {
    std::vector<ProjGauss> proj;
    std::vector<int> order;   // front-to-back (ascending depth); invalid gaussians at the end
    TileGrid tiles;           // tile binned lists (filled by build_proj / build_tile_grid)
};

// Debug/verification switches.
// g_igs_smooth: disable the rasterizer's non-differentiable heuristics (bbox culling, alpha<1/255 skip,
// alpha clamp to 0.99, early transmittance break) so finite differences validate the smooth math.
extern bool g_igs_smooth;
// CPU rasterizer thread count (1 = deterministic single thread; 0 = auto = hardware_concurrency).
extern int g_igs_threads;
// InstantGS compact_box_mult (mipnerf360 presets use 0.25; 1.0 = full 3-sigma box).
// Scales the projected truncation radius: r = sqrt(lmax * m * 2 ln(opacity * 255)).
extern float g_igs_compact_box_mult;
// CUDA backend builds the tile grid on the device: skip the host build_tile_grid in build_proj.
extern bool g_igs_lazy_tiles;
// Active SH degree override (v0.4, upstream training schedule): -1 = use g.sh_degree (default);
// 0..3 = render / backprop only bands 0..active while the storage keeps g.sh_degree (coeffs above
// the active band are ignored in forward and get zero gradient in backward).
extern int g_igs_active_sh_degree;

// Project all gaussians for one camera (incl. SH view-dependent color), sort by depth, build tiles.
void build_proj(const Gaussians& g, const Camera& cam, Projection& out);

// Build the per-tile lists for an already-projected (and sorted) projection.
void build_tile_grid(const Projection& pj, int W, int H, TileGrid& tiles);

// Forward: writes the **raw (unclamped)** render, H*W*3 floats, row-major.
// `raster_forward_cpu` is the tiled backend (default; in g_igs_smooth mode it falls back to the global
// scan because bbox culling is disabled); `_ref` is the naive global-scan reference.
void raster_forward_cpu(const Projection& pj, int W, int H, float* out_img);
void raster_forward_cpu_ref(const Projection& pj, int W, int H, float* out_img);

// Backward: given dL/d(raw render) (H*W*3), fills the gradients of every Gaussian parameter.
void raster_backward_cpu(const Gaussians& g, const Camera& cam, const Projection& pj,
                         const float* d_out, Grads& grads);
void raster_backward_cpu_ref(const Gaussians& g, const Camera& cam, const Projection& pj,
                             const float* d_out, Grads& grads);

// Chain rule from per-Gaussian accumulator gradients (dcolor[n*3], dopacity_pre[n] = dL/dopacity,
// dm2d[n*2], dconic[n*3]) to the parameter gradients. Also fills grads.m2d. Resizes & zeroes `grads`.
// Shared by the CPU path and the CUDA host glue.
// `dm2d_abs` (optional): per-gaussian sum of per-pixel |dL/d(mean2D)| -> Grads::m2d_abs.
void chain_grads(const Gaussians& g, const Camera& cam, const Projection& pj,
                 const std::vector<float>& dcolor, const std::vector<float>& dopacity_pre,
                 const std::vector<float>& dm2d, const std::vector<float>& dconic, Grads& grads,
                 const std::vector<float>* dm2d_abs = nullptr,
                 const std::vector<unsigned char>* hit = nullptr);

// Convenience fused L1 step (forward + L1 + backward), used by small tests.
double raster_l1_step_cpu(const Gaussians& g, const Camera& cam, const float* gt,
                          float* out_img, Grads* grads);

#ifdef IGS_WITH_CUDA
// Tiled CUDA kernels (default cuda backend); `_ref` = naive global-scan CUDA kernels.
void raster_forward_cuda(const Projection& pj, int W, int H, float* out_img);
void raster_backward_cuda(const Gaussians& g, const Camera& cam, const Projection& pj,
                          const float* d_out, Grads& grads);
void raster_forward_cuda_ref(const Projection& pj, int W, int H, float* out_img);
void raster_backward_cuda_ref(const Gaussians& g, const Camera& cam, const Projection& pj,
                              const float* d_out, Grads& grads);
#endif