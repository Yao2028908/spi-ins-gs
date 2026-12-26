// train_cuda.h — device-resident upstream training step (no PyTorch).
// The whole per-view hot path runs on the GPU: projection + SH, depth sort (cub radix),
// tile binning (cub radix), tiled forward, upstream loss (L1 + SSIM3 + L2) and its image
// gradient, tiled backward, parameter chain rule, densify stats and Adam. Host copies of
// the gaussians / Adam / stats are refreshed only at freq / log / event boundaries.
#pragma once
#ifdef IGS_WITH_CUDA
#include <vector>

#include "raster.h"
#include "upstream.h"

struct FreqViewData;

struct GpuUpstreamSession {
    explicit GpuUpstreamSession(const UpstreamOpts& o);
    ~GpuUpstreamSession();

    void upload(const Gaussians& g, const UpstreamAdam& adam, const UpstreamDensifyStats& stats);
    void download(Gaussians& g, UpstreamAdam& adam, UpstreamDensifyStats& stats);
    void download_params(Gaussians& g);  // params only (log / freq iterations)

    // One training view: proj -> sort -> tiles -> forward -> loss/d_out -> backward ->
    // chain rule accumulated into the total grads with `scale`; densify stats when
    // `collect_stats`. When `freq_out` is non-null the per-view data needed by the host
    // frequency statistics is downloaded into it.
    double view_step(const Gaussians& g_host, const Camera& cam, const float* gt, int deg,
                     float lambda_dssim, float lambda_l2, float scale, bool collect_stats,
                     float pixel_grad_scale, FreqViewData* freq_out);

    void zero_total_grads();
    // Adam for all six slots with per-slot learning rates; log_scale slot gets the max_scale cap.
    void adam_step(const float lr[6], float max_scale);

    struct Impl;
    Impl* p;
};
#endif