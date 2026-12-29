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
    // `loss_slot` is this view's index inside the current batch: the loss sums are copied
    // asynchronously into a device slot and read back once by flush_losses() at the batch end.
    // The returned value is 0.0 and is NOT the loss.
    double view_step(const Gaussians& g_host, const Camera& cam, const float* gt, int deg,
                     float lambda_dssim, float lambda_l2, float scale, bool collect_stats,
                     float pixel_grad_scale, FreqViewData* freq_out, int loss_slot, int view_id = -1);
    // One blocking D2H for the whole batch: k slots of three fp64 sums (raw, unnormalized).
    bool flush_losses(int k, double* out3);
    // Non-blocking variant, double buffered over two "rings" (4 view slots each). flush_losses_async()
    // queues the D2H + an event at the end of a batch; flush_losses_wait() collects a ring that was
    // queued at least one batch earlier, so it normally returns without touching the GPU queue.
    bool flush_losses_async(int ring, int k);
    bool flush_losses_wait(int ring, int k, double* out3);

    void zero_total_grads();

    // ---- v0.7: device-resident density event (event_cuda.h) ----
    // Runs the event scheduled at `iteration` against the device-resident arrays (select / optimizer
    // prune / append / survivor compaction never leave VRAM), then refreshes the host copies so the rest
    // of the training loop is unchanged. Returns false on any CUDA failure; the device state is then
    // undefined, so the caller must abort instead of falling back to the host path.
    bool event_apply(const UpstreamOpts& o, const UpstreamPlan& pl, int iteration, Gaussians& g, UpstreamAdam& adam,
                     UpstreamDensifyStats& stats, UpstreamFreqStats& freq, UpstreamEventResult* res,
                     const char** err);

    // ---- v0.6.2: device-side frequency statistics (CUDA port of upstream UpdateFreqStatsCUDA) ----
    // view_step() with a non-null `freq_out` and IGS_FREQ_GPU=1 (default) keeps the per-view
    // dL/dpixel on the device (D2D into a per-view slot) and sets freq_out->gpu_slot instead of
    // downloading the whole pre-Adam projection record. The caller then runs freq_stats() after
    // Adam -- projection buffers still hold this view's pre-Adam values, params are post-Adam --
    // and pulls the accumulators back once per density event with freq_to_host().
    bool freq_stats(int slot, int ci, const Camera& cam, const StructureTensorMap& st, const UpstreamOpts& o,
                    bool probes, uint32_t seed0, uint32_t seed1, const char** err);
    bool freq_to_host(UpstreamFreqStats& fs);  // one D2H; call only at density-event boundaries
    bool freq_device_mode() const;            // true once the device accumulators have been used

    // Adam for all six slots with per-slot learning rates; log_scale slot gets the max_scale cap.
    void adam_step(const float lr[6], float max_scale);

    struct Impl;
    Impl* p;
};
#endif