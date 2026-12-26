// train_core.h — backend-agnostic training loop (torch-free, v0.2)
//   * loss config (L1 + optional D-SSIM), SH degree 0..3
//   * adaptive density control (densify / prune / opacity reset) via densify.h
//   * progressive resolution warmup (first `warmup_iters` iterations at half resolution)
#pragma once
#include <string>
#include <vector>

#include "densify.h"
#include "igs.h"
#include "loss.h"
#include "pipeline.h"
#include "upstream.h"

struct TrainConfig {
    int iterations = 300;
    float lr_xyz = 1.6e-4f;
    float lr_fdc = 2.5e-3f;
    float lr_frest = -1.f;   // < 0 => lr_fdc / 20 (3DGS convention)
    float lr_opacity = 5e-2f;
    float lr_scale = 5e-3f;
    float lr_quat = 1e-3f;
    int log_every = 50;
    bool verbose = true;
    unsigned seed = 0;
    LossConfig loss;              // ssim_weight
    DensifyConfig densify;        // enabled + params
    int warmup_iters = 0;         // first N iterations train on half-resolution images
    float scene_extent = 0.f;     // 0 => auto from initial Gaussian bounding box
    int threads = 0;              // 0 = keep global g_igs_threads; >0 sets it
    int algo = 0;                 // 0 = native trainer, 1 = upstream InstantGS alignment (train_loop_upstream)
    UpstreamOpts upstream;        // used when algo == 1 (see upstream.h)
    int eval_test_cameras = 0;    // upstream: number of test cameras (--eval split), advancing Python's RNG stream
};

struct TrainResult {
    int iterations_done = 0;
    double first_loss = 0.0;
    double last_loss = 0.0;       // mean over the last min(10, iters) evaluations
    double seconds = 0.0;
    int gaussians_initial = 0;
    int gaussians_final = 0;
    int total_cloned = 0;
    int total_split = 0;
    int total_pruned = 0;
    int densify_events = 0;
    int algo = 0;                 // 0 native, 1 upstream
    // upstream-only event counters (v0.4)
    int up_long_axis_splits = 0;  // gaussians split at long-axis events
    int up_structure_events = 0;  // structure events (opacity ceiling + moment clear + prune; no structure-tensor densify)
    int up_resets = 0;            // opacity resets (decay 0.9 + moment clear)
    int up_prune_events = 0;      // standalone prune events that ran
    int up_capped = 0;            // opacity values clamped at structure events
    float up_scene_radius = 0.f;  // spatial_lr_scale used for position lr
    // v0.5 structure densify counters
    int up_structure_clones = 0;  // gaussians cloned at structure events
    int up_structure_splits = 0;  // grid-split children appended at structure events
    int up_structure_pruned = 0;  // gaussians dropped by the structure prune mask / optimizer prune
    int up_optimizer_pruned = 0;  // of those: marked by the optimizer-score prune
};

TrainResult train_loop(Gaussians& g, const std::vector<Camera>& cams,
                       const std::vector<std::vector<float>>& images, const TrainConfig& cfg,
                       const RenderBackend& backend);

// v0.4: upstream InstantGS (e2a14b9) aligned training loop (--algo upstream).
// `g` must be initialised with init_upstream_from_points() (storage sh degree 3, bbox-face gaussians).
// Per iteration 1..iterations-1: camera batch from the upstream sampler for the resolution / batch /
// SH-degree of the plan, upstream loss ((1-ld)L1 + ld(1-SSIM3) + l2*L2), per-element Adam
// (b0.6/0.9985/1e-8), exponential lr schedule, then the plan's density event (see upstream.h).
TrainResult train_loop_upstream(Gaussians& g, const std::vector<Camera>& cams,
                                const std::vector<std::vector<float>>& images, const TrainConfig& cfg,
                                const RenderBackend& backend);

// Initialise Gaussians from COLMAP points (xyz: n*3, rgb01: n*3 in 0..1).
// sh_degree reserves zero-initialised higher-order SH coefficients (bands 1..sh_degree).
void init_from_points(Gaussians& g, const std::vector<float>& xyz, const std::vector<float>& rgb01,
                      float scale_mult = 1.0f, unsigned seed = 0, int sh_degree = 0);

// Downscaled copy of a camera (intrinsics divided by `factor`) + bilinear-resampled image.
void downsample_camera_image(const Camera& cam, const std::vector<float>& img, int factor,
                             Camera& cam_out, std::vector<float>& img_out);