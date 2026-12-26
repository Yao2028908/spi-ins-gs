// densify.h — adaptive density control (clone / split / prune / opacity reset) à la 3DGS.
#pragma once
#include <random>
#include <vector>

#include "igs.h"

struct DensifyConfig {
    bool enabled = false;
    int from_iter = 100;            // start densifying after this many iterations
    int until_iter = 2000;          // stop densifying after this iteration
    int interval = 100;             // densify every N iterations
    float grad_threshold = 2e-4f;   // threshold on running mean ||dL/d(mean2D)||
    float percent_dense = 0.01f;    // split if max scale > percent_dense * scene_extent, else clone
    int opacity_reset_interval = 0; // 0 = off
    float reset_opacity = 0.01f;
    float min_opacity = 0.005f;     // prune gaussians below this opacity
    float max_scale_frac = 0.1f;    // prune gaussians with max scale > max_scale_frac * extent
    float split_scale_div = 1.6f;   // child scale = parent scale / split_scale_div
    int max_gaussians = 2000000;
};

struct DensifyStats {
    int before = 0, cloned = 0, split = 0, pruned = 0, after = 0;
};

// One densification event: for each gaussian, prune (low opacity / huge scale), clone or split
// (by screenspace gradient statistic), or keep. `grad_stat[i]` is the running mean ||dL/d(mean2D)||.
DensifyStats densify_step(Gaussians& g, const std::vector<float>& grad_stat, float scene_extent,
                          const DensifyConfig& cfg, std::mt19937& rng);

// Prune only (used after an opacity reset).
DensifyStats prune_gaussians(Gaussians& g, float scene_extent, const DensifyConfig& cfg);

// Set all opacity logits to logit(target). Returns the number of gaussians reset.
int reset_opacity(Gaussians& g, float target);