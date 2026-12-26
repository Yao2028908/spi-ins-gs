// upstream_schedule.h — mechanical C++ translation of InstantGS arguments/schedule.py
#pragma once
#include <cstdint>
#include <map>
#include <vector>
#include "training/training.h"

namespace igs_up {

struct UpOpt {
    int64_t iterations = 1000;
    std::vector<int64_t> sh_degree_iterations{150, 350, 550};
    std::vector<double> res_downscales{4.0, 2.0};
    std::vector<int64_t> res_downscale_until_iter{400, 600};
    std::vector<int64_t> batch_sizes{4, 2};
    std::vector<int64_t> batch_size_until_iter{800};
    double position_lr_init = 0.00016, position_lr_final = 5e-6;
    double feature_lr = 0.0025, feature_rest_lr = 0.00065, opacity_lr = 0.05;
    double scaling_lr_init = 0.04, scaling_lr_final = 0.01;
    double rotation_lr_init = 0.004, rotation_lr_final = 0.002;
    double adam_eps = 1e-8, adam_beta1 = 0.6, adam_beta2 = 0.9985;
    int64_t sparse_adam_from_iter = 0;
    double ema_decay = 0.98;
    double lambda_dssim = 0.2, lambda_l2 = 6.0;
    double lambda_opacity_entropy = 0.03;
    int64_t opacity_entropy_window = 100, opacity_entropy_stride = 2;
    double lambda_scale_reg = 1e-7;
    int64_t densification_interval = 40, densify_from_iter = 60, densify_until_iter = 700;
    double densify_grad_abs_threshold = 0.0005, densify_grad_consistency_threshold_mult = 1.5;
    double densify_prune_min_opacity = 0.005, densify_child_shrink = 0.45, densify_child_offset = 1.0,
           densify_child_opacity_scale = 0.8;
    int64_t structure_densification_interval = 200, opacity_reset_after_structure_densify = 50;
    double opacity_reset_decay = 0.9;
    double structure_grad_threshold = 0.0002, structure_grad_abs_threshold = 0.0002, percent_dense = 0.001,
           importance_score_threshold = 0.5;
    double split_ratio_threshold = 0.8, split_ratio_grad_threshold = 1e-5;
    double structure_child_scale_power = 1.0, structure_child_opacity_scale = 1.0;
    double prune_ratio_threshold = 0.8, prune_min_opacity = 0.05, prune_max_scale = 0.0;
    std::vector<int64_t> prune_iterations{500, 750};
    double optimizer_prune_fraction = 0.25;
    double probe_radius = 1.0, probe_split_ratio_threshold = 0.6, probe_loss_ratio_threshold = 0.7;
    int64_t freq_stats_interval = 20;
    double freq_opacity_threshold = 0.4, freq_transmittance_threshold = 0.9, eta_high_threshold = 0.75,
           eta_low_threshold = 0.1;
    bool no_sample_bbox_faces = false;
    float compact_box_mult = 1.0f;
    double pcd_init_opacity = 0.2;
    int64_t initial_capacity = 2000000;
    bool white_background = false;
};

struct DensityEvent {
    bool structure_densify = false, long_axis_split = false, reset = false, prune = false;
};

// Mirrors arguments.schedule.TrainingSchedule (the Python NamedTuple).
struct UpSchedule {
    std::vector<std::pair<double, int64_t>> resolution_schedule;
    std::map<int64_t, int> sh_degrees;
    std::map<int64_t, DensityEvent> density_iterations;
    std::vector<std::pair<int64_t, int>> iteration_plan;  // (batch_size, resolution_index) per iteration 0..N
};

UpSchedule training_schedule(const UpOpt& opt);
instantgs::CompiledSchedule compile_schedule(const UpOpt& opt, double extent, const UpSchedule& sched);

}  // namespace igs_up