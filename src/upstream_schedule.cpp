// upstream_schedule.cpp — line-for-line translation of arguments/schedule.py
#include "upstream_schedule.h"
#include <algorithm>
#include <set>

namespace igs_up {
using namespace instantgs;

static std::vector<int64_t> densification_range(const UpOpt& opt, int64_t interval)
{
    const int64_t first = std::max<int64_t>(1, opt.densify_from_iter / interval + 1) * interval;
    const int64_t stop = std::min(opt.densify_until_iter, opt.iterations);
    std::vector<int64_t> out;
    for (int64_t i = first; i < stop; i += interval) out.push_back(i);
    return out;
}

UpSchedule training_schedule(const UpOpt& opt)
{
    UpSchedule s;
    for (size_t k = 0; k < opt.res_downscales.size() && k < opt.res_downscale_until_iter.size(); ++k) {
        const double scale = opt.res_downscales[k];
        const int64_t end = opt.res_downscale_until_iter[k];
        if (scale > 1 && end > 1 && opt.iterations > 1) s.resolution_schedule.emplace_back(scale, end);
    }
    std::vector<int64_t> cutoffs;
    for (const auto& [scale, end] : s.resolution_schedule) cutoffs.push_back(end);

    std::vector<int64_t> batch_starts{0};
    for (int64_t v : opt.batch_size_until_iter) batch_starts.push_back(v);

    for (size_t d = 0; d < opt.sh_degree_iterations.size(); ++d)
        s.sh_degrees[opt.sh_degree_iterations[d]] = static_cast<int>(d + 1);

    const auto structure = densification_range(opt, opt.structure_densification_interval);
    const std::set<int64_t> structure_densify(structure.begin(), structure.end());
    const auto axis_all = densification_range(opt, opt.densification_interval);
    std::set<int64_t> long_axis_split;
    for (int64_t i : axis_all)
        if (!structure_densify.count(i)) long_axis_split.insert(i);
    const int64_t delay = opt.opacity_reset_after_structure_densify;
    const int64_t structure_stop = std::min(opt.densify_until_iter, opt.iterations);
    std::set<int64_t> resets;
    if (delay)
        for (int64_t i : structure_densify)
            if (i + delay < structure_stop) resets.insert(i + delay);
    const std::set<int64_t> prune(opt.prune_iterations.begin(), opt.prune_iterations.end());

    std::set<int64_t> all;
    all.insert(structure_densify.begin(), structure_densify.end());
    all.insert(long_axis_split.begin(), long_axis_split.end());
    all.insert(resets.begin(), resets.end());
    all.insert(prune.begin(), prune.end());
    for (int64_t i : all) {
        DensityEvent e;
        e.structure_densify = structure_densify.count(i) != 0;
        e.long_axis_split = long_axis_split.count(i) != 0;
        e.reset = resets.count(i) != 0;
        e.prune = prune.count(i) != 0;
        s.density_iterations[i] = e;
    }

    std::vector<int64_t> batch_ends = opt.batch_size_until_iter;
    batch_ends.push_back(opt.iterations + 1);
    for (size_t b = 0; b < batch_starts.size() && b < opt.batch_sizes.size(); ++b) {
        const int64_t start = batch_starts[b], size = opt.batch_sizes[b];
        const int64_t end = batch_ends[b];
        for (int64_t i = start; i < std::min(end, opt.iterations + 1); ++i) {
            const auto it = std::upper_bound(cutoffs.begin(), cutoffs.end(), i);
            const int index = static_cast<int>(it - cutoffs.begin());
            const int resolution_index =
                (0 < i && i < opt.iterations && index < static_cast<int>(cutoffs.size())) ? index + 1 : 0;
            s.iteration_plan.emplace_back(size, resolution_index);
        }
    }
    return s;
}

CompiledSchedule compile_schedule(const UpOpt& opt, double extent, const UpSchedule& sched)
{
    const auto& events = sched.density_iterations;
    int64_t structure_until = -1, densification_until = -1;
    for (const auto& [i, e] : events) {
        if (e.structure_densify) structure_until = std::max(structure_until, i);
        if (e.structure_densify || e.long_axis_split) densification_until = std::max(densification_until, i);
    }
    StructureSelection selection{opt.split_ratio_grad_threshold, opt.split_ratio_threshold, opt.prune_ratio_threshold,
                                 opt.structure_grad_threshold, opt.structure_grad_abs_threshold,
                                 opt.percent_dense * extent, opt.importance_score_threshold};
    DensitySettings density{
        StructureDensity{selection, opt.probe_split_ratio_threshold, opt.probe_loss_ratio_threshold,
                         opt.structure_child_opacity_scale, opt.structure_child_scale_power},
        LongAxisDensity{opt.densify_grad_abs_threshold * opt.densify_grad_consistency_threshold_mult,
                        opt.densify_child_shrink, opt.densify_child_opacity_scale, opt.densify_child_offset,
                        opt.densify_prune_min_opacity},
        opt.opacity_reset_decay, structure_until, densification_until, opt.prune_min_opacity,
        opt.prune_max_scale * extent};

    const int64_t last_iteration = static_cast<int64_t>(sched.iteration_plan.size()) - 1;
    int64_t prune_tail = -1;
    for (const auto& [i, e] : events)
        if (e.prune) prune_tail = std::max(prune_tail, i);
    const int64_t tail = std::max<int64_t>({1, opt.densify_until_iter, prune_tail});
    const int64_t tail_start = (opt.ema_decay > 0 && tail < last_iteration) ? tail : -1;
    const int64_t window_steps = tail_start >= 0 ? last_iteration - 1 - tail_start : 0;
    const double optimizer_prune = opt.optimizer_prune_fraction;
    const int64_t last_optimizer_prune = optimizer_prune ? structure_until : -1;

    std::vector<double> entropy_weight(sched.iteration_plan.size(), 0.0);
    if (opt.lambda_opacity_entropy > 0)
        for (const auto& [i, e] : events)
            if (e.structure_densify)
                for (int64_t j = i + 1; j < std::min(last_iteration, i + opt.opacity_entropy_window + 1);
                     j += opt.opacity_entropy_stride)
                    entropy_weight[j] = opt.lambda_opacity_entropy;

    std::vector<DensityStep> steps;
    std::vector<IterationSettings> settings;
    int64_t downscaled_release_iteration = 0;
    bool saw_downscaled = false;
    int degree = 0;
    for (size_t idx = 0; idx < sched.iteration_plan.size(); ++idx) {
        const int64_t i = static_cast<int64_t>(idx);
        const auto [batch, resolution_index] = sched.iteration_plan[idx];
        const bool scheduled = events.count(i) != 0;
        const DensityEvent e = scheduled ? events.at(i) : DensityEvent{};
        const bool structure = e.structure_densify, axis = e.long_axis_split, reset = e.reset, prune = e.prune;
        DensityKind kind = DensityKind::None;
        if (structure)
            kind = optimizer_prune ? DensityKind::StructureWithOptimizerPrune : DensityKind::Structure;
        else if (axis)
            kind = prune ? DensityKind::LongAxisWithOpacityGate : DensityKind::LongAxis;
        OpacityDecayPlacement decay = OpacityDecayPlacement::None;
        if (reset) {
            if (structure) decay = OpacityDecayPlacement::AfterStructureCap;
            else if (axis) decay = OpacityDecayPlacement::DuringLongAxisRebind;
            else decay = OpacityDecayPlacement::Standalone;
        }
        EmaOrder ema_order = EmaOrder::None;
        if (i == tail_start) ema_order = scheduled ? EmaOrder::AfterDensity : EmaOrder::AfterAdamWithoutDensity;
        const bool downscaled_target = resolution_index != 0;
        if (scheduled && !downscaled_target && saw_downscaled && !downscaled_release_iteration)
            downscaled_release_iteration = i;
        saw_downscaled |= downscaled_target;
        steps.push_back(DensityStep{kind, decay, prune, scheduled, structure || axis || prune, structure || prune,
                                    downscaled_target, structure || axis, ema_order,
                                    structure ? optimizer_prune : 0.0});
        if (sched.sh_degrees.count(i)) degree = sched.sh_degrees.at(i);
        settings.push_back(IterationSettings{static_cast<int>(batch),
                                             i <= structure_until && i % opt.freq_stats_interval == 0,
                                             i <= densification_until, entropy_weight[idx],
                                             i >= opt.sparse_adam_from_iter, degree,
                                             static_cast<float>(i <= opt.densify_until_iter ? opt.lambda_scale_reg : 0.0)});
    }
    DensityPlan plan{steps, last_optimizer_prune, downscaled_release_iteration, window_steps};
    return CompiledSchedule{plan, IterationSettingsTable{settings}, density, opt.ema_decay};
}

}  // namespace igs_up