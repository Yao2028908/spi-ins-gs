// upstream.h — InstantGS (e2a14b9) training-schedule alignment helpers (v0.4, "--algo upstream")
//
// Everything here mirrors the upstream Python/CUDA reference (third_party/InstantGS):
//   arguments/__init__.py + arguments/schedule.py  -> UpstreamOpts defaults, make_upstream_plan()
//   scene/cameras.py::sample_camera_batches        -> upstream_sample_batches()
//   scene/gaussian_model.py + storage_kernels.cu   -> init_upstream_from_points()
//   densification_kernels.cu                       -> long_axis_split_one() / upstream_densify_stats()
//   densification.cpp::densifyAndPruneGaussians    -> upstream_apply_event()
// The PRNG is std::mt19937 instead of Python's Mersenne Twister stream, so camera-batch *sequences*
// are statistically identical but not bit-identical to a Python run.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "igs.h"
#include "optim.h"
#include "structure.h"

struct UpstreamOpts {
    // ---- schedule (upstream defaults for InstantGS e2a14b9) ----
    int iterations = 1000;  // loop runs iteration = 1 .. iterations-1
    std::vector<int> batch_sizes{4, 2};
    std::vector<int> batch_size_until_iter{800};
    std::vector<int> sh_degree_iterations{150, 350, 550};  // i<150: 0, 150..349: 1, 350..549: 2, >=550: 3
    std::vector<float> res_downscales{4.0f, 2.0f};
    std::vector<int> res_downscale_until_iter{400, 600};  // i<400: /4, 400..599: /2, >=600: full
    std::vector<int> structure_densify_iters{200, 400, 600};
    std::vector<int> long_axis_split_iters{80,  120, 160, 240, 280, 320, 360,
                                           440, 480, 520, 560, 640, 680};
    std::vector<int> reset_opacity_iters{250, 450, 650};
    std::vector<int> prune_iters{500, 750};

    // ---- densification / opacity (arguments/__init__.py defaults) ----
    float densify_grad_abs_threshold = 5e-4f;
    float densify_grad_consistency_mult = 1.5f;  // effective threshold 7.5e-4
    float densify_child_shrink = 0.45f;
    float densify_child_opacity_scale = 0.8f;
    float densify_child_offset = 1.0f;
    float densify_prune_min_opacity = 0.005f;
    float prune_min_opacity = 0.05f;
    float prune_max_scale = 0.f;  // 0 = gate disabled
    float opacity_reset_decay = 0.9f;
    float structure_opacity_ceiling = 0.8f;
    float pcd_init_opacity = 0.2f;
    float bbox_face_opacity = 0.05f;
    int bbox_grid = 16;
    bool no_sample_bbox_faces = false;

    // ---- learning rates / optimizer ----
    float position_lr_init = 1.6e-4f, position_lr_final = 5e-6f;
    float feature_lr = 2.5e-3f, feature_rest_lr = 6.5e-4f;
    float opacity_lr = 0.05f;
    float scaling_lr_init = 0.04f, scaling_lr_final = 0.01f;
    float rotation_lr_init = 0.004f, rotation_lr_final = 0.002f;
    float adam_beta1 = 0.6f, adam_beta2 = 0.9985f, adam_eps = 1e-8f;

    // ---- loss (loss.cu) ----
    float lambda_dssim = 0.2f, lambda_l2 = 6.0f;

    // ---- runtime (not upstream CLI args) ----
    float spatial_lr_scale = 1.f;  // = scene radius; upstream scales position lr by cameras_extent
    float max_scale = 0.f;         // safety clamp on exp(log_scale) after each Adam step (0 = off, upstream-exact)
    int downsample_mode = 0;       // 0 = box/area average + quantize to 1/255 (approximates upstream bilinear + uint8)

    // ---- v0.5: structure densification (arguments/__init__.py defaults) ----
    float structure_grad_threshold = 2e-4f;      // |mean dL/dmean2D| threshold for clone (dense_grad_high)
    float structure_grad_abs_threshold = 2e-4f;  // |mean dL/dmean2D|_abs threshold for split (abs_high)
    float percent_dense = 0.001f;                // dense_extent_threshold = percent_dense * scene radius
    float importance_score_threshold = 0.5f;     // freq view_count must be > this
    float split_ratio_threshold = 0.8f;          // eta_high / view_count threshold for "high frequency"
    float split_ratio_grad_threshold = 1e-5f;    // |mean grad| needed for the high-frequency split path
    float prune_ratio_threshold = 0.8f;          // eta_low / view_count threshold for structure prune
    float structure_child_scale_power = 1.0f;    // child log_scale -= power * log(k) per axis
    float structure_child_opacity_scale = 1.0f;  // child opacity = sigmoid(parent) * this (1.0 = unchanged)
    float optimizer_prune_fraction = 0.25f;      // 0 disables the optimizer-score prune (kind STRUCTURE)
    float probe_radius = 1.0f;                   // probe cell spacing in parent-sigma units
    float probe_split_ratio_threshold = 0.6f;    // <= 0 disables probes (full grid split)
    float probe_loss_ratio_threshold = 0.7f;
    int freq_stats_interval = 20;                // collect freq/probe stats at i % interval == 0 (i <= last structure iter)
    float freq_opacity_threshold = 0.4f;         // active gaussian: opacity > this
    float freq_transmittance_threshold = 0.9f;   // active gaussian: max T_before > this (the rasterizer "hit" flag)
    float eta_high_threshold = 0.75f;            // eta > 0.75  -> high frequency view
    float eta_low_threshold = 0.1f;              // eta <= 0.1  -> low frequency view
    int capacity = 500000;                       // safety guard for appended gaussians (upstream grows its storage)
};

struct UpstreamPlan {
    int iterations = 0;               // N: valid indices 0..N-1 (training uses 1..N-1; index 0 is a placeholder)
    std::vector<int> batch_size;      // [i]
    std::vector<int> res_index;       // [i] 0 = full, 1 = /4, 2 = /2  (upstream iteration_plan encoding)
    std::vector<float> res_scale;     // [i] 1, 4, 2
    std::vector<int> sh_degree;       // [i] active sh degree during iteration i
    struct Event {
        bool structure = false, long_axis = false, reset = false, prune = false;
    };
    std::vector<Event> event;  // [i]
    std::vector<float> lr_xyz, lr_scale, lr_quat;  // [i] lr_xyz already includes spatial_lr_scale
    bool any_event(int i) const {
        return event[i].structure || event[i].long_axis || event[i].reset || event[i].prune;
    }
};

// upstream get_expon_lr_func: lr(t) = exp(log(init)*(1-t/N) + log(final)*t/N), t = step, N = max_steps.
float upstream_expon_lr(float init, float final, int step, int max_steps);

// Build the per-iteration plan (pure function of UpstreamOpts; matches upstream training_schedule(opt)).
UpstreamPlan make_upstream_plan(const UpstreamOpts& o);

// upstream scene/dataset_readers.py::get_scene_radius: 1.1 * max distance from camera centers to
// their mean; if that is not > 0 and points are given, 1.1 * max distance from points to the camera
// mean instead. `cam_centers`: n*3, `points`: m*3 (may be null).
float upstream_scene_radius(const float* cam_centers, int n_cams, const float* points, int n_points);

// upstream scene/cameras.py::sample_camera_batches (iterations 1..N-1; index 0 empty).
// `cam_shapes`: resolution key (width, height) per camera; only cameras with the same key share a batch.
// The returned vector has size pl.iterations; entry 0 is empty.
std::vector<std::vector<int>> upstream_sample_batches(const UpstreamPlan& pl,
                                                      const std::vector<std::array<int, 2>>& cam_shapes,
                                                      uint32_t seed);

// Python-exact variant: CPython random.seed(seed) -> random.shuffle(train.indices) ->
// random.shuffle(test.indices [test_count items]) -> sample_camera_batches() with shuffled_stack().
// Returned batches hold camera ids in input order (after the train shuffle); out_camera_order[r] =
// input camera id of shuffled row r (Scene cameras order).
std::vector<std::vector<int>> upstream_sample_batches_py(const UpstreamPlan& pl,
                                                         const std::vector<std::array<int, 2>>& cam_shapes,
                                                         int test_count, uint32_t seed,
                                                         std::vector<int>* out_camera_order = nullptr);

// upstream point_cloud_parameters + add_initial_gaussians: 3-nearest-neighbour mean squared distance
// per point -> isotropic log scale; opacity = logit(pcd_init_opacity); rot = (1,0,0,0);
// dc = (rgb-0.5)/SH_C0; f_rest = 0 (stored at degree 3; the active degree is driven by the plan).
// Then (unless no_sample_bbox_faces) appends 6*bbox_grid^2 box-face gaussians of the point-cloud
// bounding box (grid x grid per face, isotropic scale = mean(bbox extent)/3/grid, dc = 0,
// opacity = logit(bbox_face_opacity)).
// `pos`: n*3 world positions, `rgb`: n*3 colors in 0..1.
void init_upstream_from_points(const float* pos, const float* rgb, int n, const UpstreamOpts& o, Gaussians& g);
// 3-NN mean squared distance per point: exact brute force O(n^2) (reference) and the grid-accelerated
// version used by init_upstream_from_points (same results, O(n) expected).
void knn3_mean_dist2_bruteforce(const float* pos, int n, float* dist2_out);
void knn3_mean_dist2(const float* pos, int n, float* dist2_out);

// Long-axis densify score from accumulated per-view gradient statistics (upstream selectLongAxisParentsCUDA):
//   grads = accum/denom, grads_abs = accum_abs/denom,
//   r = clamp((grads + eps)/(grads_abs + eps), 0, 1), w = 0.8 + 25*(1-r)^15 (upstream evaluates
//   x2,x4,x8 then (x8*x4)*(x2*x)), score = |grads_abs| * w, eps = 1e-8.
float long_axis_score(float grad_accum, float grad_abs_accum, int denom, float ratio_epsilon = 1e-8f);

struct UpstreamDensifyStats {
    std::vector<float> accum;      // sum over views of |dL/d mean2D|
    std::vector<float> accum_abs;  // sum over views of |dL/d mean2D| with the abs-grad (per-pixel |.|) reduction
    std::vector<int> denom;        // number of views where the gaussian was visible
    std::vector<unsigned char> ever_visible;  // v0.5: visible in at least one view since the last clear
    void resize(int n);
    void clear();
    // Add one view's contribution for gaussian i (already-normed 2D gradient and abs gradient).
    void add(int i, float g_norm, float g_abs_norm);
};

struct UpstreamEventResult;  // defined below

// ---- v0.5: frequency / probe statistics (upstream statistics_kernels.{h,cu}) ----
struct UpstreamFreqStats {
    static constexpr int kProbeCells = 27;  // kProbeAxisCells^3 (3x3x3 probe grid around each gaussian)
    std::vector<unsigned short> view_count, eta_high, eta_low;  // [n]
    std::vector<unsigned short> split_k;                        // [3n] (kx, ky, kz)
    std::vector<unsigned short> probe_seen, probe_high;         // [27n]
    std::vector<float> probe_lossgrad;                          // [27n]
    int size() const { return (int)view_count.size(); }
    void resize(int n);  // (re)size to n zeroed entries
    void grow(int n);    // extend to n, keeping existing entries (new gaussians start zeroed)
    void clear();
};

// One view's pre-Adam state captured for the frequency statistics pass.
struct FreqViewData {
    int W = 0, H = 0;              // view size of this draw (downscaled resolution level)
    std::vector<ProjGauss> proj;   // pre-Adam projection of this view (n entries; cov = Sigma2D entries)
    std::vector<float> m2d;        // 2n per-view dL/dmean2D (before pixelGradientScale)
    std::vector<unsigned char> hit;  // n : rasterizer T_before > freq_transmittance_threshold flag
    std::vector<float> d_out;      // W*H*3 per-view dL/dpixel (per-view mean loss)
    uint32_t seed0 = 0, seed1 = 0; // upstream freqSeedHash(seed ^ (step * kMaxBatchViews + draw index))
    int gpu_slot = -1;             // v0.6.2: index of this view's dL/dpixel slot on the device (-1 = host path)
};

// upstream statistics.cpp freqSeedHash
void freq_seed_hash(uint64_t seed, uint32_t& h0, uint32_t& h1);

// Accumulate one view into `fs` (upstream UpdateFreqStatsCUDA):
//   active gaussian: hit flag && sigmoid(opacity) > freq_opacity_threshold &&
//                    |per-view mean2D grad * pixelGradientScale(view W*H)|^2 > (0.1*structure_grad_threshold)^2
//   sees post-Adam gaussian geometry (scale / rotation / opacity), pre-Adam projection (vd.proj) and
//   gradients, the full-res structure-tensor map `st` of `full_cam`; the frequency intrinsics are derived
//   from st.W/st.H + tan_fov of the camera (upstream freqCameraTerms).
void upstream_freq_stats_view(const Gaussians& g, const Camera& full_cam, const FreqViewData& vd,
                              const StructureTensorMap& st, const UpstreamOpts& o, UpstreamFreqStats& fs,
                              bool probes);

// upstream probeKeepBits(): 27-bit keep mask of probe cells for one split parent.
//   returns false when all 27 cells are dropped (then the parent is skipped).
bool probe_keep_bits(const unsigned short* seen, const unsigned short* high, const float* lossgrad,
                     float split_ratio_threshold, float loss_ratio_threshold, uint32_t& bits);
// helpers mirrored from densification_kernels.cu (exposed for the unit test)
int kept_child_count(uint32_t keep_bits, int kx, int ky, int kz);
int kept_cell_flat(uint32_t keep_bits, int kx, int ky, int kz, int r);


// Split gaussian `idx` along its longest axis (upstream longAxisSplitCUDA):
//   axis = argmax(log_scale) (first max on ties); max_s = exp(log_scale[axis])
//   log_scale *= exp(log(1-shrink)) on the long axis, * exp(0.5*log(1-shrink^2)) on the others
//   direction = column `axis` of R(quat); displacement = max_s * offset * direction
//   parent (in place) moves to xyz + disp, a new child is appended at xyz - disp;
//   both get opacity = logit(sigmoid(opacity) * child_opacity_scale); child copies rot, scale, dc and
//   f_rest (upstream passes the split parents as sh-rest clone sources).
// Returns the new child's index (g.n before append).
int long_axis_split_one(Gaussians& g, int idx, const UpstreamOpts& o);

// Opacity transforms (upstream decayOpacity / ResetOpacityCUDA).
float upstream_decay_opacity(float opacity_logit, float decay);  // logit(sigmoid(x)*decay)
float upstream_cap_opacity(float opacity_logit, float ceiling);  // logit(min(sigmoid(x), ceiling))

struct UpstreamEventResult {
    int split_parents = 0;        // long-axis: gaussians split (same number of children added)
    int pruned = 0;               // gaussians dropped (prune events, structure survivors, post-event prune)
    int kept = 0;                 // survivors after the event
    int capped = 0;               // structure: opacity values actually clamped to the ceiling
    bool structure_stub = false;  // v0.4 flag: structure event without densify (no longer set in v0.5)
    bool reset = false;           // an opacity reset (decay 0.9 + clear all Adam moments) ran
    // ---- v0.5 structure densify counters ----
    int structure_clones = 0;     // clones appended at structure events
    int structure_splits = 0;     // grid-split children appended at structure events
    int structure_pruned = 0;     // parents dropped by the structure prune mask / optimizer prune
    int optimizer_pruned = 0;     // extra prune marks from the optimizer-score prune
    bool structure_skipped_capacity = false;  // densify skipped: n + fresh > o.capacity
    bool structure_skipped_grid = false;      // some split candidate overflowed its grid (k == 65535 / cells > INT_MAX)
};

// Per-parameter Adam state, slots in the same order as Gaussians fields:
//   0 xyz (3n)  1 log_scale (3n)  2 quat (4n)  3 opacity (n)  4 f_dc (3n)  5 f_rest (3n*rest)
struct UpstreamAdam {
    AdamVec slot[6];
    void init(const Gaussians& g, const UpstreamOpts& o);
    void grow(const Gaussians& g);  // after g.n increased: new elements start fresh (m=v=0, t=0)
    void clear_all();
};

// structure event densify body (upstream selectStructureParents + MarkOptimizerPruneCUDA +
// StructureDensifyAndPruneCUDA): selects clone/split/prune masks, applies the optimizer-score prune,
// checks the capacity guard, appends clones then grid-split children and compacts survivors.
void upstream_structure_densify(Gaussians& g, const UpstreamOpts& o, UpstreamAdam& adam,
                                UpstreamDensifyStats* stats, UpstreamFreqStats* freq, UpstreamEventResult& res);

// compact gaussians + Adam + densify/freq stats to `keep` (order preserved).
// force_permute: also apply the permutation when keep.size() == g.n (Morton reorder of all gaussians).
void upstream_compact_all(Gaussians& g, const std::vector<int>& keep, UpstreamAdam& adam, UpstreamDensifyStats* stats,
                          UpstreamFreqStats* freq, bool force_permute = false);

// Morton order permutation of live gaussians (21 bits/axis over the live xyz bounds), ascending code.
std::vector<int> upstream_morton_perm(const Gaussians& g);
// Apply the Morton reorder at structure events (upstream densification.cpp enqueueMortonOrder; default on).
extern bool g_igs_morton_order;

// Apply the upstream density event at iteration `it` to gaussians + per-element Adam state + stats.
//   * structure event (v0.5): structure-tensor / frequency-statistics / 27-cell probe densify
//     (select clones & split candidates, optimizer-score prune, grid split with probe-gated cells,
//     survivors) -> opacity cap to `structure_opacity_ceiling`, reset ALL Adam moments/step counters,
//     clear densify + frequency stats; then the post-structure opacity prune (opacity < prune_min_opacity).
//   * `freq` holds the accumulated frequency / probe statistics (required for structure densify; may be null).
//   * long-axis event: select parents by score >= densify_grad_abs_threshold*consistency_mult, split each;
//     reset Adam moments of every parent and its new child; prune survivors with opacity <
//     densify_prune_min_opacity (or max_scale > prune_max_scale when enabled); clear densify stats.
//   * reset event: opacity = logit(sigmoid(opacity)*opacity_reset_decay), clear ALL Adam moments.
//   * prune event: prune opacity < prune_min_opacity.
// `stats` may be null. Returns event counters.
UpstreamEventResult upstream_apply_event(Gaussians& g, int iteration, const UpstreamPlan& pl,
                                         const UpstreamOpts& o, UpstreamAdam& adam, UpstreamDensifyStats* stats,
                                         UpstreamFreqStats* freq = nullptr);
