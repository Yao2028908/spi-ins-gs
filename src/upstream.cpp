// upstream.cpp — InstantGS (e2a14b9) schedule / init / densify alignment (see upstream.h)
#include <cstdlib>
#include "upstream.h"
#include "structure.h"  // parallel_for_strided

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>

// ---------------------------------------------------------------------------
// schedule
// ---------------------------------------------------------------------------
float upstream_expon_lr(float init, float final, int step, int max_steps) {
    if (init == final) return init;
    if (max_steps <= 0) return init;
    const double t = (double)step / (double)max_steps;
    return (float)std::exp(std::log((double)init) * (1.0 - t) + std::log((double)final) * t);
}

static bool contains(const std::vector<int>& v, int x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

UpstreamPlan make_upstream_plan(const UpstreamOpts& o) {
    UpstreamPlan pl;
    const int N = o.iterations;
    pl.iterations = N;
    pl.batch_size.assign(N, 1);
    pl.res_index.assign(N, 0);
    pl.res_scale.assign(N, 1.f);
    pl.sh_degree.assign(N, 0);
    pl.event.assign(N, UpstreamPlan::Event());
    pl.lr_xyz.assign(N, 0.f);
    pl.lr_scale.assign(N, 0.f);
    pl.lr_quat.assign(N, 0.f);

    // batch: [(0, batch_sizes[0]) ... (until[k-1], batch_sizes[k-1]) ... (last_until, batch_sizes.back())]
    {
        int start = 0;
        const int K = (int)o.batch_sizes.size();
        std::vector<int> ends = o.batch_size_until_iter;
        ends.push_back(N + 1);
        for (int k = 0; k < K && k < (int)ends.size(); k++) {
            const int end = std::min(ends[k], N + 1);
            for (int i = start; i < end && i < N; i++) pl.batch_size[i] = o.batch_sizes[k];
            start = end;
        }
        for (int i = std::max(0, start); i < N; i++) pl.batch_size[i] = o.batch_sizes.back();
    }

    // resolution: index = bisect_right(until, i);
    // benchmark hook: IGS_FULLRES=1 skips the progressive-resolution ladder (A/B of the raster)
    std::vector<int> res_until = o.res_downscale_until_iter;
    std::vector<float> res_scales = o.res_downscales;
    if (const char* fr_ = std::getenv("IGS_FULLRES"); fr_ && fr_[0] == '1') { res_until.clear(); res_scales.clear(); }
    // res_index = index+1 for 0<i<N and index<K else 0
    for (int i = 0; i < N; i++) {
        int index = 0;
        for (int u : res_until) if ((int)u <= i) index++;
        if (i > 0 && i < N && index < (int)res_until.size() &&
            index < (int)res_scales.size()) {
            pl.res_index[i] = index + 1;
            pl.res_scale[i] = res_scales[index];
        } else {
            pl.res_index[i] = 0;
            pl.res_scale[i] = 1.f;
        }
    }

    // sh degree: degrees = {step: degree for degree, step in enumerate(sh_degree_iterations, 1)}
    {
        int cur = 0;
        for (int i = 0; i < N; i++) {
            for (size_t k = 0; k < o.sh_degree_iterations.size(); k++)
                if (o.sh_degree_iterations[k] == i) cur = (int)k + 1;
            pl.sh_degree[i] = cur;
        }
    }

    // events
    for (int i = 0; i < N; i++) {
        auto& e = pl.event[i];
        e.structure = contains(o.structure_densify_iters, i);
        e.long_axis = contains(o.long_axis_split_iters, i) && !e.structure;
        e.reset = contains(o.reset_opacity_iters, i);
        e.prune = contains(o.prune_iters, i);
    }

    // lr schedules (size N; upstream uses lr_steps[iteration] with iteration = 1..N-1)
    for (int i = 0; i < N; i++) {
        pl.lr_xyz[i] = upstream_expon_lr(o.position_lr_init * o.spatial_lr_scale,
                                         o.position_lr_final * o.spatial_lr_scale, i, N);
        pl.lr_scale[i] = upstream_expon_lr(o.scaling_lr_init, o.scaling_lr_final, i, N);
        pl.lr_quat[i] = upstream_expon_lr(o.rotation_lr_init, o.rotation_lr_final, i, N);
    }
    return pl;
}

float upstream_scene_radius(const float* cam_centers, int n_cams, const float* points, int n_points) {
    double mean[3] = {0, 0, 0};
    for (int i = 0; i < n_cams; i++)
        for (int k = 0; k < 3; k++) mean[k] += cam_centers[i * 3 + k];
    if (n_cams > 0)
        for (int k = 0; k < 3; k++) mean[k] /= (double)n_cams;
    double maxd = 0.0;
    for (int i = 0; i < n_cams; i++) {
        double s = 0;
        for (int k = 0; k < 3; k++) { double d = cam_centers[i * 3 + k] - mean[k]; s += d * d; }
        maxd = std::max(maxd, std::sqrt(s));
    }
    double radius = maxd * 1.1;
    if (!(radius > 0.0) && points && n_points > 0) {
        double m2 = 0.0;
        for (int i = 0; i < n_points; i++) {
            double s = 0;
            for (int k = 0; k < 3; k++) { double d = points[i * 3 + k] - mean[k]; s += d * d; }
            m2 = std::max(m2, std::sqrt(s));
        }
        radius = m2 * 1.1;
    }
    return (float)radius;
}

// ---------------------------------------------------------------------------
// camera batch sampling (scene/cameras.py::sample_camera_batches)
// ---------------------------------------------------------------------------
std::vector<std::vector<int>> upstream_sample_batches(const UpstreamPlan& pl,
                                                      const std::vector<std::array<int, 2>>& cam_shapes,
                                                      uint32_t seed) {
    const int N = pl.iterations;
    const int ncam = (int)cam_shapes.size();
    std::vector<std::vector<int>> out(N);
    if (ncam == 0) return out;

    // shapes -> key id
    std::vector<std::array<int, 2>> uniq;
    std::vector<int> shapes(ncam);
    for (int i = 0; i < ncam; i++) {
        int id = -1;
        for (size_t k = 0; k < uniq.size(); k++)
            if (uniq[k] == cam_shapes[i]) { id = (int)k; break; }
        if (id < 0) { uniq.push_back(cam_shapes[i]); id = (int)uniq.size() - 1; }
        shapes[i] = id;
    }
    std::vector<int> counts(uniq.size(), 0);
    for (int s : shapes) counts[s]++;

    std::vector<int> rows(ncam);
    for (int i = 0; i < ncam; i++) rows[i] = i;
    std::mt19937 rng(seed);
    auto shuffled_stack = [&]() {
        std::vector<int> idx = rows;
        std::shuffle(idx.begin(), idx.end(), rng);
        std::reverse(idx.begin(), idx.end());
        return idx;
    };
    std::vector<int> stack(rows.rbegin(), rows.rend());  // rows[::-1]

    for (int iteration = 1; iteration < N; iteration++) {
        const int size = pl.batch_size[iteration];
        std::vector<int> batch;
        int shape = -1;
        int guard = 0;
        while ((int)batch.size() < size) {
            if (stack.empty()) stack = shuffled_stack();
            if (batch.empty()) {
                batch.push_back(stack.back());
                stack.pop_back();
                shape = shapes[batch[0]];
                continue;
            }
            if ((int)batch.size() == counts[shape]) break;
            int j = -1;
            for (int k = (int)stack.size() - 1; k >= 0; k--) {
                const int row = stack[k];
                if (shapes[row] == shape && std::find(batch.begin(), batch.end(), row) == batch.end()) {
                    j = k;
                    break;
                }
            }
            if (j < 0) {
                std::vector<int> fresh = shuffled_stack();
                stack.insert(stack.begin(), fresh.begin(), fresh.end());  // stack[:0] = shuffled_stack(rows)
                if (++guard > 1000000) break;  // defensive: identical to upstream logic, cannot loop forever
                continue;
            }
            batch.push_back(stack[j]);
            stack[j] = stack.back();
            stack.pop_back();
        }
        out[iteration] = batch;
    }
    return out;
}

// ---------------------------------------------------------------------------
// CPython random.Random (MT19937 init_by_array + getrandbits/randbelow/shuffle):
// scene/__init__.py calls random.seed(0) then random.shuffle(train.indices),
// random.shuffle(test.indices); sample_camera_batches() draws via random.shuffle.
// ---------------------------------------------------------------------------
struct PyRng {
    uint32_t mt[624];
    int idx = 624;
    void init_genrand(uint32_t s) {
        mt[0] = s;
        for (int i = 1; i < 624; i++)
            mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
        idx = 624;
    }
    void seed(uint64_t s) {
        uint32_t key[8];
        int keyused = 0;
        do {
            key[keyused++] = (uint32_t)(s & 0xffffffffu);
            s >>= 32;
        } while (s != 0 && keyused < 8);
        init_genrand(19650218u);
        int i = 1, j = 0;
        int k = (624 > keyused) ? 624 : keyused;
        for (; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint32_t)j;
            i++;
            j++;
            if (i >= 624) { mt[0] = mt[623]; i = 1; }
            if (j >= keyused) j = 0;
        }
        for (k = 623; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
            i++;
            if (i >= 624) { mt[0] = mt[623]; i = 1; }
        }
        mt[0] = 0x80000000u;
        idx = 624;
    }
    uint32_t genrand() {
        if (idx >= 624) {
            for (int kk = 0; kk < 624; kk++) {
                const uint32_t y = (mt[kk] & 0x80000000u) | (mt[(kk + 1) % 624] & 0x7fffffffu);
                mt[kk] = mt[(kk + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
            }
            idx = 0;
        }
        uint32_t y = mt[idx++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }
    uint32_t randbelow(int n) {  // n >= 1, CPython _randbelow_with_getrandbits
        int k = 0;
        for (uint32_t v = (uint32_t)n; v; v >>= 1) k++;  // bit_length
        uint32_t r;
        do { r = genrand() >> (32 - k); } while (r >= (uint32_t)n);
        return r;
    }
    void shuffle(std::vector<int>& x) {
        for (int i = (int)x.size() - 1; i >= 1; i--) {
            const int j = (int)randbelow(i + 1);
            std::swap(x[(size_t)i], x[(size_t)j]);
        }
    }
};

std::vector<std::vector<int>> upstream_sample_batches_py(const UpstreamPlan& pl,
                                                         const std::vector<std::array<int, 2>>& cam_shapes,
                                                         int test_count, uint32_t seed,
                                                         std::vector<int>* out_camera_order) {
    const int ncam = (int)cam_shapes.size(), N = pl.iterations;
    std::vector<std::vector<int>> out((size_t)std::max(N, 0));
    std::vector<int> cam_order((size_t)std::max(ncam, 0));
    std::iota(cam_order.begin(), cam_order.end(), 0);
    PyRng rng;
    rng.seed(seed);
    rng.shuffle(cam_order);  // Scene.__init__: random.shuffle(train.indices)
    if (test_count > 1) {    // Scene.__init__: random.shuffle(test.indices) (advances the same RNG stream)
        std::vector<int> t((size_t)test_count);
        std::iota(t.begin(), t.end(), 0);
        rng.shuffle(t);
    }
    if (out_camera_order) *out_camera_order = cam_order;
    if (ncam <= 0) return out;

    // self.cameras order = shuffled train indices -> shapes in row order
    std::vector<int> shapes((size_t)ncam);
    std::vector<std::array<int, 2>> uniq;
    for (int r = 0; r < ncam; r++) {
        const std::array<int, 2>& sh = cam_shapes[(size_t)cam_order[(size_t)r]];
        int id = -1;
        for (size_t u = 0; u < uniq.size(); u++)
            if (uniq[u] == sh) { id = (int)u; break; }
        if (id < 0) { id = (int)uniq.size(); uniq.push_back(sh); }
        shapes[(size_t)r] = id;
    }
    std::vector<int> counts(uniq.size(), 0);
    for (int s : shapes) counts[(size_t)s]++;

    std::vector<int> rows((size_t)ncam);
    std::iota(rows.begin(), rows.end(), 0);
    auto shuffled_stack = [&]() {
        std::vector<int> idx = rows;
        rng.shuffle(idx);
        std::reverse(idx.begin(), idx.end());
        return idx;
    };
    std::vector<int> stack(rows.rbegin(), rows.rend());  // rows[::-1]

    for (int iteration = 1; iteration < N; iteration++) {
        const int size = pl.batch_size[iteration];
        std::vector<int> batch;
        int shape = -1, guard = 0;
        while ((int)batch.size() < size) {
            if (stack.empty()) stack = shuffled_stack();
            if (batch.empty()) {
                batch.push_back(stack.back());
                stack.pop_back();
                shape = shapes[(size_t)batch[0]];
                continue;
            }
            if ((int)batch.size() == counts[(size_t)shape]) break;
            int j = -1;
            for (int k = (int)stack.size() - 1; k >= 0; k--) {
                const int row = stack[(size_t)k];
                if (shapes[(size_t)row] == shape && std::find(batch.begin(), batch.end(), row) == batch.end()) {
                    j = k;
                    break;
                }
            }
            if (j < 0) {
                std::vector<int> fresh = shuffled_stack();
                stack.insert(stack.begin(), fresh.begin(), fresh.end());
                if (++guard > 1000000) break;
                continue;
            }
            batch.push_back(stack[(size_t)j]);
            stack[(size_t)j] = stack.back();
            stack.pop_back();
        }
        // row -> sorted-name camera id (our camera arrays are indexed in input order)
        for (int& r : batch) r = cam_order[(size_t)r];
        out[(size_t)iteration] = batch;
    }
    return out;
}

// ---------------------------------------------------------------------------
// initialization (gaussian_model.py::create_from_pcd + storage addInitialGaussians)
// ---------------------------------------------------------------------------
// Brute-force 3-nearest-neighbour mean squared distance: O(n^2), exact reference (small n, tests).
void knn3_mean_dist2_bruteforce(const float* pos, int n, float* dist2_out) {
    // brute-force 3-nearest-neighbour mean squared distance (self excluded), like SimpleKNN::boxMeanDist
    for (int i = 0; i < n; i++) {
        float b0 = 3.4e38f, b1 = 3.4e38f, b2 = 3.4e38f;
        const float xi = pos[i * 3 + 0], yi = pos[i * 3 + 1], zi = pos[i * 3 + 2];
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            const float dx = pos[j * 3 + 0] - xi, dy = pos[j * 3 + 1] - yi, dz = pos[j * 3 + 2] - zi;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < b2) {
                if (d2 < b1) {
                    b2 = b1;
                    if (d2 < b0) { b1 = b0; b0 = d2; } else { b1 = d2; }
                } else {
                    b2 = d2;
                }
            }
        }
        const float sum = (n >= 4) ? (b0 + b1 + b2) : (n >= 2 ? (b0 + (n >= 3 ? b1 : 0.f)) : 0.f);
        const int cnt = n >= 4 ? 3 : (n >= 2 ? (n >= 3 ? 2 : 1) : 1);
        dist2_out[i] = sum / (float)cnt;
    }
}


// Grid-accelerated exact 3-NN mean squared distance (same values as the brute-force reference):
// uniform grid over the point-cloud bbox (avg ~1 point per cell), then for every point scan
// expanding cell shells until the 3rd-best distance is provably <= the distance of any unseen cell.
// O(n) expected instead of O(n^2): on a 140k-point scene this turns ~126 s of single-threaded
// init into a few milliseconds.
void knn3_mean_dist2(const float* pos, int n, float* dist2_out) {
#ifdef IGS_WITH_CUDA
    // GPU path first: exact 3-NN, no CPU involvement (the hashed grid below is the fallback).
    if (n > 1024 && knn3_mean_dist2_cuda(pos, n, dist2_out)) return;
#endif
    if (n <= 1024) { knn3_mean_dist2_bruteforce(pos, n, dist2_out); return; }
    float lo[3] = {pos[0], pos[1], pos[2]}, hi[3] = {pos[0], pos[1], pos[2]};
    for (int i = 1; i < n; i++)
        for (int k = 0; k < 3; k++) {
            const float v = pos[i * 3 + k];
            if (v < lo[k]) lo[k] = v;
            if (v > hi[k]) hi[k] = v;
        }
    double ext[3];
    for (int k = 0; k < 3; k++) ext[k] = (double)hi[k] - (double)lo[k];
    const double maxext = std::fmax(ext[0], std::fmax(ext[1], ext[2]));
    if (!(maxext > 0.0)) {  // all points coincide
        for (int i = 0; i < n; i++) dist2_out[i] = 0.f;
        return;
    }
    for (int k = 0; k < 3; k++) if (ext[k] < maxext * 1e-6) ext[k] = maxext * 1e-6;
    const double vol = ext[0] * ext[1] * ext[2];
    const double cell = std::cbrt(vol / (double)n);  // ~1 point per cell on average
    int g[3];
    double cs[3];
    for (int k = 0; k < 3; k++) {
        double gk = std::ceil(ext[k] / cell);
        if (gk < 1) gk = 1;
        if (gk > 1024) gk = 1024;
        g[k] = (int)gk;
        cs[k] = ext[k] / (double)g[k];
    }
    const size_t ncells = (size_t)g[0] * (size_t)g[1] * (size_t)g[2];
    std::vector<int> head(ncells, -1), next((size_t)n, -1);
    for (int i = 0; i < n; i++) {
        int c[3];
        for (int k = 0; k < 3; k++) {
            int ik = (int)(((double)pos[i * 3 + k] - lo[k]) / cs[k]);
            if (ik < 0) ik = 0;
            if (ik >= g[k]) ik = g[k] - 1;
            c[k] = ik;
        }
        const size_t ci = ((size_t)c[0] * (size_t)g[1] + (size_t)c[1]) * (size_t)g[2] + (size_t)c[2];
        next[i] = head[ci];
        head[ci] = i;
    }
    const double cmin = std::fmin(cs[0], std::fmin(cs[1], cs[2]));
    // every point searches the (read-only) hash grid on its own -> trivially parallel; the serial
    // version cost ~1.9 s for 52k COLMAP points on the 4090 box
    parallel_for_strided(n, [&](int i) {
        const float xi = pos[i * 3 + 0], yi = pos[i * 3 + 1], zi = pos[i * 3 + 2];
        int c[3];
        for (int k = 0; k < 3; k++) {
            int ik = (int)(((double)pos[i * 3 + k] - lo[k]) / cs[k]);
            if (ik < 0) ik = 0;
            if (ik >= g[k]) ik = g[k] - 1;
            c[k] = ik;
        }
        float b0 = 3.4e38f, b1 = 3.4e38f, b2 = 3.4e38f;
        const int maxr = std::max(g[0], std::max(g[1], g[2]));
        for (int r = 0; r <= maxr; r++) {
            const int x0 = std::max(0, c[0] - r), x1 = std::min(g[0] - 1, c[0] + r);
            const int y0 = std::max(0, c[1] - r), y1 = std::min(g[1] - 1, c[1] + r);
            const int z0 = std::max(0, c[2] - r), z1 = std::min(g[2] - 1, c[2] + r);
            for (int ix = x0; ix <= x1; ix++)
                for (int iy = y0; iy <= y1; iy++)
                    for (int iz = z0; iz <= z1; iz++) {
                        if (std::max(std::abs(ix - c[0]), std::max(std::abs(iy - c[1]), std::abs(iz - c[2]))) != r) continue;
                        const size_t ci = ((size_t)ix * (size_t)g[1] + (size_t)iy) * (size_t)g[2] + (size_t)iz;
                        for (int j = head[ci]; j >= 0; j = next[j]) {
                            if (j == i) continue;
                            const float dx = pos[j * 3 + 0] - xi, dy = pos[j * 3 + 1] - yi, dz = pos[j * 3 + 2] - zi;
                            const float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < b2) {
                                if (d2 < b1) {
                                    b2 = b1;
                                    if (d2 < b0) { b1 = b0; b0 = d2; } else { b1 = d2; }
                                } else {
                                    b2 = d2;
                                }
                            }
                        }
                    }
            // any cell outside shell r is at distance >= r * cmin from point i
            const float bound = (float)((double)r * cmin);
            if (r > 0 && b2 <= bound * bound) break;
        }
        const float sum = (n >= 4) ? (b0 + b1 + b2) : (n >= 2 ? (b0 + (n >= 3 ? b1 : 0.f)) : 0.f);
        const int cnt = n >= 4 ? 3 : (n >= 2 ? (n >= 3 ? 2 : 1) : 1);
        dist2_out[i] = sum / (float)cnt;
    });
}

void init_upstream_from_points(const float* pos, const float* rgb, int n, const UpstreamOpts& o, Gaussians& g) {
    const int base = n;
    const int grid = o.bbox_grid;
    const int faces = o.no_sample_bbox_faces ? 0 : 6 * grid * grid;
    const int total = base + faces;
    g.alloc(total, 3);  // storage degree 3; the active degree is driven by the plan
    std::fill(g.f_rest.begin(), g.f_rest.end(), 0.f);
    if (n <= 0) return;

    std::vector<float> dist2(n);
    knn3_mean_dist2(pos, n, dist2.data());
    const float inv_c0 = 1.f / SH_C0;
    const float init_op = logitf_(o.pcd_init_opacity);
    for (int i = 0; i < n; i++) {
        const float s = std::log(std::sqrt(std::fmax(dist2[i], 1e-7f)));
        for (int k = 0; k < 3; k++) {
            g.mean[i * 3 + k] = pos[i * 3 + k];
            g.log_scale[i * 3 + k] = s;
            g.f_dc[i * 3 + k] = (rgb[i * 3 + k] - 0.5f) * inv_c0;
        }
        g.quat[i * 4 + 0] = 1.f; g.quat[i * 4 + 1] = 0.f; g.quat[i * 4 + 2] = 0.f; g.quat[i * 4 + 3] = 0.f;
        g.opacity_logit[i] = init_op;
    }

    if (faces > 0) {
        float lo[3] = {pos[0], pos[1], pos[2]}, hi[3] = {pos[0], pos[1], pos[2]};
        for (int i = 1; i < n; i++)
            for (int k = 0; k < 3; k++) {
                lo[k] = std::fmin(lo[k], pos[i * 3 + k]);
                hi[k] = std::fmax(hi[k], pos[i * 3 + k]);
            }
        const float mean_dim = ((hi[0] - lo[0]) + (hi[2] - lo[2]) + (hi[1] - lo[1])) * (1.f / 3.f);
        const float step_sz = mean_dim * (1.f / (float)grid);
        const float bscale = std::log(std::sqrt(step_sz * step_sz));
        const float bop = logitf_(o.bbox_face_opacity);
        const int cells = grid * grid;
        for (int t = 0; t < faces; t++) {
            const int face = t / cells, cell = t % cells, axis = face >> 1;
            const int a = axis == 0 ? 1 : 0, b = axis == 2 ? 1 : 2;
            float p[3];
            p[axis] = (face & 1) ? hi[axis] : lo[axis];
            {
                const float st = (hi[a] - lo[a]) / (float)(grid - 1);
                const int i0 = cell / grid;
                p[a] = i0 < grid / 2 ? std::fma(st, (float)i0, lo[a]) : std::fma(-st, (float)(grid - 1 - i0), hi[a]);
            }
            {
                const float st = (hi[b] - lo[b]) / (float)(grid - 1);
                const int i0 = cell % grid;
                p[b] = i0 < grid / 2 ? std::fma(st, (float)i0, lo[b]) : std::fma(-st, (float)(grid - 1 - i0), hi[b]);
            }
            const int r = base + t;
            for (int k = 0; k < 3; k++) {
                g.mean[r * 3 + k] = p[k];
                g.log_scale[r * 3 + k] = bscale;
                g.f_dc[r * 3 + k] = 0.f;
            }
            g.quat[r * 4 + 0] = 1.f; g.quat[r * 4 + 1] = 0.f; g.quat[r * 4 + 2] = 0.f; g.quat[r * 4 + 3] = 0.f;
            g.opacity_logit[r] = bop;
        }
    }
}

// ---------------------------------------------------------------------------
// densify score / stats
// ---------------------------------------------------------------------------
float long_axis_score(float grad_accum, float grad_abs_accum, int denom, float ratio_epsilon) {
    const float inv = denom != 0 ? 1.f / (float)denom : 0.f;
    const float grads = denom != 0 ? grad_accum * inv : 0.f;
    const float grads_abs = denom != 0 ? grad_abs_accum * inv : 0.f;
    const float r = std::fmin(1.f, std::fmax(0.f, (grads + ratio_epsilon) / (grads_abs + ratio_epsilon)));
    const float x = 1.f - r;
    const float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
    // upstream: x2=x*x, x4=x2*x2, x8=x4*x4, w = base + weight*((x8*x4)*(x2*x)) = 0.8 + 25*(1-r)^15
    const float w = 0.8f + 25.f * ((x8 * x4) * (x2 * x));
    return std::fabs(grads_abs) * w;
}

void UpstreamDensifyStats::resize(int n) {
    accum.assign(n, 0.f);
    accum_abs.assign(n, 0.f);
    denom.assign(n, 0);
    ever_visible.assign(n, 0);
}
void UpstreamDensifyStats::clear() {
    std::fill(accum.begin(), accum.end(), 0.f);
    std::fill(accum_abs.begin(), accum_abs.end(), 0.f);
    std::fill(denom.begin(), denom.end(), 0);
    std::fill(ever_visible.begin(), ever_visible.end(), (unsigned char)0);
}
void UpstreamDensifyStats::add(int i, float g_norm, float g_abs_norm) {
    accum[i] += g_norm;
    accum_abs[i] += g_abs_norm;
    denom[i] += 1;
}

// ---------------------------------------------------------------------------
// long-axis split
// ---------------------------------------------------------------------------
static void quat_to_rot(const float* q, float R[9]) {
    float nrm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(nrm > 0.f)) nrm = 1.f;
    const float r = q[0] / nrm, x = q[1] / nrm, y = q[2] / nrm, z = q[3] / nrm;
    R[0] = 1.f - 2.f * (y * y + z * z);
    R[1] = 2.f * (x * y - r * z);
    R[2] = 2.f * (x * z + r * y);
    R[3] = 2.f * (x * y + r * z);
    R[4] = 1.f - 2.f * (x * x + z * z);
    R[5] = 2.f * (y * z - r * x);
    R[6] = 2.f * (x * z - r * y);
    R[7] = 2.f * (y * z + r * x);
    R[8] = 1.f - 2.f * (x * x + y * y);
}

int long_axis_split_one(Gaussians& g, int idx, const UpstreamOpts& o) {
    const int n = g.n;
    const float* sc = &g.log_scale[(size_t)idx * 3];
    int axis = 0;
    float max_raw = sc[0];
    if (sc[1] > max_raw) { max_raw = sc[1]; axis = 1; }
    if (sc[2] > max_raw) { max_raw = sc[2]; axis = 2; }
    const float max_s = std::exp(max_raw);
    const float shrink = o.densify_child_shrink;
    const float log_long = std::log(std::fmax(1.f - shrink, 1e-6f));
    const float log_other = 0.5f * std::log(std::fmax(1.f - shrink * shrink, 1e-6f));
    const float op = logitf_(std::fmin(std::fmax(1.f / (1.f + std::exp(-g.opacity_logit[idx])), 1e-7f), 1.f - 1e-7f) *
                              o.densify_child_opacity_scale);

    float R[9];
    quat_to_rot(&g.quat[(size_t)idx * 4], R);
    const float d0 = R[0 * 3 + axis], d1 = R[1 * 3 + axis], d2 = R[2 * 3 + axis];
    const float off = max_s * o.densify_child_offset;
    const float pxyz[3] = {g.mean[idx * 3 + 0], g.mean[idx * 3 + 1], g.mean[idx * 3 + 2]};
    const float new_sc[3] = {sc[0] + (axis == 0 ? log_long : log_other), sc[1] + (axis == 1 ? log_long : log_other),
                             sc[2] + (axis == 2 ? log_long : log_other)};

    const int rest = g.rest_count();
    const int child = n;
    // append child (same layout as parent)
    g.mean.resize((size_t)(n + 1) * 3);
    g.log_scale.resize((size_t)(n + 1) * 3);
    g.quat.resize((size_t)(n + 1) * 4);
    g.opacity_logit.resize(n + 1);
    g.f_dc.resize((size_t)(n + 1) * 3);
    g.f_rest.resize((size_t)(n + 1) * rest);

    const float dir[3] = {d0, d1, d2};
    for (int k = 0; k < 3; k++) {
        g.mean[(size_t)idx * 3 + k] = pxyz[k] + dir[k] * off;
        g.mean[(size_t)child * 3 + k] = pxyz[k] - dir[k] * off;
        g.log_scale[(size_t)idx * 3 + k] = new_sc[k];
        g.log_scale[(size_t)child * 3 + k] = new_sc[k];
        g.f_dc[(size_t)child * 3 + k] = g.f_dc[(size_t)idx * 3 + k];
    }
    for (int k = 0; k < 4; k++) g.quat[(size_t)child * 4 + k] = g.quat[(size_t)idx * 4 + k];
    g.opacity_logit[idx] = op;
    g.opacity_logit[child] = op;
    if (rest > 0) std::memcpy(&g.f_rest[(size_t)child * rest], &g.f_rest[(size_t)idx * rest], sizeof(float) * rest);
    g.n = n + 1;
    return child;
}

float upstream_decay_opacity(float opacity_logit, float decay) {
    const float s = 1.f / (1.f + std::exp(-opacity_logit));
    return logitf_(s * decay);
}
float upstream_cap_opacity(float opacity_logit, float ceiling) {
    const float s = 1.f / (1.f + std::exp(-opacity_logit));
    return logitf_(std::fmin(s, ceiling));
}

// ---------------------------------------------------------------------------
// Adam state
// ---------------------------------------------------------------------------
void UpstreamAdam::init(const Gaussians& g, const UpstreamOpts& o) {
    slot[0].init((size_t)g.n * 3, o.adam_beta1, o.adam_beta2, o.adam_eps);
    slot[1].init((size_t)g.n * 3, o.adam_beta1, o.adam_beta2, o.adam_eps);
    slot[2].init((size_t)g.n * 4, o.adam_beta1, o.adam_beta2, o.adam_eps);
    slot[3].init((size_t)g.n, o.adam_beta1, o.adam_beta2, o.adam_eps);
    slot[4].init((size_t)g.n * 3, o.adam_beta1, o.adam_beta2, o.adam_eps);
    slot[5].init((size_t)g.n * g.rest_count(), o.adam_beta1, o.adam_beta2, o.adam_eps);
}
void UpstreamAdam::grow(const Gaussians& g) {
    slot[0].resize((size_t)g.n * 3);
    slot[1].resize((size_t)g.n * 3);
    slot[2].resize((size_t)g.n * 4);
    slot[3].resize((size_t)g.n);
    slot[4].resize((size_t)g.n * 3);
    slot[5].resize((size_t)g.n * g.rest_count());
}
void UpstreamAdam::clear_all() {
    for (int s = 0; s < 6; s++) slot[s].reset_all();
}

// ---------------------------------------------------------------------------
// event application
// ---------------------------------------------------------------------------
bool g_igs_morton_order = true;

// ---- Morton order (upstream densification_kernels.cu: kMortonAxisBits = 21, bounds over live xyz) ----
static inline unsigned long long morton_prep(unsigned long long v) {
    v = (v | (v << 32)) & 0x001F00000000FFFFULL;
    v = (v | (v << 16)) & 0x001F0000FF0000FFULL;
    v = (v | (v << 8)) & 0x100F00F00F00F00FULL;
    v = (v | (v << 4)) & 0x10C30C30C30C30C3ULL;
    v = (v | (v << 2)) & 0x1249249249249249ULL;
    return v;
}
static inline unsigned long long morton64(const float* p, const float* mn, const float* mx) {
    const long long kMax = (1ll << 21) - 1;
    unsigned long long code = 0;
    for (int c = 0; c < 3; ++c) {
        float denom = mx[c] - mn[c];
        if (denom < 1e-12f) denom = 1e-12f;
        const float q = (p[c] - mn[c]) * ((float)kMax / denom);
        long long v = (long long)q;  // trunc toward zero, like __float2ll_rz
        v = v < 0 ? 0 : (v > kMax ? kMax : v);
        code |= morton_prep((unsigned long long)v) << c;
    }
    return code;
}
std::vector<int> upstream_morton_perm(const Gaussians& g) {
    std::vector<int> perm((size_t)g.n);
    std::iota(perm.begin(), perm.end(), 0);
    if (g.n <= 1) return perm;
    float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (int i = 0; i < g.n; i++)
        for (int c = 0; c < 3; c++) {
            mn[c] = std::fmin(mn[c], g.mean[(size_t)i * 3 + c]);
            mx[c] = std::fmax(mx[c], g.mean[(size_t)i * 3 + c]);
        }
    std::vector<unsigned long long> code((size_t)g.n);
    for (int i = 0; i < g.n; i++) code[i] = morton64(&g.mean[(size_t)i * 3], mn, mx);
    std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) { return code[a] < code[b]; });
    return perm;
}

void upstream_compact_all(Gaussians& g, const std::vector<int>& keep, UpstreamAdam& adam, UpstreamDensifyStats* stats,
                          UpstreamFreqStats* freq, bool force_permute) {
    const int m = (int)keep.size();
    if (m == g.n && !force_permute) return;
    static int cprof = -1;
    if (cprof < 0) { const char* e = std::getenv("IGS_EVENTPROF"); cprof = (e && e[0] == '1') ? 1 : 0; }
    double cp_t = 0.0, cp_p = 0.0, cp_a = 0.0, cp_s = 0.0, cp_f = 0.0;
    auto cp_now = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    if (cprof) cp_t = cp_now();
    const int rest = g.rest_count();
    // The gather itself is cheap; the cost was allocating ~350 MB of fresh pages on every event, so
    // first-touch dominated (~180 ms per event, ~1.5 s per run). Buffers now come from a persistent
    // pool and ping-pong into the live vectors via swap, so nothing is reallocated after the first
    // event. The pool is indexed (never a reference across take()) because growing the outer vector
    // would invalidate it.
    static std::vector<std::vector<float>> pool_f;
    static std::vector<std::vector<int>> pool_i;
    static std::vector<std::vector<unsigned char>> pool_b;
    if (pool_f.size() < 24) pool_f.resize(24);
    if (pool_i.size() < 12) pool_i.resize(12);
    if (pool_b.size() < 6) pool_b.resize(6);
    int fi = 0, ii = 0, bi = 0;
    auto take_f = [&](size_t n) {
        const int k = fi++;
        if (pool_f[(size_t)k].size() < n) pool_f[(size_t)k].resize(n);
        return k;
    };
    auto take_i = [&](size_t n) {
        const int k = ii++;
        if (pool_i[(size_t)k].size() < n) pool_i[(size_t)k].resize(n);
        return k;
    };
    auto take_b = [&](size_t n) {
        const int k = bi++;
        if (pool_b[(size_t)k].size() < n) pool_b[(size_t)k].resize(n);
        return k;
    };
    auto pack = [&](std::vector<float>& v, int stride) {
        const int k = take_f((size_t)m * stride);
        std::vector<float>& o = pool_f[(size_t)k];
        parallel_for_strided(m, [&](int i) {
            std::memcpy(&o[(size_t)i * stride], &v[(size_t)keep[i] * stride], sizeof(float) * stride);
        });
        v.swap(o);                                   // v owns the pool row; old v becomes the pool row
        if (o.size() != (size_t)m * stride) o.resize((size_t)m * stride);
    };
    pack(g.mean, 3); pack(g.log_scale, 3); pack(g.quat, 4); pack(g.f_dc, 3);
    if (rest > 0) pack(g.f_rest, rest);
    {
        const int ko = take_f((size_t)m);
        std::vector<float>& o = pool_f[(size_t)ko];
        parallel_for_strided(m, [&](int i) { o[(size_t)i] = g.opacity_logit[(size_t)keep[(size_t)i]]; });
        g.opacity_logit.swap(o);
        if (o.size() != (size_t)m) o.resize((size_t)m);
    }
    g.n = m;
    if (cprof) { const double t = cp_now(); cp_p = t - cp_t; cp_t = t; }
    // Adam slots: densify each
    for (int s = 0; s < 6; s++) {
        const int stride = s == 0 ? 3 : s == 1 ? 3 : s == 2 ? 4 : s == 3 ? 1 : s == 4 ? 3 : rest;
        if (stride == 0) continue;
        AdamVec& a = adam.slot[s];
        const int km = take_f((size_t)m * stride), kv = take_f((size_t)m * stride);
        const int kt = take_i((size_t)m * stride);
        std::vector<float>& om = pool_f[(size_t)km];
        std::vector<float>& ov = pool_f[(size_t)kv];
        std::vector<int>& ot = pool_i[(size_t)kt];
        parallel_for_strided(m, [&](int i) {
            const size_t src = (size_t)keep[(size_t)i] * stride, dst = (size_t)i * stride;
            for (int k = 0; k < stride; k++) {
                om[dst + k] = a.m[src + k];
                ov[dst + k] = a.v[src + k];
                ot[dst + k] = a.t[src + k];
            }
        });
        a.m.swap(om); a.v.swap(ov); a.t.swap(ot);
        if (om.size() != (size_t)m * stride) om.resize((size_t)m * stride);
        if (ov.size() != (size_t)m * stride) ov.resize((size_t)m * stride);
        if (ot.size() != (size_t)m * stride) ot.resize((size_t)m * stride);
    }
    if (cprof) { const double t = cp_now(); cp_a = t - cp_t; cp_t = t; }
    if (stats && (int)stats->accum.size() > 0) {
        const int sn = (int)stats->accum.size();
        std::vector<float> oa(m, 0.f), oaa(m, 0.f);
        std::vector<int> od(m, 0);
        std::vector<unsigned char> oe(m, 0);
        const bool have_ev = (int)stats->ever_visible.size() == sn;
        parallel_for_strided(m, [&](int i) {
            const int src = keep[(size_t)i];
            if (src < sn) {
                oa[(size_t)i] = stats->accum[(size_t)src];
                oaa[(size_t)i] = stats->accum_abs[(size_t)src];
                od[(size_t)i] = stats->denom[(size_t)src];
                if (have_ev) oe[(size_t)i] = stats->ever_visible[(size_t)src];
            }
        });
        stats->accum.swap(oa); stats->accum_abs.swap(oaa); stats->denom.swap(od); stats->ever_visible.swap(oe);
    }
    if (cprof) { const double t = cp_now(); cp_s = t - cp_t; cp_t = t; }
    if (freq && freq->size() > 0) {
        const int fn = freq->size();
        UpstreamFreqStats nf;
        nf.resize(m);  // zeroed, size m
        {
            parallel_for_strided(m, [&](int i) {
                const int src = keep[(size_t)i];
                if (src >= fn) return;  // new gaussians keep zero stats
                nf.view_count[(size_t)i] = freq->view_count[(size_t)src];
                nf.eta_high[(size_t)i] = freq->eta_high[(size_t)src];
                nf.eta_low[(size_t)i] = freq->eta_low[(size_t)src];
                for (int c = 0; c < 3; c++) nf.split_k[(size_t)i * 3 + c] = freq->split_k[(size_t)src * 3 + c];
                const size_t dst_b = (size_t)i * UpstreamFreqStats::kProbeCells;
                const size_t src_b = (size_t)src * UpstreamFreqStats::kProbeCells;
                for (int c = 0; c < UpstreamFreqStats::kProbeCells; c++) {
                    nf.probe_seen[dst_b + c] = freq->probe_seen[src_b + c];
                    nf.probe_high[dst_b + c] = freq->probe_high[src_b + c];
                    nf.probe_lossgrad[dst_b + c] = freq->probe_lossgrad[src_b + c];
                }
            });
        }
        *freq = std::move(nf);
    }
    if (cprof) {
        cp_f = cp_now() - cp_t;
        std::fprintf(stderr, "[cmprof] m=%d params=%.1f adam=%.1f stats=%.1f freq=%.1f ms\n", m, cp_p * 1e3,
                     cp_a * 1e3, cp_s * 1e3, cp_f * 1e3);
    }
}

UpstreamEventResult upstream_apply_event(Gaussians& g, int iteration, const UpstreamPlan& pl,
                                         const UpstreamOpts& o, UpstreamAdam& adam, UpstreamDensifyStats* stats,
                                         UpstreamFreqStats* freq) {
    UpstreamEventResult res;
    const auto& ev = pl.event[iteration];

    if (ev.structure) {
        // v0.5: structure-tensor + frequency statistics + 27-cell probe densify (upstream densifyAndPrune)
        upstream_structure_densify(g, o, adam, stats, freq, res);
        for (int i = 0; i < g.n; i++) {
            const float c = upstream_cap_opacity(g.opacity_logit[i], o.structure_opacity_ceiling);
            if (c != g.opacity_logit[i]) res.capped++;
            g.opacity_logit[i] = c;
        }
        adam.clear_all();
        if (stats) stats->resize(g.n);  // zeroed, sized to the post-event count
        if (freq) freq->resize(g.n);    // zeroed (retained frequency window is cleared at every structure event)
        // upstream: structure densify gathers survivors in Morton order (densification.cpp enqueueMortonOrder)
        if (g_igs_morton_order && g.n > 1) {
            const std::vector<int> perm = upstream_morton_perm(g);
            upstream_compact_all(g, perm, adam, stats, freq, true);
        }
    }

    if (ev.long_axis) {
        const float thr = o.densify_grad_abs_threshold * o.densify_grad_consistency_mult;
        std::vector<int> parents;
        if (stats && (int)stats->accum.size() == g.n) {
            for (int i = 0; i < g.n; i++) {
                const float score = long_axis_score(stats->accum[i], stats->accum_abs[i], stats->denom[i]);
                if (score >= thr) parents.push_back(i);
            }
        }
        // gaussian budget (InstantGS maxGaussians): a long-axis split may not push n past capacity
        if (o.capacity > 0) {
            const int room = o.capacity - g.n;
            if ((int)parents.size() > room) parents.resize(room > 0 ? (size_t)room : 0);
        }
        const int n_old = g.n;
        for (size_t k = 0; k < parents.size(); k++) long_axis_split_one(g, parents[k], o);
        res.split_parents = (int)parents.size();
        if (res.split_parents > 0) {
            adam.grow(g);
            if (freq) freq->grow(g.n);  // children start with zero frequency stats (retained across the event)
        }
        // reset moments of each parent and its new child (other gaussians keep their history)
        for (size_t k = 0; k < parents.size(); k++) {
            const int p = parents[k], c = n_old + (int)k;
            const int stride[6] = {3, 3, 4, 1, 3, g.rest_count()};
            for (int s = 0; s < 6; s++) {
                for (int j = 0; j < stride[s]; j++) {
                    adam.slot[s].reset_elem((size_t)p * stride[s] + j);
                    adam.slot[s].reset_elem((size_t)c * stride[s] + j);
                }
            }
        }
        if (stats) stats->resize(g.n);  // all zero, sized to the post-split count
    }

    if (ev.reset) {
        for (int i = 0; i < g.n; i++) g.opacity_logit[i] = upstream_decay_opacity(g.opacity_logit[i], o.opacity_reset_decay);
        adam.clear_all();
        res.reset = true;
    }

    // opacity prune: standalone prune events use prune_min_opacity; structure events do the same
    // (plan.opacity_prune = structure || prune), long-axis events prune survivors with densify_prune_min_opacity.
    bool pruned_any = false;
    if (ev.prune || ev.structure) {
        const float min_op = o.prune_min_opacity;
        const bool scale_gate = o.prune_max_scale > 0.f;
        std::vector<int> keep;
        keep.reserve(g.n);
        for (int i = 0; i < g.n; i++) {
            const float s = 1.f / (1.f + std::exp(-g.opacity_logit[i]));
            bool drop = s < min_op;
            if (scale_gate) {
                const float ms = std::exp(std::fmax(std::fmax(g.log_scale[i * 3], g.log_scale[i * 3 + 1]), g.log_scale[i * 3 + 2]));
                if (ms > o.prune_max_scale) drop = true;
            }
            if (!drop) keep.push_back(i);
        }
        res.pruned += g.n - (int)keep.size();
        if ((int)keep.size() != g.n) {
            upstream_compact_all(g, keep, adam, stats, freq);
            pruned_any = true;
        }
    }
    (void)pruned_any;
    if (ev.long_axis && res.split_parents >= 0) {
        // survivors with opacity < densify_prune_min_opacity (prune_max_scale gate disabled by default)
        const float min_op = o.densify_prune_min_opacity;
        const bool scale_gate = o.prune_max_scale > 0.f;
        std::vector<int> keep;
        keep.reserve(g.n);
        for (int i = 0; i < g.n; i++) {
            const float s = 1.f / (1.f + std::exp(-g.opacity_logit[i]));
            bool drop = s < min_op;
            if (scale_gate) {
                const float ms = std::exp(std::fmax(std::fmax(g.log_scale[i * 3], g.log_scale[i * 3 + 1]), g.log_scale[i * 3 + 2]));
                if (ms > o.prune_max_scale) drop = true;
            }
            if (!drop) keep.push_back(i);
        }
        res.pruned += g.n - (int)keep.size();
        if ((int)keep.size() != g.n) upstream_compact_all(g, keep, adam, stats, freq);
    }
    res.kept = g.n;
    return res;
}