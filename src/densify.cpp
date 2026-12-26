// densify.cpp — adaptive density control: clone / split / prune / opacity reset.
#include "densify.h"

#include <algorithm>
#include <cmath>

static void copy_row(Gaussians& dst, int di, const Gaussians& src, int si) {
    const int rest = src.rest_count();
    for (int k = 0; k < 3; k++) {
        dst.mean[(size_t)di * 3 + k] = src.mean[(size_t)si * 3 + k];
        dst.log_scale[(size_t)di * 3 + k] = src.log_scale[(size_t)si * 3 + k];
        dst.f_dc[(size_t)di * 3 + k] = src.f_dc[(size_t)si * 3 + k];
    }
    for (int k = 0; k < 4; k++) dst.quat[(size_t)di * 4 + k] = src.quat[(size_t)si * 4 + k];
    dst.opacity_logit[di] = src.opacity_logit[si];
    for (int k = 0; k < rest; k++) dst.f_rest[(size_t)di * rest + k] = src.f_rest[(size_t)si * rest + k];
}

DensifyStats densify_step(Gaussians& g, const std::vector<float>& grad_stat, float scene_extent,
                          const DensifyConfig& cfg, std::mt19937& rng) {
    DensifyStats st;
    const int N = g.n;
    st.before = N;
    if (N == 0) return st;

    struct Item {
        int src;
        int kind;  // 0 keep, 1 clone duplicate, 2 split child A, 3 split child B
    };
    std::vector<Item> items;
    items.reserve((size_t)N * 2);

    int count = 0;
    const float split_scale_limit = cfg.percent_dense * scene_extent;
    const float max_scale_limit = cfg.max_scale_frac * scene_extent;

    for (int i = 0; i < N; i++) {
        const float op = sigmoidf_(g.opacity_logit[i]);
        const float s0 = std::exp(g.log_scale[(size_t)i * 3 + 0]);
        const float s1 = std::exp(g.log_scale[(size_t)i * 3 + 1]);
        const float s2 = std::exp(g.log_scale[(size_t)i * 3 + 2]);
        const float smax = std::max(s0, std::max(s1, s2));
        if (!(op >= cfg.min_opacity) || smax > max_scale_limit) {
            st.pruned++;
            continue;
        }
        const float gr = (i < (int)grad_stat.size()) ? grad_stat[i] : 0.f;
        const bool want_densify = gr > cfg.grad_threshold;
        if (!want_densify || count + 2 > cfg.max_gaussians) {
            items.push_back({i, 0});
            count++;
            continue;
        }
        if (smax <= split_scale_limit) {
            items.push_back({i, 0});
            items.push_back({i, 1});
            count += 2;
            st.cloned++;
        } else {
            items.push_back({i, 2});
            items.push_back({i, 3});
            count += 2;
            st.split++;
        }
    }

    Gaussians out;
    out.alloc(count, g.sh_degree);
    std::normal_distribution<float> normal(0.f, 1.f);
    const float inv_div = 1.f / cfg.split_scale_div;
    const float log_div = std::log(cfg.split_scale_div);

    int di = 0;
    for (const Item& it : items) {
        if (it.kind == 0 || it.kind == 1) {
            copy_row(out, di, g, it.src);
            di++;
            continue;
        }
        // split child: smaller scale, position jittered by N(0, Sigma_child)
        copy_row(out, di, g, it.src);
        for (int k = 0; k < 3; k++) out.log_scale[(size_t)di * 3 + k] -= log_div;
        float R[9];
        quat_to_R(&g.quat[(size_t)it.src * 4], R);
        const float s[3] = {std::exp(out.log_scale[(size_t)di * 3 + 0]),
                            std::exp(out.log_scale[(size_t)di * 3 + 1]),
                            std::exp(out.log_scale[(size_t)di * 3 + 2])};
        const float e[3] = {normal(rng), normal(rng), normal(rng)};
        for (int r = 0; r < 3; r++) {
            const float off = R[3 * r + 0] * s[0] * e[0] + R[3 * r + 1] * s[1] * e[1] + R[3 * r + 2] * s[2] * e[2];
            out.mean[(size_t)di * 3 + r] += off;
        }
        di++;
    }
    (void)inv_div;
    g = std::move(out);
    st.after = g.n;
    return st;
}

DensifyStats prune_gaussians(Gaussians& g, float scene_extent, const DensifyConfig& cfg) {
    DensifyStats st;
    const int N = g.n;
    st.before = N;
    if (N == 0) return st;
    const float max_scale_limit = cfg.max_scale_frac * scene_extent;
    std::vector<int> keep;
    keep.reserve(N);
    for (int i = 0; i < N; i++) {
        const float op = sigmoidf_(g.opacity_logit[i]);
        const float smax = std::max(std::exp(g.log_scale[(size_t)i * 3 + 0]),
                                    std::max(std::exp(g.log_scale[(size_t)i * 3 + 1]),
                                             std::exp(g.log_scale[(size_t)i * 3 + 2])));
        if (!(op >= cfg.min_opacity) || smax > max_scale_limit) {
            st.pruned++;
            continue;
        }
        keep.push_back(i);
    }
    if ((int)keep.size() == N) { st.after = N; return st; }
    Gaussians out;
    out.alloc((int)keep.size(), g.sh_degree);
    for (size_t k = 0; k < keep.size(); k++) copy_row(out, (int)k, g, keep[k]);
    g = std::move(out);
    st.after = g.n;
    return st;
}

int reset_opacity(Gaussians& g, float target) {
    const float p = std::min(std::max(target, 1e-5f), 1.f - 1e-5f);
    const float logit = std::log(p / (1.f - p));
    for (int i = 0; i < g.n; i++) g.opacity_logit[i] = logit;
    return g.n;
}