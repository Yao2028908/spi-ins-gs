// optim.h — plain Adam optimizer for the native trainer
#pragma once
#include <cmath>
#include <vector>

struct Adam {
    std::vector<float> m, v;
    int t = 0;
    void init(size_t n) { m.assign(n, 0.f); v.assign(n, 0.f); t = 0; }
    // p -= lr * mhat / (sqrt(vhat) + eps),  bias-corrected
    void step(std::vector<float>& p, const std::vector<float>& g, float lr,
              float b1 = 0.9f, float b2 = 0.999f, float eps = 1e-15f) {
        t++;
        const float bc1 = 1.f - std::pow(b1, (float)t);
        const float bc2 = 1.f - std::pow(b2, (float)t);
        const size_t n = p.size();
        for (size_t i = 0; i < n; i++) {
            const float gi = g[i];
            if (!std::isfinite(gi)) continue;
            m[i] = b1 * m[i] + (1.f - b1) * gi;
            v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
            p[i] -= lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + eps);
        }
    }
};
// AdamVec — per-element Adam step counter (v0.4, upstream InstantGS semantics).
// InstantGS keeps a separate step count per parameter element (dense tensors reset their counters
// when a densification event zeroes its moments), so a newly created/appended gaussian or a reset
// element starts from t=0 with fresh moments while other elements keep their history.
// Defaults: beta1=0.6, beta2=0.9985, eps=1e-8 (InstantGS arguments/__init__.py).
// `step_elem(i, ...)`: optimizer state for one scalar; `step(...)`: all scalars of a vector.
struct AdamVec {
    std::vector<float> m, v;
    std::vector<int> t;  // per-element step count (bias correction)
    float b1 = 0.6f, b2 = 0.9985f, eps = 1e-8f;

    void init(size_t n, float beta1 = 0.6f, float beta2 = 0.9985f, float eps_ = 1e-8f) {
        m.assign(n, 0.f);
        v.assign(n, 0.f);
        t.assign(n, 0);
        b1 = beta1;
        b2 = beta2;
        eps = eps_;
    }
    size_t size() const { return m.size(); }
    void resize(size_t n) {  // new elements start fresh (m=v=0, t=0)
        m.resize(n, 0.f);
        v.resize(n, 0.f);
        t.resize(n, 0);
    }
    void reset_all() {
        std::fill(m.begin(), m.end(), 0.f);
        std::fill(v.begin(), v.end(), 0.f);
        std::fill(t.begin(), t.end(), 0);
    }
    void reset_elem(size_t i) {
        m[i] = 0.f;
        v[i] = 0.f;
        t[i] = 0;
    }
    void step_elem(size_t i, float& p, float g, float lr) {
        if (!std::isfinite(g)) return;
        int ti = ++t[i];
        m[i] = b1 * m[i] + (1.f - b1) * g;
        v[i] = b2 * v[i] + (1.f - b2) * g * g;
        const float bc1 = 1.f - std::pow(b1, (float)ti);
        const float bc2 = 1.f - std::pow(b2, (float)ti);
        p -= lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + eps);
    }
    // Apply to a whole parameter vector. `lr` scales each gradient: p -= lr * adam(g) (step on g*lr is
    // equivalent to lr*update because Adam is scale-equivariant up to eps; we pass lr into the update).
    void step(std::vector<float>& p, const std::vector<float>& g, float lr) {
        for (size_t i = 0; i < p.size(); i++) step_elem(i, p[i], g[i], lr);
    }
};
