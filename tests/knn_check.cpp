// knn_check.cpp — verify the grid-accelerated exact 3-NN init against the brute-force reference.
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include "upstream.h"

static bool run_case(int n, unsigned seed, bool clustered) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<float> pos((size_t)n * 3);
    const int clusters = clustered ? 8 : 1;
    std::vector<float> cc((size_t)clusters * 3);
    for (auto& v : cc) v = u(rng) * 10.f - 5.f;
    for (int i = 0; i < n; i++) {
        const int c = clustered ? (int)(rng() % clusters) : 0;
        for (int k = 0; k < 3; k++) pos[(size_t)i * 3 + k] = cc[(size_t)c * 3 + k] + (u(rng) - 0.5f) * (clustered ? 0.8f : 20.f);
    }
    // duplicate a few points to exercise ties
    for (int t = 0; t < 5 && n > 10; t++) for (int k = 0; k < 3; k++) pos[(size_t)t * 3 + k] = pos[(size_t)(n - 1 - t) * 3 + k];
    std::vector<float> a(n), b(n);
    knn3_mean_dist2_bruteforce(pos.data(), n, a.data());
    knn3_mean_dist2(pos.data(), n, b.data());
    double maxrel = 0;
    for (int i = 0; i < n; i++) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        const double r = d / std::fmax(1e-12, std::fabs((double)a[i]));
        if (r > maxrel) maxrel = r;
    }
    const bool ok = maxrel < 1e-5;
    std::printf("%-8s n=%-6d seed=%u clustered=%d  max rel diff = %.3e  %s\n", ok ? "ok" : "FAIL", n, seed, (int)clustered, maxrel, ok ? "" : "MISMATCH");
    return ok;
}

int main() {
    bool ok = true;
    ok &= run_case(2000, 1, false);
    ok &= run_case(5000, 2, true);
    ok &= run_case(20000, 3, true);
    ok &= run_case(20000, 4, false);
    ok &= run_case(1500, 5, true);
    std::printf("KNN_CHECK %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
