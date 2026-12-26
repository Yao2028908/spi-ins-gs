// pyrand_check.cpp — cross-check upstream_sample_batches_py against CPython random (see /tmp/pyref.py).
#include <cstdio>
#include <vector>

#include "upstream.h"

int main() {
    UpstreamOpts o;
    const UpstreamPlan pl = make_upstream_plan(o);
    std::vector<std::array<int, 2>> shapes(161, {324, 210});
    std::vector<int> order;
    const auto b = upstream_sample_batches_py(pl, shapes, 24, 0, &order);
    std::printf("order0:");
    for (int i = 0; i < 16; i++) std::printf(" %d", order[(size_t)i]);
    std::printf("\n");
    const int its[] = {1, 2, 3, 100, 799, 800, 801, 999};
    for (int it : its) {
        std::printf("it %d:", it);
        for (int c : b[(size_t)it]) std::printf(" %d", c);
        std::printf("\n");
    }
    return 0;
}
