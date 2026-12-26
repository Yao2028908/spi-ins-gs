// sh_check.cpp — verify SH basis values (3DGS convention, a few analytic spot checks) and the
// analytic derivatives dY_k/d(direction) against central finite differences.
#include "../src/sh.h"

#include <cmath>
#include <cstdio>
#include <random>

int main() {
    std::mt19937 rng(123u);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    int bad = 0, checked = 0;
    for (int deg = 1; deg <= 3; deg++) {
        const int N = (deg + 1) * (deg + 1);
        double max_abs = 0.0, max_rel = 0.0;
        for (int t = 0; t < 200; t++) {
            float d[3] = {u(rng), u(rng), u(rng)};
            float n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (n < 1e-3f) continue;
            for (int c = 0; c < 3; c++) d[c] /= n;
            float Y[16], dY[48];
            sh_basis_grad(d, deg, Y, dY);
            const float eps = 1e-3f;
            for (int c = 0; c < 3; c++) {
                float dp[3] = {d[0], d[1], d[2]}, dm[3] = {d[0], d[1], d[2]};
                dp[c] += eps; dm[c] -= eps;
                float Yp[16], Ym[16];
                sh_basis(dp, deg, Yp);
                sh_basis(dm, deg, Ym);
                for (int k = 0; k < N; k++) {
                    const double num = ((double)Yp[k] - (double)Ym[k]) / (2.0 * eps);
                    const double ana = (double)dY[k * 3 + c];
                    const double abs_err = std::fabs(num - ana);
                    const double rel = abs_err / std::max(1e-6, std::max(std::fabs(num), std::fabs(ana)));
                    max_abs = std::max(max_abs, abs_err);
                    max_rel = std::max(max_rel, rel);
                    checked++;
                    if (abs_err > 5e-3) {
                        bad++;
                        if (bad < 10) std::printf("MISMATCH deg=%d k=%d c=%d ana=%.6f num=%.6f\n", deg, k, c, ana, num);
                    }
                }
            }
        }
        std::printf("degree %d: %d coeffs, dY/ddir max_abs=%.2e max_rel=%.2e\n", deg, N, max_abs, max_rel);
    }
    // spot-check a couple of values at +z (x=y=0,z=1): Y1=0, Y2=C1, Y3=0, Y6=C2_2*2, Y12=C3_3*2
    float z[3] = {0.f, 0.f, 1.f};
    float Y[16];
    sh_basis(z, 3, Y);
    const double exp6 = 0.31539156525252005 * 2.0, exp12 = 0.3731763325901154 * 2.0;
    if (std::fabs(Y[2] - 0.4886025119029199) > 1e-6 || std::fabs(Y[6] - exp6) > 1e-6 ||
        std::fabs(Y[12] - exp12) > 1e-6) {
        std::printf("SPOT CHECK FAIL Y2=%.6f Y6=%.6f Y12=%.6f\n", Y[2], Y[6], Y[12]);
        bad++;
    }
    std::printf(bad == 0 ? "SH_CHECK PASS (%d derivative entries checked)\n" : "SH_CHECK FAIL (%d)\n", checked);
    return bad == 0 ? 0 : 1;
}