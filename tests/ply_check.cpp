// ply_check.cpp — PLY round-trip (write -> read) for SH degrees 0 and 3, shuffled-property PLY
// (3DGS exporter style), and truncate_sh re-packing.
#include "../src/ply_io.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL: %s\n", msg); fails++; } else std::printf("ok  : %s\n", msg); } while (0)

static double maxdiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30;
    double m = 0; for (size_t i = 0; i < a.size(); i++) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

int main() {
    for (int deg = 0; deg <= 3; deg += 3) {
        const int N = 37;
        Gaussians g; g.alloc(N, deg);
        std::mt19937 rng(77u + deg); std::uniform_real_distribution<float> u(-1.f, 1.f);
        const int rest = g.rest_count();
        for (int i = 0; i < N; i++) {
            for (int k = 0; k < 3; k++) g.mean[3*i+k] = u(rng);
            for (int k = 0; k < 4; k++) g.quat[4*i+k] = (k == 0 ? 1.f : 0.f) + 0.2f * u(rng);
            for (int k = 0; k < 3; k++) { g.log_scale[3*i+k] = -3.f + 0.5f * u(rng); g.f_dc[3*i+k] = 0.3f * u(rng); }
            g.opacity_logit[i] = u(rng);
            for (int k = 0; k < rest; k++) g.f_rest[(size_t)i*rest+k] = 0.1f * u(rng);
        }
        // normalized quats (what write_gaussian_ply stores)
        std::vector<float> qn = g.quat;
        for (int i = 0; i < N; i++) {
            float* q = &qn[4*i]; float n = std::sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
            for (int k = 0; k < 4; k++) q[k] /= n;
        }
        std::string path = "/tmp/igs_ply_check_" + std::to_string(deg) + ".ply";
        std::string err;
        CHECK(write_gaussian_ply(g, path, &err), ("write deg" + std::to_string(deg)).c_str());
        Gaussians h;
        CHECK(read_gaussian_ply(path, h, &err), ("read deg" + std::to_string(deg)).c_str());
        CHECK(h.n == N && h.sh_degree == deg, "n / sh_degree");
        CHECK(maxdiff(h.mean, g.mean) == 0.0, "mean bitwise");
        CHECK(maxdiff(h.log_scale, g.log_scale) == 0.0, "log_scale bitwise");
        CHECK(maxdiff(h.f_dc, g.f_dc) == 0.0, "f_dc bitwise");
        CHECK(maxdiff(h.opacity_logit, g.opacity_logit) == 0.0, "opacity bitwise");
        CHECK(maxdiff(h.f_rest, g.f_rest) == 0.0, "f_rest bitwise");
        CHECK(maxdiff(h.quat, qn) < 1e-7, "quat (normalized)");
    }

    // ---- shuffled property order (standard 3DGS export order: x y z f_dc opacity scale rot f_rest) ----
    {
        const int N = 3, rest = 9;
        std::vector<std::string> names = {"x","y","z","f_dc_0","f_dc_1","f_dc_2","opacity","scale_0","scale_1","scale_2",
                                          "rot_0","rot_1","rot_2","rot_3"};
        for (int k = 0; k < rest; k++) names.push_back("f_rest_" + std::to_string(k));
        std::string path = "/tmp/igs_ply_shuffled.ply";
        FILE* f = std::fopen(path.c_str(), "wb");
        std::string hdr = "ply\nformat binary_little_endian 1.0\ncomment shuffled test\nelement vertex 3\n";
        for (auto& nm : names) hdr += "property float " + nm + "\n";
        hdr += "end_header\n";
        std::fwrite(hdr.data(), 1, hdr.size(), f);
        std::vector<float> rows;
        for (int i = 0; i < N; i++) {
            std::vector<float> v(names.size());
            for (size_t c = 0; c < names.size(); c++) v[c] = (float)(i * 100 + (int)c) * 0.01f;
            v[0] = (float)i; v[1] = (float)i + 0.5f; v[2] = -(float)i;
            v[6] = 0.25f; v[10] = 1.f; v[11] = 0.f; v[12] = 0.f; v[13] = 0.f;
            rows.insert(rows.end(), v.begin(), v.end());
        }
        std::fwrite(rows.data(), sizeof(float), rows.size(), f);
        std::fclose(f);
        Gaussians h; std::string err;
        const bool ok = read_gaussian_ply(path, h, &err);
        CHECK(ok && h.n == 3 && h.sh_degree == 1, "shuffled 3DGS-style PLY parsed (deg inferred = 1)");
        if (ok) {
            CHECK(h.mean[3*2+0] == 2.f && h.mean[3*2+1] == 2.5f && h.mean[3*2+2] == -2.f, "shuffled: mean mapped by name");
            CHECK(h.opacity_logit[1] == 0.25f, "shuffled: opacity mapped by name");
            CHECK(h.f_rest[9*1 + 3] == rows[(size_t)1 * names.size() + 17], "shuffled: f_rest mapped by name");
        }
    }

    // ---- truncate_sh: deg3 -> deg1 keeps bands 0..1 of every channel ----
    {
        Gaussians g; g.alloc(5, 3);
        const int rest3 = g.rest_count();
        for (int i = 0; i < 5; i++) for (int k = 0; k < rest3; k++) g.f_rest[(size_t)i*rest3+k] = (float)(i * 1000 + k);
        std::vector<float> orig = g.f_rest;
        truncate_sh(g, 1);
        bool ok = g.sh_degree == 1 && (int)g.f_rest.size() == 5 * 9;
        for (int i = 0; i < 5 && ok; i++)
            for (int c = 0; c < 3 && ok; c++)
                for (int k = 0; k < 3; k++)  // bands 1..3 of degree 1
                    if (g.f_rest[(size_t)i*9 + c*3 + k] != orig[(size_t)i*45 + c*15 + k]) ok = false;
        CHECK(ok, "truncate_sh deg3->deg1 re-packs channel-major bands");
        const size_t sz = g.f_rest.size();
        truncate_sh(g, 3);
        CHECK(g.sh_degree == 1 && g.f_rest.size() == sz, "truncate_sh no-op when new_deg >= current");
    }

    std::printf(fails == 0 ? "PLY_CHECK PASS\n" : "PLY_CHECK FAIL\n");
    return fails == 0 ? 0 : 1;
}
