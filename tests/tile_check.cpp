// tile_check.cpp — verifies the 16x16 tile-binned CPU rasterizer against the naive global-scan
// reference: bit-level forward equality, gradient equality, tile-list invariants, thread determinism.
#include "../src/pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

int main() {
    const int W = 67, H = 53, N = 48;  // deliberately non-multiples of 16 (edge tiles are partial)
    Camera cam{};
    cam.width = W; cam.height = H;
    cam.fx = 1.2f * W; cam.fy = 1.2f * W; cam.cx = 0.5f * W; cam.cy = 0.5f * H;
    for (int i = 0; i < 9; i++) cam.R[i] = 0.f;
    cam.R[0] = 1; cam.R[4] = 1; cam.R[8] = 1;
    cam.t[2] = 3.5f;

    Gaussians g; g.alloc(N, 3);
    std::mt19937 rng(424242u); std::uniform_real_distribution<float> u(-1.f, 1.f);
    const int rest = g.rest_count();
    for (int i = 0; i < N; i++) {
        g.mean[3*i] = 1.1f * u(rng); g.mean[3*i+1] = 0.9f * u(rng); g.mean[3*i+2] = 0.6f * u(rng);
        for (int k = 0; k < 3; k++) g.log_scale[3*i+k] = std::log(0.05f + 0.03f * std::fabs(u(rng)));
        g.quat[4*i] = 1.f; for (int k = 1; k < 4; k++) g.quat[4*i+k] = 0.3f * u(rng);
        g.opacity_logit[i] = 0.5f * u(rng);
        for (int k = 0; k < 3; k++) g.f_dc[3*i+k] = 0.4f * u(rng);
        for (int k = 0; k < rest; k++) g.f_rest[(size_t)i*rest+k] = 0.08f * u(rng);
    }
    std::vector<float> gt((size_t)W*H*3); std::uniform_real_distribution<float> ug(0.1f, 0.9f);
    for (auto& v : gt) v = ug(rng);
    LossConfig lc; lc.ssim_weight = 0.0f;

    // ---- tile list invariants ----
    Projection pj; build_proj(g, cam, pj);
    const TileGrid& tg = pj.tiles;
    int fails = 0;
    {
        const int ntiles = tg.tiles_x * tg.tiles_y;
        bool ok = tg.tiles_x == (W + 15) / 16 && tg.tiles_y == (H + 15) / 16 && (int)tg.offsets.size() == ntiles + 1;
        for (int t = 0; t < ntiles && ok; t++) if (tg.offsets[t+1] < tg.offsets[t]) ok = false;
        if (tg.offsets[ntiles] != (int)tg.gid.size()) ok = false;
        // rank map: gaussian -> position in global depth order
        std::vector<int> rank(N, -1);
        for (int k = 0; k < N; k++) rank[pj.order[k]] = k;
        for (int t = 0; t < ntiles && ok; t++) {
            int prev = -1;
            for (int k = tg.offsets[t]; k < tg.offsets[t+1]; k++) {
                const int r = rank[tg.gid[k]];
                if (r <= prev) { ok = false; break; }
                prev = r;
            }
        }
        // every gaussian bbox-overlapping a tile is listed there
        int validN = 0; for (int i = 0; i < N; i++) validN += pj.proj[i].valid;
        std::vector<std::vector<int>> listed(ntiles);
        for (int t = 0; t < ntiles; t++) listed[t].assign(tg.gid.begin()+tg.offsets[t], tg.gid.begin()+tg.offsets[t+1]);
        for (int i = 0; i < N; i++) {
            const ProjGauss& p = pj.proj[i];
            if (!p.valid) continue;
            for (int ty = 0; ty < tg.tiles_y; ty++) for (int tx = 0; tx < tg.tiles_x; tx++) {
                const float x0 = tx * 16, x1 = x0 + 16, y0 = ty * 16, y1 = y0 + 16;
                const bool overlap = !(p.mx + p.radius < x0 || p.mx - p.radius > x1 || p.my + p.radius < y0 || p.my - p.radius > y1);
                const int t = ty * tg.tiles_x + tx;
                const bool has = std::find(listed[t].begin(), listed[t].end(), i) != listed[t].end();
                if (overlap != has) { ok = false; break; }
            }
        }
        std::printf("tile grid: %dx%d tiles (%d), entries %.2f/tile, valid gaussians %d\n", tg.tiles_x, tg.tiles_y,
                    ntiles, (double)tg.gid.size() / std::max(1, ntiles), validN);
        std::printf("tile invariants: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    // ---- forward / backward: tiled vs naive reference (single thread => identical arithmetic order) ----
    g_igs_smooth = false;
    g_igs_threads = 1;
    std::vector<float> out_ref((size_t)W*H*3), out_tile((size_t)W*H*3), out_tile4((size_t)W*H*3);
    raster_forward_cpu_ref(pj, W, H, out_ref.data());
    raster_forward_cpu(pj, W, H, out_tile.data());
    const double fdiff = max_abs_diff(out_ref, out_tile);
    std::printf("forward tiled vs ref: max_abs=%.3e  %s\n", fdiff, fdiff == 0.0 ? "PASS (bitwise)" : "FAIL");
    if (fdiff != 0.0) fails++;

    std::vector<float> d_out((size_t)W*H*3, 0.f);
    for (size_t i = 0; i < d_out.size(); i++) d_out[i] = 0.001f * std::sin((float)i * 0.37f) + 0.0007f * std::cos((float)i);
    Grads gref, gtile;
    raster_backward_cpu_ref(g, cam, pj, d_out.data(), gref);
    raster_backward_cpu(g, cam, pj, d_out.data(), gtile);
    double bdiff = 0.0;
    bdiff = std::max(bdiff, max_abs_diff(gref.mean, gtile.mean));
    bdiff = std::max(bdiff, max_abs_diff(gref.log_scale, gtile.log_scale));
    bdiff = std::max(bdiff, max_abs_diff(gref.quat, gtile.quat));
    bdiff = std::max(bdiff, max_abs_diff(gref.opacity_logit, gtile.opacity_logit));
    bdiff = std::max(bdiff, max_abs_diff(gref.f_dc, gtile.f_dc));
    bdiff = std::max(bdiff, max_abs_diff(gref.f_rest, gtile.f_rest));
    bdiff = std::max(bdiff, max_abs_diff(gref.m2d, gtile.m2d));
    std::printf("backward tiled vs ref: max_abs=%.3e  %s\n", bdiff, bdiff == 0.0 ? "PASS (bitwise)" : "FAIL");
    if (bdiff != 0.0) fails++;

    // ---- 4 threads tiled vs 1 thread tiled (determinism) ----
    g_igs_threads = 4;
    raster_forward_cpu(pj, W, H, out_tile4.data());
    const double tdiff = max_abs_diff(out_tile, out_tile4);
    Grads gtile4; raster_backward_cpu(g, cam, pj, d_out.data(), gtile4);
    const double gdiff = max_abs_diff(gtile.mean, gtile4.mean);
    std::printf("threads 4 vs 1 (tiled): forward=%.3e  mean-grad=%.3e  %s\n", tdiff, gdiff,
                (tdiff == 0.0 && gdiff < 1e-6) ? "PASS" : "FAIL");
    if (!(tdiff == 0.0 && gdiff < 1e-6)) fails++;
    g_igs_threads = 1;

    // ---- smooth mode (g_igs_smooth): tiled entry point must fall back to global scan ----
    g_igs_smooth = true;
    std::vector<float> out_s1((size_t)W*H*3), out_s2((size_t)W*H*3);
    raster_forward_cpu_ref(pj, W, H, out_s1.data());
    raster_forward_cpu(pj, W, H, out_s2.data());
    const double sdiff = max_abs_diff(out_s1, out_s2);
    std::printf("smooth mode fallback: max_abs=%.3e  %s\n", sdiff, sdiff == 0.0 ? "PASS" : "FAIL");
    if (sdiff != 0.0) fails++;
    g_igs_smooth = false;

    std::printf(fails == 0 ? "TILE_CHECK PASS\n" : "TILE_CHECK FAIL\n");
    return fails == 0 ? 0 : 1;
}
