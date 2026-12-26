// structure_check.cpp — v0.5: unit checks for the structure-tensor densification port
//   1. structure tensor golden (tests/fixtures/st_golden_40x48.bin, numpy reference of upstream
//      structure_tensor_kernels.cu; max_abs 1.7e-6)
//   2. probe helpers: probe_keep_bits / kept_child_count / kept_cell_flat (brute-force equivalence)
//   3. frequency statistics view accumulation (formula check against an independent re-implementation)
//   4. structure event: clones + grid split + prune mask + opacity cap + stats clear
//   5. probe-gated grid split (single kept probe cell)
//   6. optimizer-score prune (lowest moment/(1-opacity)^2, protected parents skipped)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "upstream.h"

static int g_fail = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            g_fail++;                            \
            std::printf("FAIL %s:%d  ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);            \
            std::printf("\n");                   \
        }                                        \
    } while (0)

static float logit_ref(float p) { return std::log(p / (1.f - p)); }

// --- independent copies of the upstream hash helpers (statistics_kernels.cu) ---
static uint32_t pcg_ref(uint32_t in) {
    const uint32_t state = in * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
static void hash_normal2_ref(uint32_t s0, uint32_t s1, uint32_t idx, float& ex, float& ey) {
    const uint32_t h1 = pcg_ref(idx ^ s0), h2 = pcg_ref(idx ^ s1);
    const float u1 = 1.f - (float)(h1 >> 8) * 5.9604644775390625e-8f;
    const float u2 = (float)(h2 >> 8) * 5.9604644775390625e-8f;
    const float r = std::sqrt(-2.f * std::log(u1));
    ex = r * std::cos(6.2831853071795864f * u2);
    ey = r * std::sin(6.2831853071795864f * u2);
}

// ---------------------------------------------------------------------------
// 1. structure tensor golden
// ---------------------------------------------------------------------------
static void test_structure_tensor_golden() {
    FILE* f = std::fopen("tests/fixtures/st_golden_40x48.bin", "rb");
    CHECK(f != nullptr, "open tests/fixtures/st_golden_40x48.bin");
    if (!f) return;
    int H = 0, W = 0;
    if (std::fread(&H, 4, 1, f) != 1 || std::fread(&W, 4, 1, f) != 1) { std::fclose(f); CHECK(false, "header"); return; }
    std::vector<float> img((size_t)H * W * 3), ref((size_t)H * W);
    if (std::fread(img.data(), 4, img.size(), f) != img.size() ||
        std::fread(ref.data(), 4, ref.size(), f) != ref.size()) { std::fclose(f); CHECK(false, "body"); return; }
    std::fclose(f);
    StructureTensorMap m;
    std::string err;
    const bool ok = compute_structure_tensor(img.data(), H, W, m, &err);
    CHECK(ok && m.ok() && m.H == H && m.W == W, "compute_structure_tensor ok (%s)", err.c_str());
    if (!ok) return;
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double d = std::fabs((double)m.f[i] - (double)ref[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1e-12, (double)std::fabs(ref[i])));
        if (d > 2e-5) bad++;
    }
    std::printf("[structure tensor] %dx%d golden: max_abs=%.3g max_rel=%.3g bad(>2e-5)=%d\n", H, W, max_abs, max_rel, bad);
    CHECK(bad == 0 && max_abs < 2e-5, "structure tensor golden mismatch max_abs=%.3g", max_abs);
    // sampling helper: bilinear, zero padded, +1e-5
    const float s0 = st_sample_frequency(m, -5.f, -5.f);
    CHECK(std::fabs(s0 - 1e-5f) < 1e-9f, "sample outside = 1e-5 (%g)", s0);
    // at integer coordinates exactly the map value + 1e-5
    const float s1 = st_sample_frequency(m, 3.f, 2.f);
    CHECK(std::fabs(s1 - (m.f[(size_t)2 * W + 3] + 1e-5f)) < 1e-7f, "sample exact (%g)", s1);
    // pixelGradientScale
    CHECK(pixel_gradient_scale(64 * 48) == 8.f, "pgs(3072)=8 (%g)", pixel_gradient_scale(64 * 48));
    CHECK(pixel_gradient_scale(32 * 24) == 2.f, "pgs(768)=2 (%g)", pixel_gradient_scale(32 * 24));
    CHECK(pixel_gradient_scale(16 * 12) == 1.f, "pgs(192)=1 (%g)", pixel_gradient_scale(16 * 12));
    CHECK(pixel_gradient_scale(1) == 1.f, "pgs(1)=1");
}

// ---------------------------------------------------------------------------
// 2. probe helpers
// ---------------------------------------------------------------------------
static void test_probe_helpers() {
    // --- probe_keep_bits ---
    unsigned short seen[27], high[27];
    float loss[27];
    uint32_t bits = 0;
    // (a) uniform: seen=2 high=2 -> raw 1.0 > 0.6, loss_rel = 1.0 -> all 27 kept
    for (int i = 0; i < 27; i++) { seen[i] = 2; high[i] = 2; loss[i] = 1.0f; }
    CHECK(probe_keep_bits(seen, high, loss, 0.6f, 0.7f, bits) && bits == ((1u << 27) - 1u), "probe uniform all kept (%x)", bits);
    // (b) raw_score 0.5 <= 0.6 -> none kept
    for (int i = 0; i < 27; i++) { seen[i] = 2; high[i] = 1; loss[i] = 1.0f; }
    CHECK(!probe_keep_bits(seen, high, loss, 0.6f, 0.7f, bits) && bits == 0u, "probe raw 0.5 dropped (%x)", bits);
    // (c) only cells 3, 13 keep high; others seen but low -> loss_rel = 1 -> bits = {3, 13}
    for (int i = 0; i < 27; i++) { seen[i] = 1; high[i] = 0; loss[i] = 2.0f; }
    seen[3] = seen[13] = 1; high[3] = high[13] = 1;
    CHECK(probe_keep_bits(seen, high, loss, 0.6f, 0.7f, bits) && bits == ((1u << 3) | (1u << 13)), "probe cells 3,13 (%x)", bits);
    // (d) loss ratio filter: seen cells A=id 0 (loss 10) and B=id 1 (loss 0.5), both raw=1.
    //     mean = (10+0.5)/2 = 5.25; A: loss_rel = 10/5.25 ~ 1.9 (keep), B: 0.5/5.25 = 0.095 (drop)
    for (int i = 0; i < 27; i++) { seen[i] = 0; high[i] = 0; loss[i] = 0.f; }
    seen[0] = seen[1] = 1; high[0] = high[1] = 1; loss[0] = 10.f; loss[1] = 0.5f;
    CHECK(probe_keep_bits(seen, high, loss, 0.6f, 0.7f, bits) && bits == 1u, "probe loss ratio filter (%x)", bits);
    // (e) all seen = 0 -> no keep
    for (int i = 0; i < 27; i++) { seen[i] = 0; high[i] = 0; loss[i] = 0.f; }
    CHECK(!probe_keep_bits(seen, high, loss, 0.6f, 0.7f, bits) && bits == 0u, "probe unseen -> 0");

    // --- kept_child_count / kept_cell_flat vs brute force enumeration ---
    // axis partition for k children: cell 0 -> ix < k/2, cell 1 -> middle (odd k only, 1 slot), cell 2 -> rest
    auto axis_cell = [](int k, int ix) -> int {
        const int a = k >> 1;
        if (ix < a) return 0;
        if (ix < a + (k & 1)) return 1;
        return 2;
    };
    uint32_t rng = 12345u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    int checked_masks = 0;
    for (int trial = 0; trial < 200; trial++) {
        const int kx = 1 + (int)(next_u32() % 7), ky = 1 + (int)(next_u32() % 7), kz = 1 + (int)(next_u32() % 7);
        uint32_t mask = next_u32() & ((1u << 27) - 1u);
        if (trial == 0) mask = (1u << 27) - 1u;
        if (trial == 1) mask = 0u;
        if (trial == 2) mask = 1u << 13;
        std::vector<int> expect;
        for (int ix = 0; ix < kx; ix++)
            for (int iy = 0; iy < ky; iy++)
                for (int iz = 0; iz < kz; iz++) {
                    const int cx = axis_cell(kx, ix), cy = axis_cell(ky, iy), cz = axis_cell(kz, iz);
                    const int pid = 9 * cx + 3 * cy + cz;
                    if ((mask >> pid) & 1u) expect.push_back((ix * ky + iy) * kz + iz);
                }
        const int cnt = kept_child_count(mask, kx, ky, kz);
        CHECK(cnt == (int)expect.size(), "kept_child_count mask=%x k=(%d,%d,%d): %d vs %d", mask, kx, ky, kz, cnt,
              (int)expect.size());
        bool all_flat = true;
        for (int r = 0; r < cnt; r++) {
            const int flat = kept_cell_flat(mask, kx, ky, kz, r);
            if (flat != expect[(size_t)r]) all_flat = false;
        }
        CHECK(all_flat, "kept_cell_flat mask=%x k=(%d,%d,%d)", mask, kx, ky, kz);
        checked_masks++;
    }
    // full grid: flat == r for all r
    {
        const int kx = 3, ky = 4, kz = 2, full = kx * ky * kz;
        bool ok = kept_child_count(0x7ffffffu, kx, ky, kz) == full;
        for (int r = 0; r < full; r++)
            if (kept_cell_flat(0x7ffffffu, kx, ky, kz, r) != r) ok = false;
        CHECK(ok, "full grid flat == r");
    }
    std::printf("[probe helpers] 27-bit mask semantics + %d random (mask, kx, ky, kz) brute-force grid checks\n",
                checked_masks);
}

// ---------------------------------------------------------------------------
// 3. frequency statistics view accumulation
// ---------------------------------------------------------------------------
static void test_freq_stats_view() {
    Gaussians g;
    g.alloc(1, 0);
    g.mean = {0.5f, -0.2f, 3.0f};
    g.log_scale = {std::log(0.3f), std::log(0.2f), std::log(0.1f)};
    g.quat = {1.f, 0.f, 0.f, 0.f};
    g.opacity_logit[0] = logit_ref(0.9f);
    g.f_dc = {0.1f, 0.2f, 0.3f};

    // full-res camera: 64x48, fx=64 (tan_fovx=0.5), fy=48 (tan_fovy=0.5), R = identity
    Camera full_cam;
    full_cam.width = 64; full_cam.height = 48;
    full_cam.fx = 64.f; full_cam.fy = 48.f; full_cam.cx = 32.f; full_cam.cy = 24.f;
    const float I3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::memcpy(full_cam.R, I3, sizeof(I3));
    full_cam.t[0] = full_cam.t[1] = full_cam.t[2] = 0.f;

    // constant structure-tensor map 0.25 over 64x48
    StructureTensorMap st;
    st.H = 48; st.W = 64;
    st.f.assign((size_t)64 * 48, 0.25f);

    const int W = 16, H = 12;  // downscaled view (1/4)
    FreqViewData vd;
    vd.W = W; vd.H = H;
    vd.proj.resize(1);
    ProjGauss& p = vd.proj[0];
    p.valid = 1; p.mx = 8.2f; p.my = 6.1f; p.z = 2.0f;
    p.cov[0] = 0.8f; p.cov[1] = 0.1f; p.cov[2] = 0.6f;
    p.radius = 10.f; p.opacity = 0.9f;
    vd.m2d = {1e-3f, 5e-4f};
    vd.hit = {2};  // T_before > gate bit
    vd.d_out.assign((size_t)W * H * 3, 0.f);
    for (size_t k = 0; k < vd.d_out.size(); k++) vd.d_out[k] = 0.01f * (float)((int)(k % 7) - 3);
    freq_seed_hash(987654321ull, vd.seed0, vd.seed1);

    UpstreamOpts o;  // defaults: structure_grad_threshold 2e-4 -> freq grad threshold 2e-5
    UpstreamFreqStats fs;
    fs.resize(1);
    upstream_freq_stats_view(g, full_cam, vd, st, o, fs, /*probes=*/true);

    // ---- independent expectation ----
    const float pgs_view = 1.f;                 // pixelGradientScale(16*12) = 1
    const float grad_thr = 0.1f * o.structure_grad_threshold;
    const float gx = vd.m2d[0] * pgs_view, gy = vd.m2d[1] * pgs_view;
    CHECK(gx * gx + gy * gy > grad_thr * grad_thr, "active threshold sanity");
    const float cx = (64 - 1) * 0.5f, cy = (48 - 1) * 0.5f;
    const float lim = 1.3f * 0.5f;              // limx = limy
    const float fx = 64.f, fy = 48.f;           // st.W/(2*tan) = 64, st.H/(2*tan) = 48
    float ex, ey;
    hash_normal2_ref(vd.seed0, vd.seed1, 0u, ex, ey);
    const float L11 = std::sqrt(std::max(0.8f, 1e-6f)), L21 = 0.1f / L11, L22 = std::sqrt(std::max(0.6f - L21 * L21, 1e-6f));
    const float sx = L11 * ex + 8.2f, sy = 6.1f + (L21 * ex + L22 * ey);
    const float inv_wl = 0.25f + 1e-5f;         // constant map (sx, sy inside the map)
    CHECK(sx > 0 && sx < 64 && sy > 0 && sy < 48, "sample inside map (%g,%g)", sx, sy);
    const float x_z = (8.2f - cx) / fx, y_z = (6.1f - cy) / fy, inv_z = 0.5f;
    const float J00 = fx * inv_z, J02 = -J00 * std::min(lim, std::max(-lim, x_z));
    const float J11 = fy * inv_z, J12 = -J11 * std::min(lim, std::max(-lim, y_z));
    const float scale3[3] = {0.3f, 0.2f, 0.1f};
    float a2[3];
    for (int j = 0; j < 3; j++) {  // Rt = I
        const float axx = (j == 0) ? scale3[j] : 0.f, axy = (j == 1) ? scale3[j] : 0.f, axz = (j == 2) ? scale3[j] : 0.f;
        const float u = J00 * axx + J02 * axz, v = J11 * axy + J12 * axz;
        a2[j] = u * u + v * v + 1e-8f;
    }
    CHECK(fs.view_count[0] == 1, "freq view_count %d", fs.view_count[0]);
    for (int j = 0; j < 3; j++) {
        const float eta = std::sqrt(a2[j]) * inv_wl;
        const int k = std::min(65535, (int)std::ceil(std::sqrt(std::max(eta, 1.f))));
        CHECK((int)fs.split_k[j] == k, "split_k[%d] = %d (expect %d, eta=%.4f)", j, (int)fs.split_k[j], k, eta);
    }
    const float eta_max = std::sqrt(std::max(a2[0], std::max(a2[1], a2[2]))) * inv_wl;
    CHECK(fs.eta_high[0] == (eta_max > 0.75f ? 1 : 0) && fs.eta_low[0] == (eta_max <= 0.1f ? 1 : 0),
          "eta_max=%.4f high=%d low=%d", eta_max, (int)fs.eta_high[0], (int)fs.eta_low[0]);

    // probes: independent loop
    const float vec_x = (8.2f - cx) * (2.0f / fx), vec_y = (6.1f - cy) * (2.0f / fy);
    const float grad_scale = 64.f * 48.f / 3.f / 8.f;  // = 128: (stH*stW)/3/pixelGradientScale(st area)
    int exp_seen = 0, exp_high = 0;
    double exp_loss[27] = {0};
    for (int pid = 0; pid < 27; pid++) {
        const float ls[3] = {(float)((pid / 9) - 1), (float)(((pid / 3) % 3) - 1), (float)((pid % 3) - 1)};
        const float lx = ls[0] * 1.0f * scale3[0], ly = ls[1] * 1.0f * scale3[1], lz = ls[2] * 1.0f * scale3[2];
        const float pcx = vec_x + lx, pcy = vec_y + ly, pcz = 2.0f + lz;  // Rt = I
        if (!(pcz > 0.2f)) continue;
        const float inv_pcz = 1.f / pcz, pcx_z = pcx * inv_pcz, pcy_z = pcy * inv_pcz;
        const float sxp = fx * pcx_z + cx, syp = fy * pcy_z + cy;
        if (sxp < 0.f || sxp >= 64.f || syp < 0.f || syp >= 48.f) continue;
        const float inv_pw = 0.25f + 1e-5f;
        const float pJ00 = fx * inv_pcz, pJ02 = -pJ00 * std::min(lim, std::max(-lim, pcx_z));
        const float pJ11 = fy * inv_pcz, pJ12 = -pJ11 * std::min(lim, std::max(-lim, pcy_z));
        float amax = 0.f;
        for (int j = 0; j < 3; j++) {
            const float axx = (j == 0) ? scale3[j] : 0.f, axy = (j == 1) ? scale3[j] : 0.f,
                        axz = (j == 2) ? scale3[j] : 0.f;
            const float u = pJ00 * axx + pJ02 * axz, v = pJ11 * axy + pJ12 * axz;
            amax = std::max(amax, u * u + v * v + 1e-8f);
        }
        const float p_eta = std::sqrt(amax) * inv_pw;
        exp_seen++;
        if (p_eta > 0.75f) exp_high++;
        // bilinear zero-padded |d_out| sample at (sxp, syp) on the 16x12 view * pgs_view * grad_scale
        const float fx0 = std::floor(sxp), fy0 = std::floor(syp);
        const int x0 = (int)fx0, y0 = (int)fy0;
        const float wx1 = sxp - fx0, wy1 = syp - fy0;
        double gmag = 0.0;
        for (int dy = 0; dy <= 1; dy++) {
            const int yy = y0 + dy;
            if (yy < 0 || yy >= H) continue;
            const float wy = dy ? wy1 : 1.f - wy1;
            for (int dx = 0; dx <= 1; dx++) {
                const int xx = x0 + dx;
                if (xx < 0 || xx >= W) continue;
                const float w = wy * (dx ? wx1 : 1.f - wx1);
                const size_t base = ((size_t)yy * W + xx) * 3;
                for (int c = 0; c < 3; c++) gmag += (double)w * std::fabs(vd.d_out[base + c]);
            }
        }
        exp_loss[pid] = gmag * pgs_view * grad_scale;
    }
    int got_seen = 0, got_high = 0;
    double loss_err = 0.0;
    for (int pid = 0; pid < 27; pid++) {
        got_seen += fs.probe_seen[pid];
        got_high += fs.probe_high[pid];
        loss_err = std::max(loss_err, std::fabs((double)fs.probe_lossgrad[pid] - exp_loss[pid]));
    }
    CHECK(got_seen == exp_seen && got_high == exp_high, "probe counts seen %d/%d high %d/%d", got_seen, exp_seen, got_high,
          exp_high);
    CHECK(loss_err < 1e-4 * (1.0 + std::fabs(exp_loss[13])), "probe lossgrad max err %.3g", loss_err);
    std::printf("[freq stats] view_count=1 split_k=(%d,%d,%d) eta=%.4f; probes seen=%d high=%d lossgrad_err=%.3g\n",
                (int)fs.split_k[0], (int)fs.split_k[1], (int)fs.split_k[2], eta_max, got_seen, got_high, loss_err);

    // inactive cases: hit bit clear -> nothing; low grad -> nothing; opacity <= 0.4 -> nothing
    {
        FreqViewData v2 = vd;
        v2.hit = {1};
        UpstreamFreqStats f2; f2.resize(1);
        upstream_freq_stats_view(g, full_cam, v2, st, o, f2, true);
        CHECK(f2.view_count[0] == 0, "no T-hit bit -> inactive");
        v2 = vd; v2.m2d = {1e-6f, 1e-6f};
        UpstreamFreqStats f3; f3.resize(1);
        upstream_freq_stats_view(g, full_cam, v2, st, o, f3, true);
        CHECK(f3.view_count[0] == 0, "grad below 0.1*structure_grad_threshold -> inactive");
        Gaussians gl = g; gl.opacity_logit[0] = logit_ref(0.3f);
        UpstreamFreqStats f4; f4.resize(1);
        upstream_freq_stats_view(gl, full_cam, vd, st, o, f4, true);
        CHECK(f4.view_count[0] == 0, "opacity <= 0.4 -> inactive");
    }
}

// ---------------------------------------------------------------------------
// 4. structure event: clones + grid split + prune mask + cap + clear
// ---------------------------------------------------------------------------
static void test_structure_event_clone_split() {
    const bool morton_saved = g_igs_morton_order;
    g_igs_morton_order = false;  // this test asserts the pre-Morton survivor index order
    const int n = 5;
    Gaussians g;
    g.alloc(n, 0);
    for (int i = 0; i < n; i++) {
        g.mean[i * 3 + 0] = 5.f * i; g.mean[i * 3 + 1] = 0.f; g.mean[i * 3 + 2] = 0.f;
        g.quat[i * 4 + 0] = 1.f;
        g.opacity_logit[i] = logit_ref(0.5f);
        g.f_dc[i * 3 + 0] = 0.1f * i; g.f_dc[i * 3 + 1] = 0.2f; g.f_dc[i * 3 + 2] = 0.3f;
    }
    const float small = 0.05f, large = 0.5f;  // dense threshold = percent_dense(0.01) * spatial_lr_scale(10) = 0.1
    for (int k = 0; k < 3; k++) {
        g.log_scale[0 * 3 + k] = std::log(small);   // i=0: clone via high_ratio_and_grad
        g.log_scale[1 * 3 + k] = std::log(large);   // i=1: split via abs_high (8 grid children)
        g.log_scale[2 * 3 + k] = std::log(0.3f);    // i=2: prune (low_ratio)
        g.log_scale[3 * 3 + k] = std::log(0.3f);    // i=3: prune (never visible)
        g.log_scale[4 * 3 + k] = std::log(small);   // i=4: clone via clone_grad_high
    }

    UpstreamOpts o;
    o.spatial_lr_scale = 10.f;
    o.percent_dense = 0.01f;           // dense_extent_threshold = 0.1
    o.optimizer_prune_fraction = 0.f;  // isolated in test 6
    o.probe_split_ratio_threshold = 0.f;  // probes off -> full grid split
    o.prune_min_opacity = 0.05f;
    o.structure_opacity_ceiling = 0.8f;

    UpstreamDensifyStats st;
    st.resize(n);
    st.ever_visible.assign(n, 1);
    st.ever_visible[3] = 0;
    // i=0: mean grad 1e-4 (>= split_ratio_grad_threshold 1e-5, < 2e-4 clone_grad_high)
    st.accum[0] = 4 * 1e-4f; st.accum_abs[0] = 4 * 0.f; st.denom[0] = 4;
    // i=1: grads 0, grads_abs 3e-4 (>= abs threshold 2e-4) -> split
    st.accum[1] = 0.f; st.accum_abs[1] = 4 * 3e-4f; st.denom[1] = 4;
    // i=2: no gradient
    st.accum[2] = 0.f; st.accum_abs[2] = 0.f; st.denom[2] = 4;
    // i=3: never visible
    st.accum[3] = 0.f; st.accum_abs[3] = 0.f; st.denom[3] = 0;
    // i=4: clone_grad_high (grads 1e-3 >= 2e-4); no freq high
    st.accum[4] = 4 * 1e-3f; st.accum_abs[4] = 4 * 1e-3f; st.denom[4] = 4;

    UpstreamFreqStats fr;
    fr.resize(n);
    // i=0: eta_high ratio 1.0 -> high_ratio_and_grad
    fr.view_count[0] = 4; fr.eta_high[0] = 4;
    // i=2: eta_low ratio 1.0 -> prune
    fr.view_count[2] = 4; fr.eta_low[2] = 4;
    // i=4: eta_low ratio 0 (kept)
    fr.view_count[4] = 4;
    // i=1: split grid k = (2,2,2)
    fr.view_count[1] = 4;
    fr.split_k[1 * 3 + 0] = 2; fr.split_k[1 * 3 + 1] = 2; fr.split_k[1 * 3 + 2] = 2;

    UpstreamAdam a;
    a.init(g, o);
    for (int s = 0; s < 6; s++)
        for (size_t i = 0; i < a.slot[s].m.size(); i++) { a.slot[s].m[i] = 0.3f; a.slot[s].v[i] = 0.2f; a.slot[s].t[i] = 9; }

    // build a plan that has a structure event only at iteration 200
    UpstreamPlan pl;
    pl.iterations = 1000;
    pl.event.assign(1000, UpstreamPlan::Event{});
    pl.event[200].structure = true;
    const UpstreamEventResult r = upstream_apply_event(g, 200, pl, o, a, &st, &fr);

    // upstream semantics: a grid-split parent is REPLACED by its children (parents_with_children are dropped);
    // a cloned parent stays. live = 5 parents + 2 clones + 8 children = 15;
    // dropped: parent 1 (has children), parent 2 (low_ratio prune), parent 3 (never visible) -> 12 kept.
    CHECK(r.structure_clones == 2 && r.structure_splits == 8 && r.structure_pruned == 3 && r.kept == 12 && g.n == 12,
          "counts clones=%d splits=%d sp=%d pruned=%d kept=%d n=%d", r.structure_clones, r.structure_splits,
          r.structure_pruned, r.pruned, r.kept, g.n);
    CHECK(r.capped == 0 && r.optimizer_pruned == 0, "capped=%d optimizer_pruned=%d", r.capped, r.optimizer_pruned);
    // survivors keep ascending original index order:
    //   [orig 0, orig 4, clone(0)=5, clone(4)=6, children(1)=7..14]
    //   -> compacted: 0=parent0, 1=parent4, 2=clone0, 3=clone4, 4..11=children
    const float dlt = 3.4641016151377544f * 0.5f * large / 2.f;
    CHECK(g.mean[0] == 0.f && g.mean[3] == 20.f && g.mean[6] == 0.f && g.mean[9] == 20.f &&
              std::fabs(g.mean[12] - (5.f - dlt)) < 1e-4f,
          "parents + clones in order (%g,%g,%g,%g,%g)", g.mean[0], g.mean[3], g.mean[6], g.mean[9], g.mean[12]);
    // clone of 0 at compacted idx 2: same mean/scale/dc as parent 0
    // (parent 0 has dc = 0.1*0 = 0; parent 1 has 0.1; parent 4 has 0.4)
    CHECK(g.mean[6] == 0.f && g.mean[7] == 0.f && g.mean[8] == 0.f && std::fabs(g.f_dc[6] - 0.f) < 1e-6f &&
              std::fabs(g.f_dc[7] - 0.2f) < 1e-6f && std::fabs(g.f_dc[8] - 0.3f) < 1e-6f,
          "clone of 0 at idx 2: mean=(%g,%g,%g) dc=(%g,%g,%g)", g.mean[6], g.mean[7], g.mean[8], g.f_dc[6], g.f_dc[7],
          g.f_dc[8]);
    CHECK(std::fabs(g.log_scale[6] - std::log(small)) < 1e-6f && std::fabs(g.opacity_logit[2] - logit_ref(0.5f)) < 1e-6f,
          "clone of 0 scale/opacity");
    // clone of 4 at compacted idx 3: mean = 20, dc = 0.4
    CHECK(g.mean[9] == 20.f && std::fabs(g.f_dc[9] - 0.4f) < 1e-6f, "clone of 4 at idx 3: mean=%g dc=%g", g.mean[9], g.f_dc[9]);
    // children 4..11: parent 1 at (5,0,0), delta = sqrt(12)*(±0.5)*0.5/2 = ±0.4330127
    bool child_ok = true;
    for (int c = 0; c < 8; c++) {
        const int idx = 4 + c;
        const int ix = (c / 4) & 1, iy = (c / 2) & 1, iz = c & 1;
        const float ex = 5.f + (ix ? dlt : -dlt), ey = (iy ? dlt : -dlt), ez = (iz ? dlt : -dlt);
        if (std::fabs(g.mean[idx * 3 + 0] - ex) > 1e-4f || std::fabs(g.mean[idx * 3 + 1] - ey) > 1e-4f ||
            std::fabs(g.mean[idx * 3 + 2] - ez) > 1e-4f)
            child_ok = false;
        for (int k = 0; k < 3; k++)
            if (std::fabs(g.log_scale[idx * 3 + k] - (std::log(large) - std::log(2.f))) > 1e-5f) child_ok = false;
        if (std::fabs(g.opacity_logit[idx] - logit_ref(0.5f)) > 1e-6f || g.quat[idx * 4 + 0] != 1.f) child_ok = false;
        if (std::fabs(g.f_dc[idx * 3 + 0] - 0.1f) > 1e-6f) child_ok = false;  // parent 1 dc = 0.1
    }
    CHECK(child_ok, "grid-split children geometry/scale/opacity/sh");
    // Adam cleared, densify + freq stats resized and zeroed
    bool cleared = true;
    for (int s = 0; s < 6; s++)
        for (size_t i = 0; i < a.slot[s].m.size(); i++)
            if (a.slot[s].m[i] != 0.f || a.slot[s].v[i] != 0.f || a.slot[s].t[i] != 0) cleared = false;
    CHECK(cleared, "structure event clears all Adam moments");
    bool stats_zero = (int)st.accum.size() == 12 && (int)st.ever_visible.size() == 12;
    for (float v : st.accum) stats_zero = stats_zero && v == 0.f;
    for (unsigned char v : st.ever_visible) stats_zero = stats_zero && v == 0;
    CHECK(stats_zero, "densify stats cleared + resized");
    bool freq_zero = fr.size() == 12;
    for (auto v : fr.view_count) freq_zero = freq_zero && v == 0;
    for (auto v : fr.split_k) freq_zero = freq_zero && v == 0;
    for (auto v : fr.probe_seen) freq_zero = freq_zero && v == 0;
    for (auto v : fr.probe_high) freq_zero = freq_zero && v == 0;
    for (auto v : fr.probe_lossgrad) freq_zero = freq_zero && v == 0.f;
    CHECK(freq_zero, "freq + probe stats cleared + resized");
    std::printf("[structure event] clones=2 splits=8 structure_pruned=3 -> n=%d (child delta=%.4f)\n", g.n, dlt);
    g_igs_morton_order = morton_saved;
}

// ---------------------------------------------------------------------------
// 5. probe-gated grid split: only the center probe cell kept -> 1 child at the parent center
// ---------------------------------------------------------------------------
static void test_structure_probe_split() {
    Gaussians g;
    g.alloc(1, 0);
    g.mean = {1.f, 2.f, 3.f};
    g.log_scale = {std::log(0.5f), std::log(0.5f), std::log(0.5f)};
    g.quat = {1.f, 0.f, 0.f, 0.f};
    g.opacity_logit[0] = logit_ref(0.6f);
    g.f_dc = {0.2f, 0.3f, 0.4f};

    UpstreamOpts o;
    o.spatial_lr_scale = 10.f;
    o.percent_dense = 0.01f;  // dense threshold 0.1 -> 0.5 is "large"
    o.optimizer_prune_fraction = 0.f;
    o.probe_split_ratio_threshold = 0.6f;
    o.probe_loss_ratio_threshold = 0.7f;

    UpstreamDensifyStats st;
    st.resize(1);
    st.ever_visible.assign(1, 1);
    st.accum[0] = 0.f; st.accum_abs[0] = 3e-4f; st.denom[0] = 1;  // abs_high -> split
    UpstreamFreqStats fr;
    fr.resize(1);
    fr.view_count[0] = 2;
    fr.split_k[0] = 3; fr.split_k[1] = 3; fr.split_k[2] = 3;
    for (int pid = 0; pid < 27; pid++) { fr.probe_seen[pid] = 2; fr.probe_high[pid] = 0; fr.probe_lossgrad[pid] = 2.f; }
    const int center = 13;  // probeCellX=1, Y=1, Z=1 (gx=gy=gz=0)
    fr.probe_high[center] = 2;  // raw score 1.0 > 0.6, loss_rel = 1.0 -> keep center only
    // make another cell the only survivor to test kept_cell_flat ordering: cell (0,0,0) = pid 0 -> lower corner child
    UpstreamAdam a;
    a.init(g, o);
    UpstreamPlan pl;
    pl.iterations = 1000;
    pl.event.assign(1000, UpstreamPlan::Event{});
    pl.event[200].structure = true;

    {
        // center-only cell kept -> 1 child at the parent position; the split parent is dropped -> n == 1
        Gaussians gc = g;
        UpstreamDensifyStats stc = st;
        UpstreamFreqStats frc = fr;
        UpstreamAdam ac = a;
        const auto r = upstream_apply_event(gc, 200, pl, o, ac, &stc, &frc);
        CHECK(r.structure_splits == 1 && r.kept == 1 && gc.n == 1, "probe center-only: splits=%d kept=%d n=%d",
              r.structure_splits, r.kept, gc.n);
        CHECK(std::fabs(gc.mean[0] - 1.f) < 1e-6f && std::fabs(gc.mean[1] - 2.f) < 1e-6f && std::fabs(gc.mean[2] - 3.f) < 1e-6f,
              "center child at parent pos (%g,%g,%g)", gc.mean[0], gc.mean[1], gc.mean[2]);
        for (int k = 0; k < 3; k++)
            CHECK(std::fabs(gc.log_scale[k] - (std::log(0.5f) - std::log(3.f))) < 1e-5f, "child scale axis %d (%g)", k,
                  gc.log_scale[k]);
        CHECK(std::fabs(gc.f_dc[0] - 0.2f) < 1e-6f && std::fabs(gc.opacity_logit[0] - logit_ref(0.6f)) < 1e-6f,
              "child inherits dc/opacity");
    }
    {
        // keep only cell pid 0 -> axis cells (0,0,0) -> ix=iy=iz=0 -> gx=gy=gz=-1
        Gaussians gc = g;
        UpstreamDensifyStats stc = st;
        UpstreamFreqStats frc = fr;
        frc.probe_high[center] = 0;
        frc.probe_high[0] = 2;
        UpstreamAdam ac = a;
        const auto r = upstream_apply_event(gc, 200, pl, o, ac, &stc, &frc);
        CHECK(r.structure_splits == 1 && gc.n == 1, "probe corner-only: splits=%d n=%d", r.structure_splits, gc.n);
        const float loc = -3.4641016151377544f * 0.5f / 3.f;
        CHECK(std::fabs(gc.mean[0] - (1.f + loc)) < 1e-5f && std::fabs(gc.mean[1] - (2.f + loc)) < 1e-5f &&
                  std::fabs(gc.mean[2] - (3.f + loc)) < 1e-5f, "corner child pos (%g,%g,%g)", gc.mean[0], gc.mean[1], gc.mean[2]);
        for (int k = 0; k < 3; k++)
            CHECK(std::fabs(gc.log_scale[k] - (std::log(0.5f) - std::log(3.f))) < 1e-5f, "corner child scale %d (%g)", k,
                  gc.log_scale[k]);
    }
    {
        // no probe cell kept -> parent is not split, no children -> parent survives untouched
        Gaussians gc = g;
        UpstreamDensifyStats stc = st;
        UpstreamFreqStats frc = fr;
        for (int pid = 0; pid < 27; pid++) frc.probe_high[pid] = 0;
        UpstreamAdam ac = a;
        const auto r = upstream_apply_event(gc, 200, pl, o, ac, &stc, &frc);
        CHECK(r.structure_splits == 0 && r.kept == 1 && gc.n == 1, "probe none kept: splits=%d kept=%d n=%d",
              r.structure_splits, r.kept, gc.n);
        CHECK(std::fabs(gc.mean[0] - 1.f) < 1e-6f && std::fabs(gc.log_scale[0] - std::log(0.5f)) < 1e-6f,
              "unsplit parent unchanged");
    }
    std::printf("[probe split] center-only -> 1 child at parent; corner-only -> 1 child offset %.4f; none -> 0 children\n",
                -3.4641016151377544f * 0.5f / 3.f);
}

// ---------------------------------------------------------------------------
// 6. optimizer-score prune
// ---------------------------------------------------------------------------
static void test_optimizer_prune() {
    const bool morton_saved = g_igs_morton_order;
    g_igs_morton_order = false;  // this test asserts the pre-Morton survivor index order
    UpstreamOpts o;
    o.spatial_lr_scale = 10.f;
    o.percent_dense = 0.01f;
    o.optimizer_prune_fraction = 0.25f;  // max_remove = (int)(4*0.25) = 1
    o.probe_split_ratio_threshold = 0.f; // probes off (no probe stats here; k=1 full grid split -> 1 child)
    const int n = 4;

    auto build = [&](Gaussians& g, UpstreamDensifyStats& st, UpstreamFreqStats& fr, UpstreamAdam& a) {
        g.alloc(n, 0);
        for (int i = 0; i < n; i++) {
            g.mean[i * 3 + 0] = 10.f * i; g.mean[i * 3 + 1] = i; g.mean[i * 3 + 2] = -i;
            g.log_scale[i * 3 + 0] = g.log_scale[i * 3 + 1] = g.log_scale[i * 3 + 2] = std::log(0.3f);
            g.quat[i * 4 + 0] = 1.f;
            g.opacity_logit[i] = logit_ref(0.5f);
            g.f_dc[i * 3 + 0] = (float)i;
        }
        st.resize(n);
        st.ever_visible.assign(n, 1);
        for (int i = 0; i < n; i++) { st.accum[i] = 0.f; st.accum_abs[i] = 0.f; st.denom[i] = 1; }
        fr.resize(n);
        a.init(g, o);
        const float v[4] = {0.01f, 0.001f, 0.02f, 0.03f};  // gaussian 1 has the smallest second moment
        for (int i = 0; i < n; i++) { a.slot[3].v[i] = v[i]; a.slot[3].m[i] = 0.01f; a.slot[3].t[i] = 5; }
        // other slots: non-zero so we can check they travel with their gaussian
        for (int s = 0; s < 6; s++)
            for (size_t i = 0; i < a.slot[s].m.size(); i++) { a.slot[s].m[i] = 0.5f; a.slot[s].v[i] = 0.25f; a.slot[s].t[i] = 5; }
        for (int i = 0; i < n; i++) { a.slot[3].v[i] = v[i]; a.slot[3].t[i] = 5; }
    };
    UpstreamPlan pl;
    pl.iterations = 1000;
    pl.event.assign(1000, UpstreamPlan::Event{});
    pl.event[200].structure = true;

    // (a) gaussian 1 (lowest moment / (1-opacity)^2) is pruned
    {
        Gaussians g; UpstreamDensifyStats st; UpstreamFreqStats fr; UpstreamAdam a;
        build(g, st, fr, a);
        const auto r = upstream_apply_event(g, 200, pl, o, a, &st, &fr);
        CHECK(r.optimizer_pruned == 1 && r.structure_pruned == 1 && r.kept == 3 && g.n == 3,
              "opt prune: opt=%d struct=%d kept=%d n=%d", r.optimizer_pruned, r.structure_pruned, r.kept, g.n);
        CHECK(g.mean[0] == 0.f && g.mean[3] == 20.f && g.mean[6] == 30.f, "opt prune survivors %g %g %g", g.mean[0],
              g.mean[3], g.mean[6]);
        CHECK(g.f_dc[0] == 0.f && g.f_dc[3] == 2.f && g.f_dc[6] == 3.f, "opt prune survivors dc");
    }
    // (b) gaussian 1 protected (high_ratio_and_grad with split, k=1 -> 1 child at parent pos) -> gaussian 2 pruned
    {
        Gaussians g; UpstreamDensifyStats st; UpstreamFreqStats fr; UpstreamAdam a;
        build(g, st, fr, a);
        st.accum[1] = 2e-5f * 2.f; st.denom[1] = 2;                 // mean grad 2e-5 >= split_ratio_grad_threshold 1e-5
        fr.view_count[1] = 2; fr.eta_high[1] = 2;                   // high_ratio 1.0 > 0.8 -> high_ratio_and_grad
        fr.split_k[1 * 3 + 0] = 1; fr.split_k[1 * 3 + 1] = 1; fr.split_k[1 * 3 + 2] = 1;  // 1x1x1 -> 1 child
        const auto r = upstream_apply_event(g, 200, pl, o, a, &st, &fr);
        // protected: gaussian 1 (split candidate, 1 child at its own position) is not eligible for the
        // optimizer prune; the eligible gaussians are {0: v=0.01, 2: v=0.02, 3: v=0.03} -> gaussian 0 pruned
        CHECK(r.optimizer_pruned == 1 && r.structure_splits == 1, "opt prune protected: opt=%d splits=%d",
              r.optimizer_pruned, r.structure_splits);
        // parent 1 is replaced by its 1 child; survivors: orig 2 (mean 20), orig 3 (mean 30), child(1) (mean 10)
        CHECK(g.n == 3, "n after protected-prune + 1 child: %d (expect 3: 2,3 + child)", g.n);
        CHECK(g.mean[0] == 20.f && g.mean[3] == 30.f && g.mean[6] == 10.f,
              "survivor means %g %g %g", g.mean[0], g.mean[3], g.mean[6]);
    }
    // (c) opacity below exclude threshold (0.05) -> never eligible
    {
        Gaussians g; UpstreamDensifyStats st; UpstreamFreqStats fr; UpstreamAdam a;
        build(g, st, fr, a);
        g.opacity_logit[1] = logit_ref(0.03f);  // < 0.05 -> not eligible as optimizer prune; dropped later by prune_min_opacity
        const auto r = upstream_apply_event(g, 200, pl, o, a, &st, &fr);
        CHECK(r.optimizer_pruned == 1, "opt prune excludes opacity<0.05: opt=%d", r.optimizer_pruned);
        // gaussian 1 excluded from the optimizer prune (opacity 0.03 < 0.05); lowest eligible is gaussian 0 (v=0.01)
        // -> optimizer-pruned; gaussian 1 then dropped by the structure prune_min_opacity pass
        CHECK(r.kept == 2 && g.n == 2 && g.mean[0] == 20.f && g.mean[3] == 30.f, "kept=%d n=%d means %g %g", r.kept, g.n,
              g.mean[0], g.mean[3]);
    }
    std::printf("[optimizer prune] lowest moment/(1-opacity)^2 removed; protected parent skipped; opacity<0.05 excluded\n");
    g_igs_morton_order = morton_saved;
}

static void test_morton_reorder() {
    UpstreamOpts o;
    o.probe_split_ratio_threshold = 0.f;  // probes off
    const int n = 8;
    Gaussians g;
    g.alloc(n, 0);
    const float pts[8][3] = {{3, 1, 0}, {-2, 4, 1}, {0, 0, 0}, {5, -3, 2},
                             {1, 2, -4}, {-1, -1, 3}, {2, 5, 1}, {4, 0, -2}};
    for (int i = 0; i < n; i++) {
        g.mean[i * 3 + 0] = pts[i][0]; g.mean[i * 3 + 1] = pts[i][1]; g.mean[i * 3 + 2] = pts[i][2];
        g.log_scale[i * 3 + 0] = g.log_scale[i * 3 + 1] = g.log_scale[i * 3 + 2] = std::log(0.2f);
        g.quat[i * 4 + 0] = 1.f;
        g.opacity_logit[i] = logit_ref(0.7f);
        g.f_dc[i * 3 + 0] = (float)i;
    }
    UpstreamDensifyStats st; UpstreamFreqStats fr; UpstreamAdam a;
    st.resize(n); st.ever_visible.assign(n, 1);
    for (int i = 0; i < n; i++) { st.accum[i] = 0.f; st.accum_abs[i] = 0.f; st.denom[i] = 1; }
    fr.resize(n);
    a.init(g, o);
    UpstreamPlan pl;
    pl.iterations = 1000;
    pl.event.assign(1000, UpstreamPlan::Event{});
    pl.event[200].structure = true;
    const bool saved = g_igs_morton_order;
    g_igs_morton_order = true;
    const UpstreamEventResult r = upstream_apply_event(g, 200, pl, o, a, &st, &fr);
    g_igs_morton_order = saved;
    CHECK(r.kept == g.n && g.n >= 2, "morton: kept=%d n=%d", r.kept, g.n);
    // permutation helper on the final state must be the identity (already sorted ascending by code)
    const std::vector<int> perm = upstream_morton_perm(g);
    bool identity = true;
    for (int k = 0; k < g.n; k++) if (perm[(size_t)k] != k) identity = false;
    CHECK(identity, "morton: final gaussians are in ascending Morton order (perm identity)");
    // f_dc travels with its gaussian: values still a permutation of 0..7 (integers, distinct)
    bool seen[8] = {false};
    bool perm_ok = true;
    for (int k = 0; k < g.n; k++) {
        const int v = (int)g.f_dc[(size_t)k * 3 + 0];
        if (v < 0 || v >= 8 || seen[v]) perm_ok = false;
        else seen[v] = true;
    }
    CHECK(perm_ok, "morton: f_dc values unique (gaussians carried their attributes)");
    std::printf("[morton] %d gaussians reordered by 21-bit/axis Morton code after the structure event\n", g.n);
}

int main() {
    test_structure_tensor_golden();
    test_probe_helpers();
    test_freq_stats_view();
    test_structure_event_clone_split();
    test_structure_probe_split();
    test_optimizer_prune();
    test_morton_reorder();
    if (g_fail == 0) std::printf("STRUCTURE_CHECK PASS\n");
    else std::printf("STRUCTURE_CHECK: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}