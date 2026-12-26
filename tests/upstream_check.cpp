// upstream_check.cpp — v0.4: verifies the --algo upstream alignment against the upstream InstantGS
// reference schedule (tests/fixtures/upstream_plan_default.json, produced by running upstream's own
// arguments/schedule.py::training_schedule(opt)), plus init / long-axis split / prune / reset / stats
// unit checks.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "raster.h"
#include "upstream.h"

// ---------------------------------------------------------------------------
// tiny JSON value + parser (objects, arrays, strings, numbers; no escapes needed)
// ---------------------------------------------------------------------------
struct JVal {
    enum Type { NUL, NUM, STR, ARR, OBJ } type = NUL;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
    const JVal& operator[](const char* k) const { return obj.at(k); }
};
struct JParser {
    const char* s;
    size_t i = 0;
    void ws() { while (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r') i++; }
    JVal parse() {
        ws();
        JVal v;
        if (s[i] == '{') {
            v.type = JVal::OBJ; i++; ws();
            if (s[i] == '}') { i++; return v; }
            for (;;) {
                ws();
                JVal k = parse();
                ws(); i++;  // ':'
                v.obj[k.str] = parse();
                ws();
                if (s[i] == ',') { i++; continue; }
                i++;  // '}'
                return v;
            }
        }
        if (s[i] == '[') {
            v.type = JVal::ARR; i++; ws();
            if (s[i] == ']') { i++; return v; }
            for (;;) {
                v.arr.push_back(parse());
                ws();
                if (s[i] == ',') { i++; continue; }
                i++;
                return v;
            }
        }
        if (s[i] == '"') {
            v.type = JVal::STR; i++;
            while (s[i] != '"') v.str.push_back(s[i++]);
            i++;
            return v;
        }
        // number
        char* end = nullptr;
        v.num = std::strtod(s + i, &end);
        v.type = JVal::NUM;
        i = (size_t)(end - s);
        return v;
    }
};

static int g_fails = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("FAIL %s:%d  ", __FILE__, __LINE__);                   \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static float logitf_ref(float p) { return std::log(p / (1.f - p)); }

int main() {
    // -----------------------------------------------------------------------
    // 1. plan vs upstream Python fixture
    // -----------------------------------------------------------------------
    const char* fixture_path = "tests/fixtures/upstream_plan_default.json";
    FILE* f = std::fopen(fixture_path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s (run from the project root)\n", fixture_path); return 2; }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string js((size_t)sz, '\0');
    if (std::fread(&js[0], 1, (size_t)sz, f) != (size_t)sz) { std::fclose(f); return 2; }
    std::fclose(f);
    JParser jp{js.c_str(), 0};
    const JVal root = jp.parse();

    UpstreamOpts o;  // defaults must equal upstream arguments/__init__.py
    const UpstreamPlan pl = make_upstream_plan(o);
    const int N = (int)root["iterations"].num;
    CHECK(N == o.iterations, "iterations %d vs fixture %d", o.iterations, N);
    CHECK((int)pl.iterations == N, "plan size %d vs %d", pl.iterations, N);
    const std::string& fb = root["batch"].str;
    const std::string& fr = root["res"].str;
    const std::string& fd = root["deg"].str;
    const std::string& ff = root["flags"].str;
    CHECK((int)fb.size() == N && (int)fr.size() == N && (int)fd.size() == N && (int)ff.size() == N,
          "fixture string sizes %zu %zu %zu %zu", fb.size(), fr.size(), fd.size(), ff.size());
    int mism_b = 0, mism_r = 0, mism_d = 0, mism_f = 0;
    for (int i = 0; i < N && i < (int)fb.size(); i++) {
        if (pl.batch_size[i] != fb[i] - '0') mism_b++;
        if (pl.res_index[i] != fr[i] - '0') mism_r++;
        if (pl.sh_degree[i] != fd[i] - '0') mism_d++;
        char c = '.';
        std::string fs;
        if (pl.event[i].structure) fs += 'S';
        if (pl.event[i].long_axis) fs += 'L';
        if (pl.event[i].reset) fs += 'R';
        if (pl.event[i].prune) fs += 'P';
        c = fs.empty() ? '.' : fs[0];
        if (fs.size() > 1) c = '?';
        if (ff[i] != c) mism_f++;
    }
    std::printf("[plan] per-iteration mismatches vs upstream fixture: batch=%d res=%d deg=%d flags=%d\n", mism_b,
                mism_r, mism_d, mism_f);
    CHECK(mism_b == 0 && mism_r == 0 && mism_d == 0 && mism_f == 0, "plan mismatch");
    // event lists
    {
        auto list_eq = [&](const std::vector<int>& a, const char* key) {
            const auto& arr = root["events"][key].arr;
            std::vector<int> b;
            for (const auto& v : arr) b.push_back((int)v.num);
            return a == b;
        };
        CHECK(list_eq(o.structure_densify_iters, "structure_densify"), "structure list");
        CHECK(list_eq(o.long_axis_split_iters, "long_axis_split"), "long_axis list");
        CHECK(list_eq(o.reset_opacity_iters, "reset"), "reset list");
        CHECK(list_eq(o.prune_iters, "prune"), "prune list");
    }
    // lr check
    {
        const auto& lr = root["lr_check"];
        const auto& its = lr["iters"].arr;
        const auto& xyz = lr["xyz"].arr;
        const auto& scl = lr["scale"].arr;
        const auto& qut = lr["quat"].arr;
        double max_rel = 0;
        for (size_t k = 0; k < its.size(); k++) {
            const int t = (int)its[k].num;
            auto rel = [&](double a, double b) { return std::fabs(a - b) / std::max(1e-30, std::fabs(b)); };
            max_rel = std::max(max_rel, rel(pl.lr_xyz[t], xyz[k].num));
            max_rel = std::max(max_rel, rel(pl.lr_scale[t], scl[k].num));
            max_rel = std::max(max_rel, rel(pl.lr_quat[t], qut[k].num));
        }
        std::printf("[plan] lr schedule max relative error vs upstream = %.3e\n", max_rel);
        // plan stores float32 lr values -> ~1e-7 relative rounding vs Python float64
        CHECK(max_rel < 1e-6, "lr schedule mismatch");
        // spatial_lr_scale multiplies xyz lr only
        UpstreamOpts o2 = o;
        o2.spatial_lr_scale = 3.5f;
        const UpstreamPlan pl2 = make_upstream_plan(o2);
        const int t = 100;
        CHECK(std::fabs(pl2.lr_xyz[t] - 3.5 * pl.lr_xyz[t]) < 1e-9, "spatial scale on xyz lr");
        CHECK(pl2.lr_scale[t] == pl.lr_scale[t] && pl2.lr_quat[t] == pl.lr_quat[t], "spatial scale must not affect scale/quat lr");
    }

    // -----------------------------------------------------------------------
    // 2. camera batch sampling invariants
    // -----------------------------------------------------------------------
    {
        std::vector<std::array<int, 2>> shapes = {{64, 48}, {64, 48}, {80, 60}, {64, 48}, {80, 60}};
        const auto b1 = upstream_sample_batches(pl, shapes, 7);
        const auto b2 = upstream_sample_batches(pl, shapes, 7);
        CHECK(b1 == b2, "sampling must be deterministic for a fixed seed");
        CHECK(b1[0].empty(), "iteration 0 must be empty");
        int nonempty = 0, bad = 0;
        std::vector<int> seen(5, 0);
        for (int it = 1; it < N; it++) {
            const auto& b = b1[it];
            if (b.empty()) continue;
            nonempty++;
            const int sz = std::min(pl.batch_size[it], (int)0 + 0);
            (void)sz;
            std::vector<int> uniq = b;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            if (uniq.size() != b.size()) bad++;
            for (size_t k = 1; k < b.size(); k++)
                if (shapes[b[k]] != shapes[b[0]]) bad++;
            // batch always fully consumes one resolution group: size == min(plan_batch, count(shape))
            const auto& sh = shapes[b[0]];
            int cnt = 0;
            for (auto& s : shapes) if (s == sh) cnt++;
            if ((int)b.size() != std::min(pl.batch_size[it], cnt)) bad++;
            for (int c : b) seen[c]++;
        }
        std::printf("[batch] 5 cams (3x 64x48, 2x 80x60): %d iterations sampled, bad=%d, coverage=%d%d%d%d%d\n", nonempty,
                    bad, seen[0] > 0, seen[1] > 0, seen[2] > 0, seen[3] > 0, seen[4] > 0);
        CHECK(nonempty == N - 1, "every iteration 1..N-1 must have a batch");
        CHECK(bad == 0, "batch invariants violated");
        for (int c = 0; c < 5; c++) CHECK(seen[c] > 0, "camera %d never sampled", c);

        // single shape: batch size == min(plan batch, ncam)
        const auto b3 = upstream_sample_batches(pl, {{64, 48}, {64, 48}, {64, 48}}, 11);
        int bad3 = 0;
        for (int it = 1; it < N; it++) {
            if ((int)b3[it].size() != std::min(pl.batch_size[it], 3)) bad3++;
        }
        CHECK(bad3 == 0, "single-shape batch sizes wrong (%d)", bad3);
        std::printf("[batch] single-shape 3 cams: batch size mismatches=%d (expect 0)\n", bad3);

        // no cameras
        const auto b4 = upstream_sample_batches(pl, {}, 3);
        CHECK((int)b4.size() == N && b4[1].empty(), "empty camera list");
    }

    // -----------------------------------------------------------------------
    // 3. init: 3-NN scale, opacity 0.2, rot identity, dc, bbox faces
    // -----------------------------------------------------------------------
    {
        const float pos[18] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1};
        const float rgb[18] = {1, 0, 0.5f, 0.2f, 0.4f, 0.6f, 0.5f, 0.5f, 0.5f, 0.9f, 0.1f, 0.3f, 0.3f, 0.3f, 0.3f, 0.7f, 0.2f, 0.1f};
        const int n = 6;
        Gaussians g;
        init_upstream_from_points(pos, rgb, n, o, g);
        CHECK(g.n == n + 6 * 16 * 16, "init count %d (expect %d)", g.n, n + 1536);
        CHECK(g.sh_degree == 3 && (int)g.f_rest.size() == g.n * 45, "storage sh degree 3 / 45 rest coeffs");
        // point 0 at (0,0,0): 3 nearest neighbours are at squared distance 1,1,1 (only 3 corners are adjacent)
        const float d2 = (1.f + 1.f + 1.f) / 3.f;
        const float expect_scale = std::log(std::sqrt(std::fmax(d2, 1e-7f)));
        CHECK(std::fabs(g.log_scale[0] - expect_scale) < 1e-6f && std::fabs(g.log_scale[1] - expect_scale) < 1e-6f &&
                  std::fabs(g.log_scale[2] - expect_scale) < 1e-6f,
              "3-NN scale %f expect %f", g.log_scale[0], expect_scale);
        CHECK(std::fabs(sigmoidf_(g.opacity_logit[0]) - 0.2f) < 1e-6f, "init opacity");
        CHECK(g.quat[0] == 1.f && g.quat[1] == 0.f && g.quat[2] == 0.f && g.quat[3] == 0.f, "init rot");
        CHECK(std::fabs(g.f_dc[0] - (1.f - 0.5f) / SH_C0) < 1e-5f, "init dc r");
        CHECK(std::fabs(g.f_dc[1] - (0.f - 0.5f) / SH_C0) < 1e-5f, "init dc g");
        bool rest_zero = true;
        for (float v : g.f_rest) if (v != 0.f) rest_zero = false;
        CHECK(rest_zero, "f_rest must start at zero");
        // bbox faces: cube [0,1]^3 -> mean_dim = 1 -> step 1/16 -> scale log(1/16)
        const float bscale = std::log(1.f / 16.f);  // log(sqrt((1/16)^2))
        const int base = n;
        bool ok = true;
        for (int t = 0; t < 1536; t++) {
            const int r = base + t;
            if (std::fabs(g.log_scale[r * 3] - bscale) > 1e-6f) ok = false;
            if (g.f_dc[r * 3] != 0.f) ok = false;
            if (std::fabs(sigmoidf_(g.opacity_logit[r]) - 0.05f) > 1e-6f) ok = false;
            if (g.quat[r * 4] != 1.f) ok = false;
        }
        CHECK(ok, "bbox face gaussian parameters");
        // face 0: axis 0 at lo=0, a=1 (y), b=2 (z); cell 0 -> (0,0,0); cell last (255) -> (0,1,1)
        CHECK(std::fabs(g.mean[base * 3 + 0] - 0.f) < 1e-6f && std::fabs(g.mean[base * 3 + 1] - 0.f) < 1e-6f &&
                  std::fabs(g.mean[base * 3 + 2] - 0.f) < 1e-6f,
              "face0 cell0 = (%f,%f,%f)", g.mean[base * 3], g.mean[base * 3 + 1], g.mean[base * 3 + 2]);
        const int last0 = base + 255;
        CHECK(std::fabs(g.mean[last0 * 3 + 0] - 0.f) < 1e-6f && std::fabs(g.mean[last0 * 3 + 1] - 1.f) < 1e-6f &&
                  std::fabs(g.mean[last0 * 3 + 2] - 1.f) < 1e-6f,
              "face0 cell255 = (%f,%f,%f)", g.mean[last0 * 3], g.mean[last0 * 3 + 1], g.mean[last0 * 3 + 2]);
        // face 1: x = hi = 1; face 2: axis 1 -> y = lo = 0, a = 0 (x), b = 2 (z)
        const int f1 = base + 256, f2 = base + 512, f4 = base + 1024;
        CHECK(std::fabs(g.mean[f1 * 3 + 0] - 1.f) < 1e-6f, "face1 x");
        CHECK(std::fabs(g.mean[f2 * 3 + 1] - 0.f) < 1e-6f, "face2 y");
        // face2: cell = cell/grid (x idx) * grid + cell%grid (z idx); cell 15 -> x idx 0, z idx 15 -> (x=0, z=1)
        CHECK(std::fabs(g.mean[(f2 + 15) * 3 + 0] - 0.f) < 1e-6f && std::fabs(g.mean[(f2 + 15) * 3 + 2] - 1.f) < 1e-6f,
              "face2 cell15 (x=0,z=1) = (%f,%f)", g.mean[(f2 + 15) * 3], g.mean[(f2 + 15) * 3 + 2]);
        CHECK(std::fabs(g.mean[f4 * 3 + 2] - 0.f) < 1e-6f, "face4 z");
        // linspace midpoint: cell (0, 8) on face 0 -> y=0 (i=0 < 8 -> fma(step, 0, 0)), z = 8/15
        const int mid = base + 8;
        CHECK(std::fabs(g.mean[mid * 3 + 2] - 8.f / 15.f) < 1e-5f, "face0 z idx 8 = %.6f expect %.6f", g.mean[mid * 3 + 2],
              8.f / 15.f);
        // no bbox
        UpstreamOpts o2 = o;
        o2.no_sample_bbox_faces = true;
        Gaussians g2;
        init_upstream_from_points(pos, rgb, n, o2, g2);
        CHECK(g2.n == n, "no_sample_bbox_faces count %d", g2.n);
    }

    // -----------------------------------------------------------------------
    // 4. resize_sh_degree (grow keeps values, shrink restores)
    // -----------------------------------------------------------------------
    {
        Gaussians g;
        g.alloc(2, 1);  // deg 1: rest = 3*(4-1) = 9 per gaussian
        for (size_t i = 0; i < g.f_rest.size(); i++) g.f_rest[i] = (float)(i + 1);
        Gaussians copy = g;
        resize_sh_degree(g, 2);  // rest per gaussian: 3*(9-1) = 24
        CHECK(g.sh_degree == 2 && g.rest_count() == 24 && g.f_rest.size() == 48, "resize up dims");
        bool ok = true;
        for (int i = 0; i < 2; i++)
            for (int c = 0; c < 3; c++)
                for (int k = 0; k < 3; k++)  // old coefficients c*3 + (0..2) -> new c*8 + (0..2)
                    if (g.f_rest[(size_t)i * 24 + c * 8 + k] != copy.f_rest[(size_t)i * 9 + c * 3 + k]) ok = false;
        // new coefficients (k = 3..7) are zero
        for (int i = 0; i < 2; i++)
            for (int c = 0; c < 3; c++)
                for (int k = 3; k < 8; k++)
                    if (g.f_rest[(size_t)i * 24 + c * 8 + k] != 0.f) ok = false;
        CHECK(ok, "resize_sh_degree grow layout");
        resize_sh_degree(g, 1);
        CHECK(g.sh_degree == 1 && g.f_rest == copy.f_rest, "resize_sh_degree shrink roundtrip");
        resize_sh_degree(g, 3);
        resize_sh_degree(g, 3);
        CHECK(g.sh_degree == 3 && g.rest_count() == 45, "resize to 3 idempotent");
    }

    // -----------------------------------------------------------------------
    // 5. long_axis_split_one geometry / scale / opacity / f_rest copy
    // -----------------------------------------------------------------------
    {
        UpstreamOpts op = o;
        Gaussians g;
        g.alloc(1, 0);
        g.mean = {1.f, 2.f, 3.f};
        g.log_scale = {std::log(0.1f), std::log(0.5f), std::log(0.2f)};  // long axis = y
        g.quat = {1.f, 0.f, 0.f, 0.f};
        g.opacity_logit = {logitf_ref(0.6f)};
        g.f_dc = {0.1f, 0.2f, 0.3f};
        const int child = long_axis_split_one(g, 0, op);
        CHECK(child == 1 && g.n == 2, "split child index / count");
        const float max_s = 0.5f, off = max_s * op.densify_child_offset;
        const float shrink = op.densify_child_shrink;
        const float lg = std::log(1.f - shrink), lo = 0.5f * std::log(1.f - shrink * shrink);
        CHECK(std::fabs(g.mean[0] - 1.f) < 1e-6f && std::fabs(g.mean[1] - (2.f + off)) < 1e-6f &&
                  std::fabs(g.mean[2] - 3.f) < 1e-6f,
              "parent pos (%f,%f,%f)", g.mean[0], g.mean[1], g.mean[2]);
        CHECK(std::fabs(g.mean[3] - 1.f) < 1e-6f && std::fabs(g.mean[4] - (2.f - off)) < 1e-6f &&
                  std::fabs(g.mean[5] - 3.f) < 1e-6f,
              "child pos (%f,%f,%f)", g.mean[3], g.mean[4], g.mean[5]);
        CHECK(std::fabs(g.log_scale[0] - (std::log(0.1f) + lo)) < 1e-6f &&
                  std::fabs(g.log_scale[1] - (std::log(0.5f) + lg)) < 1e-6f &&
                  std::fabs(g.log_scale[2] - (std::log(0.2f) + lo)) < 1e-6f,
              "parent scales");
        for (int k = 0; k < 3; k++) CHECK(g.log_scale[k] == g.log_scale[3 + k], "child scale == parent scale");
        const float eo = logitf_ref(0.6f * 0.8f);
        CHECK(std::fabs(g.opacity_logit[0] - eo) < 1e-5f && std::fabs(g.opacity_logit[1] - eo) < 1e-5f, "opacity x0.8");
        CHECK(g.quat[4] == 1.f && g.f_dc[3] == 0.1f && g.f_dc[4] == 0.2f && g.f_dc[5] == 0.3f, "child copies rot/dc");

        // non-identity rotation: 90 deg about z -> local x maps to world y; long axis = x
        Gaussians h;
        h.alloc(1, 0);
        h.mean = {0.f, 0.f, 0.f};
        h.log_scale = {std::log(0.4f), std::log(0.1f), std::log(0.1f)};  // long axis = x (index 0)
        h.quat = {0.70710678f, 0.f, 0.f, 0.70710678f};
        h.opacity_logit = {0.f};
        h.f_dc = {0, 0, 0};
        long_axis_split_one(h, 0, op);
        CHECK(std::fabs(h.mean[1] - 0.4f) < 1e-5f && std::fabs(h.mean[0]) < 1e-6f, "rotated parent dir (%f,%f,%f)",
              h.mean[0], h.mean[1], h.mean[2]);
        CHECK(std::fabs(h.mean[4] + 0.4f) < 1e-5f, "rotated child dir (%f,%f,%f)", h.mean[3], h.mean[4], h.mean[5]);

        // ties -> axis 0
        Gaussians t;
        t.alloc(1, 0);
        t.mean = {0, 0, 0};
        t.log_scale = {std::log(0.3f), std::log(0.3f), std::log(0.3f)};
        t.quat = {1, 0, 0, 0};
        t.opacity_logit = {0};
        t.f_dc = {0, 0, 0};
        long_axis_split_one(t, 0, op);
        CHECK(std::fabs(t.mean[0] - 0.3f) < 1e-6f && std::fabs(t.mean[3] + 0.3f) < 1e-6f, "tie -> axis 0");
    }

    // -----------------------------------------------------------------------
    // 6. long_axis_score
    // -----------------------------------------------------------------------
    {
        // consistent gradient (accum == accum_abs): r = 1 (eps -> 0), w -> 0.8
        const float s1 = long_axis_score(1e-3f, 1e-3f, 1);
        CHECK(std::fabs(s1 - 0.8e-3f) < 1e-7f, "score consistent = %g (expect 0.8e-3)", s1);
        // fully cancelled: accum = 0, accum_abs = a -> r = eps/(a+eps), w = 0.8 + 25*(1-r)^12
        const float s2 = long_axis_score(0.f, 1e-4f, 1);
        {
            // upstream computes x2,x4,x8 then ((x8*x4)*(x2*x)) = (1-r)^15
            const double r = 1e-8 / (1e-4 + 1e-8), ex = 1e-4 * (0.8 + 25.0 * std::pow(1.0 - r, 15.0));
            CHECK(std::fabs(s2 - ex) < 1e-8f, "score cancelled = %g (expect %.8g)", s2, ex);
        }
        // denom averages
        const float s3 = long_axis_score(2e-3f, 2e-3f, 2);
        CHECK(std::fabs(s3 - s1) < 1e-7f, "score averages over denom");
        // zero denom -> 0
        CHECK(long_axis_score(1.f, 1.f, 0) == 0.f, "score denom 0");
        // threshold check: 7.5e-4 = 5e-4 * 1.5
        const float thr = o.densify_grad_abs_threshold * o.densify_grad_consistency_mult;
        CHECK(std::fabs(thr - 7.5e-4f) < 1e-9f, "threshold %g", thr);
        CHECK(s1 >= thr, "consistent 1e-3 passes threshold");
        CHECK(long_axis_score(5e-4f, 5e-4f, 1) < thr, "consistent 5e-4 does not pass");
    }

    // -----------------------------------------------------------------------
    // 7. events: reset / prune / structure / long-axis, Adam slices
    // -----------------------------------------------------------------------
    auto make_g = [](int n) {
        Gaussians g;
        g.alloc(n, 0);
        for (int i = 0; i < n; i++) {
            g.mean[i * 3 + 0] = 10.f + i;
            g.mean[i * 3 + 1] = 20.f + i;
            g.mean[i * 3 + 2] = 30.f + i;
            g.log_scale[i * 3 + 0] = g.log_scale[i * 3 + 1] = g.log_scale[i * 3 + 2] = std::log(0.1f * (i + 1));
            g.quat[i * 4 + 0] = 1.f;
            g.f_dc[i * 3 + 0] = 0.1f * (i + 1);
        }
        return g;
    };
    auto fill_adam = [](UpstreamAdam& a, const Gaussians& g, const UpstreamOpts& op) {
        a.init(g, op);
        for (int s = 0; s < 6; s++) {
            for (size_t i = 0; i < a.slot[s].m.size(); i++) {
                a.slot[s].m[i] = 0.5f;
                a.slot[s].v[i] = 0.25f;
                a.slot[s].t[i] = 7;
            }
        }
    };

    // reset event at 250: opacity *= 0.9 in probability space, all Adam cleared
    {
        Gaussians g = make_g(2);
        g.opacity_logit[0] = logitf_ref(0.9f);
        g.opacity_logit[1] = logitf_ref(0.3f);
        UpstreamAdam a;
        fill_adam(a, g, o);
        UpstreamDensifyStats st;
        st.resize(g.n);
        const auto r = upstream_apply_event(g, 250, pl, o, a, &st);
        CHECK(r.reset && !r.structure_stub && r.split_parents == 0 && r.pruned == 0 && r.kept == 2, "reset flags");
        CHECK(std::fabs(sigmoidf_(g.opacity_logit[0]) - 0.81f) < 1e-5f, "reset 0.9 -> %.6f", sigmoidf_(g.opacity_logit[0]));
        CHECK(std::fabs(sigmoidf_(g.opacity_logit[1]) - 0.27f) < 1e-5f, "reset 0.3 -> %.6f", sigmoidf_(g.opacity_logit[1]));
        bool cleared = true;
        for (int s = 0; s < 6; s++)
            for (size_t i = 0; i < a.slot[s].m.size(); i++)
                if (a.slot[s].m[i] != 0.f || a.slot[s].v[i] != 0.f || a.slot[s].t[i] != 0) cleared = false;
        CHECK(cleared, "reset must clear all Adam moments");
    }
    // prune event at 500: opacity < 0.05 removed, remaining compacted with Adam
    {
        Gaussians g = make_g(3);
        g.opacity_logit[0] = logitf_ref(0.8f);
        g.opacity_logit[1] = logitf_ref(0.03f);
        g.opacity_logit[2] = logitf_ref(0.2f);
        UpstreamAdam a;
        fill_adam(a, g, o);
        const auto r = upstream_apply_event(g, 500, pl, o, a, nullptr);
        CHECK(r.pruned == 1 && r.kept == 2 && g.n == 2, "prune counts (%d,%d,%d)", r.pruned, r.kept, g.n);
        CHECK(g.mean[0] == 10.f && g.mean[3] == 12.f, "prune compaction mean (%f,%f)", g.mean[0], g.mean[3]);
        CHECK(a.slot[0].m[0] == 0.5f && a.slot[0].m[3] == 0.5f && a.slot[0].size() == 6, "prune compaction adam");
        CHECK((int)a.slot[3].m.size() == 2, "prune compaction opacity adam");
    }
    // structure event at 200 (v0.5): without frequency statistics there are no clones/splits; prune mask
    // falls back to `!ever_visible`; opacity ceiling 0.8, Adam cleared, densify stats cleared, prune < 0.05
    {
        Gaussians g = make_g(3);
        g.opacity_logit[0] = logitf_ref(0.95f);
        g.opacity_logit[1] = logitf_ref(0.10f);
        g.opacity_logit[2] = logitf_ref(0.02f);
        UpstreamAdam a;
        fill_adam(a, g, o);
        UpstreamDensifyStats st;
        st.resize(g.n);
        st.ever_visible.assign(3, 1);  // all seen (a never-visible gaussian is pruned by the structure prune mask)
        // no freq stats -> valid = false -> no clone / split (all frequency-driven paths inactive)
        const auto r = upstream_apply_event(g, 200, pl, o, a, &st);
        CHECK(!r.structure_stub && r.capped == 1 && r.structure_clones == 0 && r.structure_splits == 0,
              "structure flags (%d,%d,%d,%d)", (int)r.structure_stub, r.capped, r.structure_clones, r.structure_splits);
        CHECK(r.pruned == 1 && r.kept == 2 && g.n == 2, "structure prune (%d,%d,%d)", r.pruned, r.kept, g.n);
        CHECK(std::fabs(sigmoidf_(g.opacity_logit[0]) - 0.8f) < 1e-5f, "opacity cap 0.8 -> %.6f",
              sigmoidf_(g.opacity_logit[0]));
        CHECK(std::fabs(sigmoidf_(g.opacity_logit[1]) - 0.10f) < 1e-5f, "opacity 0.1 kept");
        CHECK(g.mean[0] == 10.f && g.mean[3] == 11.f, "structure prune compaction");
        bool cleared = true;
        for (int s = 0; s < 6; s++)
            for (size_t i = 0; i < a.slot[s].m.size(); i++)
                if (a.slot[s].m[i] != 0.f || a.slot[s].v[i] != 0.f || a.slot[s].t[i] != 0) cleared = false;
        CHECK(cleared, "structure event must clear all Adam moments");
        bool stats_zero = (int)st.accum.size() == 2;
        for (float v : st.accum) stats_zero = stats_zero && v == 0.f;
        for (float v : st.accum_abs) stats_zero = stats_zero && v == 0.f;
        for (int v : st.denom) stats_zero = stats_zero && v == 0;
        CHECK(stats_zero, "structure event clears + resizes densify stats");
    }
    // long-axis event at 80
    {
        Gaussians g = make_g(4);
        for (int i = 0; i < 4; i++) g.opacity_logit[i] = logitf_ref(0.6f);
        UpstreamAdam a;
        fill_adam(a, g, o);
        UpstreamDensifyStats st;
        st.resize(4);
        // gaussian 0: score = 0.8*1e-3 = 8e-4 >= 7.5e-4 -> split
        st.add(0, 1e-3f, 1e-3f);
        // gaussian 1: inconsistent -> 25.8*1e-4 = 2.58e-3 -> split
        st.add(1, 0.f, 1e-4f);
        // gaussian 2: score = 0.8*1e-4 = 8e-5 < thr -> not split
        st.add(2, 1e-4f, 1e-4f);
        // gaussian 3: not visible (denom 0) -> score 0 -> not split
        const auto r = upstream_apply_event(g, 80, pl, o, a, &st);
        CHECK(r.split_parents == 2 && g.n == 6, "long-axis split count %d, n=%d", r.split_parents, g.n);
        CHECK(r.pruned == 0 && r.kept == 6, "long-axis survivors");
        // children at 4 and 5 correspond to parents 0 and 1 (symmetric around the original centre)
        CHECK(std::fabs((g.mean[0] + g.mean[4 * 3]) * 0.5f - 10.f) < 1e-5f, "child0/parent symmetric (x)");
        CHECK(std::fabs((g.mean[1] + g.mean[4 * 3 + 1]) * 0.5f - 20.f) < 1e-5f, "child0/parent symmetric (y)");
        CHECK(std::fabs((g.mean[3] + g.mean[5 * 3]) * 0.5f - 11.f) < 1e-5f, "child1/parent symmetric (x)");
        // parent+child opacities = logit(sigmoid(0.6)*0.8)
        const float eo = logitf_ref(0.6f * 0.8f);
        CHECK(std::fabs(g.opacity_logit[0] - eo) < 1e-5f && std::fabs(g.opacity_logit[4] - eo) < 1e-5f, "split opacity p/c");
        CHECK(std::fabs(g.opacity_logit[1] - eo) < 1e-5f && std::fabs(g.opacity_logit[5] - eo) < 1e-5f, "split opacity p/c 2");
        CHECK(std::fabs(g.opacity_logit[2] - logitf_ref(0.6f)) < 1e-6f, "non-parent opacity unchanged");
        // Adam: parents 0,1 and children 4,5 reset; 2,3 keep history (m=0.5,t=7)
        const int stride[6] = {3, 3, 4, 1, 3, 0};
        for (int s = 0; s < 5; s++) {
            for (int gid : {0, 1, 4, 5})
                for (int k = 0; k < stride[s]; k++) {
                    const size_t idx = (size_t)gid * stride[s] + k;
                    CHECK(a.slot[s].m[idx] == 0.f && a.slot[s].v[idx] == 0.f && a.slot[s].t[idx] == 0,
                          "parent/child adam reset slot %d gid %d", s, gid);
                }
            for (int gid : {2, 3})
                for (int k = 0; k < stride[s]; k++) {
                    const size_t idx = (size_t)gid * stride[s] + k;
                    CHECK(a.slot[s].m[idx] == 0.5f && a.slot[s].t[idx] == 7, "spectator adam kept slot %d gid %d", s, gid);
                }
        }
        CHECK(a.slot[5].size() == 0, "rest-size 0");
        bool stats_zero = (int)st.accum.size() == 6;
        for (float v : st.accum) stats_zero = stats_zero && v == 0.f;
        for (float v : st.accum_abs) stats_zero = stats_zero && v == 0.f;
        for (int v : st.denom) stats_zero = stats_zero && v == 0;
        CHECK(stats_zero, "long-axis clears densify stats (sized to new n)");

        // separability: child = parent mirrored across the original centre: p_mid = (mean_p + mean_c)/2 == mean(idx)
        Gaussians h = make_g(1);
        UpstreamOpts op = o;
        op.prune_min_opacity = 0.f;
        h.opacity_logit[0] = logitf_ref(0.6f);
        UpstreamAdam a2;
        a2.init(h, o);
        UpstreamDensifyStats st2;
        st2.resize(1);
        st2.add(0, 1e-3f, 1e-3f);
        const float ox = h.mean[0], oy = h.mean[1], oz = h.mean[2];
        upstream_apply_event(h, 80, pl, op, a2, &st2);
        CHECK(h.n == 2, "single split n=2");
        CHECK(std::fabs((h.mean[0] + h.mean[3]) * 0.5f - ox) < 1e-5f &&
                  std::fabs((h.mean[1] + h.mean[4]) * 0.5f - oy) < 1e-5f &&
                  std::fabs((h.mean[2] + h.mean[5]) * 0.5f - oz) < 1e-5f,
              "children symmetric around original centre");
    }

    // -----------------------------------------------------------------------
    // 8. scene radius
    // -----------------------------------------------------------------------
    {
        const float centers[6] = {0, 0, 0, 4, 0, 0};
        const float r = upstream_scene_radius(centers, 2, nullptr, 0);
        CHECK(std::fabs(r - 2.2f) < 1e-5f, "scene radius %f expect 2.2", r);
        // degenerate: cameras all at origin -> fallback to point cloud distance from camera mean (0,0,0): 5 -> 5.5
        const float same[6] = {0, 0, 0, 0, 0, 0};
        const float pts[6] = {3, 4, 0, 1, 0, 0};
        const float r2 = upstream_scene_radius(same, 2, pts, 2);
        CHECK(std::fabs(r2 - 5.5f) < 1e-4f, "fallback radius %f expect 5.5", r2);
    }

    if (g_fails == 0) std::printf("ALL PASS (upstream_check)\n");
    else std::printf("%d FAILURES\n", g_fails);
    return g_fails ? 1 : 0;
}