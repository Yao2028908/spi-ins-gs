// tests/freq_gpu_check.cu — device port of upstream_freq_stats_view() vs the host reference.
// Builds one synthetic view (random gaussians, random projection records, random structure-tensor map,
// random dL/dpixel) and compares every output slot.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "freq_cuda.h"
#include "igs.h"
#include "structure.h"
#include "upstream.h"

#define CK(call)                                                             \
    do {                                                                     \
        cudaError_t e_ = (call);                                             \
        if (e_ != cudaSuccess) {                                             \
            std::printf("CUDA fail %s: %s\n", #call, cudaGetErrorString(e_)); \
            return 1;                                                        \
        }                                                                    \
    } while (0)

template <typename T>
static bool upload(const std::vector<T>& v, T** d) {
    if (cudaMalloc((void**)d, v.size() * sizeof(T)) != cudaSuccess) return false;
    if (cudaMemcpy(*d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return true;
}

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : 5000;
    const int W = 400, H = 300, stW = 1200, stH = 900;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u01(0.f, 1.f);

    Gaussians g;
    g.alloc(n, 0);
    Camera cam;
    cam.width = 1200; cam.height = 900; cam.fx = 40.f; cam.fy = 40.f; cam.cx = 600.f; cam.cy = 450.f;
    cam.model = 1;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) cam.R[i * 3 + j] = (i == j) ? 1.f : 0.1f * (u01(rng) - 0.5f);
    for (int r = 0; r < 3; r++) {  // Gram-Schmidt so R is a real rotation
        float* a = &cam.R[r * 3];
        for (int p = 0; p < r; p++) {
            const float* b = &cam.R[p * 3];
            const float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            a[0] -= d * b[0]; a[1] -= d * b[1]; a[2] -= d * b[2];
        }
        const float nn = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        a[0] /= nn; a[1] /= nn; a[2] /= nn;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < 3; j++) {
            g.mean[(size_t)i * 3 + j] = 4.f * (u01(rng) - 0.5f);
            g.log_scale[(size_t)i * 3 + j] = -3.5f + 1.5f * u01(rng);
            g.f_dc[(size_t)i * 3 + j] = u01(rng);
        }
        for (int j = 0; j < 4; j++) g.quat[(size_t)i * 4 + j] = u01(rng) - 0.5f;
        g.opacity_logit[i] = -1.f + 4.f * u01(rng);
    }

    FreqViewData vd;
    vd.W = W; vd.H = H;
    vd.proj.resize(n);
    vd.m2d.resize((size_t)n * 2);
    vd.hit.resize(n);
    vd.d_out.resize((size_t)W * H * 3);
    vd.seed0 = 0x9e3779b9u; vd.seed1 = 0x85ebca6bu;
    for (int i = 0; i < n; i++) {
        ProjGauss& p = vd.proj[i];
        p.mx = W * u01(rng);
        p.my = H * u01(rng);
        p.z = 0.5f + 4.f * u01(rng);
        p.cov[0] = 0.2f + 6.f * u01(rng);
        p.cov[1] = 2.f * (u01(rng) - 0.5f);
        p.cov[2] = 0.2f + 6.f * u01(rng);
        p.valid = (u01(rng) < 0.9f) ? 1 : 0;
        vd.m2d[(size_t)i * 2 + 0] = 2.f * (u01(rng) - 0.5f);
        vd.m2d[(size_t)i * 2 + 1] = 2.f * (u01(rng) - 0.5f);
        const float r = u01(rng);
        vd.hit[i] = (r < 0.8f) ? 0x3 : (unsigned char)(r < 0.9f ? 0x1 : 0x2);
    }
    for (auto& v : vd.d_out) v = 2.f * (u01(rng) - 0.5f);

    StructureTensorMap st;
    st.H = stH; st.W = stW;
    st.f.resize((size_t)stW * stH);
    for (auto& v : st.f) v = 0.5f * u01(rng);

    UpstreamOpts o;
    o.probe_radius = 1.0f;
    o.structure_grad_threshold = 2e-4f;
    o.eta_high_threshold = 0.75f;
    o.eta_low_threshold = 0.1f;
    o.freq_opacity_threshold = 0.4f;

    UpstreamFreqStats fs;
    fs.resize(n);
    upstream_freq_stats_view(g, cam, vd, st, o, fs, /*probes=*/true);

    // ---- device side ----
    std::vector<float> h_mx(n), h_my(n), h_zz(n), h_c0(n), h_c1(n), h_c2(n);
    std::vector<int> h_val(n);
    for (int i = 0; i < n; i++) {
        h_mx[i] = vd.proj[i].mx; h_my[i] = vd.proj[i].my; h_zz[i] = vd.proj[i].z;
        h_c0[i] = vd.proj[i].cov[0]; h_c1[i] = vd.proj[i].cov[1]; h_c2[i] = vd.proj[i].cov[2];
        h_val[i] = vd.proj[i].valid;
    }

    FreqStatsDevArgs a;
    a.n = n; a.W = W; a.H = H; a.stH = stH; a.stW = stW; a.probes = 1;
    bool ok = upload(h_mx, (float**)&a.mx) && upload(h_my, (float**)&a.my) && upload(h_zz, (float**)&a.zz) &&
              upload(h_c0, (float**)&a.cov0) && upload(h_c1, (float**)&a.cov1) && upload(h_c2, (float**)&a.cov2) &&
              upload(h_val, (int**)&a.valid) && upload(vd.hit, (unsigned char**)&a.hit) &&
              upload(vd.m2d, (float**)&a.dm2d) && upload(vd.d_out, (float**)&a.dout) &&
              upload(g.opacity_logit, (float**)&a.opac) && upload(g.quat, (float**)&a.quat) &&
              upload(g.log_scale, (float**)&a.lscale) && upload(st.f, (float**)&a.stf);
    if (!ok) { std::printf("upload failed\n"); return 1; }
    std::memcpy(a.Rv, cam.R, sizeof(a.Rv));

    const int fw = 1200, fh = 900;
    const float tanx = (float)fw / (2.f * cam.fx), tany = (float)fh / (2.f * cam.fy);
    a.t.cx = ((float)stW - 1.f) * 0.5f;
    a.t.cy = ((float)stH - 1.f) * 0.5f;
    a.t.limx = 1.3f * tanx; a.t.limy = 1.3f * tany;
    a.t.fx = (float)stW / (2.f * tanx); a.t.fy = (float)stH / (2.f * tany);
    a.t.inv_fx = 1.f / a.t.fx; a.t.inv_fy = 1.f / a.t.fy;
    a.t.grad_scale = pixel_grad_scale_for(stW, stH);
    a.pgs_view = pixel_gradient_scale(W * H);
    const float fgt = 0.1f * o.structure_grad_threshold;
    a.grad_thr2 = fgt * fgt;
    a.eta_hi = o.eta_high_threshold; a.eta_lo = o.eta_low_threshold;
    a.probe_radius = o.probe_radius;
    a.freq_opacity_threshold = o.freq_opacity_threshold;
    a.seed0 = vd.seed0; a.seed1 = vd.seed1;

    std::vector<unsigned short> z_1(n, 0), z_3((size_t)n * 3, 0), z_27((size_t)n * 27, 0);
    std::vector<float> z_27f((size_t)n * 27, 0.f);
    ok = upload(z_1, &a.view_count) && upload(z_1, &a.eta_high) && upload(z_1, &a.eta_low) &&
         upload(z_3, &a.split_k) && upload(z_27, &a.probe_seen) && upload(z_27, &a.probe_high) &&
         upload(z_27f, &a.probe_lossgrad);
    if (!ok) { std::printf("upload2 failed\n"); return 1; }

    const char* err = nullptr;
    if (!freq_stats_view_cuda(a, &err)) {
        std::printf("kernel failed: %s\n", err ? err : "?");
        return 1;
    }
    CK(cudaDeviceSynchronize());

    std::vector<unsigned short> r_vc(n), r_eh(n), r_el(n), r_sk((size_t)n * 3), r_ps((size_t)n * 27), r_ph((size_t)n * 27);
    std::vector<float> r_plg((size_t)n * 27);
    CK(cudaMemcpy(r_vc.data(), a.view_count, r_vc.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r_eh.data(), a.eta_high, r_eh.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r_el.data(), a.eta_low, r_el.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r_sk.data(), a.split_k, r_sk.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r_ps.data(), a.probe_seen, r_ps.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r_ph.data(), a.probe_high, r_ph.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r_plg.data(), a.probe_lossgrad, r_plg.size() * 4, cudaMemcpyDeviceToHost));

    int bad = 0;
    auto cmp_u16 = [&](const char* name, const std::vector<unsigned short>& h, const std::vector<unsigned short>& d) {
        int nbad = 0;
        for (size_t i = 0; i < h.size(); i++)
            if (h[i] != d[i]) nbad++;
        if (nbad) std::printf("  %-12s MISMATCH %d / %zu\n", name, nbad, h.size());
        bad += nbad;
    };
    cmp_u16("view_count", fs.view_count, r_vc);
    cmp_u16("eta_high", fs.eta_high, r_eh);
    cmp_u16("eta_low", fs.eta_low, r_el);
    cmp_u16("split_k", fs.split_k, r_sk);
    cmp_u16("probe_seen", fs.probe_seen, r_ps);
    cmp_u16("probe_high", fs.probe_high, r_ph);

    int nbad = 0;
    double maxabs = 0, maxrel = 0;
    for (size_t i = 0; i < r_plg.size(); i++) {
        const double h = fs.probe_lossgrad[i], d = r_plg[i];
        const double ad = std::fabs(h - d);
        if (ad > 1e-3 * std::max(1.0, std::fabs(h)) + 1e-6) nbad++;
        maxabs = std::max(maxabs, ad);
        maxrel = std::max(maxrel, ad / std::max(1e-30, std::fabs(h)));
    }
    std::printf("  probe_lossgrad mismatch %d / %zu (max abs %.3e, max rel %.3e)\n", nbad, r_plg.size(), maxabs, maxrel);
    bad += nbad;

    int active = 0;
    long long high_all = 0;
    for (int i = 0; i < n; i++) {
        if (fs.view_count[i]) active++;
        for (int j = 0; j < 3; j++) high_all += fs.split_k[(size_t)i * 3 + j];
    }
    std::printf("freq_gpu_check n=%d active=%d split_k_sum=%lld\n", n, active, high_all);

    cudaFree((void*)a.mx); cudaFree((void*)a.my); cudaFree((void*)a.zz);
    cudaFree((void*)a.cov0); cudaFree((void*)a.cov1); cudaFree((void*)a.cov2);
    cudaFree((void*)a.valid); cudaFree((void*)a.hit); cudaFree((void*)a.dm2d); cudaFree((void*)a.dout);
    cudaFree((void*)a.opac); cudaFree((void*)a.quat); cudaFree((void*)a.lscale); cudaFree((void*)a.stf);
    cudaFree(a.view_count); cudaFree(a.eta_high); cudaFree(a.eta_low); cudaFree(a.split_k);
    cudaFree(a.probe_seen); cudaFree(a.probe_high); cudaFree(a.probe_lossgrad);

    if (bad) { std::printf("FAIL (%d mismatched slots)\n", bad); return 1; }
    std::printf("PASS (device port matches upstream_freq_stats_view on all slots)\n");
    return 0;
}
