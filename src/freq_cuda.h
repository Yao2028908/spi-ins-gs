// freq_cuda.h — device port of upstream_freq_stats_view() (upstream statistics_kernels.cu).
// Pure per-gaussian math with private output slots (no atomics, no cross-gaussian reduction), so it
// maps 1:1 onto one thread per gaussian. Lets the frequency/probe pass stay on the device instead of
// walking 500k gaussians on the host and downloading proj/m2d/hit/d_out every 20 iterations.
#pragma once
#ifdef IGS_WITH_CUDA
#include <cstdint>

struct FreqTermsDev {
    float cx = 0, cy = 0, limx = 0, limy = 0, fx = 0, fy = 0, inv_fx = 0, inv_fy = 0, grad_scale = 0;
};

struct FreqStatsDevArgs {
    int n = 0, W = 0, H = 0, stH = 0, stW = 0, probes = 0;
    const float* mx = nullptr;
    const float* my = nullptr;
    const float* zz = nullptr;
    const float* cov0 = nullptr;
    const float* cov1 = nullptr;
    const float* cov2 = nullptr;
    const int* valid = nullptr;
    const unsigned char* hit = nullptr;
    const float* dm2d = nullptr;
    const float* dout = nullptr;
    const float* opac = nullptr;
    const float* quat = nullptr;
    const float* lscale = nullptr;
    const float* stf = nullptr;  // structure-tensor frequency map, stH*stW, single channel (sqrt lambda_max)
    float Rv[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};  // camera world->view rotation (Camera::R)
    FreqTermsDev t{};
    float pgs_view = 0.f, grad_thr2 = 0.f, eta_hi = 0.f, eta_lo = 0.f, probe_radius = 0.f;
    float freq_opacity_threshold = 0.f;
    uint32_t seed0 = 0, seed1 = 0;
    unsigned short* view_count = nullptr;
    unsigned short* eta_high = nullptr;
    unsigned short* eta_low = nullptr;
    unsigned short* split_k = nullptr;     // n*3
    unsigned short* probe_seen = nullptr;  // n*27
    unsigned short* probe_high = nullptr;  // n*27
    float* probe_lossgrad = nullptr;       // n*27
};

bool freq_stats_view_cuda(const FreqStatsDevArgs& a, const char** err);
#endif
