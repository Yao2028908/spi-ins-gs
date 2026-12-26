// pipeline.h — pluggable render backend (CPU / CUDA) + one differentiable raster step.
#pragma once
#include "igs.h"
#include "loss.h"
#include "raster.h"

struct RenderBackend {
    const char* name;
    void (*forward)(const Projection&, int W, int H, float* out);
    void (*backward)(const Gaussians&, const Camera&, const Projection&, const float* d_out, Grads& grads);
};

extern const RenderBackend kBackendCpu;     // tiled CPU rasterizer (16x16 tiles, multi-thread)
extern const RenderBackend kBackendCpuRef;  // naive O(W*H*N) CPU reference
#ifdef IGS_WITH_CUDA
extern const RenderBackend kBackendCuda;     // tiled CUDA kernels
extern const RenderBackend kBackendCudaRef;  // naive O(W*H*N) CUDA kernels
#endif

// project -> forward -> compute_loss(d_out) -> [optional backward]. `out_img` must be non-null (W*H*3).
double raster_step(const RenderBackend& be, const Gaussians& g, const Camera& cam, const float* gt,
                   float* out_img, Grads* grads, const LossConfig& lc);