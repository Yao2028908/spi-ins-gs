// pipeline.cpp — backend table + raster_step implementation.
#include "pipeline.h"

#include <vector>

#ifndef IGS_WITH_CUDA
// CUDA builds carry no CPU rasterizer: these entries are the only roots that keep the host
// forward/backward kernels alive, so they are compiled out here and the now-unreferenced
// sections are dropped by --gc-sections at link time.
const RenderBackend kBackendCpu = {"cpu", raster_forward_cpu, raster_backward_cpu};
const RenderBackend kBackendCpuRef = {"cpu-ref", raster_forward_cpu_ref, raster_backward_cpu_ref};
#endif
#ifdef IGS_WITH_CUDA
const RenderBackend kBackendCuda = {"cuda", raster_forward_cuda, raster_backward_cuda};
const RenderBackend kBackendCudaRef = {"cuda-ref", raster_forward_cuda_ref, raster_backward_cuda_ref};
#endif

double raster_step(const RenderBackend& be, const Gaussians& g, const Camera& cam, const float* gt,
                   float* out_img, Grads* grads, const LossConfig& lc) {
    const int W = cam.width, H = cam.height;
    const size_t n = (size_t)W * H * 3;
    Projection pj;
    build_proj(g, cam, pj);
    be.forward(pj, W, H, out_img);
    std::vector<float> d_out(n);
    const double loss = compute_loss(out_img, gt, W, H, lc, d_out.data());
    if (grads) be.backward(g, cam, pj, d_out.data(), *grads);
    return loss;
}