// structure.h — upstream InstantGS structure tensor (training/densification/structure_tensor.cpp +
// structure_tensor_kernels.cu), CPU float32 port for the "--algo upstream" structure densify events.
//
// Upstream computes, per training image, a multiscale structure tensor of the RGB image and stores
// sqrt(lambda_max) of the trace-normalised, band-weighted tensor sum as an fp16 map [H,W].
// The frequency statistics kernel then samples this map (bilinear, zero padded) to get the local
// "inverse wavelength" used to pick the split grid of a gaussian (eta = projected axis length * inv wavelength).
//
// Port notes:
//   * Upstream runs every blur/gradient in fp16 or via __approxf intrinsics on the GPU; here everything
//     is float64/float32 exact math and the final map is kept in float32 (upstream stores __half).
//   * Tile/block decomposition is not reproduced (it is just an implementation detail of the CUDA kernels);
//     the math below mirrors the kernels' arithmetic exactly (reflect-padded separable blurs, zero-padded
//     sobel stencil, clamped bilinear down/up sampling, zero-padded frequency sampling).
#pragma once
#include <functional>
#include <string>
#include <vector>

struct StructureTensorMap {
    int H = 0, W = 0;
    std::vector<float> f;  // H*W : sqrt(lambda_max) of the multiscale structure tensor
    bool ok() const { return H > 0 && W > 0; }
};

// upstream arguments/schedule.py: kScales = {1.0, 1.5, 2.25, 3.375}; support sigma 4.0.
// `img` is RGB float [0,1], row-major (H*W*3), already quantized to 1/255 by the caller (uint8 targets).
// Returns false (with *err) when the image is too small for the upstream blur plan (< 8x8 etc.).
bool compute_structure_tensor(const float* img, int H, int W, StructureTensorMap& out, std::string* err = nullptr);

#ifdef IGS_WITH_CUDA
// CUDA port of compute_structure_tensor (same math; buffers allocated per call, returns host result).
// `stream` is a cudaStream_t passed as void* so this header stays free of CUDA headers (it is included
// by plain C++ translation units too).
bool compute_structure_tensor_cuda(const float* img, int H, int W, StructureTensorMap& out, std::string* err = nullptr,
                                   void* stream = nullptr);

// k=3 mean squared nearest-neighbour distance, all on the device (upstream init uses this for the
// gaussian scale). Returns false on CUDA failure so the caller can fall back to the CPU grid search.
bool knn3_mean_dist2_cuda(const float* pos, int n, float* out);

// Runs one camera per CPU worker on its own non-blocking stream (structure_cuda.cu). Cameras are
// independent and the per-camera arena makes the alloc path cheap, so the kernels overlap.
bool compute_structure_tensors_multi_cuda(const std::vector<const float*>& imgs, const std::vector<int>& heights,
                                          const std::vector<int>& widths, std::vector<StructureTensorMap*>& outs,
                                          std::string* err = nullptr);
#endif

// upstream sampleFrequency(): bilinear (zero padded outside) + 1e-5.
float st_sample_frequency(const StructureTensorMap& m, float px, float py);

// upstream common/cuda.cuh pixelGradientScale(): 2^max(0, floor(log2(pixels)) - 8).
// Strided parallel loop over [0, n) on g_igs_threads threads (fn(i) must write only index i).
void parallel_for_strided(int n, const std::function<void(int)>& fn);

float pixel_gradient_scale(int pixels);

// upstream statistics_kernels.cu: grad_scale = (H*W)/3 / pixelGradientScale(H*W).
inline float pixel_grad_scale_for(int W, int H) {
    return (float)((double)W * (double)H) / 3.0f / pixel_gradient_scale(W * H);
}