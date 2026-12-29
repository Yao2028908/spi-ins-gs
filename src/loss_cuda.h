// loss_cuda.h — upstream loss (InstantGS e2a14b9: L1 + zero-pad 3x3 SSIM + L2) on the GPU.
// One fused, shared-memory tiled kernel replaces the old 22-kernel-per-channel chain
// (66 launches + 12 full-image scratch buffers per view). `legacy=true` reproduces the old
// per-kernel pipeline bit-for-bit for A/B checks (tests/loss_gpu_check.cu).
#pragma once
#ifdef IGS_WITH_CUDA

// d_img: device buffer H*W*3 (render, unclamped). d_gt: device buffer H*W*3.
// d_dimg: device buffer H*W*3, overwritten with dL/d(render).
// Returns the loss value (same formula as loss.cpp::upstream_loss).
double upstream_loss_cuda(const float* d_img, const float* d_gt, int W, int H, float lambda_dssim, float lambda_l2,
                          float* d_dimg, bool legacy = false);

// Launch-only variant: the three fp64 partial sums stay on the device (no host copy, no sync),
// so the caller can keep the pipeline asynchronous. Pair with upstream_loss_cuda_sums() and
// upstream_loss_cuda_finish() to recover the scalar loss later, once per batch.
bool upstream_loss_cuda_launch(const float* d_img, const float* d_gt, int W, int H, float lambda_dssim,
                               float lambda_l2, float* d_dimg, bool legacy = false);
const double* upstream_loss_cuda_sums();
double upstream_loss_cuda_finish(const double h[3], int W, int H, float lambda_dssim, float lambda_l2);

#endif
