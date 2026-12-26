// loss.h — image losses for training with analytic image gradients.
//   mode 0 (native)  : (1-w)*L1 + w*(1-SSIM), SSIM = 11x11 Gaussian(sigma 1.5) 'valid' convolution.
//   mode 1 (upstream): InstantGS e2a14b9 training loss (loss.cu):
//        (1-ld)*L1 + ld*(1-SSIM3) + l2*L2
//      where SSIM3 uses a 3x3 sigma=1.5 Gaussian truncated at +-1 (weights 0.307801329123 / 0.384397341753 /
//      0.307801329123) as a separable zero-padded correlation, C1=0.01^2, C2=0.03^2, mean over all W*H*3 pixels.
#pragma once

struct LossConfig {
    float ssim_weight = 0.f;     // native: total = (1-w)*L1 + w*(1-SSIM); 0 = pure L1
    int mode = 0;                // 0 = native (11x11 valid D-SSIM), 1 = upstream InstantGS
    float l2_weight = 0.f;       // upstream mode: lambda_l2 (InstantGS default 6.0)
    float upstream_dssim = 0.2f; // upstream mode: lambda_dssim; lambda_l1 = 1 - lambda_dssim
};

// Mean |img - gt| over W*H*3. `d_img` (may be nullptr) receives dL/dimg (overwrites).
double l1_loss(const float* img, const float* gt, int W, int H, float* d_img);

// 1 - SSIM(img, gt) with an 11x11 Gaussian window (sigma 1.5), 'valid' convolution, C1=0.01^2, C2=0.03^2.
// Returns 0 for images smaller than 11x11 (and zeroes d_img).
double dssim_loss(const float* img, const float* gt, int W, int H, float* d_img);

// InstantGS-compatible loss (see header comment). d_img (may be nullptr) receives dL/dimg.
double upstream_loss(const float* img, const float* gt, int W, int H, float lambda_dssim, float lambda_l2,
                     float* d_img);

// Combined loss per LossConfig; fills d_img (overwrites) and returns the scalar loss.
double compute_loss(const float* img, const float* gt, int W, int H, const LossConfig& lc, float* d_img);
