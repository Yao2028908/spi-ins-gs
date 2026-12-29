// CUDA preprocessing for direct video input: area-average the decoded NV12 luma plane into
// an 8-bit grayscale frame on the GPU.
#include "video.h"

#include <cuda_runtime.h>

namespace fsfm {
namespace {

__global__ void k_luma_area_downsample(const unsigned char *__restrict__ src, int sw, int sh, int spitch,
                                       unsigned char *__restrict__ dst, int dw, int dh) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh)
    return;
  int x0 = (int)(((long long)x * sw) / dw);
  int x1 = (int)(((long long)(x + 1) * sw) / dw);
  int y0 = (int)(((long long)y * sh) / dh);
  int y1 = (int)(((long long)(y + 1) * sh) / dh);
  if (x1 <= x0)
    x1 = x0 + 1;
  if (y1 <= y0)
    y1 = y0 + 1;
  if (x1 > sw)
    x1 = sw;
  if (y1 > sh)
    y1 = sh;
  unsigned int sum = 0;
  int cnt = 0;
  for (int sy = y0; sy < y1; sy++) {
    const unsigned char *row = src + (size_t)sy * (size_t)spitch;
    for (int sx = x0; sx < x1; sx++) {
      sum += row[sx];
      cnt++;
    }
  }
  dst[(size_t)y * (size_t)dw + x] = (unsigned char)((sum + (unsigned int)(cnt >> 1)) / (unsigned int)cnt);
}

} // namespace

void video_resample_luma_to_gray(const unsigned char *src, int src_w, int src_h, int src_pitch,
                                 unsigned char *dst, int dst_w, int dst_h) {
  dim3 block(16, 16);
  dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
  k_luma_area_downsample<<<grid, block>>>(src, src_w, src_h, src_pitch, dst, dst_w, dst_h);
}

} // namespace fsfm
