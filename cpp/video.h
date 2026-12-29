// Direct video input (.insv / .mp4 with HEVC): MP4 demux + NVDEC hardware decode + CUDA resampling
// into GPU-resident grayscale frames, ready for the CUDA SIFT core.
#pragma once
#include "core.h"

#include <string>

namespace fsfm {

struct VideoOptions {
  int track = 0;       // video track index (0-based; .insv has two HEVC lens tracks)
  int frames = 0;      // maximum number of kept frames (0 = all)
  int step = 1;        // keep every step-th frame
  int skip = 0;        // skip the first skip frames
  int max_side = 1280; // downscale so max(w,h) == max_side (0 = native resolution)
  int verbose = 0;
};

struct VideoStats {
  int video_tracks = 0;
  int width = 0, height = 0; // decoded output size
  int frames = 0;
  double fps = 0.0;
};

// Decode video frames into out.device (N * H * W grayscale on the GPU). NVDEC is loaded dynamically
// from the NVIDIA driver (nvcuvid.dll), so the executable gains no extra link-time DLL dependency.
void load_video_frames(const std::string &path, const VideoOptions &opt, Images &out,
                       VideoStats *stats = nullptr);

// CUDA helper implemented in video_gpu.cu: area-average the NV12 luma plane into 8-bit gray.
void video_resample_luma_to_gray(const unsigned char *src, int src_w, int src_h, int src_pitch,
                                 unsigned char *dst, int dst_w, int dst_h);

} // namespace fsfm
