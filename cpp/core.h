// Pure C++ interface of the FlashSfM Structure-from-Motion core (no Python, no PyTorch).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace fsfm {

struct Config {
  int K = 8192;   // features per photo
  int KM = 2048;  // of these the coarsest are matched
  int KW = 4096;  // features around weak links (only used by the loose-graph recovery)
  // smaller sets: if N*(N-1)/2 <= most, all pairs are matched with at least K / KM features
  int small_most[2] = {1000, 500};
  int small_K[2] = {8192, 16384};
  int small_KM[2] = {4096, 8192};
  int nbr = 24, always = 10;
  float world = 4.0f;
  int minv = 6;
  float thr = 2.0f;
  int hyps = 2;
  int min_inl = 20;
  int gp_q = 100, gp_iters = 0;
  float scales[3] = {32.0f, 8.0f, 2.0f};
  float peak = 0.004f;
  float tolf = 1e-3f;
  int itf = 8, it0 = 8;
  float tol0 = 1e-2f, tol1 = 3e-3f, lam = 1e-7f;
  int fixr = 2;
  float ks[6] = {-0.12f, -0.09f, -0.06f, -0.03f, 0.0f, 0.03f};
  float shift = 0.05f;
  int again = 2;
  bool ratio = true;
  float loose = 0.005f;
  int grow = 12, strong = 15;
  float gcap = 2.0f, fair = 4.0f;
  int gp_len = 64;
  bool lud = true;
  float ba_scale = 2.0f;
  bool opt_k = false, aspect = true, opt_pp = false;
  float focal = 0.0f;  // <= 0: estimate; otherwise focal length in pixels
  bool fisheye = false;
  int verbose = 0;
};

struct ImageSize {
  int w = 0, h = 0;
};

struct Result {
  int N = 0, G = 0, nt = 0, no = 0;
  bool fisheye = false;
  std::vector<ImageSize> size;          // N
  std::vector<std::string> names;       // N
  std::vector<float> R;                 // N*9, world -> camera, row major
  std::vector<float> c;                 // N*3, camera centres
  std::vector<float> intr;              // G*2: f, k
  std::vector<float> fxy;               // G*2: fx, fy
  std::vector<float> pp;                // N*2: principal point
  std::vector<int> ci;                  // N: intrinsics group of each photo
  std::vector<float> X;                 // nt*3 points
  std::vector<int> tr_ptr, tr_len;      // nt+1, nt (tracks sorted by decreasing length)
  std::vector<int> tr_img;              // no observation photo index
  std::vector<float> tr_xy;             // no*2 observation pixel coordinates
  std::vector<uint8_t> reg;             // N registered flags
  std::vector<std::string> log;         // human readable diagnostics / stage timings

  int pairs = 0, used = 0, tracks = 0, t3 = 0, registered = 0;
  int sub_nt = 0, sub_no = 0, full_nt = 0, full_no = 0;
  float f0 = 0, k0 = 0;
  double seconds = 0;
};

// Input images: either decoded to pinned host memory (image folder) or already resident on the GPU
// as N * H * W grayscale frames (direct video input decoded with NVDEC and CUDA resampling).
struct Images {
  std::vector<std::string> names;
  std::vector<std::string> paths;
  std::vector<ImageSize> size;
  int W = 0, H = 0;
  uint8_t *pinned = nullptr;  // N * H * W grayscale, row-padded to W (image folder mode)
  uint8_t *device = nullptr;  // N * H * W grayscale on the GPU (video mode; pinned is null)
  Images() = default;
  explicit Images(const std::string &folder);
  ~Images();
  Images(const Images &) = delete;
  Images &operator=(const Images &) = delete;
  int count() const { return (int)names.size(); }
};

// Run the whole SfM pipeline. Images must already be decoded (Images(folder)).
Result run(const Images &images, const Config &cfg = Config());

// Write a reconstruction as COLMAP sparse model (cameras.bin / images.bin / points3D.bin / points3D.ply).
void write_colmap(const Result &r, const std::string &out_dir);

// Collect image files of a folder (sorted, .jpg/.jpeg/.ppm/.pgm; .png is rejected by Images for now).
std::vector<std::string> list_images(const std::string &folder);

}  // namespace fsfm
