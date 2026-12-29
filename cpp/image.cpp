// Image folder loading for the C++ SfM core: JPEG via libjpeg-turbo (TurboJPEG) and binary PGM/PPM.
#include "core.h"

#include <cuda_runtime.h>
#include <turbojpeg.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fsfm {

static std::string lower_ext(const std::string &s) {
  auto p = s.find_last_of('.');
  if (p == std::string::npos)
    return "";
  std::string e = s.substr(p);
  for (auto &c : e)
    c = (char)std::tolower((unsigned char)c);
  return e;
}

std::vector<std::string> list_images(const std::string &folder) {
  std::vector<std::string> out;
  // portable directory listing via std::filesystem
  namespace fs = std::filesystem;
  for (auto &e : fs::directory_iterator(folder)) {
    if (!e.is_regular_file())
      continue;
    std::string ext = lower_ext(e.path().filename().string());
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".ppm" || ext == ".pgm")
      out.push_back(e.path().filename().string());
  }
  std::sort(out.begin(), out.end());
  return out;
}

namespace {
std::vector<uint8_t> read_file(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open image: " + p);
  f.seekg(0, std::ios::end);
  std::streamoff n = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> b((size_t)n);
  if (n && !f.read((char *)b.data(), n))
    throw std::runtime_error("cannot read image: " + p);
  return b;
}

bool is_jpeg(const std::vector<uint8_t> &b) { return b.size() > 2 && b[0] == 0xff && b[1] == 0xd8; }
bool is_png(const std::vector<uint8_t> &b) {
  return b.size() > 8 && b[0] == 0x89 && b[1] == 'P' && b[2] == 'N' && b[3] == 'G';
}
bool is_pnm(const std::vector<uint8_t> &b) {
  return b.size() > 2 && b[0] == 'P' && (b[1] == '5' || b[1] == '6');
}

// parse P5/P6 header; returns offset of pixel data
size_t pnm_header(const std::vector<uint8_t> &b, int &w, int &h, int &kind) {
  if (!is_pnm(b))
    throw std::runtime_error("not a binary PGM/PPM");
  kind = b[1] - '0'; // 5 gray, 6 rgb
  size_t i = 2;
  auto skip = [&]() {
    while (i < b.size()) {
      if (b[i] == '#') {
        while (i < b.size() && b[i] != '\n')
          i++;
      } else if (b[i] == ' ' || b[i] == '\t' || b[i] == '\r' || b[i] == '\n' || b[i] == ',') {
        i++;
      } else
        break;
    }
  };
  auto num = [&]() {
    skip();
    int v = 0;
    while (i < b.size() && b[i] >= '0' && b[i] <= '9') {
      v = v * 10 + (b[i] - '0');
      i++;
    }
    return v;
  };
  w = num();
  h = num();
  int maxv = num();
  if (w <= 0 || h <= 0 || maxv <= 0 || maxv > 255)
    throw std::runtime_error("bad PGM/PPM header");
  skip();
  return i;
}

void decode_one(const std::string &path, int W, int H, uint8_t *dst, int &w, int &h) {
  std::vector<uint8_t> b = read_file(path);
  if (is_jpeg(b)) {
    tjhandle dec = tjInitDecompress();
    int ss = 0, cs = 0;
    if (tjDecompressHeader3(dec, b.data(), (unsigned long)b.size(), &w, &h, &ss, &cs) != 0) {
      std::string e = tjGetErrorStr2(dec);
      tjDestroy(dec);
      throw std::runtime_error("JPEG header error in " + path + ": " + e);
    }
    if (tjDecompress2(dec, b.data(), (unsigned long)b.size(), dst, w, W, h, TJPF_GRAY,
                      TJFLAG_FASTDCT | TJFLAG_FASTUPSAMPLE) != 0) {
      std::string e = tjGetErrorStr2(dec);
      tjDestroy(dec);
      throw std::runtime_error("JPEG decode error in " + path + ": " + e);
    }
    tjDestroy(dec);
  } else if (is_pnm(b)) {
    int kind = 0;
    size_t off = pnm_header(b, w, h, kind);
    size_t need = (size_t)w * h * (kind == 6 ? 3 : 1);
    if (off + need > b.size())
      throw std::runtime_error("truncated PGM/PPM: " + path);
    if (kind == 5) {
      for (int y = 0; y < h; y++)
        memcpy(dst + (size_t)y * W, b.data() + off + (size_t)y * w, w);
    } else {
      const uint8_t *s = b.data() + off;
      for (int y = 0; y < h; y++) {
        uint8_t *d = dst + (size_t)y * W;
        for (int x = 0; x < w; x++) {
          int r = s[0], g = s[1], bl = s[2];
          d[x] = (uint8_t)((299 * r + 587 * g + 114 * bl + 500) / 1000);
          s += 3;
        }
      }
    }
  } else if (is_png(b)) {
    throw std::runtime_error("PNG is not supported by the C++ reader yet (use JPEG or PPM/PGM): " + path);
  } else {
    throw std::runtime_error("unsupported image format: " + path);
  }
}

void dims_one(const std::string &path, int &w, int &h) {
  std::vector<uint8_t> b = read_file(path);
  if (is_jpeg(b)) {
    tjhandle dec = tjInitDecompress();
    int ss = 0, cs = 0;
    if (tjDecompressHeader3(dec, b.data(), (unsigned long)b.size(), &w, &h, &ss, &cs) != 0) {
      std::string e = tjGetErrorStr2(dec);
      tjDestroy(dec);
      throw std::runtime_error("JPEG header error in " + path + ": " + e);
    }
    tjDestroy(dec);
  } else if (is_pnm(b)) {
    int kind = 0;
    pnm_header(b, w, h, kind);
  } else if (is_png(b)) {
    throw std::runtime_error("PNG is not supported by the C++ reader yet (use JPEG or PPM/PGM): " + path);
  } else {
    throw std::runtime_error("unsupported image format: " + path);
  }
}
}  // namespace

Images::Images(const std::string &folder) {
  names = list_images(folder);
  if (names.empty())
    throw std::runtime_error("no images found in " + folder);
  int N = (int)names.size();
  paths.resize(N);
  size.resize(N);
  for (int i = 0; i < N; i++)
    paths[i] = folder + "/" + names[i];
  for (int i = 0; i < N; i++) {
    int w = 0, h = 0;
    dims_one(paths[i], w, h);
    size[i] = {w, h};
    W = std::max(W, w);
    H = std::max(H, h);
  }
  cudaError_t e = cudaMallocHost((void **)&pinned, (size_t)N * H * W);
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("cudaMallocHost failed: ") + cudaGetErrorString(e));
  memset(pinned, 0, (size_t)N * H * W);
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0)
    nt = 4;
  nt = std::min(nt, 16u);
  std::vector<std::thread> th;
  std::vector<std::string> errs(nt);
  for (unsigned t = 0; t < nt; t++) {
    th.emplace_back([&, t]() {
      try {
        for (int i = (int)t; i < N; i += (int)nt) {
          int w = 0, h = 0;
          decode_one(paths[i], W, H, pinned + (size_t)i * H * W, w, h);
        }
      } catch (const std::exception &ex) {
        errs[t] = ex.what();
      }
    });
  }
  for (auto &t : th)
    t.join();
  for (auto &s : errs)
    if (!s.empty())
      throw std::runtime_error(s);
}

Images::~Images() {
  if (pinned)
    cudaFreeHost(pinned);
  if (device)
    cudaFree(device);
}

}  // namespace fsfm
