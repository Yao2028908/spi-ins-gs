// flashsfm_sfm: native C++ Structure-from-Motion CLI (no Python, no PyTorch).
#include "core.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace fsfm;

static void usage(const char *argv0) {
  fprintf(stderr,
          "usage: %s <photo_dir> [options]\n"
          "  --out DIR        COLMAP sparse model output directory (default: sparse/0; empty string = no export)\n"
          "  --fisheye        raw equidistant fisheye photos (one lens circle per image, no rectification)\n"
          "  --opt-k          estimate the distortion term k together with the focal length in BA\n"
          "  --fine           more matched features (KM=4096, KW=8192)\n"
          "  --K N            SIFT features per photo (default 8192)\n"
          "  --KM N           matched features per photo (default 2048)\n"
          "  --KW N           features used by the loose-graph recovery (kept for option compatibility)\n"
          "  --nbr N          neighbour candidates per photo (default 24)\n"
          "  --min-inl N      min verified inliers per pair (default 20)\n"
          "  --focal F        focal length in pixels (default: estimate)\n"
          "  --again N        retries when the coarse BA changes the focal length (default 2)\n"
          "  --no-export      do not write a COLMAP model\n"
          "Supported input: JPEG (.jpg/.jpeg) and binary .ppm/.pgm in one folder; PNG is not supported yet.\n",
          argv0);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    usage(argv[0]);
    return 1;
  }
  std::string folder = argv[1];
  if (folder == "--help" || folder == "-h") {
    usage(argv[0]);
    return 0;
  }
  Config cfg;
  std::string out = "sparse/0";
  bool do_export = true;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&](const char *what) -> std::string {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", what);
        exit(2);
      }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      usage(argv[0]);
      return 0;
    } else if (a == "--fisheye")
      cfg.fisheye = true;
    else if (a == "--opt-k")
      cfg.opt_k = true;
    else if (a == "--fine") {
      cfg.KM = 4096;
      cfg.KW = 8192;
    } else if (a == "--K")
      cfg.K = std::atoi(next("--K").c_str());
    else if (a == "--KM")
      cfg.KM = std::atoi(next("--KM").c_str());
    else if (a == "--KW")
      cfg.KW = std::atoi(next("--KW").c_str());
    else if (a == "--nbr")
      cfg.nbr = std::atoi(next("--nbr").c_str());
    else if (a == "--min-inl")
      cfg.min_inl = std::atoi(next("--min-inl").c_str());
    else if (a == "--focal")
      cfg.focal = (float)std::atof(next("--focal").c_str());
    else if (a == "--again")
      cfg.again = std::atoi(next("--again").c_str());
    else if (a == "--out") {
      out = next("--out");
      if (out.empty())
        do_export = false;
    } else if (a == "--no-export")
      do_export = false;
    else {
      fprintf(stderr, "unknown option: %s\n", a.c_str());
      usage(argv[0]);
      return 2;
    }
  }
  auto t0 = std::chrono::steady_clock::now();
  try {
    Images images(folder);
    double t_load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Result r = run(images, cfg);
    if (do_export) {
      write_colmap(r, out);
    }
    double t_all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("FlashSfM C++: %d photos, %d registered, %d pairs used, %d points, %d tracks\n", r.N, r.registered,
           r.used, r.nt, r.nt);
    printf("  fx=%.2f  k=%.5f  model=%s  f0=%.2f\n", r.fxy.empty() ? 0.0f : r.fxy[0],
           r.intr.empty() ? 0.0f : r.intr[1], r.fisheye ? "SIMPLE_RADIAL_FISHEYE" : "pinhole", r.f0);
    printf("  load %.2f s, total %.2f s (SfM %.2f s)\n", t_load, t_all, r.seconds);
    if (do_export)
      printf("  wrote COLMAP model to %s\n", out.c_str());
    for (auto &s : r.log)
      printf("  %s\n", s.c_str());
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "flashsfm_sfm failed: %s\n", e.what());
    return 1;
  }
}
