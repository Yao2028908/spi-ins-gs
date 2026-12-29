// COLMAP sparse model writer for the C++ SfM core (port of flashsfm/export.py).
#include "core.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace fsfm {
namespace {

struct ObsOut {
  double x, y;
  int64_t point_id;
};

void rot2quat(const double R[9], double q[4]) {
  // returns (w, x, y, z); q[0] >= 0
  double tr = R[0] + R[4] + R[8];
  double w, x, y, z;
  if (tr > 0) {
    double S = std::sqrt(tr + 1.0) * 2.0;
    w = 0.25 * S;
    x = (R[7] - R[5]) / S;
    y = (R[2] - R[6]) / S;
    z = (R[3] - R[1]) / S;
  } else if (R[0] > R[4] && R[0] > R[8]) {
    double S = std::sqrt(1.0 + R[0] - R[4] - R[8]) * 2.0;
    w = (R[7] - R[5]) / S;
    x = 0.25 * S;
    y = (R[1] + R[3]) / S;
    z = (R[2] + R[6]) / S;
  } else if (R[4] > R[8]) {
    double S = std::sqrt(1.0 + R[4] - R[0] - R[8]) * 2.0;
    w = (R[2] - R[6]) / S;
    x = (R[1] + R[3]) / S;
    y = 0.25 * S;
    z = (R[5] + R[7]) / S;
  } else {
    double S = std::sqrt(1.0 + R[8] - R[0] - R[4]) * 2.0;
    w = (R[3] - R[1]) / S;
    x = (R[2] + R[6]) / S;
    y = (R[5] + R[7]) / S;
    z = 0.25 * S;
  }
  if (w < 0) {
    w = -w;
    x = -x;
    y = -y;
    z = -z;
  }
  q[0] = w;
  q[1] = x;
  q[2] = y;
  q[3] = z;
}

void wr(std::ofstream &f, const void *p, size_t n) { f.write((const char *)p, (std::streamsize)n); }

}  // namespace

void write_colmap(const Result &r, const std::string &out) {
  namespace fs = std::filesystem;
  fs::create_directories(out);
  int N = r.N;
  int nt = (int)(r.X.size() / 3);

  // ---- per-image observation lists (registered images only), points in ascending order
  std::vector<std::vector<ObsOut>> img_obs(N);
  std::vector<int> obs_slot(r.no, -1);  // slot of observation o in its image list
  std::vector<double> err_sum(nt, 0.0);
  std::vector<int64_t> err_cnt(nt, 0);
  std::vector<double> tvec((size_t)N * 3);
  for (int i = 0; i < N; i++) {
    const double *R = (const double *)(r.R.data() + (size_t)i * 9);
    const double *c = (const double *)(r.c.data() + (size_t)i * 3);
    for (int k = 0; k < 3; k++)
      tvec[i * 3 + k] = -(R[k * 3] * c[0] + R[k * 3 + 1] * c[1] + R[k * 3 + 2] * c[2]);
  }
  for (int t = 0; t < nt; t++) {
    for (int o = r.tr_ptr[t]; o < r.tr_ptr[t + 1]; o++) {
      int im = r.tr_img[o];
      if (!r.reg[im])
        continue;
      double x = r.tr_xy[(size_t)o * 2], y = r.tr_xy[(size_t)o * 2 + 1];
      int slot = (int)img_obs[im].size();
      img_obs[im].push_back({x, y, (int64_t)t + 1});
      obs_slot[o] = slot;
      int g = r.ci[im];
      double Xw[3] = {r.X[(size_t)t * 3], r.X[(size_t)t * 3 + 1], r.X[(size_t)t * 3 + 2]};
      const double *R = (const double *)(r.R.data() + (size_t)im * 9);
      double P[3];
      for (int k = 0; k < 3; k++)
        P[k] = R[k * 3] * Xw[0] + R[k * 3 + 1] * Xw[1] + R[k * 3 + 2] * Xw[2] + tvec[im * 3 + k];
      double px = r.pp[(size_t)im * 2], py = r.pp[(size_t)im * 2 + 1];
      double fk = r.intr[(size_t)g * 2 + 1];
      double u, v;
      if (r.fisheye) {
        double rho = std::hypot(P[0], P[1]);
        double th = std::atan2(rho, P[2]);
        double rr = r.fxy[(size_t)g * 2] * th * (1.0 + fk * th * th);
        double inv = 1.0 / std::max(rho, 1e-12);
        u = px + rr * P[0] * inv;
        v = py + rr * P[1] * inv;
      } else {
        double iz = 1.0 / P[2];
        double nx = P[0] * iz, ny = P[1] * iz;
        double q = nx * nx + ny * ny;
        double dd = 1.0 + fk * q;
        u = r.fxy[(size_t)g * 2] * dd * nx + px;
        v = r.fxy[(size_t)g * 2 + 1] * dd * ny + py;
      }
      err_sum[t] += std::hypot(u - x, v - y);
      err_cnt[t]++;
    }
  }

  // ---- cameras.bin: one camera per distinct (size, intrinsics group, principal point)
  std::map<std::tuple<int, int, int, double, double>, int> keys;
  std::vector<int> cam_id(N, 0);
  std::vector<std::pair<int, std::tuple<int, int, int, double, double>>> cam_list;
  for (int i = 0; i < N; i++) {
    auto key = std::make_tuple(r.size[i].w, r.size[i].h, r.ci[i], (double)r.pp[(size_t)i * 2],
                               (double)r.pp[(size_t)i * 2 + 1]);
    auto it = keys.find(key);
    if (it == keys.end()) {
      int id = (int)keys.size() + 1;
      keys[key] = id;
      cam_id[i] = id;
      cam_list.push_back({id, key});
    } else
      cam_id[i] = it->second;
  }
  {
    std::ofstream f(out + "/cameras.bin", std::ios::binary);
    uint64_t nc = keys.size();
    wr(f, &nc, 8);
    for (auto &kv : cam_list) {
      int32_t id = kv.first;
      int32_t w = std::get<0>(kv.second), h = std::get<1>(kv.second), g = std::get<2>(kv.second);
      uint64_t uw = (uint64_t)(uint32_t)w, uh = (uint64_t)(uint32_t)h;
      double px = std::get<3>(kv.second), py = std::get<4>(kv.second);
      int32_t model;
      double p1, p2, p3, p4;
      if (r.fisheye) {
        model = 8; // SIMPLE_RADIAL_FISHEYE: f, cx, cy, k
        p1 = r.fxy[(size_t)g * 2];
        p2 = px;
        p3 = py;
        p4 = r.intr[(size_t)g * 2 + 1];
      } else if (r.intr[(size_t)g * 2 + 1] != 0.0) {
        model = 2; // SIMPLE_RADIAL: f, cx, cy, k
        p1 = r.fxy[(size_t)g * 2];
        p2 = px;
        p3 = py;
        p4 = r.intr[(size_t)g * 2 + 1];
      } else {
        model = 1; // PINHOLE: fx, fy, cx, cy
        p1 = r.fxy[(size_t)g * 2];
        p2 = r.fxy[(size_t)g * 2 + 1];
        p3 = px;
        p4 = py;
      }
      wr(f, &id, 4);
      wr(f, &model, 4);
      wr(f, &uw, 8);
      wr(f, &uh, 8);
      wr(f, &p1, 8);
      wr(f, &p2, 8);
      wr(f, &p3, 8);
      wr(f, &p4, 8);
    }
  }

  // ---- images.bin
  int nreg = 0;
  for (int i = 0; i < N; i++)
    nreg += r.reg[i] ? 1 : 0;
  {
    std::ofstream f(out + "/images.bin", std::ios::binary);
    uint64_t nr = nreg;
    wr(f, &nr, 8);
    for (int i = 0; i < N; i++) {
      if (!r.reg[i])
        continue;
      double Rd[9];
      for (int k = 0; k < 9; k++)
        Rd[k] = r.R[(size_t)i * 9 + k];
      double q[4];
      rot2quat(Rd, q);
      int32_t iid = i + 1;
      wr(f, &iid, 4);
      wr(f, q, 32);
      wr(f, &tvec[(size_t)i * 3], 24);
      int32_t cid = cam_id[i];
      wr(f, &cid, 4);
      f.write(r.names[i].c_str(), (std::streamsize)r.names[i].size() + 1);
      uint64_t no = img_obs[i].size();
      wr(f, &no, 8);
      for (auto &ob : img_obs[i]) {
        wr(f, &ob.x, 8);
        wr(f, &ob.y, 8);
        wr(f, &ob.point_id, 8);
      }
    }
  }

  // ---- points3D.bin
  {
    std::ofstream f(out + "/points3D.bin", std::ios::binary);
    uint64_t npt = nt;
    wr(f, &npt, 8);
    for (int t = 0; t < nt; t++) {
      uint64_t id = (uint64_t)t + 1;
      wr(f, &id, 8);
      wr(f, &r.X[(size_t)t * 3], 24);
      uint8_t rgb[3] = {128, 128, 128};
      wr(f, rgb, 3);
      double err = err_cnt[t] ? err_sum[t] / (double)err_cnt[t] : 0.0;
      wr(f, &err, 8);
      uint64_t cnt = 0;
      for (int o = r.tr_ptr[t]; o < r.tr_ptr[t + 1]; o++)
        if (obs_slot[o] >= 0)
          cnt++;
      wr(f, &cnt, 8);
      for (int o = r.tr_ptr[t]; o < r.tr_ptr[t + 1]; o++) {
        if (obs_slot[o] < 0)
          continue;
        int32_t iid = r.tr_img[o] + 1;
        int32_t slot = obs_slot[o];
        wr(f, &iid, 4);
        wr(f, &slot, 4);
      }
    }
  }

  // ---- points3D.ply
  {
    std::ofstream f(out + "/points3D.ply", std::ios::binary);
    char hdr[1024];
    snprintf(hdr, sizeof(hdr),
             "ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
             "property float x\nproperty float y\nproperty float z\n"
             "property float nx\nproperty float ny\nproperty float nz\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
             nt);
    f.write(hdr, (std::streamsize)strlen(hdr));
    for (int t = 0; t < nt; t++) {
      float p[6] = {r.X[(size_t)t * 3], r.X[(size_t)t * 3 + 1], r.X[(size_t)t * 3 + 2], 0.f, 0.f, 0.f};
      uint8_t col[3] = {128, 128, 128};
      wr(f, p, 24);
      wr(f, col, 3);
    }
  }
}

}  // namespace fsfm
