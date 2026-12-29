// C++ port of flashsfm/pipeline.py + backend.py (SfM core, no Python, no PyTorch).
// GPU work: existing CUDA kernels (csrc/*.cu via libflashsfm.so) + self-contained CUDA dense kernels (cpp/gpu_ops.cu).
#include "core.h"
#include "gpu_ops.h"
#include "sfm_c.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fsfm {
namespace {

constexpr int MMAX = 1024;  // max matches per pair, same as frontend.match's default

template <class T>
struct DBuf {
  T *p = nullptr;
  size_t n = 0;
  DBuf() = default;
  ~DBuf() {
    if (p)
      cudaFree(p);
  }
  DBuf(const DBuf &) = delete;
  DBuf &operator=(const DBuf &) = delete;
  DBuf(DBuf &&o) noexcept : p(o.p), n(o.n) {
    o.p = nullptr;
    o.n = 0;
  }
  DBuf &operator=(DBuf &&o) noexcept {
    if (this != &o) {
      if (p)
        cudaFree(p);
      p = o.p;
      n = o.n;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
  void swap(DBuf &o) {
    std::swap(p, o.p);
    std::swap(n, o.n);
  }
  void ensure(size_t m) {
    if (m > n) {
      if (p)
        cudaFree(p);
      p = (T *)gpu_alloc(m * sizeof(T));
      n = m;
    }
  }
  void zero(size_t m) {
    ensure(m);
    if (m)
      gpu_zero(p, m * sizeof(T));
  }
  void upload(const T *h, size_t m) {
    ensure(m);
    if (m)
      gpu_h2d(p, h, m * sizeof(T));
  }
  void download(T *h, size_t m) const {
    if (m)
      gpu_d2h(h, p, m * sizeof(T));
  }
  T *operator+(size_t o) { return p + o; }
  const T *operator+(size_t o) const { return p + o; }
};

struct Timer {
  double t[16] = {0};
  double last = 0;
  double t0 = 0;
  Timer() { start(); }
  void start() {
    gpu_sync();
    last = now();
    t0 = last;
  }
  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void lap(int k) {
    gpu_sync();
    double t1 = now();
    t[k] += t1 - last;
    last = t1;
  }
};

struct Tracks {
  int nt = 0, no = 0;
  std::vector<int> len, ptr, img;
  std::vector<float2> xy;
  DBuf<int> d_ptr, d_len, d_img;
  DBuf<float2> d_xy;
  Tracks() = default;
  Tracks(const Tracks &) = delete;
  Tracks &operator=(const Tracks &) = delete;
  Tracks(Tracks &&) = default;
  Tracks &operator=(Tracks &&) = default;
  void upload() {
    d_ptr.upload(ptr.data(), ptr.size());
    d_len.upload(len.data(), len.size());
    d_img.upload(img.data(), img.size());
    d_xy.upload(xy.data(), xy.size());
  }
};

inline float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }

float median_lower(std::vector<float> v) {
  if (v.empty())
    return 0.0f;
  size_t k = (v.size() - 1) / 2;
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}

void fish_ray_host(float dx, float dy, float f, float k, float d[3]) {
  float r2 = dx * dx + dy * dy;
  if (r2 < 1e-24f) {
    d[0] = 0;
    d[1] = 0;
    d[2] = 1;
    return;
  }
  float r = sqrtf(r2), q = r / f, th = q;
  if (k != 0.0f) {
    for (int it = 0; it < 6; it++) {
      float t2 = th * th;
      th -= (th * (1 + k * t2) - q) / (1 + 3 * k * t2);
      if (th < 0)
        th = 0;
    }
  }
  float s = sinf(th) / r;
  d[0] = s * dx;
  d[1] = s * dy;
  d[2] = cosf(th);
}

void ray_host(float dx, float dy, float f, float k, bool fish, float d[3]) {
  if (fish) {
    fish_ray_host(dx, dy, f, k, d);
  } else {
    float u = dx / f, v = dy / f;
    float inv = 1.0f / sqrtf(u * u + v * v + 1.0f);
    d[0] = u * inv;
    d[1] = v * inv;
    d[2] = inv;
  }
}

void mat3_apply(const float *R, const float v[3], float o[3]) {
  o[0] = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
  o[1] = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
  o[2] = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
}

void mat3T_apply(const float *R, const float v[3], float o[3]) {
  o[0] = R[0] * v[0] + R[3] * v[1] + R[6] * v[2];
  o[1] = R[1] * v[0] + R[4] * v[1] + R[7] * v[2];
  o[2] = R[2] * v[0] + R[5] * v[1] + R[8] * v[2];
}

// ---------------------------------------------------------------- tracks on host

Tracks build_tracks_from_L(const std::vector<int> &L, const std::vector<float4> &kp, int N, int K, int minlen = 2,
                           int maxlen = 64) {
  int NK = N * K;
  std::vector<int> c(NK, 0);
  for (int i = 0; i < NK; i++)
    c[L[i]]++;
  std::vector<int> node;
  node.reserve(NK);
  for (int i = 0; i < NK; i++)
    if (c[L[i]] >= minlen)
      node.push_back(i);
  // sort by label (stable: node order ascending)
  std::stable_sort(node.begin(), node.end(), [&](int a, int b) { return L[a] < L[b]; });
  // drop all observations of a (label, image) with duplicates
  struct Obs {
    int img, node;
  };
  std::vector<Obs> ded;
  ded.reserve(node.size());
  size_t i = 0;
  while (i < node.size()) {
    size_t j = i + 1;
    int lab = L[node[i]], im = node[i] / K;
    while (j < node.size() && L[node[j]] == lab && node[j] / K == im)
      j++;
    if (j - i == 1)
      ded.push_back({im, node[i]});
    i = j;
  }
  // groups of equal label -> tracks (first maxlen obs)
  struct Tr {
    std::vector<Obs> obs;
  };
  std::vector<Tr> ts;
  i = 0;
  while (i < ded.size()) {
    size_t j = i + 1;
    int lab = L[ded[i].node];
    while (j < ded.size() && L[ded[j].node] == lab)
      j++;
    Tr t;
    size_t cnt = std::min<size_t>(maxlen, j - i);
    t.obs.insert(t.obs.end(), ded.begin() + i, ded.begin() + i + cnt);
    if ((int)t.obs.size() >= minlen)
      ts.push_back(std::move(t));
    i = j;
  }
  // decreasing length, stable
  std::stable_sort(ts.begin(), ts.end(), [](const Tr &a, const Tr &b) { return a.obs.size() > b.obs.size(); });
  Tracks out;
  out.nt = (int)ts.size();
  out.ptr.resize(out.nt + 1);
  out.len.resize(out.nt);
  for (int t = 0; t < out.nt; t++) {
    out.len[t] = (int)ts[t].obs.size();
    out.ptr[t + 1] = out.ptr[t] + out.len[t];
  }
  out.no = out.ptr[out.nt];
  out.img.resize(out.no);
  out.xy.resize(out.no);
  for (int t = 0; t < out.nt; t++) {
    int o = out.ptr[t];
    for (auto &ob : ts[t].obs) {
      out.img[o] = ob.img;
      float4 p = kp[ob.node];
      out.xy[o] = make_float2(p.x, p.y);
      o++;
    }
  }
  return out;
}

std::vector<uint8_t> pick_subset(const Tracks &tr, int N, int q) {
  std::vector<uint8_t> keep(tr.nt, 0);
  std::vector<int> cnt(N, 0);
  for (int t = 0; t < tr.nt; t++) {
    for (int o = tr.ptr[t]; o < tr.ptr[t + 1]; o++) {
      int im = tr.img[o];
      if (cnt[im] < q) {
        keep[t] = 1;
        cnt[im]++;
      }
    }
  }
  return keep;
}

Tracks subset_tracks(const Tracks &tr, const std::vector<uint8_t> &keep_track) {
  Tracks out;
  std::vector<int> ids;
  for (int t = 0; t < tr.nt; t++)
    if (keep_track[t])
      ids.push_back(t);
  out.nt = (int)ids.size();
  out.ptr.resize(out.nt + 1);
  out.len.resize(out.nt);
  for (int a = 0; a < out.nt; a++) {
    out.len[a] = tr.len[ids[a]];
    out.ptr[a + 1] = out.ptr[a] + out.len[a];
  }
  out.no = out.ptr[out.nt];
  out.img.resize(out.no);
  out.xy.resize(out.no);
  for (int a = 0; a < out.nt; a++) {
    int t = ids[a];
    int o = out.ptr[a];
    for (int k = tr.ptr[t]; k < tr.ptr[t + 1]; k++, o++) {
      out.img[o] = tr.img[k];
      out.xy[o] = tr.xy[k];
    }
  }
  return out;
}

// keep_obs: per observation byte; keep_track optional: per old track byte; X_in: old points nt*3.
Tracks filter_tracks(const Tracks &tr, const std::vector<uint8_t> &keep_obs, const std::vector<uint8_t> *keep_track,
                     int minlen, const std::vector<float> *X_in, std::vector<float> *X_out) {
  std::vector<int> ln(tr.nt, 0);
  for (int t = 0; t < tr.nt; t++) {
    if (keep_track && !(*keep_track)[t])
      continue;
    int c = 0;
    for (int o = tr.ptr[t]; o < tr.ptr[t + 1]; o++)
      c += keep_obs[o] ? 1 : 0;
    ln[t] = c;
  }
  std::vector<int> ids;
  for (int t = 0; t < tr.nt; t++)
    if (ln[t] >= minlen)
      ids.push_back(t);
  std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return ln[a] > ln[b]; });
  Tracks out;
  out.nt = (int)ids.size();
  out.ptr.resize(out.nt + 1);
  out.len.resize(out.nt);
  for (int a = 0; a < out.nt; a++) {
    out.len[a] = ln[ids[a]];
    out.ptr[a + 1] = out.ptr[a] + out.len[a];
  }
  out.no = out.ptr[out.nt];
  out.img.resize(out.no);
  out.xy.resize(out.no);
  if (X_out && X_in) {
    X_out->resize((size_t)out.nt * 3);
  }
  for (int a = 0; a < out.nt; a++) {
    int t = ids[a], d = out.ptr[a];
    for (int o = tr.ptr[t]; o < tr.ptr[t + 1]; o++) {
      if (!keep_obs[o])
        continue;
      out.img[d] = tr.img[o];
      out.xy[d] = tr.xy[o];
      d++;
    }
    if (X_out && X_in)
      for (int c = 0; c < 3; c++)
        (*X_out)[a * 3 + c] = (*X_in)[t * 3 + c];
  }
  return out;
}

// ---------------------------------------------------------------- GPU front-end helpers

struct TvOut {
  int P = 0;
  DBuf<float> R, t, ang, sc;
  DBuf<int> n;
  DBuf<uint8_t> inl;
};

void call_two_view(const float4 *kp, int K, const float *foc, const float2 *pp, const int2 *pairs, const int2 *m,
                   const int *nm, int Pblocks, int M, float thr, int hyps, bool want_inl, const int *sel,
                   float fscale, const float *fsv, int fish, float fdist, TvOut &o) {
  o.P = Pblocks;
  o.R.ensure((size_t)Pblocks * 9);
  o.t.ensure((size_t)Pblocks * 3);
  o.n.ensure(Pblocks);
  o.ang.ensure(Pblocks);
  o.sc.ensure(Pblocks);
  if (want_inl)
    o.inl.ensure((size_t)Pblocks * M);
  fs_twoview(kp, foc, pp, pairs, m, nm, Pblocks, K, M, thr, hyps, o.R.p, o.t.p, o.n.p, o.ang.p, o.sc.p,
             want_inl ? o.inl.p : nullptr, sel, fscale, fsv, fish, fdist);
}

// linspace indices as torch.linspace(0, top-1, n).long()
std::vector<int> linspace_idx(int top, int n) {
  std::vector<int> q(n);
  for (int i = 0; i < n; i++) {
    double v = n <= 1 ? 0.0 : (double)i * (top - 1) / (n - 1);
    int k = (int)v; // positive truncation == floor
    if (k >= top)
      k = top - 1;
    q[i] = k;
  }
  return q;
}

struct VoteMatch {
  int pairs_ = 0;
};

}  // namespace

// ---------------------------------------------------------------- Solver

struct Solver {
  Config C;
  const Images &im;
  int N = 0, G = 1, K = 8192, KM = 2048;
  bool every = false;
  int Mmax = MMAX;

  std::vector<ImageSize> size;
  std::vector<int2> sz2;
  std::vector<float2> pp_h;
  DBuf<float2> pp_d;
  std::vector<int> ci_h;
  DBuf<int> ci_d;
  std::vector<float> pp_zero_unused;

  std::vector<int> cnt_h;
  DBuf<int> cnt_d;      // clamped to K
  std::vector<float4> kp_h;
  DBuf<float4> kp_d;
  DBuf<__half> desc_d;
  DBuf<int2> size2_d;

  std::vector<int2> pairs;
  DBuf<int2> pairs_d;
  DBuf<int2> m_d;
  DBuf<int> nm_d;
  std::vector<int> nm;
  int P = 0;
  std::vector<std::string> log;
  double tim[16] = {0};

  Solver(const Images &images, const Config &cfg) : C(cfg), im(images) {
    N = im.count();
    size = im.size;
    if (C.fisheye) {
      C.aspect = false;
      C.opt_pp = false;
    }
    int npairs = N * (N - 1) / 2;
    K = C.K;
    KM = C.KM;
    for (int i = 0; i < 2; i++) {
      if (npairs <= C.small_most[i]) {
        every = true;
        K = std::max(K, C.small_K[i]);
        KM = std::max(KM, C.small_KM[i]);
      }
    }
    C.K = K;
    C.KM = KM;
    // intrinsics groups
    sz2.resize(N);
    for (int i = 0; i < N; i++)
      sz2[i] = make_int2(size[i].w, size[i].h);
    std::map<std::pair<int, int>, int> gmap;
    ci_h.resize(N);
    for (int i = 0; i < N; i++) {
      auto key = std::make_pair(size[i].w, size[i].h);
      auto it = gmap.find(key);
      if (it == gmap.end()) {
        int id = (int)gmap.size();
        gmap[key] = id;
        ci_h[i] = id;
      } else
        ci_h[i] = it->second;
    }
    G = (int)gmap.size();
    if (G > 4) {
      ci_h.assign(N, 0);
      G = 1;
    }
    pp_h.resize(N);
    for (int i = 0; i < N; i++)
      pp_h[i] = make_float2(size[i].w * 0.5f, size[i].h * 0.5f);
    pp_d.upload(pp_h.data(), pp_h.size());
    ci_d.upload(ci_h.data(), ci_h.size());
    size2_d.upload(sz2.data(), sz2.size());
  }

  static void log_time(Solver &s, int k, Timer &T) { s.tim[k] += 0; }

  void extract() {
    Timer T;
    // batch SIFT
    int B = 16;
    void *ctx = fs_sift_create(B, im.W, im.H, K);
    size_t nk = (size_t)N * K;
    DBuf<float4> kp_in;
    kp_in.zero(nk);
    DBuf<uint8_t> desc_u8;
    desc_u8.zero(nk * 128);
    DBuf<int> cnt_raw;
    cnt_raw.zero(N);
    DBuf<uint8_t> gray;
    if (!im.device)
      gray.ensure((size_t)B * im.H * im.W);
    DBuf<float2> dummy; // not used
    for (int i = 0; i < N; i += B) {
      int n = std::min(B, N - i);
      const uint8_t *src;
      if (im.device) {
        src = im.device + (size_t)i * im.H * im.W;
      } else {
        gpu_h2d(gray.p, im.pinned + (size_t)i * im.H * im.W, (size_t)n * im.H * im.W);
        src = gray.p;
      }
      fs_sift_run(ctx, src, size2_d.p + i, n, i, kp_in.p, desc_u8.p, cnt_raw.p, C.peak, 10.0f, 2);
      gpu_sync();
    }
    fs_sift_destroy(ctx);
    // counts clamped to K
    std::vector<int> cr(N);
    cnt_raw.download(cr.data(), N);
    cnt_h = cr;
    for (int i = 0; i < N; i++)
      cnt_h[i] = std::min(cnt_h[i], K);
    cnt_d.upload(cnt_h.data(), N);
    // order keypoints per image by sigma descending
    std::vector<float4> kin(nk);
    kp_in.download(kin.data(), nk);
    std::vector<int> ord(nk);
    for (int i = 0; i < N; i++) {
      int base = i * K;
      for (int k = 0; k < K; k++)
        ord[base + k] = k;
      std::stable_sort(ord.begin() + base, ord.begin() + base + K,
                       [&](int a, int b) { return kin[base + a].z > kin[base + b].z; });
      for (int k = 0; k < K; k++)
        ord[base + k] += base;
    }
    DBuf<int> ord_d;
    ord_d.upload(ord.data(), nk);
    kp_d.ensure(nk);
    desc_d.ensure(nk * 128);
    permute_kp_desc(kp_in.p, kp_d.p, ord_d.p, N, K, desc_u8.p, desc_d.p);
    kp_h.resize(nk);
    kp_d.download(kp_h.data(), nk);
    gpu_sync();
    tim[0] += T.now() - T.last;
    T.last = T.now();
  }

  void vote_select() {
    Timer T;
    if (every || N <= 1) {
      pairs.clear();
      for (int i = 0; i < N; i++)
        for (int j = i + 1; j < N; j++)
          pairs.push_back(make_int2(i, j));
      P = (int)pairs.size();
      if (P)
        pairs_d.upload(pairs.data(), P);
      return;
    }
    int k = 512;
    int tile = 8;
    std::vector<int> c512(N);
    for (int i = 0; i < N; i++)
      c512[i] = std::min(cnt_h[i], k);
    DBuf<int> c512_d;
    c512_d.upload(c512.data(), N);
    DBuf<__half> d512;
    d512.ensure((size_t)N * k * 128);
    // copy the first k descriptors of every image (source pitched by K*128 halfs)
    gpu_d2d(d512.p, desc_d.p, 0); // no-op guard to keep stream order; real copy below
    cudaMemcpy2DAsync(d512.p, (size_t)k * 128 * sizeof(__half), desc_d.p, (size_t)K * 128 * sizeof(__half),
                      (size_t)k * 128 * sizeof(__half), N, cudaMemcpyDeviceToDevice);
    gpu_sync();
    int KK = tile * k;
    DBuf<__half> S;
    S.ensure((size_t)KK * KK);
    DBuf<int> Vd;
    Vd.zero((size_t)N * N);
    for (int a = 0; a < N; a += tile) {
      int na = std::min(tile, N - a) * k;
      for (int b = a; b < N; b += tile) {
        int nb = std::min(tile, N - b) * k;
        const __half *A = d512.p + (size_t)a * k * 128;
        const __half *B = d512.p + (size_t)b * k * 128;
        half_gemm_nt(A, B, S.p, na, nb, 128);
        fs_vote((const uint16_t *)S.p, k, nb, na / k, nb / k, a, b, N, c512_d.p, Vd.p, 0.8f, 0.7f);
      }
    }
    gpu_sync();
    std::vector<int> V(N * N);
    Vd.download(V.data(), V.size());
    std::vector<int> Vs(N * N, 0);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        Vs[i * N + j] = V[i * N + j] + V[j * N + i];
    // per-row topk selection
    int kk = std::min(C.nbr, N - 1);
    std::vector<uint8_t> M((size_t)N * N, 0);
    if (N > 1) {
      std::vector<std::pair<int, int>> row(N);
      std::vector<int> idx(N);
      for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++)
          idx[j] = j;
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int x, int y) { return Vs[i * N + x] > Vs[i * N + y]; });
        for (int r = 0; r < kk; r++) {
          int j = idx[r], v = Vs[i * N + j];
          bool ok = v >= C.minv || (r < C.always && v > 0);
          if (ok)
            M[i * N + j] = 1;
        }
      }
    }
    pairs.clear();
    for (int i = 0; i < N; i++)
      for (int j = i + 1; j < N; j++)
        if (M[i * N + j] || M[j * N + i])
          pairs.push_back(make_int2(i, j));
    P = (int)pairs.size();
    pairs_d.upload(pairs.data(), P);
    gpu_sync();
    tim[1] += T.now() - T.last;
    T.last = T.now();
  }

  void match_pairs() {
    Timer T;
    if (P == 0)
      throw std::runtime_error("no pairs selected (check image overlap)");
    int k = KM;
    std::vector<int> ck(N);
    for (int i = 0; i < N; i++)
      ck[i] = std::min(cnt_h[i], k);
    DBuf<int> ck_d;
    ck_d.upload(ck.data(), N);
    m_d.zero((size_t)P * Mmax);
    nm_d.zero(P);
    long long tile_ll = (long long)4096 * 4096 / ((long long)k * k);
    int tile = (int)std::max(1LL, tile_ll);
    DBuf<__half> S, A, B;
    S.ensure((size_t)tile * k * k);
    A.ensure((size_t)tile * k * 128);
    B.ensure((size_t)tile * k * 128);
    DBuf<unsigned> best, col;
    best.ensure((size_t)tile * k);
    col.ensure((size_t)tile * k);
    for (int p0 = 0; p0 < P; p0 += tile) {
      int n = std::min(tile, P - p0);
      for (int b = 0; b < n; b++) {
        int2 pr = pairs[p0 + b];
        size_t bytes = (size_t)k * 128 * sizeof(__half);
        cudaMemcpyAsync(A.p + (size_t)b * k * 128, desc_d.p + (size_t)pr.x * K * 128, bytes,
                        cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(B.p + (size_t)b * k * 128, desc_d.p + (size_t)pr.y * K * 128, bytes,
                        cudaMemcpyDeviceToDevice);
      }
      if (!half_gemm_nt_batched(A.p, B.p, S.p, n, k, k, 128))
        throw std::runtime_error("batched half GEMM failed");
      // fs_match indexes match/nm by the absolute pair index (p0 + p) internally, so pass the base pointers.
      fs_match((const uint16_t *)S.p, k, n, p0, pairs_d.p, ck_d.p, best.p, col.p, m_d.p, nm_d.p, Mmax, 0.8f, 0.7f);
    }
    gpu_sync();
    nm.resize(P);
    nm_d.download(nm.data(), P);
    tim[2] += T.now() - T.last;
    T.last = T.now();
  }

  float estimate_focal(const Config &cfg, float base, bool fish) {
    std::vector<int> order(P);
    for (int i = 0; i < P; i++)
      order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return nm[a] > nm[b]; });
    int few = 0;
    for (int i = 0; i < P; i++)
      few += nm[i] >= 50;
    int top = std::min({512, P, std::max(8, few)});
    std::vector<float> one(N, 1.0f);
    DBuf<float> one_d;
    one_d.upload(one.data(), N);
    auto ev = [&](const std::vector<float> &fs, int n) {
      int nq = std::min(n, top);
      auto qloc = linspace_idx(top, nq);
      std::vector<int> q(nq);
      for (int i = 0; i < nq; i++)
        q[i] = order[qloc[i]];
      int blocks = (int)fs.size() * nq;
      std::vector<int> sel(blocks);
      std::vector<float> fsv(blocks);
      for (size_t fi = 0; fi < fs.size(); fi++)
        for (int j = 0; j < nq; j++) {
          sel[fi * nq + j] = q[j];
          fsv[fi * nq + j] = fs[fi];
        }
      DBuf<int> sel_d;
      DBuf<float> fsv_d;
      sel_d.upload(sel.data(), blocks);
      fsv_d.upload(fsv.data(), blocks);
      TvOut tv;
      call_two_view(kp_d.p, K, one_d.p, pp_d.p, pairs_d.p, m_d.p, nm_d.p, blocks, Mmax, 1.0f, 1, false, sel_d.p, 1.0f,
                    fsv_d.p, fish ? 1 : 0, 0.0f, tv);
      gpu_sync();
      std::vector<float> g(blocks);
      tv.sc.download(g.data(), blocks);
      std::vector<float> out(fs.size(), 0.0f);
      for (size_t fi = 0; fi < fs.size(); fi++)
        for (int j = 0; j < nq; j++)
          out[fi] += g[fi * nq + j] / std::max(1, nm[q[j]]);
      return out;
    };
    double lo = fish ? 0.12 : 0.35, hi = fish ? 1.2 : 2.8;
    std::vector<float> fs(28);
    for (int i = 0; i < 28; i++)
      fs[i] = base * (float)std::pow(10.0, std::log10(lo) + (std::log10(hi) - std::log10(lo)) * i / 27.0);
    auto s0 = ev(fs, 128);
    int bi = (int)(std::max_element(s0.begin(), s0.end()) - s0.begin());
    float f1 = fs[std::max(0, bi - 1)], f2 = fs[std::min(27, bi + 1)];
    std::vector<float> fr(9);
    for (int i = 0; i < 9; i++)
      fr[i] = (float)std::exp(std::log((double)f1) + (std::log((double)f2) - std::log((double)f1)) * i / 8.0);
    auto s1 = ev(fr, 256);
    return fr[(int)(std::max_element(s1.begin(), s1.end()) - s1.begin())];
  }

  std::pair<float, float> estimate_lens(const Config &cfg, float base) {
    // sorted by match count, top 512
    std::vector<int> selp(P);
    for (int i = 0; i < P; i++)
      selp[i] = i;
    std::stable_sort(selp.begin(), selp.end(), [&](int a, int b) { return nm[a] > nm[b]; });
    if ((int)selp.size() > 512)
      selp.resize(512);
    std::vector<float> one(N, 1.0f);
    DBuf<float> one_d;
    one_d.upload(one.data(), N);
    auto ev = [&](float kk, const std::vector<float> &fs, int n, DBuf<float4> &kpu_d) {
      int nq = std::min<int>(n, (int)selp.size());
      auto qloc = linspace_idx((int)selp.size(), nq);
      std::vector<int> q(nq);
      for (int i = 0; i < nq; i++)
        q[i] = selp[qloc[i]];
      int blocks = (int)fs.size() * nq;
      std::vector<int> sel(blocks);
      std::vector<float> fsv(blocks);
      for (size_t fi = 0; fi < fs.size(); fi++)
        for (int j = 0; j < nq; j++) {
          sel[fi * nq + j] = q[j];
          fsv[fi * nq + j] = fs[fi];
        }
      DBuf<int> sel_d;
      DBuf<float> fsv_d;
      sel_d.upload(sel.data(), blocks);
      fsv_d.upload(fsv.data(), blocks);
      TvOut tv;
      call_two_view(kpu_d.p, K, one_d.p, pp_d.p, pairs_d.p, m_d.p, nm_d.p, blocks, Mmax, C.thr, 1, false, sel_d.p, 1.0f,
                    fsv_d.p, 0, 0.0f, tv);
      gpu_sync();
      std::vector<float> g(blocks);
      tv.sc.download(g.data(), blocks);
      std::vector<float> out(fs.size(), 0.0f);
      for (size_t fi = 0; fi < fs.size(); fi++)
        for (int j = 0; j < nq; j++)
          out[fi] += g[fi * nq + j] / std::max(1, nm[q[j]]);
      return out;
    };
    double lo = 0.35, hi = 2.8;
    std::vector<float> fs(28);
    for (int i = 0; i < 28; i++)
      fs[i] = base * (float)std::pow(10.0, std::log10(lo) + (std::log10(hi) - std::log10(lo)) * i / 27.0);
    int nk = 6;
    std::vector<std::vector<float>> S(nk);
    DBuf<float4> kpu_d;
    kpu_d.ensure((size_t)N * K);
    for (int a = 0; a < nk; a++) {
      undistort_kp(kp_d.p, kpu_d.p, pp_d.p, N, K, cfg.ks[a], base / 2.0f);
      S[a] = ev(cfg.ks[a], fs, 64, kpu_d);
    }
    float best = -1e30f;
    int ba = 0, bi = 0;
    for (int a = 0; a < nk; a++)
      for (int i = 0; i < 28; i++)
        if (S[a][i] > best) {
          best = S[a][i];
          ba = a;
          bi = i;
        }
    float f1 = fs[std::max(0, bi - 1)], f2 = fs[std::min(27, bi + 1)];
    std::vector<float> fr(9);
    for (int i = 0; i < 9; i++)
      fr[i] = (float)std::exp(std::log((double)f1) + (std::log((double)f2) - std::log((double)f1)) * i / 8.0);
    float dk = cfg.ks[1] - cfg.ks[0];
    float k2[3] = {cfg.ks[ba] - dk / 2, cfg.ks[ba], cfg.ks[ba] + dk / 2};
    std::vector<std::vector<float>> S2(3);
    for (int a = 0; a < 3; a++) {
      undistort_kp(kp_d.p, kpu_d.p, pp_d.p, N, K, k2[a], base / 2.0f);
      S2[a] = ev(k2[a], fr, 128, kpu_d);
    }
    best = -1e30f;
    float bf = fr[0], bk = k2[0];
    for (int a = 0; a < 3; a++)
      for (int i = 0; i < 9; i++)
        if (S2[a][i] > best) {
          best = S2[a][i];
          bf = fr[i];
          bk = k2[a];
        }
    return {bf, bk};
  }

  // ------------------------------------------------------------ dense host-built solves

  // cohesion of the verified-pair graph: second smallest eigenvalue of the normalised Laplacian
  float cohesion(const std::vector<uint8_t> &ok) {
    std::vector<float> A((size_t)N * N, 0.0f);
    for (int p = 0; p < P; p++)
      if (ok[p]) {
        int i = pairs[p].x, j = pairs[p].y;
        A[(size_t)i * N + j] = 1.0f;
        A[(size_t)j * N + i] = 1.0f;
      }
    std::vector<float> d(N, 0.0f);
    double sd = 0;
    for (int i = 0; i < N; i++) {
      double s = 0;
      for (int j = 0; j < N; j++)
        s += A[(size_t)i * N + j];
      d[i] = (float)s;
      sd += s;
    }
    for (int i = 0; i < N; i++)
      d[i] = std::max(d[i], 1e-9f);
    std::vector<float> v(N);
    for (int i = 0; i < N; i++)
      v[i] = (float)std::sqrt(d[i] / (float)std::max(1e-30, sd));
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        A[(size_t)i * N + j] /= std::sqrt(d[i] * d[j]);
    std::vector<float> M((size_t)N * N);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        M[(size_t)i * N + j] = 0.5f * (A[(size_t)i * N + j] + (i == j ? 1.0f : 0.0f)) - v[i] * v[j];
    DBuf<float> A_d, Md, M2d;
    A_d.upload(A.data(), A.size());
    Md.upload(M.data(), M.size());
    M2d.ensure(M.size());
    std::vector<float> x((size_t)N * 4);
    std::mt19937 g(0);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto &z : x)
      z = nd(g);
    DBuf<float> xd, x2d, Axd;
    xd.upload(x.data(), x.size());
    x2d.ensure(x.size());
    Axd.ensure(x.size());
    std::vector<float> diag(N);
    for (int it = 0; it < 10; it++) {
      matmul_f32(Md.p, Md.p, M2d.p, N, N, N, 1.0f, 0.0f);
      cudaMemcpy2D(diag.data(), sizeof(float), M2d.p, (size_t)(N + 1) * sizeof(float), sizeof(float), N,
                   cudaMemcpyDeviceToHost);
      float mx = 1e-30f;
      for (int i = 0; i < N; i++)
        mx = std::max(mx, diag[i]);
      if (mx > 1e-30f)
        scale_f32(M2d.p, (long long)N * N, 1.0f / mx);
      Md.swap(M2d);
    }
    matmul_f32(Md.p, xd.p, x2d.p, N, 4, N, 1.0f, 0.0f);
    x2d.download(x.data(), x.size());
    for (int c = 0; c < 4; c++) {
      double dotv = 0;
      for (int i = 0; i < N; i++)
        dotv += (double)v[i] * x[(size_t)i * 4 + c];
      for (int i = 0; i < N; i++)
        x[(size_t)i * 4 + c] -= v[i] * (float)dotv;
    }
    xd.upload(x.data(), x.size());
    matmul_f32(A_d.p, xd.p, Axd.p, N, 4, N, 1.0f, 0.0f);
    std::vector<float> Ax(x.size());
    Axd.download(Ax.data(), Ax.size());
    float res = 1e30f;
    for (int c = 0; c < 4; c++) {
      double num = 0, den = 0;
      for (int i = 0; i < N; i++) {
        num += (double)x[(size_t)i * 4 + c] * Ax[(size_t)i * 4 + c];
        den += (double)x[(size_t)i * 4 + c] * x[(size_t)i * 4 + c];
      }
      float val = 1.0f - (float)(num / std::max(den, 1e-30));
      res = std::min(res, val);
    }
    return res;
  }

  std::vector<float> lud_positions(const std::vector<float> &R, const std::vector<float> &t,
                                   const std::vector<float> &wt, const std::vector<uint8_t> &reg) const {
    int n = 3 * N;
    std::vector<float> v((size_t)P * 3), u((size_t)P * 3, 0.0f);
    for (int p = 0; p < P; p++) {
      float o[3];
      mat3T_apply(&R[(size_t)pairs[p].y * 9], &t[(size_t)p * 3], o);
      v[p * 3] = o[0];
      v[p * 3 + 1] = o[1];
      v[p * 3 + 2] = o[2];
    }
    double wsum = 0;
    for (int p = 0; p < P; p++)
      if (wt[p] > 0)
        wsum += wt[p];
    float med = 1.0f;
    std::vector<float> A((size_t)n * n);
    std::vector<float> g((size_t)N * 3);
    std::vector<float> c((size_t)N * 3, 0.0f);
    DBuf<float> A_d, B_d;
    A_d.ensure(A.size());
    B_d.ensure((size_t)3 * N);
    std::vector<float> B((size_t)3 * N);
    for (int it = 0; it < 16; it++) {
      std::fill(A.begin(), A.end(), 0.0f);
      std::fill(g.begin(), g.end(), 0.0f);
      std::vector<float> hval((size_t)P * 3);
      bool has_u = it > 0;
      for (int p = 0; p < P; p++) {
        if (wt[p] <= 0)
          continue;
        float a, freef = 0.0f, sc = 0.0f;
        float tgt[3];
        const float *vv = &v[p * 3];
        if (!has_u) {
          a = wt[p];
          for (int k = 0; k < 3; k++)
            tgt[k] = vv[k];
        } else {
          const float *uu = &u[p * 3];
          sc = uu[0] * vv[0] + uu[1] * vv[1] + uu[2] * vv[2];
          freef = sc > 1.0f ? 1.0f : 0.0f;
          float e[3];
          float scc = std::max(sc, 1.0f);
          for (int k = 0; k < 3; k++)
            e[k] = uu[k] - scc * vv[k];
          float ee = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
          a = wt[p] / std::sqrt(ee + 1e-4f * med * med);
          for (int k = 0; k < 3; k++)
            tgt[k] = vv[k] * (1.0f - freef);
        }
        float H[9];
        float c099 = 0.999f * freef;
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++)
            H[i * 3 + j] = a * ((i == j ? 1.0f : 0.0f) - c099 * vv[i] * vv[j]);
        int pi = pairs[p].x, pj = pairs[p].y;
        float *Aii = &A[(size_t)pi * 3 * n + pi * 3];
        float *Ajj = &A[(size_t)pj * 3 * n + pj * 3];
        float *Aij = &A[(size_t)pi * 3 * n + pj * 3];
        float *Aji = &A[(size_t)pj * 3 * n + pi * 3];
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++) {
            float hv = H[i * 3 + j];
            Aii[i * n + j] += hv;
            Ajj[i * n + j] += hv;
            Aij[i * n + j] -= hv;
            Aji[i * n + j] -= hv;
          }
        float b[3];
        for (int k = 0; k < 3; k++) {
          b[k] = a * tgt[k];
          g[pi * 3 + k] += b[k];
          g[pj * 3 + k] -= b[k];
        }
        if (has_u && freef > 0) {
          for (int k = 0; k < 3; k++) {
            float h = a * freef * 0.001f * sc * vv[k];
            hval[p * 3 + k] = h;
            g[pi * 3 + k] += h;
            g[pj * 3 + k] -= h;
          }
        }
      }
      double dsum = 0;
      for (int i = 0; i < n; i++)
        dsum += A[(size_t)i * n + i];
      float dm = (float)(dsum / n);
      for (int cam = 0; cam < N; cam++) {
        float add = 1e-6f * dm + (reg[cam] ? 0.0f : 1.0f);
        for (int k = 0; k < 3; k++)
          A[(size_t)(cam * 3 + k) * n + cam * 3 + k] += add;
      }
      A_d.upload(A.data(), A.size());
      for (int i = 0; i < N; i++)
        for (int k = 0; k < 3; k++)
          B[(size_t)k * N + i] = g[i * 3 + k];
      B_d.upload(B.data(), B.size());
      bool ok = spd_solve(A_d.p, B_d.p, n, 3);
      B_d.download(B.data(), B.size());
      for (int i = 0; i < N; i++)
        for (int k = 0; k < 3; k++)
          c[i * 3 + k] = ok ? B[(size_t)k * N + i] : std::numeric_limits<float>::quiet_NaN();
      double wsum_norm = 0;
      for (int p = 0; p < P; p++) {
        if (wt[p] <= 0)
          continue;
        for (int k = 0; k < 3; k++)
          u[p * 3 + k] = c[pairs[p].x * 3 + k] - c[pairs[p].y * 3 + k];
        wsum_norm += wt[p];
      }
      double sm = 0;
      for (int p = 0; p < P; p++) {
        if (wt[p] <= 0)
          continue;
        float nn = std::sqrt(u[p * 3] * u[p * 3] + u[p * 3 + 1] * u[p * 3 + 1] + u[p * 3 + 2] * u[p * 3 + 2]);
        sm += (double)nn * wt[p];
      }
      med = (float)(sm / std::max(1e-12, wsum_norm));
    }
    return c;
  }

  std::vector<float> scaled_positions(const std::vector<float> &R, const std::vector<float> &t,
                                      const std::vector<float> &w, const std::vector<uint8_t> &reg,
                                      const std::vector<float> &b) const {
    std::vector<float> v((size_t)P * 3), a(P);
    for (int p = 0; p < P; p++) {
      float o[3];
      mat3T_apply(&R[(size_t)pairs[p].y * 9], &t[(size_t)p * 3], o);
      for (int k = 0; k < 3; k++)
        v[p * 3 + k] = o[k] * b[p];
      a[p] = w[p] / (b[p] * b[p]);
    }
    std::vector<float> A((size_t)N * N), g((size_t)N * 3), c((size_t)N * 3);
    DBuf<float> A_d, B_d;
    A_d.ensure(A.size());
    B_d.ensure((size_t)3 * N);
    std::vector<float> B((size_t)3 * N);
    const float delta = 0.1f;
    for (int it = 0; it < 10; it++) {
      std::fill(A.begin(), A.end(), 0.0f);
      std::fill(g.begin(), g.end(), 0.0f);
      for (int p = 0; p < P; p++) {
        int i = pairs[p].x, j = pairs[p].y;
        float ap = a[p];
        A[(size_t)i * N + i] += ap;
        A[(size_t)j * N + j] += ap;
        A[(size_t)i * N + j] -= ap;
        A[(size_t)j * N + i] -= ap;
        for (int k = 0; k < 3; k++) {
          g[i * 3 + k] += ap * v[p * 3 + k];
          g[j * 3 + k] -= ap * v[p * 3 + k];
        }
      }
      double dsum = 0;
      for (int i = 0; i < N; i++)
        dsum += A[(size_t)i * N + i];
      float dm = (float)(dsum / N);
      for (int i = 0; i < N; i++)
        A[(size_t)i * N + i] += 1e-6f * dm + (reg[i] ? 0.0f : 1.0f);
      A_d.upload(A.data(), A.size());
      for (int i = 0; i < N; i++)
        for (int k = 0; k < 3; k++)
          B[(size_t)k * N + i] = g[i * 3 + k];
      B_d.upload(B.data(), B.size());
      bool ok = spd_solve(A_d.p, B_d.p, N, 3);
      B_d.download(B.data(), B.size());
      for (int i = 0; i < N; i++)
        for (int k = 0; k < 3; k++)
          c[i * 3 + k] = ok ? B[(size_t)k * N + i] : 0.0f;
      for (int p = 0; p < P; p++) {
        int i = pairs[p].x, j = pairs[p].y;
        float e[3];
        for (int k = 0; k < 3; k++)
          e[k] = c[i * 3 + k] - c[j * 3 + k] - v[p * 3 + k];
        float en = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) / b[p];
        a[p] = w[p] / (b[p] * b[p]) / std::sqrt(en * en + delta * delta);
      }
    }
    return c;
  }

  // baseline length ratios: see backend.baseline_ratios for the derivation
  void baseline_ratios(const std::vector<float4> &kv, const std::vector<float> &Rr, const std::vector<float> &tr,
                       const std::vector<float> &wt, const std::vector<int2> &m_h, const std::vector<uint8_t> &inl_h,
                       float f0, float k0, const std::vector<float> &x0, std::vector<float> &xout,
                       std::vector<int> &nbout) {
    struct Ob {
      int e;
      int q;
    };
    std::vector<Ob> obs;
    const int per = 64;
    for (int e = 0; e < P; e++) {
      if (wt[e] <= 0)
        continue;
      int c = 0;
      for (int q = 0; q < Mmax; q++) {
        if (!inl_h[(size_t)e * Mmax + q])
          continue;
        c++;
        if (c <= per)
          obs.push_back({e, q});
      }
    }
    struct Kept {
      int e;
      int nodekey;
      float l, b;
    };
    std::vector<Kept> kept;
    kept.reserve(obs.size() * 2);
    for (auto &ob : obs) {
      int e = ob.e;
      int2 mm = m_h[(size_t)e * Mmax + ob.q];
      int i = pairs[e].x, j = pairs[e].y;
      const float4 pa = kv[(size_t)i * K + mm.x];
      const float4 pb = kv[(size_t)j * K + mm.y];
      float ri[3], rj[3], di[3], dj[3];
      ray_host(pa.x - pp_h[i].x, pa.y - pp_h[i].y, f0, k0, C.fisheye, ri);
      ray_host(pb.x - pp_h[j].x, pb.y - pp_h[j].y, f0, k0, C.fisheye, rj);
      mat3_apply(&Rr[(size_t)e * 9], ri, di);
      dj[0] = rj[0];
      dj[1] = rj[1];
      dj[2] = rj[2];
      const float *v = &tr[(size_t)e * 3];
      float g = di[0] * dj[0] + di[1] * dj[1] + di[2] * dj[2];
      float vi = v[0] * di[0] + v[1] * di[1] + v[2] * di[2];
      float vj = v[0] * dj[0] + v[1] * dj[1] + v[2] * dj[2];
      float cx = di[1] * dj[2] - di[2] * dj[1];
      float cy = di[2] * dj[0] - di[0] * dj[2];
      float cz = di[0] * dj[1] - di[1] * dj[0];
      float s2 = std::max(cx * cx + cy * cy + cz * cz, 1e-9f);
      float zj = (vj - g * vi) / s2, zi = (g * vj - vi) / s2;
      if (!(zj > 0 && zi > 0 && s2 > 0.0001f))
        continue;
      float bb = std::min(s2 / (0.1f * 0.1f), 1.0f);
      kept.push_back({e, i * K + mm.x, std::log(zi), bb});
      kept.push_back({e, j * K + mm.y, std::log(zj), bb});
    }
    int Nobs = (int)obs.size();
    int nent = (int)kept.size();
    nbout.assign(P, 0);
    for (auto &ob : obs)
      nbout[ob.e]++;
    if (Nobs == 0) {
      xout = x0;
      return;
    }
    std::vector<int> keys;
    keys.reserve(nent);
    for (auto &k : kept)
      keys.push_back(k.nodekey);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    int nn = (int)keys.size();
    std::vector<int> E(nent), nd(nent);
    std::vector<float> l(nent), b(nent), h(nent), r(nent, 0.0f);
    for (int k = 0; k < nent; k++) {
      E[k] = kept[k].e;
      nd[k] = (int)(std::lower_bound(keys.begin(), keys.end(), kept[k].nodekey) - keys.begin());
      l[k] = kept[k].l;
      b[k] = kept[k].b;
    }
    std::vector<float> x = x0;
    std::vector<float> d(nn), he(P), mu(P), prec(P), res(P), S((size_t)N * N), Li;
    bool has_inv = false;
    auto scatter_add = [](std::vector<float> &dst, const std::vector<int> &idx, const std::vector<float> &val, int n) {
      std::fill(dst.begin(), dst.end(), 0.0f);
      for (size_t i = 0; i < idx.size(); i++)
        dst[idx[i]] += val[i];
    };
    std::vector<float> tmp(nn), S_dev_buf;
    DBuf<float> S_d, Inv_d;
    const float sig = 0.05f, anchor = 1e-6f;
    for (int it = 0; it < 2; it++) {
      if (it == 0) {
        for (int k = 0; k < nent; k++)
          h[k] = b[k];
      } else {
        for (int k = 0; k < nent; k++)
          h[k] = b[k] / std::sqrt(r[k] * r[k] + sig * sig);
      }
      std::fill(d.begin(), d.end(), 0.0f);
      for (int k = 0; k < nent; k++)
        d[nd[k]] += h[k];
      for (int i = 0; i < nn; i++)
        d[i] = std::max(d[i], 1e-12f);
      std::fill(he.begin(), he.end(), 0.0f);
      for (int k = 0; k < nent; k++)
        he[E[k]] += h[k];
      double sumhe = 0;
      for (int p = 0; p < P; p++)
        sumhe += he[p];
      float meanhe = (float)(sumhe / std::max(1, P));
      for (int p = 0; p < P; p++) {
        mu[p] = anchor * (he[p] + meanhe) + 1e-6f;
        prec[p] = he[p] + mu[p];
      }
      // res
      std::fill(tmp.begin(), tmp.end(), 0.0f);
      for (int k = 0; k < nent; k++)
        tmp[nd[k]] += h[k] * (x[E[k]] + l[k]);
      for (int i = 0; i < nn; i++)
        tmp[i] /= d[i];
      std::fill(res.begin(), res.end(), 0.0f);
      for (int k = 0; k < nent; k++)
        res[E[k]] += h[k] * (tmp[nd[k]] - l[k]);
      for (int p = 0; p < P; p++)
        res[p] -= he[p] * x[p] + mu[p] * (x[p] - x0[p]);
      has_inv = false;
      if (it < 2) {
        std::vector<float> q(nent);
        for (int k = 0; k < nent; k++)
          q[k] = h[k] / std::sqrt(d[nd[k]]) / 2.0f;
        std::fill(S.begin(), S.end(), 0.0f);
        for (int p = 0; p < P; p++) {
          int pi = pairs[p].x, pj = pairs[p].y;
          float v4 = prec[p] / 4.0f;
          S[(size_t)pi * N + pi] += v4;
          S[(size_t)pj * N + pj] += v4;
          S[(size_t)pi * N + pj] += v4;
          S[(size_t)pj * N + pi] += v4;
        }
        for (int k = 0; k < nent; k++) {
          int p = E[k];
          int pi = pairs[p].x, pj = pairs[p].y;
          float qq = q[k] * q[k];
          S[(size_t)pi * N + pi] -= qq;
          S[(size_t)pj * N + pj] -= qq;
          S[(size_t)pi * N + pj] -= qq;
          S[(size_t)pj * N + pi] -= qq;
        }
        double sd = 0;
        for (int i = 0; i < N; i++)
          sd += S[(size_t)i * N + i];
        float add = (float)(1e-5 * sd / N + 1e-9);
        for (int i = 0; i < N; i++)
          S[(size_t)i * N + i] += add;
        S_d.upload(S.data(), S.size());
        Inv_d.ensure(S.size());
        if (spd_inverse(S_d.p, Inv_d.p, N)) {
          Li.resize(S.size());
          Inv_d.download(Li.data(), Li.size());
          has_inv = true;
        }
      }
      auto apply_A = [&](const std::vector<float> &y, std::vector<float> &out) {
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        for (int k = 0; k < nent; k++)
          tmp[nd[k]] += h[k] * y[E[k]];
        for (int i = 0; i < nn; i++)
          tmp[i] /= d[i];
        out.assign(P, 0.0f);
        for (int k = 0; k < nent; k++)
          out[E[k]] += h[k] * tmp[nd[k]];
        for (int p = 0; p < P; p++)
          out[p] = prec[p] * y[p] - out[p];
      };
      auto apply_M = [&](const std::vector<float> &y, std::vector<float> &z) {
        z.resize(P);
        for (int p = 0; p < P; p++)
          z[p] = y[p] / prec[p];
        if (has_inv) {
          std::vector<float> s(N, 0.0f), u(N, 0.0f);
          for (int p = 0; p < P; p++) {
            s[pairs[p].x] += y[p];
            s[pairs[p].y] += y[p];
          }
          for (int i = 0; i < N; i++) {
            double acc = 0;
            for (int j = 0; j < N; j++)
              acc += (double)Li[(size_t)i * N + j] * s[j];
            u[i] = (float)(acc / 4.0);
          }
          for (int p = 0; p < P; p++)
            z[p] += u[pairs[p].x] + u[pairs[p].y];
        }
      };
      std::vector<float> z, p_(P), Ap, ytmp;
      apply_M(res, z);
      p_ = z;
      double rz = 0;
      for (int p = 0; p < P; p++)
        rz += (double)res[p] * z[p];
      double stop = 1e-8 * rz + 1e-12;
      for (int cg = 0; cg < 10; cg++) {
        apply_A(p_, Ap);
        double denom = 1e-20;
        for (int p = 0; p < P; p++)
          denom += (double)p_[p] * Ap[p];
        float al = rz > stop ? (float)(rz / std::max(denom, 1e-20)) : 0.0f;
        for (int p = 0; p < P; p++) {
          x[p] += al * p_[p];
          res[p] -= al * Ap[p];
        }
        apply_M(res, z);
        double rn = 0;
        for (int p = 0; p < P; p++)
          rn += (double)res[p] * z[p];
        float coef = rz > stop ? (float)(rn / std::max(rz, 1e-20)) : 0.0f;
        for (int p = 0; p < P; p++)
          p_[p] = z[p] + coef * p_[p];
        rz = rn;
      }
      // r = x[E] + l - D[n], D[n] = sum h (x[E]+l) / d
      std::fill(tmp.begin(), tmp.end(), 0.0f);
      for (int k = 0; k < nent; k++)
        tmp[nd[k]] += h[k] * (x[E[k]] + l[k]);
      for (int i = 0; i < nn; i++)
        tmp[i] /= d[i];
      for (int k = 0; k < nent; k++)
        r[k] = x[E[k]] + l[k] - tmp[nd[k]];
    }
    xout = x;
    for (int p = 0; p < P; p++) {
      if (!std::isfinite(xout[p]))
        xout[p] = x0[p];
      xout[p] = clampf(xout[p], x0[p] - 5.0f, x0[p] + 5.0f);
    }
  }

  // ------------------------------------------------------------ bundle adjustment

  struct BAState {
    DBuf<float> R, c, intr, X;
  };

  void bundle_adjust(Tracks &tr, DBuf<float> &R, DBuf<float> &c, DBuf<float> &intr, int I, DBuf<float> &X, int iters,
                     float scale, bool fix_k, bool fix_f, float tol, float lam, bool fix_R) {
    tr.upload();
    int nt = tr.nt, no = tr.no;
    int n = 6 * N + I * G;
    // dense tracks and Z buffer
    int nd = 0;
    for (int t = 0; t < nt; t++)
      if (tr.len[t] > 10)
        nd++;
    nd = std::min(nd, 6144);
    DBuf<float> S_sys[2], rhs_sys[2], diag_sys[2], W_sys[2], Vi_sys[2];
    size_t nw = (size_t)no * (18 + 3 * I);
    for (int b = 0; b < 2; b++) {
      S_sys[b].ensure((size_t)n * n);
      rhs_sys[b].ensure(n);
      diag_sys[b].ensure(n);
      W_sys[b].ensure(nw);
      Vi_sys[b].ensure((size_t)nt * 9);
    }
    DBuf<float> Z;
    if (nd > 0)
      Z.ensure((size_t)n * 3 * nd);
    DBuf<double> cost;
    cost.ensure(1);
    DBuf<float> Awork, bwork, svec, dx;
    DBuf<int> fix_d;
    Awork.ensure((size_t)n * n);
    bwork.ensure(n);
    svec.ensure(n);
    dx.ensure(n);
    std::vector<int> fix_idx;
    if (fix_R)
      for (int i = 0; i < N; i++) {
        fix_idx.push_back(i * 6 + 0);
        fix_idx.push_back(i * 6 + 1);
        fix_idx.push_back(i * 6 + 2);
      }
    if (fix_f)
      for (int g = 0; g < G; g++)
        fix_idx.push_back(6 * N + I * g);
    if (fix_k)
      for (int g = 0; g < G; g++)
        fix_idx.push_back(6 * N + I * g + 1);
    if (!fix_idx.empty())
      fix_d.upload(fix_idx.data(), fix_idx.size());

    BAState st[2];
    st[0].R = std::move(R);
    st[0].c = std::move(c);
    st[0].intr = std::move(intr);
    st[0].X = std::move(X);
    st[1].R.ensure((size_t)N * 9);
    st[1].c.ensure((size_t)N * 3);
    st[1].intr.ensure((size_t)G * I);
    st[1].X.ensure((size_t)nt * 3);

    int cur = 0, st_idx = 0, acc_idx = 0;
    bool has_acc = false;
    double best = 0.0;
    const int restore_I = I;
    (void)restore_I;
    for (int it = 0; it <= iters; it++) {
      int sb = 1 - cur;
      BAState &sst = st[st_idx];
      fs_ba_build(tr.d_ptr.p, tr.d_img.p, tr.d_xy.p, sst.R.p, sst.c.p, sst.intr.p, ci_d.p, pp_d.p, sst.X.p, nt, N,
                  n, lam, scale, S_sys[sb].p, rhs_sys[sb].p, diag_sys[sb].p, W_sys[sb].p, Vi_sys[sb].p,
                  cost.p, nd > 0 ? Z.p : nullptr, nd);
      if (nd > 0)
        matmul_f32_abt(Z.p, Z.p, S_sys[sb].p, n, n, 3 * nd, -1.0f, 1.0f);
      double e = 0;
      cost.download(&e, 1);
      gpu_sync();
      int use_sys = cur;
      if (!has_acc || e < best) {
        bool done = has_acc && (best - e) < (double)tol * best;
        best = e;
        acc_idx = st_idx;
        has_acc = true;
        cur = 1 - cur;
        lam = std::max(lam / 5.0f, 1e-8f);
        use_sys = cur;
        if (done)
          break;
      } else {
        lam = std::min(lam * 10.0f, 1e3f);
        use_sys = cur;
      }
      if (it == iters)
        break;
      if (!fix_idx.empty())
        ba_fix_system(S_sys[use_sys].p, rhs_sys[use_sys].p, diag_sys[use_sys].p, fix_d.p, (int)fix_idx.size(), n);
      ba_scale_system(S_sys[use_sys].p, rhs_sys[use_sys].p, diag_sys[use_sys].p, n, lam, Awork.p, bwork.p, svec.p);
      bool ok = spd_solve(Awork.p, bwork.p, n, 1);
      if (!ok)
        continue;
      ba_unscale(bwork.p, svec.p, dx.p, n);
      int nxt = 1 - acc_idx;
      fs_ba_update(tr.d_ptr.p, tr.d_img.p, ci_d.p, nt, N, G, dx.p, W_sys[use_sys].p, Vi_sys[use_sys].p,
                   st[acc_idx].R.p, st[acc_idx].c.p, st[acc_idx].intr.p, st[acc_idx].X.p, st[nxt].R.p,
                   st[nxt].c.p, st[nxt].intr.p, st[nxt].X.p);
      gpu_sync();
      st_idx = nxt;
    }
    R = std::move(st[acc_idx].R);
    c = std::move(st[acc_idx].c);
    intr = std::move(st[acc_idx].intr);
    X = std::move(st[acc_idx].X);
  }

  void triangulate(Tracks &tr, DBuf<float> &R, DBuf<float> &c, DBuf<float> &intr, DBuf<float> &X, float scale,
                   int iters = 6, bool init = true) {
    tr.upload();
    X.zero((size_t)tr.nt * 3);
    fs_triangulate(tr.d_ptr.p, tr.d_img.p, tr.d_xy.p, R.p, c.p, intr.p, ci_d.p, pp_d.p, tr.nt, scale, iters,
                   init ? 1 : 0, X.p);
  }

  // returns keep bytes (per obs) and cosang per track
  void stats(Tracks &tr, DBuf<float> &R, DBuf<float> &c, DBuf<float> &intr, DBuf<float> &X, float thr,
             std::vector<uint8_t> &keep, std::vector<float> &cosang) {
    tr.upload();
    DBuf<uint8_t> k_d;
    DBuf<int> ln_d;
    DBuf<float> ca_d, err_d;
    k_d.ensure(tr.no);
    ln_d.ensure(tr.nt);
    ca_d.ensure(tr.nt);
    err_d.ensure(tr.nt);
    fs_stats(tr.d_ptr.p, tr.d_img.p, tr.d_xy.p, R.p, c.p, intr.p, ci_d.p, pp_d.p, X.p, tr.nt, thr, k_d.p, ln_d.p,
             ca_d.p, err_d.p);
    gpu_sync();
    keep.resize(tr.no);
    cosang.resize(tr.nt);
    k_d.download(keep.data(), tr.no);
    ca_d.download(cosang.data(), tr.nt);
  }

  // ------------------------------------------------------------ the geometry stage

  struct GeomOut {
    std::vector<float> R, c, intr, X, pp;
    std::vector<int> ci;
    std::vector<uint8_t> reg;
    Tracks tracks;
    int pairs = 0, used = 0, t3 = 0, sub_nt = 0, sub_no = 0;
    float f0 = 0, k0 = 0;
    float cohesion = 1.0f;
    int full_nt = 0, full_no = 0;
  };

  GeomOut geometry(float f0, float k0, const float4 *kp_view_d, const std::vector<float4> *kp_view_h, int again) {
    GeomOut out;
    out.f0 = f0;
    out.k0 = k0;
    Timer T;
    std::vector<float> foc_h(N, f0);
    DBuf<float> foc_d;
    foc_d.upload(foc_h.data(), N);
    TvOut tv;
    call_two_view(kp_view_d, K, foc_d.p, pp_d.p, pairs_d.p, m_d.p, nm_d.p, P, Mmax, C.thr, C.hyps, true, nullptr, 1.0f,
                  nullptr, C.fisheye ? 1 : 0, k0, tv);
    gpu_sync();
    T.lap(3);
    std::vector<float> Rr_h((size_t)P * 9), tr_h((size_t)P * 3), ang_h(P), sc_h(P);
    std::vector<int> ni_h(P);
    tv.R.download(Rr_h.data(), Rr_h.size());
    tv.t.download(tr_h.data(), tr_h.size());
    tv.ang.download(ang_h.data(), ang_h.size());
    tv.sc.download(sc_h.data(), sc_h.size());
    tv.n.download(ni_h.data(), ni_h.size());
    auto good = [&](int p) { return ni_h[p] >= C.min_inl && ni_h[p] > 0.25f * nm[p]; };
    std::vector<uint8_t> goodp(P, 0);
    for (int p = 0; p < P; p++)
      goodp[p] = good(p) ? 1 : 0;
    // cohesion / loose-graph check
    out.cohesion = C.loose > 0 ? cohesion(goodp) : 1.0f;
    if (C.loose > 0 && out.cohesion < C.loose)
      log.push_back("warning: verified-pair graph is loose; weak-link growth / conflict sampling are not ported to the C++ core, continuing with the selected pairs");
    // weights and rotation averaging
    std::vector<float> w(P, 0.0f), wr(P, 0.0f);
    for (int p = 0; p < P; p++) {
      bool okp = ni_h[p] >= C.min_inl && (float)ni_h[p] / std::max(1, nm[p]) > 0.25f;
      w[p] = okp ? std::min(ni_h[p], 300) / 300.0f : 0.0f;
      wr[p] = okp ? std::min(ni_h[p], 1000) / 1000.0f : 0.0f;
    }
    std::vector<float> Rh((size_t)N * 9);
    std::vector<uint8_t> reg(N, 0);
    std::vector<float> err(P, 1e3f);
    std::vector<int> pairs_i((size_t)P * 2);
    for (int p = 0; p < P; p++) {
      pairs_i[p * 2] = pairs[p].x;
      pairs_i[p * 2 + 1] = pairs[p].y;
    }
    int nreg = fs_rotavg(N, P, pairs_i.data(), Rr_h.data(), wr.data(), Rh.data(), reg.data(), err.data(), 5.0f, 8, 20);
    for (int p = 0; p < P; p++)
      if (err[p] > 5.0f) {
        w[p] = 0;
        wr[p] = 0;
      }
    nreg = fs_rotavg(N, P, pairs_i.data(), Rr_h.data(), wr.data(), Rh.data(), reg.data(), err.data(), 5.0f, 8, 20);
    std::vector<uint8_t> use(P, 0);
    for (int p = 0; p < P; p++)
      use[p] = (w[p] > 0 && err[p] < 5.0f) ? 1 : 0;
    out.used = 0;
    for (int p = 0; p < P; p++)
      out.used += use[p];
    T.lap(4);
    DBuf<float> R_d, c_d, intr_d;
    R_d.upload(Rh.data(), Rh.size());
    std::vector<float> intr_h((size_t)G * 2);
    for (int g = 0; g < G; g++) {
      intr_h[g * 2] = f0;
      intr_h[g * 2 + 1] = k0;
    }
    intr_d.upload(intr_h.data(), intr_h.size());
    // tracks
    DBuf<int> L_d;
    L_d.ensure((size_t)N * K);
    DBuf<uint8_t> use_d;
    use_d.upload(use.data(), P);
    fs_tracks(L_d.p, (int)((size_t)N * K), pairs_d.p, m_d.p, tv.inl.p, nm_d.p, use_d.p, K, Mmax, P);
    gpu_sync();
    std::vector<int> L_h((size_t)N * K);
    L_d.download(L_h.data(), L_h.size());
    Tracks allt = build_tracks_from_L(L_h, kp_h, N, K);
    std::vector<uint8_t> k3(allt.nt, 0);
    for (int t = 0; t < allt.nt; t++)
      k3[t] = allt.len[t] >= 3 ? 1 : 0;
    Tracks t3 = subset_tracks(allt, k3);
    out.t3 = t3.nt;
    if (t3.nt == 0)
      throw std::runtime_error("no tracks of length >= 3");
    auto subkeep = pick_subset(t3, N, C.gp_q);
    Tracks sub = subset_tracks(t3, subkeep);
    out.sub_nt = sub.nt;
    out.sub_no = sub.no;
    T.lap(5);
    // camera centres (LUD positions + baseline ratios)
    std::vector<float> wt(P, 0.0f);
    for (int p = 0; p < P; p++)
      wt[p] = w[p] * use[p] * clampf(ang_h[p] / 0.05f, 0.02f, 1.0f);
    auto normalize_c = [&](std::vector<float> &c) {
      std::vector<float> mu(3, 0.0f);
      for (int k = 0; k < 3; k++) {
        std::vector<float> col;
        for (int i = 0; i < N; i++)
          if (reg[i])
            col.push_back(c[i * 3 + k]);
        mu[k] = median_lower(col);
      }
      std::vector<float> dist;
      for (int i = 0; i < N; i++)
        if (reg[i]) {
          float dx = c[i * 3] - mu[0], dy = c[i * 3 + 1] - mu[1], dz = c[i * 3 + 2] - mu[2];
          dist.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
        }
      float s = median_lower(dist);
      if (!(s > 0))
        s = 1.0f;
      for (int i = 0; i < N; i++)
        for (int k = 0; k < 3; k++)
          c[i * 3 + k] = (c[i * 3 + k] - mu[k]) / s;
    };
    if (!C.lud)
      log.push_back("warning: lud=false (global positioning) is not ported; the C++ core uses the LUD positions");
    std::vector<float> c_h = lud_positions(Rh, tr_h, wt, reg);
    if (C.ratio) {
      std::vector<float> x0(P);
      for (int p = 0; p < P; p++) {
        int i = pairs[p].x, j = pairs[p].y;
        float ux = c_h[i * 3] - c_h[j * 3], uy = c_h[i * 3 + 1] - c_h[j * 3 + 1],
              uz = c_h[i * 3 + 2] - c_h[j * 3 + 2];
        float nn = std::sqrt(ux * ux + uy * uy + uz * uz);
        x0[p] = std::log(std::max(nn, 1e-6f));
      }
      std::vector<int2> m_h((size_t)P * Mmax);
      m_d.download(m_h.data(), m_h.size());
      std::vector<uint8_t> inl_h((size_t)P * Mmax);
      tv.inl.download(inl_h.data(), inl_h.size());
      std::vector<float> x;
      std::vector<int> nb;
      baseline_ratios(*kp_view_h, Rr_h, tr_h, wt, m_h, inl_h, f0, k0, x0, x, nb);
      std::vector<float> b(P);
      for (int p = 0; p < P; p++)
        b[p] = std::exp(x[p]);
      std::vector<float> wt2 = wt;
      for (int p = 0; p < P; p++)
        wt2[p] *= (nb[p] >= 10 ? 1.0f : 1e-3f);
      c_h = scaled_positions(Rh, tr_h, wt2, reg, b);
    }
    normalize_c(c_h);
    c_d.upload(c_h.data(), c_h.size());
    T.lap(6);
    DBuf<int2> dummy;
    (void)dummy;
    // coarse bundle adjustment on the positioning subset
    int fixk = !C.opt_k;
    bool asp = C.aspect && fixk && !C.fisheye;
    int bamode = (C.fisheye ? 4 : 0) | (asp ? 1 : 0);
    fs_ba_mode(bamode);
    DBuf<float> X_d;
    triangulate(sub, R_d, c_d, intr_d, X_d, C.scales[0]);
    for (int i = 0; i < 3; i++) {
      bundle_adjust(sub, R_d, c_d, intr_d, 2, X_d, C.it0, C.scales[i], fixk, false, C.tol0, 1e-4f, i < C.fixr);
    }
    T.lap(7);
    std::vector<float> intr_now((size_t)G * 2);
    intr_d.download(intr_now.data(), intr_now.size());
    float f1 = 0, k1 = 0;
    {
      std::vector<float> fi(N), ki;
      for (int i = 0; i < N; i++)
        fi[i] = intr_now[ci_h[i] * 2];
      f1 = median_lower(fi);
      if (C.opt_k) {
        ki.resize(N);
        for (int i = 0; i < N; i++)
          ki[i] = intr_now[ci_h[i] * 2 + 1];
        k1 = median_lower(ki);
      }
    }
    if (again > 0 && C.focal <= 0 && f1 / f0 > 0.3f && f1 / f0 < 3.0f && std::fabs(f1 / f0 - 1.0f) > C.shift) {
      fs_ba_mode(0);
      if (C.fisheye)
        return geometry(f1, C.opt_k ? k1 : 0.0f, kp_view_d, kp_view_h, again - 1);
      float h = 0; // h = half the longer side, same as run()
      {
        int mxs = 0;
        for (int i = 0; i < N; i++)
          mxs = std::max(mxs, std::max(size[i].w, size[i].h));
        h = mxs * 0.5f;
      }
      if (C.opt_k) {
        DBuf<float4> kpu;
        kpu.ensure((size_t)N * K);
        undistort_kp(kp_d.p, kpu.p, pp_d.p, N, K, k1 * (h / f1) * (h / f1), h);
        std::vector<float4> kpu_h((size_t)N * K);
        kpu.download(kpu_h.data(), kpu_h.size());
        return geometry(f1, k1, kpu.p, &kpu_h, again - 1);
      }
      return geometry(f1, k1, kp_d.p, &kp_h, again - 1);
    }
    // refine on all tracks
    DBuf<float> Xt;
    triangulate(t3, R_d, c_d, intr_d, Xt, 4.0f);
    std::vector<uint8_t> keep;
    std::vector<float> cosang;
    stats(t3, R_d, c_d, intr_d, Xt, 8.0f, keep, cosang);
    std::vector<uint8_t> kt(t3.nt, 0);
    float cthr = std::cos(1.0f * 3.14159265358979323846f / 180.0f);
    for (int t = 0; t < t3.nt; t++)
      kt[t] = cosang[t] < cthr ? 1 : 0;
    std::vector<float> Xhost((size_t)t3.nt * 3);
    Xt.download(Xhost.data(), Xhost.size());
    std::vector<float> Xf;
    Tracks full = filter_tracks(t3, keep, &kt, 3, &Xhost, &Xf);
    X_d.zero((size_t)full.nt * 3);
    X_d.upload(Xf.data(), Xf.size());
    bundle_adjust(full, R_d, c_d, intr_d, 2, X_d, 8, C.ba_scale, fixk && !asp, false, C.tol1, C.lam, false);
    T.lap(8);
    // stats + filter + final BA
    stats(full, R_d, c_d, intr_d, X_d, 4.0f, keep, cosang);
    kt.assign(full.nt, 0);
    for (int t = 0; t < full.nt; t++)
      kt[t] = cosang[t] < cthr ? 1 : 0;
    std::vector<float> Xhost2((size_t)full.nt * 3);
    X_d.download(Xhost2.data(), Xhost2.size());
    std::vector<float> Xf2;
    Tracks finalt = filter_tracks(full, keep, &kt, 3, &Xhost2, &Xf2);
    out.full_nt = finalt.nt;
    out.full_no = finalt.no;
    X_d.zero((size_t)finalt.nt * 3);
    X_d.upload(Xf2.data(), Xf2.size());
    bundle_adjust(finalt, R_d, c_d, intr_d, 2, X_d, C.itf, 1.0f, fixk && !asp, false, C.tolf, C.lam, false);
    T.lap(9);
    std::vector<int> nobs(N, 0);
    for (int o = 0; o < finalt.no; o++)
      nobs[finalt.img[o]]++;
    for (int i = 0; i < N; i++)
      if (nobs[i] < 15)
        reg[i] = 0;
    fs_ba_mode(0);
    // outputs
    out.R.resize((size_t)N * 9);
    out.c.resize((size_t)N * 3);
    out.intr.resize((size_t)G * 2);
    out.X.resize((size_t)finalt.nt * 3);
    R_d.download(out.R.data(), out.R.size());
    c_d.download(out.c.data(), out.c.size());
    intr_d.download(out.intr.data(), out.intr.size());
    X_d.download(out.X.data(), out.X.size());
    for (float &z : out.c)
      z *= C.world;
    for (float &z : out.X)
      z *= C.world;
    out.pp.resize((size_t)N * 2);
    for (int i = 0; i < N; i++) {
      out.pp[i * 2] = pp_h[i].x;
      out.pp[i * 2 + 1] = pp_h[i].y;
    }
    out.ci = ci_h;
    out.reg = reg;
    out.tracks = std::move(finalt);
    out.pairs = P;
    T.lap(10);
    tim[11] += T.t[3] + T.t[4] + T.t[5] + T.t[6] + T.t[7] + T.t[8] + T.t[9] + T.t[10];
    return out;
  }

  Result run_pipeline() {
    Timer T;
    Result res;
    res.N = N;
    res.size = size;
    res.names = im.names;
    res.fisheye = C.fisheye;
    int mx = 0;
    for (int i = 0; i < N; i++)
      mx = std::max(mx, std::max(size[i].w, size[i].h));
    float h_long = 0.5f * mx;
    extract();
    vote_select();
    match_pairs();
    float f0, k0 = 0.0f;
    DBuf<float4> kpu_keep;
    std::vector<float4> kpu_h;
    const float4 *kp_view = kp_d.p;
    const std::vector<float4> *kp_view_h = &kp_h;
    if (C.opt_k && !C.fisheye && C.focal <= 0) {
      auto fk = estimate_lens(C, 2.0f * h_long);
      f0 = fk.first;
      float kn = fk.second;
      k0 = kn * (f0 / h_long) * (f0 / h_long);
      kpu_keep.ensure((size_t)N * K);
      undistort_kp(kp_d.p, kpu_keep.p, pp_d.p, N, K, kn, h_long);
      kpu_h.resize((size_t)N * K);
      kpu_keep.download(kpu_h.data(), kpu_h.size());
      kp_view = kpu_keep.p;
      kp_view_h = &kpu_h;
    } else {
      f0 = C.focal > 0 ? C.focal : estimate_focal(C, 2.0f * h_long, C.fisheye);
    }
    GeomOut g = geometry(f0, k0, kp_view, kp_view_h, C.again);
    fs_ba_mode(0);
    // fill result
    res.G = G;
    res.intr = g.intr;
    res.fxy.resize((size_t)G * 2);
    for (int gg = 0; gg < G; gg++) {
      res.fxy[gg * 2] = res.intr[gg * 2];
      res.fxy[gg * 2 + 1] = res.intr[gg * 2];
    }
    if (C.aspect && !C.fisheye && !C.opt_k) {
      for (int gg = 0; gg < G; gg++) {
        res.fxy[gg * 2 + 1] *= 1.0f + res.intr[gg * 2 + 1];
        res.intr[gg * 2 + 1] = 0.0f;
      }
    }
    res.R = g.R;
    res.c = g.c;
    res.X = g.X;
    res.pp = g.pp;
    res.ci = g.ci;
    res.reg = g.reg;
    res.pairs = g.pairs;
    res.used = g.used;
    res.t3 = g.t3;
    res.sub_nt = g.sub_nt;
    res.sub_no = g.sub_no;
    res.full_nt = g.full_nt;
    res.full_no = g.full_no;
    res.f0 = g.f0;
    res.k0 = g.k0;
    res.nt = g.tracks.nt;
    res.no = g.tracks.no;
    res.tr_ptr = g.tracks.ptr;
    res.tr_len = g.tracks.len;
    res.tr_img = g.tracks.img;
    res.tr_xy.resize((size_t)g.tracks.xy.size() * 2);
    for (size_t i = 0; i < g.tracks.xy.size(); i++) {
      res.tr_xy[i * 2] = g.tracks.xy[i].x;
      res.tr_xy[i * 2 + 1] = g.tracks.xy[i].y;
    }
    int nreg = 0;
    for (auto b : res.reg)
      nreg += b;
    res.registered = nreg;
    res.seconds = Timer::now() - T.t0;
    for (auto &s : log)
      res.log.push_back(s);
    {
      char buf[256];
      snprintf(buf, sizeof(buf), "pairs=%d used=%d registered=%d/%d tracks=%d", res.pairs, res.used, nreg, N,
               res.nt);
      res.log.push_back(buf);
    }
    return res;
  }
  int registered = 0;
};

Result run(const Images &images, const Config &cfg) {
  if (images.count() < 2)
    throw std::runtime_error("need at least 2 images");
  Solver s(images, cfg);
  return s.run_pipeline();
}

}  // namespace fsfm
