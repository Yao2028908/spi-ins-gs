// structure.cpp — CPU port of upstream InstantGS structure tensor (see structure.h).
#include "structure.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "raster.h"   // g_igs_threads (shared CPU thread budget)

namespace {
int st_threads() {
    const int nt = g_igs_threads;
    if (nt > 0) return nt;
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? (int)hw : 1;
}

// Persistent team so a parallel region does not spawn (up to 200+) threads every time:
// the structure tensor runs ~20 regions per image and 161 images per scene.
class TeamPool {
public:
    static TeamPool& instance() {
        static TeamPool* p = new TeamPool();   // leaked on purpose: workers die with the process
        return *p;
    }
    void run(int n, const std::function<void(int)>& fn) {
        const int want = std::min(st_threads(), std::max(1, n));
        if (want <= 1) {
            for (int i = 0; i < n; i++) fn(i);
            return;
        }
        std::unique_lock<std::mutex> lk(_mu);
        while ((int)_threads.size() < want - 1) {
            const int t = (int)_threads.size() + 1;
            const uint64_t seen = _gen;
            _threads.emplace_back([this, t, seen] { worker(t, seen); });
        }
        _fn = &fn; _n = n; _nt = want; _pending = (int)_threads.size(); _gen++;
        _cv.notify_all();
        lk.unlock();
        slice(0, n, want, fn);
        lk.lock();
        _done_cv.wait(lk, [this] { return _pending == 0; });
        _fn = nullptr;
    }

private:
    static void slice(int t, int n, int nt, const std::function<void(int)>& fn) {
        for (int i = t; i < n; i += nt) fn(i);
    }
    void worker(int t, uint64_t seen) {
        std::unique_lock<std::mutex> lk(_mu);
        for (;;) {
            _cv.wait(lk, [&] { return _gen != seen; });
            seen = _gen;
            const std::function<void(int)>* fn = _fn;
            const int n = _n, nt = _nt;
            lk.unlock();
            if (fn && t < nt) slice(t, n, nt, *fn);
            lk.lock();
            if (--_pending == 0) _done_cv.notify_one();
        }
    }
    std::mutex _mu;
    std::condition_variable _cv, _done_cv;
    std::vector<std::thread> _threads;   // worker t (1..) takes slice t
    const std::function<void(int)>* _fn = nullptr;
    int _n = 0, _nt = 0, _pending = 0;
    uint64_t _gen = 0;
};
}  // namespace

// Strided split of [0, n) on the CPU thread budget; fn(i) writes only index i.
void parallel_for_strided(int n, const std::function<void(int)>& fn) { TeamPool::instance().run(n, fn); }

namespace {

constexpr double kSupportSigma = 4.0;
constexpr double kScales[4] = {1.0, 1.5, 2.25, 3.375};
constexpr int kBaseRadius = 4;

int64_t blur_kernel_size(int64_t h, int64_t w, double sigma) {
    const int64_t a = (int64_t)(2.0 * kSupportSigma * sigma + 1.0) | (int64_t)1;
    return std::min({a, (h - 1) * 2 - 1, (w - 1) * 2 - 1});
}

std::vector<float> gaussian_weights(int kernel_size, double sigma) {
    const int radius = kernel_size / 2;
    std::vector<double> w((size_t)kernel_size);
    double sum = 0.0;
    for (int k = -radius; k <= radius; k++) {
        w[(size_t)(k + radius)] = std::exp(-(double)(k * k) / (2.0 * sigma * sigma));
        sum += w[(size_t)(k + radius)];
    }
    std::vector<float> out((size_t)kernel_size);
    for (int i = 0; i < kernel_size; i++) out[(size_t)i] = (float)((double)w[(size_t)i] / sum);
    // Python: host_weights[k] = (float)(v/sum) — float32 rounding happens once; mimic float() cast above.
    return out;
}

inline int reflect_index(int x, int size) {
    if (size <= 1) return 0;
    while (x < 0 || x >= size) {
        if (x < 0) x = -x;
        if (x >= size) x = 2 * size - 2 - x;
    }
    return x;
}

// out[c][y][x] = sum_{a,b} w[a] w[b] in[c][reflect(y+a)][reflect(x+b)]  (separable, reflect padded)
void blur_reflect(const float* in, int C, int H, int W, const std::vector<float>& w, float* out) {
    const int r = (int)w.size() / 2;
    std::vector<float> tmp((size_t)C * H * W);
    parallel_for_strided(C * H, [&](int idx) {
        const int c = idx / H, y = idx % H;
        for (int x = 0; x < W; x++) {
            float acc = 0.f;
            for (int b = -r; b <= r; b++) acc += w[(size_t)(b + r)] * in[((size_t)c * H + y) * W + reflect_index(x + b, W)];
            tmp[((size_t)c * H + y) * W + x] = acc;
        }
    });
    parallel_for_strided(C * H, [&](int idx) {
        const int c = idx / H, y = idx % H;
        for (int x = 0; x < W; x++) {
            float acc = 0.f;
            for (int a = -r; a <= r; a++) acc += w[(size_t)(a + r)] * tmp[((size_t)c * H + reflect_index(y + a, H)) * W + x];
            out[((size_t)c * H + y) * W + x] = acc;
        }
    });
}

struct Taps {
    int y0, y1, x0, x1;
    float ly0, ly1, lx0, lx1;
};

inline float source_index(float scale, int dst) {
    const float src = scale * ((float)dst + 0.5f) - 0.5f;
    return src < 0.f ? 0.f : src;
}

// upstream bilinearTaps(): clamped (not reflected) taps, used by every down/up sampling path.
Taps bilinear_taps(float hs, float ws, int y, int x, int h, int w) {
    Taps t;
    const float sy = source_index(hs, y), sx = source_index(ws, x);
    t.y0 = std::min((int)std::floor(sy), h - 1);
    t.x0 = std::min((int)std::floor(sx), w - 1);
    t.y1 = std::min(t.y0 + 1, h - 1);
    t.x1 = std::min(t.x0 + 1, w - 1);
    t.ly1 = std::min(std::max(sy - (float)t.y0, 0.f), 1.f);
    t.lx1 = std::min(std::max(sx - (float)t.x0, 0.f), 1.f);
    t.ly0 = 1.f - t.ly1;
    t.lx0 = 1.f - t.lx1;
    return t;
}

inline float bilinear_plane(const float* p, int w, const Taps& t) {
    const float v0 = t.lx0 * p[t.y0 * w + t.x0] + t.lx1 * p[t.y0 * w + t.x1];
    const float v1 = t.lx0 * p[t.y1 * w + t.x0] + t.lx1 * p[t.y1 * w + t.x1];
    return t.ly0 * v0 + t.ly1 * v1;
}

// upstream downsampleBlurCUDA: bilinear resample to (out_h,out_w) then reflect-padded separable blur.
// `norm_div` > 0 divides every sample first (upstream NORMALIZED path divides by max_trace).
void downsample_blur(const float* in, int C, int H, int W, int out_h, int out_w, const std::vector<float>& w,
                     float norm_div, float* out) {
    const float inv = norm_div > 0.f ? 1.f / norm_div : 1.f;
    std::vector<float> tmp((size_t)C * out_h * out_w);
    const float hs = (float)H / (float)out_h, ws = (float)W / (float)out_w;
    parallel_for_strided(C * out_h, [&](int idx) {
        const int c = idx / out_h, oy = idx % out_h;
        for (int ox = 0; ox < out_w; ox++) {
            const Taps t = bilinear_taps(hs, ws, oy, ox, H, W);
            tmp[((size_t)c * out_h + oy) * out_w + ox] = bilinear_plane(in + (size_t)c * H * W, W, t) * inv;
        }
    });
    blur_reflect(tmp.data(), C, out_h, out_w, w, out);
}

// upstream bandDownsampleBlurCUDA: band response (current vs next) at input res, bilinear down to
// (out_h,out_w), reflect-padded band blur.  next is either same-size (handled by the caller passing
// a same-size `next`) or an upsampled low-res image (`next_low` with next_lh/nw).
void band_low_map(const float* current, int H, int W, const float* next, const float* next_low, int n_lh,
                  int n_lw, int out_h, int out_w, const std::vector<float>& w, float* out) {
    std::vector<float> resp((size_t)H * W);
    const float nhs = next_low ? (float)n_lh / (float)H : 0.f;
    const float nws = next_low ? (float)n_lw / (float)W : 0.f;
    parallel_for_strided(H, [&](int y) {
        for (int x = 0; x < W; x++) {
            float sum_sq = 0.f;
            Taps nt;
            if (next_low) nt = bilinear_taps(nhs, nws, y, x, n_lh, n_lw);
            for (int c = 0; c < 3; c++) {
                const float cur = current[((size_t)c * H + y) * W + x];
                const float nv = next_low ? bilinear_plane(next_low + (size_t)c * n_lh * n_lw, n_lw, nt)
                                          : next[((size_t)c * H + y) * W + x];
                const float d = cur - nv;
                sum_sq += d * d;
            }
            resp[(size_t)y * W + x] = std::sqrt(sum_sq);
        }
    });
    std::vector<float> tmp((size_t)out_h * out_w);
    const float hs = (float)H / (float)out_h, ws = (float)W / (float)out_w;
    parallel_for_strided(out_h, [&](int oy) {
        for (int ox = 0; ox < out_w; ox++)
            tmp[(size_t)oy * out_w + ox] = bilinear_plane(resp.data(), W, bilinear_taps(hs, ws, oy, ox, H, W));
    });
    blur_reflect(tmp.data(), 1, out_h, out_w, w, out);
}

struct Weighted {
    double xx = 0, xy = 0, yy = 0, weight = 0;
};
inline Weighted weighted_tensor(float xx, float xy, float yy, float band, float wl_sq_inv) {
    const double trace = (double)xx + (double)yy + 1e-6;
    const double weight = (double)band * (double)band * (double)band;
    const double scale = weight * (double)wl_sq_inv / trace;
    Weighted r;
    r.xx = xx * scale; r.xy = xy * scale; r.yy = yy * scale; r.weight = weight;
    return r;
}

// upstream computeStructureTensorCUDA: smooth -> zero-padded sobel products -> blur (no reflection on
// the outer blur: products are evaluated on the full extended grid p in [-r, H+r) with the sobel stencil
// clamped to the image bounds, exactly like the tiled kernel's prod halo).
void base_structure_tensor(const float* img, int H, int W, const std::vector<float>& wbase,
                           std::vector<float>& tensor, std::vector<float>& smooth, float& max_trace) {
    const int r = (int)wbase.size() / 2;
    smooth.assign((size_t)3 * H * W, 0.f);
    blur_reflect(img, 3, H, W, wbase, smooth.data());

    // extended products grid: (H + 2r) x (W + 2r), index (p + r, q + r) for p in [-r, H+r)
    const int eh = H + 2 * r, ew = W + 2 * r;
    std::vector<float> prod((size_t)3 * eh * ew, 0.f);
    parallel_for_strided(eh, [&](int ey) {
        const int p = ey - r;
        for (int ex = 0; ex < ew; ex++) {
            const int q = ex - r;
            double sxx = 0, sxy = 0, syy = 0;
            for (int c = 0; c < 3; c++) {
                double ix = 0, iy = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    const int yy = p + dy;
                    if (yy < 0 || yy >= H) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        const int xx = q + dx;
                        if (xx < 0 || xx >= W) continue;
                        const double v = smooth[((size_t)c * H + yy) * W + xx];
                        const double wx = (double)dx * ((dy == 0) ? 2.0 : 1.0);
                        const double wy = (double)dy * ((dx == 0) ? 2.0 : 1.0);
                        ix += wx * v; iy += wy * v;
                    }
                }
                sxx += (float)(ix * ix); sxy += (float)(ix * iy); syy += (float)(iy * iy);
            }
            const size_t idx = (size_t)ey * ew + ex;
            prod[0 * (size_t)eh * ew + idx] = (float)sxx;
            prod[1 * (size_t)eh * ew + idx] = (float)sxy;
            prod[2 * (size_t)eh * ew + idx] = (float)syy;
        }
    });
    tensor.assign((size_t)3 * H * W, 0.f);
    std::vector<float> row_max((size_t)H, 0.f);
    parallel_for_strided(H, [&](int y) {
        float mt = 0.f;
        for (int x = 0; x < W; x++) {
            for (int c = 0; c < 3; c++) {
                float acc = 0.f;
                for (int a = -r; a <= r; a++)
                    for (int b = -r; b <= r; b++)
                        acc += wbase[(size_t)(a + r)] * wbase[(size_t)(b + r)] *
                               prod[(size_t)c * eh * ew + (size_t)(y + a + r) * ew + (size_t)(x + b + r)];
                tensor[((size_t)c * H + y) * W + x] = acc;
            }
            const float tr = tensor[(size_t)0 * H * W + (size_t)y * W + x] + tensor[(size_t)2 * H * W + (size_t)y * W + x];
            if (tr > mt) mt = tr;
        }
        row_max[(size_t)y] = mt;
    });
    float mt = 0.f;
    for (float v : row_max) mt = std::max(mt, v);
    max_trace = std::max(mt, 0.f) + 1e-6f;
}

}  // namespace

float pixel_gradient_scale(int pixels) {
    int shift = -8;
    for (int p = pixels; p > 1; p >>= 1) ++shift;
    return (float)(1 << (shift > 0 ? shift : 0));
}

float st_sample_frequency(const StructureTensorMap& m, float px, float py) {
    const float fx0 = std::floor(px), fy0 = std::floor(py);
    const int x0 = (int)fx0, y0 = (int)fy0;
    const float wx1 = px - fx0, wy1 = py - fy0;
    float f = 0.f;
    for (int dy = 0; dy <= 1; dy++) {
        const int yy = y0 + dy;
        if (yy < 0 || yy >= m.H) continue;
        const float wy = dy ? wy1 : 1.f - wy1;
        for (int dx = 0; dx <= 1; dx++) {
            const int xx = x0 + dx;
            if (xx < 0 || xx >= m.W) continue;
            f += wy * (dx ? wx1 : 1.f - wx1) * m.f[(size_t)yy * m.W + xx];
        }
    }
    return f + 1e-5f;
}

bool compute_structure_tensor(const float* img, int H, int W, StructureTensorMap& out, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    out = StructureTensorMap();
    if (H < 8 || W < 8) return fail("structure tensor image must be at least 8x8 px, got " + std::to_string(H) + "x" + std::to_string(W));
    if ((double)H * (double)W > 2.0e9 / 3.0) return fail("structure tensor image too large");

    // caller gives interleaved RGB (HWC, like every image in this code base); upstream kernels are planar.
    std::vector<float> planar((size_t)3 * H * W);
    parallel_for_strided(H, [&](int y) {
        for (int x = 0; x < W; x++)
            for (int c = 0; c < 3; c++) planar[((size_t)c * H + y) * W + x] = img[((size_t)y * W + x) * 3 + c];
    });
    const float* pimg = planar.data();

    // ---- base level ----
    const std::vector<float> wbase = gaussian_weights(2 * kBaseRadius + 1, 1.0);
    std::vector<float> base_t, smooth;
    float max_trace = 1.f;
    base_structure_tensor(pimg, H, W, wbase, base_t, smooth, max_trace);

    // ---- integration levels: downsample-blur the normalised base tensor ----
    std::vector<float> st_low[4];
    int th[4], tw[4];
    auto downsampled_dims = [&](double sigma, int& h, int& w, double& sigma_eff, const char* stage) -> bool {
        const int64_t sc = std::min({(int64_t)sigma, (int64_t)(H / 4), (int64_t)(W / 4)});
        if (sc <= 1) return fail(std::string(stage) + " image must be at least 8x8 px");
        h = H / (int)sc; w = W / (int)sc;
        sigma_eff = sigma / ((double)H / (double)h);
        return true;
    };
    for (int i = 0; i < 4; i++) {
        int h = 0, w = 0; double se = 0;
        if (!downsampled_dims(kScales[i] * 3.0, h, w, se, "downsampled integration blur")) return false;
        const int64_t ks = blur_kernel_size(h, w, se);
        const std::vector<float> wt = gaussian_weights((int)ks, se);
        st_low[i].assign((size_t)3 * h * w, 0.f);
        downsample_blur(base_t.data(), 3, H, W, h, w, wt, max_trace, st_low[i].data());
        th[i] = h; tw[i] = w;
    }

    // ---- bands ----
    std::vector<float> band_low[3];
    int bh[3], bw[3];
    std::vector<float> current = smooth;  // base_presmooth
    int cur_h = H, cur_w = W;
    for (int i = 1; i < 4; i++) {
        const double scale = kScales[i], prev = kScales[i - 1];
        const double sigma = std::sqrt(std::max(1e-6, scale * scale - prev * prev));
        const bool upsampled = (i + 1 == 4);
        std::vector<float> next;
        int nh = H, nw = W;
        if (upsampled) {
            double se = 0;
            if (!downsampled_dims(sigma, nh, nw, se, "downsampled blur")) return false;
            const std::vector<float> wt = gaussian_weights((int)blur_kernel_size(nh, nw, se), se);
            next.assign((size_t)3 * nh * nw, 0.f);
            downsample_blur(current.data(), 3, cur_h, cur_w, nh, nw, wt, 0.f, next.data());
        } else {
            const std::vector<float> wt = gaussian_weights((int)blur_kernel_size(H, W, sigma), sigma);
            next.assign((size_t)3 * H * W, 0.f);
            blur_reflect(current.data(), 3, H, W, wt, next.data());
        }
        // fused band response blur
        int rh = 0, rw = 0; double se = 0;
        if (!downsampled_dims(scale * 2.0, rh, rw, se, "fused band response")) return false;
        const std::vector<float> rwt = gaussian_weights((int)blur_kernel_size(rh, rw, se), se);
        const int taps = (int)rwt.size();
        if (taps != 2 * 4 + 1 && taps != 2 * 5 + 1)
            return fail("structure tensor band " + std::to_string(i) + " taps must be 9 or 11, got " + std::to_string(taps) +
                        " for an image of " + std::to_string(H) + "x" + std::to_string(W) + " px");
        band_low[i - 1].assign((size_t)rh * rw, 0.f);
        band_low_map(current.data(), cur_h, cur_w, upsampled ? nullptr : next.data(), upsampled ? next.data() : nullptr,
                     nh, nw, rh, rw, rwt, band_low[i - 1].data());
        bh[i - 1] = rh; bw[i - 1] = rw;
        current.swap(next);
        cur_h = nh; cur_w = nw;
    }

    // ---- multiscale accumulate: sqrt(lambda_max) at full resolution ----
    float wl_inv[4];
    for (int i = 0; i < 4; i++) {
        const double v = 1.0 / kScales[i];
        wl_inv[i] = (float)(v * v);
    }
    out.H = H; out.W = W;
    out.f.assign((size_t)H * W, 0.f);
    parallel_for_strided(H, [&](int y) {
        for (int x = 0; x < W; x++) {
            // scale-0 tensor (normalised, downsampled) sampled at full-res coords
            const Taps t0 = bilinear_taps((float)th[0] / (float)H, (float)tw[0] / (float)W, y, x, th[0], tw[0]);
            const float i_sxx = bilinear_plane(st_low[0].data() + (size_t)0 * th[0] * tw[0], tw[0], t0);
            const float i_sxy = bilinear_plane(st_low[0].data() + (size_t)1 * th[0] * tw[0], tw[0], t0);
            const float i_syy = bilinear_plane(st_low[0].data() + (size_t)2 * th[0] * tw[0], tw[0], t0);
            float sum_sq = 0.f;
            for (int c = 0; c < 3; c++) {
                const float d = pimg[((size_t)c * H + y) * W + x] - smooth[((size_t)c * H + y) * W + x];
                sum_sq += d * d;
            }
            const float scale0_band = std::sqrt(sum_sq);
            Weighted sum = weighted_tensor(i_sxx, i_sxy, i_syy, scale0_band, wl_inv[0]);
            for (int k = 0; k < 3; k++) {
                const int li = k + 1;
                const float response = bilinear_plane(band_low[k].data(), bw[k],
                                                      bilinear_taps((float)bh[k] / (float)H, (float)bw[k] / (float)W, y, x, bh[k], bw[k]));
                const Taps t = bilinear_taps((float)th[li] / (float)H, (float)tw[li] / (float)W, y, x, th[li], tw[li]);
                const size_t plane = (size_t)th[li] * tw[li];
                const float xx = bilinear_plane(st_low[li].data() + 0 * plane, tw[li], t);
                const float xy = bilinear_plane(st_low[li].data() + 1 * plane, tw[li], t);
                const float yy = bilinear_plane(st_low[li].data() + 2 * plane, tw[li], t);
                const Weighted c = weighted_tensor(xx, xy, yy, response, wl_inv[li]);
                sum.xx += c.xx; sum.xy += c.xy; sum.yy += c.yy; sum.weight += c.weight;
            }
            const double inv = 1.0 / (sum.weight + 1e-6);
            const double sxx = sum.xx * inv, sxy = sum.xy * inv, syy = sum.yy * inv;
            const double half_trace = (sxx + syy) * 0.5;
            const double det = sxx * syy - sxy * sxy;
            const double delta = std::sqrt(std::max(half_trace * half_trace - det, 0.0));
            out.f[(size_t)y * W + x] = (float)std::sqrt(half_trace + delta);
        }
    });
    return true;
}