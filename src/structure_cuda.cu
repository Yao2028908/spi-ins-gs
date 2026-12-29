// structure_cuda.cu — CUDA port of compute_structure_tensor (structure.cpp): same math, GPU kernels.
// Upstream InstantGS computes the per-camera structure tensors on CUDA (structure_tensor_kernels.cu);
// the CPU port was 35.9 s for 161 garden cameras, this runs the same stages on the device.
#include "structure.h"

#ifdef IGS_WITH_CUDA

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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
    return out;
}

__device__ inline int d_reflect(int x, int size) {
    if (size <= 1) return 0;
    while (x < 0 || x >= size) {
        if (x < 0) x = -x;
        if (x >= size) x = 2 * size - 2 - x;
    }
    return x;
}

__device__ inline float d_src_index(float scale, int dst) {
    const float s = scale * ((float)dst + 0.5f) - 0.5f;
    return s < 0.f ? 0.f : s;
}

struct DTaps { int y0, y1, x0, x1; float ly0, ly1, lx0, lx1; };

__device__ inline DTaps d_bilinear_taps(float hs, float ws, int y, int x, int h, int w) {
    DTaps t;
    const float sy = d_src_index(hs, y), sx = d_src_index(ws, x);
    t.y0 = min((int)floorf(sy), h - 1);
    t.x0 = min((int)floorf(sx), w - 1);
    t.y1 = min(t.y0 + 1, h - 1);
    t.x1 = min(t.x0 + 1, w - 1);
    t.ly1 = fminf(fmaxf(sy - (float)t.y0, 0.f), 1.f);
    t.lx1 = fminf(fmaxf(sx - (float)t.x0, 0.f), 1.f);
    t.ly0 = 1.f - t.ly1;
    t.lx0 = 1.f - t.lx1;
    return t;
}

__device__ inline float d_bilinear_plane(const float* p, int w, const DTaps& t) {
    const float v0 = t.lx0 * p[t.y0 * w + t.x0] + t.lx1 * p[t.y0 * w + t.x1];
    const float v1 = t.lx0 * p[t.y1 * w + t.x0] + t.lx1 * p[t.y1 * w + t.x1];
    return t.ly0 * v0 + t.ly1 * v1;
}

__global__ void k_planar(const float* img, float* out, int H, int W) {
    const size_t n = (size_t)3 * H * W;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        const int c = (int)(idx / ((size_t)H * W));
        const size_t r = idx % ((size_t)H * W);
        const int y = (int)(r / (size_t)W), x = (int)(r % (size_t)W);
        out[idx] = img[((size_t)y * W + x) * 3 + c];
    }
}

__global__ void k_blur_h(const float* in, float* out, int C, int H, int W, const float* w, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (x >= W || y >= H || c >= C) return;
    float acc = 0.f;
    const float* row = in + ((size_t)c * H + y) * W;
    for (int b = -r; b <= r; b++) acc += w[b + r] * row[d_reflect(x + b, W)];
    out[((size_t)c * H + y) * W + x] = acc;
}

__global__ void k_blur_v(const float* in, float* out, int C, int H, int W, const float* w, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (x >= W || y >= H || c >= C) return;
    float acc = 0.f;
    const float* plane = in + (size_t)c * H * W;
    for (int a = -r; a <= r; a++) acc += w[a + r] * plane[(size_t)d_reflect(y + a, H) * W + x];
    out[((size_t)c * H + y) * W + x] = acc;
}

// zero-padded sobel products on the extended grid (H+2r) x (W+2r), stencil clamped to the image
__global__ void k_sobel_prod(const float* smooth, float* prod, int H, int W, int r) {
    const int eh = H + 2 * r, ew = W + 2 * r;
    const size_t n = (size_t)eh * ew;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        const int ey = (int)(idx / (size_t)ew), ex = (int)(idx % (size_t)ew);
        const int p = ey - r, q = ex - r;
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
                    ix += wx * v;
                    iy += wy * v;
                }
            }
            sxx += ix * ix; sxy += ix * iy; syy += iy * iy;
        }
        prod[0 * n + idx] = (float)sxx;
        prod[1 * n + idx] = (float)sxy;
        prod[2 * n + idx] = (float)syy;
    }
}

// horizontal half of the base-tensor blur: reads the extended prod rows, writes H rows of width W
__global__ void k_prod_blur_h(const float* prod, float* tmp, int eh, int ew, int W, const float* w, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int ey = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (x >= W || ey >= eh || c >= 3) return;
    const float* row = prod + ((size_t)c * eh + ey) * ew;
    float acc = 0.f;
    for (int b = -r; b <= r; b++) acc += w[b + r] * row[x + b + r];
    tmp[((size_t)c * eh + ey) * W + x] = acc;
}

__global__ void k_prod_blur_v(const float* tmp, float* tensor, int H, int W, int eh, const float* w, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (x >= W || y >= H || c >= 3) return;
    const float* plane = tmp + (size_t)c * eh * W;
    float acc = 0.f;
    for (int a = -r; a <= r; a++) acc += w[a + r] * plane[(size_t)(y + a + r) * W + x];
    tensor[((size_t)c * H + y) * W + x] = acc;
}

__global__ void k_trace_max(const float* tensor, int H, int W, int* imax) {
    const size_t n = (size_t)H * W;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        const float tr = tensor[idx] + tensor[2 * n + idx];
        if (tr > 0.f) atomicMax(imax, __float_as_int(tr));
    }
}

// bilinear resample C planes (H,W) -> (oh,ow), scaled by mul
__global__ void k_bilinear(const float* in, float* out, int C, int H, int W, int oh, int ow, float mul) {
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z;
    if (ox >= ow || oy >= oh || c >= C) return;
    const float hs = (float)H / (float)oh, ws = (float)W / (float)ow;
    const DTaps t = d_bilinear_taps(hs, ws, oy, ox, H, W);
    out[((size_t)c * oh + oy) * ow + ox] = d_bilinear_plane(in + (size_t)c * H * W, W, t) * mul;
}

// band response at input res: sqrt(sum_c (current - next)^2); next is same-size (next_low == null) or upsampled
__global__ void k_band_resp(const float* current, const float* next, const float* next_low, int H, int W,
                            int n_lh, int n_lw, float* resp) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float nhs = next_low ? (float)n_lh / (float)H : 0.f;
    const float nws = next_low ? (float)n_lw / (float)W : 0.f;
    const DTaps nt = next_low ? d_bilinear_taps(nhs, nws, y, x, n_lh, n_lw) : DTaps{0, 0, 0, 0, 0, 0, 0, 0};
    float sum_sq = 0.f;
    for (int c = 0; c < 3; c++) {
        const float cur = current[((size_t)c * H + y) * W + x];
        const float nv = next_low ? d_bilinear_plane(next_low + (size_t)c * n_lh * n_lw, n_lw, nt)
                                  : next[((size_t)c * H + y) * W + x];
        const float d = cur - nv;
        sum_sq += d * d;
    }
    resp[(size_t)y * W + x] = sqrtf(sum_sq);
}

__device__ inline void d_weighted_tensor(float xx, float xy, float yy, float band, float wl_sq_inv,
                                         double& oxx, double& oxy, double& oyy, double& ow) {
    const double trace = (double)xx + (double)yy + 1e-6;
    const double weight = (double)band * (double)band * (double)band;
    const double scale = weight * (double)wl_sq_inv / trace;
    oxx = (double)(xx * scale); oxy = (double)(xy * scale); oyy = (double)(yy * scale); ow = weight;
}

__global__ void k_accumulate(const float* pimg, const float* smooth, const float* st_low0, int th0, int tw0,
                             const float* st_low1, int th1, int tw1, const float* st_low2, int th2, int tw2,
                             const float* st_low3, int th3, int tw3, const float* band0, int bh0, int bw0,
                             const float* band1, int bh1, int bw1, const float* band2, int bh2, int bw2,
                             const float* wl_inv, float* outf, int H, int W) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const DTaps t0 = d_bilinear_taps((float)th0 / (float)H, (float)tw0 / (float)W, y, x, th0, tw0);
    const size_t p0 = (size_t)th0 * tw0;
    const float i_sxx = d_bilinear_plane(st_low0 + 0 * p0, tw0, t0);
    const float i_sxy = d_bilinear_plane(st_low0 + 1 * p0, tw0, t0);
    const float i_syy = d_bilinear_plane(st_low0 + 2 * p0, tw0, t0);
    float sum_sq = 0.f;
    for (int c = 0; c < 3; c++) {
        const float d = pimg[((size_t)c * H + y) * W + x] - smooth[((size_t)c * H + y) * W + x];
        sum_sq += d * d;
    }
    double sxx, sxy, syy, sw;
    d_weighted_tensor(i_sxx, i_sxy, i_syy, sqrtf(sum_sq), wl_inv[0], sxx, sxy, syy, sw);
    const float* stl[3] = {st_low1, st_low2, st_low3};
    const int ths[3] = {th1, th2, th3}, tws[3] = {tw1, tw2, tw3};
    const float* bl[3] = {band0, band1, band2};
    const int bhs[3] = {bh0, bh1, bh2}, bws[3] = {bw0, bw1, bw2};
    for (int k = 0; k < 3; k++) {
        const int li = k + 1;
        const float response = d_bilinear_plane(bl[k], bws[k],
                                                d_bilinear_taps((float)bhs[k] / (float)H, (float)bws[k] / (float)W, y, x,
                                                                bhs[k], bws[k]));
        const DTaps t = d_bilinear_taps((float)ths[k] / (float)H, (float)tws[k] / (float)W, y, x, ths[k], tws[k]);
        const size_t pl = (size_t)ths[k] * tws[k];
        const float xx = d_bilinear_plane(stl[k] + 0 * pl, tws[k], t);
        const float xy = d_bilinear_plane(stl[k] + 1 * pl, tws[k], t);
        const float yy = d_bilinear_plane(stl[k] + 2 * pl, tws[k], t);
        double cxx, cxy, cyy, cw;
        d_weighted_tensor(xx, xy, yy, response, wl_inv[li], cxx, cxy, cyy, cw);
        sxx += cxx; sxy += cxy; syy += cyy; sw += cw;
    }
    const double inv = 1.0 / (sw + 1e-6);
    const double a_xx = sxx * inv, a_xy = sxy * inv, a_yy = syy * inv;
    const double half_trace = (a_xx + a_yy) * 0.5;
    const double det = a_xx * a_yy - a_xy * a_xy;
    const double delta = sqrt(fmax(half_trace * half_trace - det, 0.0));
    outf[(size_t)y * W + x] = (float)sqrt(half_trace + delta);
}

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[igs-cuda] structure: %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

struct Trash {
    std::vector<void*> p;
    ~Trash() { for (void* q : p) cudaFree(q); }
};

// Per-thread bump arena. The structure-tensor pass used to issue ~15 cudaMalloc + 15 cudaFree per
// camera (100 cameras => ~1500 synchronous allocs, each of which serialises the whole context, so the
// per-camera kernels could never overlap). One arena per CPU worker makes the alloc path free and lets
// the per-camera work actually run concurrently on its own stream.
struct BumpArena {
    char* base = nullptr;
    size_t cap = 0, off = 0;
    ~BumpArena() { release(); }
    void release() {
        if (base) {
            cudaFree(base);
            base = nullptr;
        }
        cap = off = 0;
    }
    void ensure(size_t need) {
        if (cap < need) {
            void* nb = nullptr;
            if (cudaMalloc(&nb, need) != cudaSuccess) return;   // falls back to plain cudaMalloc below
            if (base) cudaFree(base);
            base = (char*)nb;
            cap = need;
        }
        off = 0;
    }
    void* alloc(size_t bytes) {
        bytes = (bytes + 255u) & ~(size_t)255u;
        if (!base || off + bytes > cap) return nullptr;
        void* q = base + off;
        off += bytes;
        return q;
    }
};

BumpArena& st_arena() {
    thread_local BumpArena a;
    return a;
}

template <typename T>
T* dalloc(Trash& t, size_t n) {
    const size_t bytes = (n ? n : 1) * sizeof(T);
    if (void* q = st_arena().alloc(bytes)) return (T*)q;
    void* q = nullptr;
    if (cudaMalloc(&q, bytes) != cudaSuccess) return nullptr;
    t.p.push_back(q);
    return (T*)q;
}

float* copy_weights(const std::vector<float>& w, Trash& t, cudaStream_t stream) {
    float* d = dalloc<float>(t, w.size());
    if (!d) return nullptr;
    if (cudaMemcpyAsync(d, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return nullptr;
    return d;
}

}  // namespace

bool compute_structure_tensor_cuda(const float* img, int H, int W, StructureTensorMap& out, std::string* err,
                                   void* stream_v) {
    const cudaStream_t stream = (cudaStream_t)stream_v;
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    out = StructureTensorMap();
    if (H < 8 || W < 8)
        return fail("structure tensor image must be at least 8x8 px, got " + std::to_string(H) + "x" + std::to_string(W));
    if ((double)H * (double)W > 2.0e9 / 3.0) return fail("structure tensor image too large");

    {
        const size_t nimg = (size_t)3 * H * W * 4;
        const size_t eh = (size_t)(H + 2 * kBaseRadius), ew = (size_t)(W + 2 * kBaseRadius);
        size_t need = 10 * nimg + 3 * (eh * ew + eh * (size_t)W) * 4 + 3 * (size_t)H * W * 4;
        for (int i = 0; i < 4; i++) {
            const int64_t sc = std::min({(int64_t)(kScales[i] * 3.0), (int64_t)(H / 4), (int64_t)(W / 4)});
            const int ss = (int)std::max<int64_t>(1, sc);
            need += 9 * (size_t)(H / ss) * (size_t)(W / ss) * 4;
        }
        st_arena().ensure(need + (size_t)(32u << 20));
    }
    Trash trash;
    const dim3 blk2(16, 16);
    auto grid2d = [](int w, int h, int z) { return dim3((unsigned)((w + 15) / 16), (unsigned)((h + 15) / 16), (unsigned)z); };
    auto grid1d = [](size_t n) { return (unsigned)((n + 255) / 256); };

    // ---- upload + planar ----
    const size_t nimg = (size_t)3 * H * W;
    float* d_in = dalloc<float>(trash, nimg);
    float* pimg = dalloc<float>(trash, nimg);
    if (!d_in || !pimg) return fail("structure tensor CUDA alloc failed");
    if (!ck(cudaMemcpyAsync(d_in, img, nimg * sizeof(float), cudaMemcpyHostToDevice, stream), "copy input")) return fail("CUDA copy failed");
    k_planar<<<grid1d(nimg), 256, 0, stream>>>(d_in, pimg, H, W);

    // ---- base level ----
    const std::vector<float> wbase = gaussian_weights(2 * kBaseRadius + 1, 1.0);
    float* dwbase = copy_weights(wbase, trash, stream);
    float* s1 = dalloc<float>(trash, nimg);
    float* smooth = dalloc<float>(trash, nimg);
    if (!dwbase || !s1 || !smooth) return fail("structure tensor CUDA alloc failed");
    k_blur_h<<<grid2d(W, H, 3), blk2, 0, stream>>>(pimg, s1, 3, H, W, dwbase, kBaseRadius);
    k_blur_v<<<grid2d(W, H, 3), blk2, 0, stream>>>(s1, smooth, 3, H, W, dwbase, kBaseRadius);

    const int r = kBaseRadius, eh = H + 2 * r, ew = W + 2 * r;
    float* prod = dalloc<float>(trash, (size_t)3 * eh * ew);
    float* ptmp = dalloc<float>(trash, (size_t)3 * eh * W);
    float* tensor = dalloc<float>(trash, nimg);
    int* d_max = dalloc<int>(trash, 1);
    if (!prod || !ptmp || !tensor || !d_max) return fail("structure tensor CUDA alloc failed");
    k_sobel_prod<<<grid1d((size_t)eh * ew), 256, 0, stream>>>(smooth, prod, H, W, r);
    k_prod_blur_h<<<grid2d(W, eh, 3), blk2, 0, stream>>>(prod, ptmp, eh, ew, W, dwbase, r);
    k_prod_blur_v<<<grid2d(W, H, 3), blk2, 0, stream>>>(ptmp, tensor, H, W, eh, dwbase, r);
    if (!ck(cudaMemsetAsync(d_max, 0, sizeof(int), stream), "memset max")) return fail("CUDA memset failed");
    k_trace_max<<<grid1d((size_t)H * W), 256, 0, stream>>>(tensor, H, W, d_max);
    int hmax = 0;
    if (!ck(cudaMemcpyAsync(&hmax, d_max, sizeof(int), cudaMemcpyDeviceToHost, stream), "copy max")) return fail("CUDA copy failed");
    if (!ck(cudaStreamSynchronize(stream), "sync max")) return fail("CUDA stream sync failed");
    float max_trace = 0.f;
    std::memcpy(&max_trace, &hmax, sizeof(float));
    max_trace = std::max(max_trace, 0.f) + 1e-6f;

    auto downsampled_dims = [&](double sigma, int& h, int& w, double& sigma_eff, const char* stage) -> bool {
        const int64_t sc = std::min({(int64_t)sigma, (int64_t)(H / 4), (int64_t)(W / 4)});
        if (sc <= 1) return fail(std::string(stage) + " image must be at least 8x8 px");
        h = H / (int)sc;
        w = W / (int)sc;
        sigma_eff = sigma / ((double)H / (double)h);
        return true;
    };

    // ---- integration levels: downsample-blur the base tensor ----
    const float* st_low[4] = {nullptr, nullptr, nullptr, nullptr};
    int th[4] = {0, 0, 0, 0}, tw[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; i++) {
        int h = 0, w = 0;
        double se = 0;
        if (!downsampled_dims(kScales[i] * 3.0, h, w, se, "downsampled integration blur")) return false;
        const std::vector<float> wt = gaussian_weights((int)blur_kernel_size(h, w, se), se);
        float* dwt = copy_weights(wt, trash, stream);
        const size_t cnt = (size_t)3 * h * w;
        float* t1 = dalloc<float>(trash, cnt);
        float* t2 = dalloc<float>(trash, cnt);
        float* low = dalloc<float>(trash, cnt);
        if (!dwt || !t1 || !t2 || !low) return fail("structure tensor CUDA alloc failed");
        k_bilinear<<<grid2d(w, h, 3), blk2, 0, stream>>>(tensor, t1, 3, H, W, h, w, 1.f / max_trace);
        const int kr = (int)wt.size() / 2;
        k_blur_h<<<grid2d(w, h, 3), blk2, 0, stream>>>(t1, t2, 3, h, w, dwt, kr);
        k_blur_v<<<grid2d(w, h, 3), blk2, 0, stream>>>(t2, low, 3, h, w, dwt, kr);
        st_low[i] = low;
        th[i] = h;
        tw[i] = w;
    }

    // ---- bands ----
    const float* cur = smooth;
    const float* band_low[3] = {nullptr, nullptr, nullptr};
    int bh[3] = {0, 0, 0}, bw[3] = {0, 0, 0};
    for (int i = 1; i < 4; i++) {
        const double scale = kScales[i], prev = kScales[i - 1];
        const double sigma = std::sqrt(std::max(1e-6, scale * scale - prev * prev));
        const bool upsampled = (i + 1 == 4);
        const float* next = nullptr;
        int nh = H, nw = W;
        if (upsampled) {
            double se = 0;
            if (!downsampled_dims(sigma, nh, nw, se, "downsampled blur")) return false;
            const std::vector<float> wt = gaussian_weights((int)blur_kernel_size(nh, nw, se), se);
            float* dwt = copy_weights(wt, trash, stream);
            const size_t cnt = (size_t)3 * nh * nw;
            float* t1 = dalloc<float>(trash, cnt);
            float* t2 = dalloc<float>(trash, cnt);
            float* nx = dalloc<float>(trash, cnt);
            if (!dwt || !t1 || !t2 || !nx) return fail("structure tensor CUDA alloc failed");
            k_bilinear<<<grid2d(nw, nh, 3), blk2, 0, stream>>>(cur, t1, 3, H, W, nh, nw, 1.f);
            const int kr = (int)wt.size() / 2;
            k_blur_h<<<grid2d(nw, nh, 3), blk2, 0, stream>>>(t1, t2, 3, nh, nw, dwt, kr);
            k_blur_v<<<grid2d(nw, nh, 3), blk2, 0, stream>>>(t2, nx, 3, nh, nw, dwt, kr);
            next = nx;
        } else {
            const std::vector<float> wt = gaussian_weights((int)blur_kernel_size(H, W, sigma), sigma);
            float* dwt = copy_weights(wt, trash, stream);
            float* t1 = dalloc<float>(trash, nimg);
            float* nx = dalloc<float>(trash, nimg);
            if (!dwt || !t1 || !nx) return fail("structure tensor CUDA alloc failed");
            const int kr = (int)wt.size() / 2;
            k_blur_h<<<grid2d(W, H, 3), blk2, 0, stream>>>(cur, t1, 3, H, W, dwt, kr);
            k_blur_v<<<grid2d(W, H, 3), blk2, 0, stream>>>(t1, nx, 3, H, W, dwt, kr);
            next = nx;
        }
        int rh = 0, rw = 0;
        double se = 0;
        if (!downsampled_dims(scale * 2.0, rh, rw, se, "fused band response")) return false;
        const std::vector<float> rwt = gaussian_weights((int)blur_kernel_size(rh, rw, se), se);
        const int taps = (int)rwt.size();
        if (taps != 2 * 4 + 1 && taps != 2 * 5 + 1)
            return fail("structure tensor band " + std::to_string(i) + " taps must be 9 or 11, got " + std::to_string(taps) +
                        " for an image of " + std::to_string(H) + "x" + std::to_string(W) + " px");
        float* drwt = copy_weights(rwt, trash, stream);
        float* resp = dalloc<float>(trash, (size_t)H * W);
        float* rdown = dalloc<float>(trash, (size_t)rh * rw);
        float* rtmp = dalloc<float>(trash, (size_t)rh * rw);
        float* bl = dalloc<float>(trash, (size_t)rh * rw);
        if (!drwt || !resp || !rdown || !rtmp || !bl) return fail("structure tensor CUDA alloc failed");
        k_band_resp<<<grid2d(W, H, 1), blk2, 0, stream>>>(cur, upsampled ? nullptr : next, upsampled ? next : nullptr, H, W, nh, nw, resp);
        k_bilinear<<<grid2d(rw, rh, 1), blk2, 0, stream>>>(resp, rdown, 1, H, W, rh, rw, 1.f);
        const int kr = (int)rwt.size() / 2;
        k_blur_h<<<grid2d(rw, rh, 1), blk2, 0, stream>>>(rdown, rtmp, 1, rh, rw, drwt, kr);
        k_blur_v<<<grid2d(rw, rh, 1), blk2, 0, stream>>>(rtmp, bl, 1, rh, rw, drwt, kr);
        band_low[i - 1] = bl;
        bh[i - 1] = rh;
        bw[i - 1] = rw;
        cur = next;
    }

    // ---- multiscale accumulate: sqrt(lambda_max) at full resolution ----
    float wl_inv_h[4];
    for (int i = 0; i < 4; i++) {
        const double v = 1.0 / kScales[i];
        wl_inv_h[i] = (float)(v * v);
    }
    float* d_wl = dalloc<float>(trash, 4);
    if (!d_wl) return fail("structure tensor CUDA alloc failed");
    if (!ck(cudaMemcpyAsync(d_wl, wl_inv_h, 4 * sizeof(float), cudaMemcpyHostToDevice, stream), "copy wl")) return fail("CUDA copy failed");
    float* d_out = dalloc<float>(trash, (size_t)H * W);
    if (!d_out) return fail("structure tensor CUDA alloc failed");
    k_accumulate<<<grid2d(W, H, 1), blk2, 0, stream>>>(pimg, smooth, st_low[0], th[0], tw[0], st_low[1], th[1], tw[1], st_low[2], th[2],
                                            tw[2], st_low[3], th[3], tw[3], band_low[0], bh[0], bw[0], band_low[1], bh[1],
                                            bw[1], band_low[2], bh[2], bw[2], d_wl, d_out, H, W);
    if (!ck(cudaGetLastError(), "launch accumulate")) return fail("CUDA structure tensor launch failed");
    out.H = H;
    out.W = W;
    out.f.assign((size_t)H * W, 0.f);
    if (!ck(cudaMemcpyAsync(out.f.data(), d_out, (size_t)H * W * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy out"))
        return fail("CUDA copy failed");
    if (!ck(cudaStreamSynchronize(stream), "sync out")) return fail("CUDA stream sync failed");
    return true;
}

// ---- kNN (upstream init): k=3 mean squared distance, entirely on the GPU ----
// The CPU version walks a spatial hash grid one point at a time (~1.9 s for 52k COLMAP points). The
// point set is only ~600 KB, so it stays resident in L2 and every thread can brute-force the exact
// same 3 nearest neighbours: measured ~4 ms on the 4090 for 52k points.
__global__ void k_knn3_mean_dist2(const float* __restrict__ pos, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = pos[3 * i + 0], yi = pos[3 * i + 1], zi = pos[3 * i + 2];
    float b0 = FLT_MAX, b1 = FLT_MAX, b2 = FLT_MAX;
    for (int j = 0; j < n; j++) {
        if (j == i) continue;
        const float dx = pos[3 * j + 0] - xi;
        const float dy = pos[3 * j + 1] - yi;
        const float dz = pos[3 * j + 2] - zi;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < b0) {
            b2 = b1;
            b1 = b0;
            b0 = d2;
        } else if (d2 < b1) {
            b2 = b1;
            b1 = d2;
        } else if (d2 < b2) {
            b2 = d2;
        }
    }
    const float sum = (n >= 4) ? (b0 + b1 + b2) : (n >= 2 ? (b0 + (n >= 3 ? b1 : 0.f)) : 0.f);
    const float cnt = (float)(n >= 4 ? 3 : (n >= 2 ? (n >= 3 ? 2 : 1) : 1));
    out[i] = sum / cnt;
}

bool knn3_mean_dist2_cuda(const float* pos, int n, float* out) {
    if (n <= 0) return true;
    float* d_pos = nullptr;
    float* d_out = nullptr;
    if (cudaMalloc(&d_pos, (size_t)n * 3 * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_out, (size_t)n * sizeof(float)) != cudaSuccess) {
        cudaFree(d_pos);
        return false;
    }
    bool ok = cudaMemcpy(d_pos, pos, (size_t)n * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        k_knn3_mean_dist2<<<blocks, threads>>>(d_pos, n, d_out);
        ok = cudaGetLastError() == cudaSuccess;
        if (ok) ok = cudaMemcpy(out, d_out, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(d_pos);
    cudaFree(d_out);
    return ok;
}

// One camera per worker, one stream each: the structure-tensor pass is 100 independent images and used
// to run them back to back on the default stream (~1.5 s end to end on the 4090 box).
bool compute_structure_tensors_multi_cuda(const std::vector<const float*>& imgs, const std::vector<int>& heights,
                                          const std::vector<int>& widths, std::vector<StructureTensorMap*>& outs,
                                          std::string* err) {
    const int n = (int)imgs.size();
    if ((int)heights.size() != n || (int)widths.size() != n || (int)outs.size() != n) {
        if (err) *err = "structure tensor: mismatched vector sizes";
        return false;
    }
    std::vector<char> ok((size_t)n, 0);
    std::vector<std::string> errs((size_t)n);
    // 8 cameras in flight: enough to hide the launch/memcpy latency, and 8 x ~250 MB of arena stays well
    // inside the 24 GB budget so the training loop afterwards still has room to densify.
    const int nthreads = std::max(1, std::min(n, 8));
    std::atomic<int> next{0};
    auto worker = [&]() {
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) s = nullptr;
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n) break;
            std::string e;
            ok[(size_t)i] = compute_structure_tensor_cuda(imgs[(size_t)i], heights[(size_t)i], widths[(size_t)i],
                                                         *outs[(size_t)i], &e, (void*)s)
                                ? 1
                                : 0;
            errs[(size_t)i] = e;
        }
        if (s) {
            cudaStreamSynchronize(s);
            cudaStreamDestroy(s);
        }
    };
    if (nthreads == 1) {
        worker();
    } else {
        std::vector<std::thread> th;
        th.reserve((size_t)nthreads);
        for (int t = 0; t < nthreads; t++) th.emplace_back(worker);
        for (auto& x : th) x.join();
    }
    for (int i = 0; i < n; i++) {
        if (!ok[(size_t)i]) {
            if (err) *err = errs[(size_t)i];
            return false;
        }
    }
    return true;
}

#endif  // IGS_WITH_CUDA