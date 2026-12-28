// raster_cpu.cpp — CPU implementation of the differentiable 3DGS rasterizer (v0.3)
//   * SH degree 0..3 colors (3DGS convention) evaluated per Gaussian using the view direction
//   * split forward / backward, loss-agnostic (dL/d(render) comes from the caller)
//   * 16x16 tile binning (TileGrid): each pixel only scans the Gaussians whose bbox overlaps its tile.
//     `raster_*_cpu` = tiled backend (default); `raster_*_cpu_ref` = naive global-scan reference.
//   * multi-thread row partitioning, deterministic reduction order
//   * analytic backward verified by finite differences in tests/gradcheck.cpp
#include "raster.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <thread>
#include <vector>

#include "sh.h"

static constexpr float kPi = 3.14159265358979323846f;

// ---------------------------------------------------------------------------
// OPENCV_FISHEYE (COLMAP model 5): equidistant fisheye with the k1..k4 radial
// polynomial.  theta = atan(r) on the normalized plane, then
//   theta_d = theta * (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8)
//   xu = theta_d * xn / r,  yu = theta_d * yn / r
// The Jacobian is analytic; its derivative w.r.t. (X,Y,Z) (the "dJ" used by the
// mean->Sigma2D path) is taken by central differences, which is exact enough at
// ~1e-3 relative step and keeps this branch short.
// ---------------------------------------------------------------------------
struct FishTerms {
    float u = 0, v = 0;
    float r = 0, S = 1, tdp = 1, cf = 0, sf = 0;   // r, theta_d/r, d(theta_d)/dr, cos/sin of azimuth
    float A = 1, B = 0, D = 1;                     // d(xu)/d(xn), d(xu)/d(yn), d(yu)/d(yn)
    float invz = 0;
};

static inline bool fish_terms(const Camera& cam, float X, float Y, float Z, FishTerms& ft) {
    if (!(Z > 1e-6f)) return false;
    const float invz = 1.f / Z;
    const float xn = X * invz, yn = Y * invz;
    const float r2 = xn * xn + yn * yn;
    const float r = std::sqrt(r2);
    const float th = std::atan(r);
    const float th2 = th * th;
    const float k1 = cam.k[0], k2 = cam.k[1], k3 = cam.k[2], k4 = cam.k[3];
    const float w = 1.f + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4)));
    const float b = 1.f + th2 * (2.f * k1 + th2 * (4.f * k2 + th2 * (6.f * k3 + th2 * 8.f * k4)));
    const float td = th * w;
    float S, tdp, cf, sf;
    if (r > 1e-6f) {
        S = td / r;
        tdp = b / (1.f + r2);
        cf = xn / r;
        sf = yn / r;
    } else {
        S = 1.f; tdp = 1.f; cf = 0.f; sf = 0.f;
    }
    // d(xu)/d(xn): xu = S*xn with S = S(r), r = r(xn,yn); dS/dr = (tdp - S)/r
    const float ds = tdp - S;
    ft.invz = invz;
    ft.r = r; ft.S = S; ft.tdp = tdp; ft.cf = cf; ft.sf = sf;
    ft.A = S + cf * cf * ds;
    ft.B = cf * sf * ds;
    ft.D = S + sf * sf * ds;
    ft.u = cam.fx * (xn * S) + cam.cx;
    ft.v = cam.fy * (yn * S) + cam.cy;
    return true;
}

static inline void fish_jac(const Camera& cam, const FishTerms& ft, float J[6]) {
    // xn = X/Z, yn = Y/Z  =>  d(xn)/dZ = -xn/Z, d(yn)/dZ = -yn/Z
    J[0] = cam.fx * ft.A * ft.invz;
    J[1] = cam.fx * ft.B * ft.invz;
    J[2] = -cam.fx * ft.r * (ft.A * ft.cf + ft.B * ft.sf) * ft.invz;
    J[3] = cam.fy * ft.B * ft.invz;
    J[4] = cam.fy * ft.D * ft.invz;
    J[5] = -cam.fy * ft.r * (ft.B * ft.cf + ft.D * ft.sf) * ft.invz;
}

bool g_igs_smooth = false;
int g_igs_active_sh_degree = -1;
float g_igs_compact_box_mult = 1.0f;
bool g_igs_lazy_tiles = false;
// g_igs_threads is defined in loss.cpp (it is shared by the CPU rasterizer and the loss code).
static inline int active_deg(const Gaussians& g) {
    return (g_igs_active_sh_degree >= 0 && g_igs_active_sh_degree < g.sh_degree) ? g_igs_active_sh_degree
                                                                                 : g.sh_degree;
}

static int effective_threads(int H) {
    int nt = g_igs_threads;
    if (nt <= 0) nt = (int)std::thread::hardware_concurrency();
    if (nt < 1) nt = 1;
    if (nt > H) nt = H;
    return nt;
}

// Strided row partitioning: thread `t` handles rows t, t+nt, t+2*nt, ... Interleaving (instead of
// contiguous bands) balances the workload when Gaussians concentrate around the image center.
static void run_strided(int H, int nt, const std::function<void(int, int)>& fn) {
    (void)H;
    if (nt <= 1) { fn(0, 1); return; }
    std::vector<std::thread> th;
    th.reserve(nt);
    for (int t = 0; t < nt; t++) th.emplace_back([&fn, t, nt]() { fn(t, nt); });
    for (auto& x : th) x.join();
}

// ---------------------------------------------------------------------------
// Tile binning: every gaussian is listed in the 16x16 tiles its pixel bbox overlaps.
// Counting sort over the global depth order => each tile's list is depth-sorted.
// ---------------------------------------------------------------------------
void build_tile_grid(const Projection& pj, int W, int H, TileGrid& tg) {
    const int tx_n = (W + IGS_TILE - 1) / IGS_TILE, ty_n = (H + IGS_TILE - 1) / IGS_TILE;
    tg.tiles_x = tx_n;
    tg.tiles_y = ty_n;
    const int ntiles = tx_n * ty_n;
    tg.offsets.assign((size_t)ntiles + 1, 0);
    tg.gid.clear();
    if (ntiles <= 0) return;

    auto tile_bounds = [&](const ProjGauss& p, int& x0, int& y0, int& x1, int& y1) -> bool {
        x0 = (int)std::floor((p.mx - p.radius) / IGS_TILE);
        x1 = (int)std::floor((p.mx + p.radius) / IGS_TILE);
        y0 = (int)std::floor((p.my - p.radius) / IGS_TILE);
        y1 = (int)std::floor((p.my + p.radius) / IGS_TILE);
        if (x1 < 0 || y1 < 0 || x0 >= tx_n || y0 >= ty_n) return false;
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > tx_n - 1) x1 = tx_n - 1;
        if (y1 > ty_n - 1) y1 = ty_n - 1;
        return true;
    };

    // pass 1: per-tile counts (accumulated into offsets[t+1])
    for (int k = 0; k < (int)pj.order.size(); k++) {
        const int i = pj.order[k];
        const ProjGauss& p = pj.proj[i];
        if (!p.valid) break;
        int x0, y0, x1, y1;
        if (!tile_bounds(p, x0, y0, x1, y1)) continue;
        for (int ty = y0; ty <= y1; ty++)
            for (int tx = x0; tx <= x1; tx++) tg.offsets[(size_t)ty * tx_n + tx + 1]++;
    }
    for (int t = 0; t < ntiles; t++) tg.offsets[(size_t)t + 1] += tg.offsets[(size_t)t];
    tg.gid.assign((size_t)tg.offsets[(size_t)ntiles], 0);
    std::vector<int> cur(tg.offsets.begin(), tg.offsets.begin() + ntiles);

    // pass 2: fill in global depth order
    for (int k = 0; k < (int)pj.order.size(); k++) {
        const int i = pj.order[k];
        const ProjGauss& p = pj.proj[i];
        if (!p.valid) break;
        int x0, y0, x1, y1;
        if (!tile_bounds(p, x0, y0, x1, y1)) continue;
        for (int ty = y0; ty <= y1; ty++)
            for (int tx = x0; tx <= x1; tx++) tg.gid[(size_t)cur[(size_t)ty * tx_n + tx]++] = i;
    }
}

// ---------------------------------------------------------------------------
// Projection: 3D Gaussian -> 2D mean / conic / radius, color from SH
// ---------------------------------------------------------------------------
void build_proj(const Gaussians& g, const Camera& cam, Projection& out) {
    const int N = g.n;
    const float* Rc = cam.R;
    float C[3];  // camera center = -Rc^T t
    for (int j = 0; j < 3; j++) C[j] = -(Rc[0 * 3 + j] * cam.t[0] + Rc[1 * 3 + j] * cam.t[1] + Rc[2 * 3 + j] * cam.t[2]);

    const int deg = active_deg(g);
    const int shN = sh_coeffs(deg);
    const int rest = g.rest_count();

    out.proj.assign(N, ProjGauss());
    out.order.resize(N);
    std::iota(out.order.begin(), out.order.end(), 0);

    for (int i = 0; i < N; i++) {
        ProjGauss& p = out.proj[i];
        const float* mu = &g.mean[(size_t)i * 3];
        const float X = Rc[0] * mu[0] + Rc[1] * mu[1] + Rc[2] * mu[2] + cam.t[0];
        const float Y = Rc[3] * mu[0] + Rc[4] * mu[1] + Rc[5] * mu[2] + cam.t[1];
        const float Z = Rc[6] * mu[0] + Rc[7] * mu[1] + Rc[8] * mu[2] + cam.t[2];

        // ---- view-dependent SH color (3DGS convention: dir = normalize(mean - camera_center)) ----
        float Yv[16];
        Yv[0] = SH_C0;
        if (deg > 0) {
            float v[3] = {mu[0] - C[0], mu[1] - C[1], mu[2] - C[2]};
            const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            const float inv = 1.f / std::max(len, 1e-8f);
            const float dir[3] = {v[0] * inv, v[1] * inv, v[2] * inv};
            sh_basis(dir, deg, Yv);
        }
        for (int c = 0; c < 3; c++) {
            float col = Yv[0] * g.f_dc[(size_t)i * 3 + c] + 0.5f;
            const size_t base = (size_t)i * rest + (size_t)c * (shN - 1);
            for (int k = 1; k < shN; k++) col += Yv[k] * g.f_rest[base + (k - 1)];
            p.color[c] = col;
        }

        p.opacity = sigmoidf_(g.opacity_logit[i]);
        p.valid = 0;
        // EQUIRECTANGULAR (COLMAP model 17): the panorama sees every direction, so
        // there is no near-plane cut; the pixel is a longitude/latitude pair and the
        // Jacobian is the sphere-to-image derivative, not a perspective one.
        const bool eq = (cam.model == 17);
        const bool fish = (cam.model == 5);
        const float invz = 1.f / Z, invz2 = invz * invz;
        float J[6];
        if (eq) {
            const float nrm = std::sqrt(X * X + Y * Y + Z * Z);
            if (!(nrm > 1e-6f)) continue;
            p.z = nrm;
            const float r2 = std::max(X * X + Z * Z, 1e-12f);
            const float r = std::sqrt(r2);
            const float n2 = std::max(r2 + Y * Y, 1e-12f);
            const float lon = std::atan2(X, Z);
            const float lat = std::atan2(-Y, r);
            p.mx = (lon / (2.f * kPi) + 0.5f) * (float)cam.width;
            p.my = (lat / kPi + 0.5f) * (float)cam.height;
            const float wl = (float)cam.width / (2.f * kPi);
            const float hl = (float)cam.height / kPi;
            J[0] = wl * Z / r2;
            J[1] = 0.f;
            J[2] = -wl * X / r2;
            J[3] = hl * Y * X / (n2 * r);
            J[4] = -hl * r / n2;
            J[5] = hl * Y * Z / (n2 * r);
        } else if (fish) {
            FishTerms ft;
            if (!fish_terms(cam, X, Y, Z, ft)) continue;
            p.z = Z;
            p.mx = ft.u;
            p.my = ft.v;
            if (ft.u < -2.f * (float)cam.width || ft.u > 3.f * (float)cam.width ||
                ft.v < -2.f * (float)cam.height || ft.v > 3.f * (float)cam.height)
                continue;   // far outside the fisheye disk: nothing it could paint
            fish_jac(cam, ft, J);
        } else {
            p.z = Z;
            if (Z <= 0.2f) continue;
            p.mx = cam.fx * X * invz + cam.cx;
            p.my = cam.fy * Y * invz + cam.cy;
            J[0] = cam.fx * invz; J[1] = 0.f;            J[2] = -cam.fx * X * invz2;
            J[3] = 0.f;           J[4] = cam.fy * invz;  J[5] = -cam.fy * Y * invz2;
        }

        // M = R(quat) * diag(scale),  Sigma3D = M M^T
        float R[9];
        quat_to_R(&g.quat[(size_t)i * 4], R);
        const float s[3] = {std::exp(g.log_scale[(size_t)i * 3 + 0]),
                            std::exp(g.log_scale[(size_t)i * 3 + 1]),
                            std::exp(g.log_scale[(size_t)i * 3 + 2])};
        float M[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) M[3 * r + c] = R[3 * r + c] * s[c];
        float S3[9];
        mm3_ABt(M, M, S3);

        // Sigma_cam = Rc * Sigma3D * Rc^T
        float tmp[9], Sc[9];
        mm3(Rc, S3, tmp);
        mm3_ABt(tmp, Rc, Sc);

        // Sigma2D = J * Sigma_cam * J^T + 0.3 I
        float JS[6];
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 3; b++)
                JS[3 * a + b] = J[3 * a + 0] * Sc[0 + b] + J[3 * a + 1] * Sc[3 + b] + J[3 * a + 2] * Sc[6 + b];
        const float a00 = JS[0] * J[0] + JS[1] * J[1] + JS[2] * J[2] + 0.3f;
        const float a01 = JS[0] * J[3] + JS[1] * J[4] + JS[2] * J[5];
        const float a11 = JS[3] * J[3] + JS[4] * J[4] + JS[5] * J[5] + 0.3f;
        const float det = a00 * a11 - a01 * a01;
        if (!(det > 1e-12f)) continue;  // degenerate -> drop

        p.conic[0] = a11 / det;    // A
        p.conic[1] = -a01 / det;   // B
        p.conic[2] = a00 / det;    // C
        p.cov[0] = a00; p.cov[1] = a01; p.cov[2] = a11;  // v0.5: raw Sigma2D (freq statistics)

        const float mid = 0.5f * (a00 + a11);
        const float disc = std::sqrt(std::max(0.f, 0.25f * (a00 - a11) * (a00 - a11) + a01 * a01));
        const float lmax = mid + disc;
        float rad;
        if (g_igs_compact_box_mult != 1.0f) {
            // InstantGS tile_walk: t = compact_box_mult * t_full, t_full = 2 ln(opacity * 255)
            // (alpha cutoff 1/255), pixel radius = sqrt(lmax * t)
            const float op = p.opacity;
            const float qmax = op > 1.f / 255.f
                                   ? std::max(g_igs_compact_box_mult, 0.f) * 2.f * std::log(op * 255.f)
                                   : 0.f;
            rad = std::ceil(std::sqrt(std::max(lmax, 0.f) * qmax));
        } else {
            rad = std::ceil(3.f * std::sqrt(std::max(lmax, 0.f)));
        }
        const float rmax = (float)std::max(cam.width, cam.height);
        if (rad > rmax) rad = rmax;
        p.radius = rad;
        p.valid = 1;
    }

    // sort ascending by depth (front-to-back); invalid entries sink to the end
    std::stable_sort(out.order.begin(), out.order.end(), [&](int a, int b) {
        const ProjGauss& pa = out.proj[a];
        const ProjGauss& pb = out.proj[b];
        if (pa.valid != pb.valid) return pa.valid > pb.valid;
        return pa.z < pb.z;
    });

    if (!g_igs_lazy_tiles) build_tile_grid(out, cam.width, cam.height, out.tiles);
}

// ---------------------------------------------------------------------------
// Forward: raw (unclamped) render, H*W*3
// ---------------------------------------------------------------------------
static void raster_forward_impl(const Projection& pj, int W, int H, float* out_img, bool tiled) {
    const auto& proj = pj.proj;
    const auto& order = pj.order;
    const auto& tg = pj.tiles;
    const bool smooth = g_igs_smooth;
    const int nt = effective_threads(H);

    run_strided(H, nt, [&](int y_start, int y_step) {
        for (int y = y_start; y < H; y += y_step) {
            const float py = (float)y + 0.5f;
            const int tile_row = tiled ? (y / IGS_TILE) * tg.tiles_x : 0;
            for (int x = 0; x < W; x++) {
                const float px = (float)x + 0.5f;
                float o0 = 0.f, o1 = 0.f, o2 = 0.f, T = 1.f;
                // blend one candidate gaussian into the pixel; returns false => stop the stack
                auto blend = [&](int i) -> bool {
                    const ProjGauss& p = proj[i];
                    const float dx = px - p.mx, dy = py - p.my;
                    if (!smooth && (std::fabs(dx) > p.radius || std::fabs(dy) > p.radius)) return true;
                    const float power =
                        -0.5f * (p.conic[0] * dx * dx + 2.f * p.conic[1] * dx * dy + p.conic[2] * dy * dy);
                    if (power > 0.f) return true;
                    float alpha = p.opacity * std::exp(power);
                    if (!smooth) {
                        if (alpha < 1.f / 255.f) return true;
                        if (alpha > 0.99f) alpha = 0.99f;
                    }
                    o0 += T * alpha * p.color[0];
                    o1 += T * alpha * p.color[1];
                    o2 += T * alpha * p.color[2];
                    T *= (1.f - alpha);
                    return smooth || T >= 1e-4f;
                };
                if (tiled) {
                    const int tile = tile_row + x / IGS_TILE;
                    const int b = tg.offsets[(size_t)tile], e = tg.offsets[(size_t)tile + 1];
                    for (int k = b; k < e; k++)
                        if (!blend(tg.gid[(size_t)k])) break;
                } else {
                    for (size_t k = 0; k < order.size(); k++) {
                        const int i = order[k];
                        if (!proj[i].valid) break;  // invalid entries sink to the end of `order`
                        if (!blend(i)) break;
                    }
                }
                const size_t idx = ((size_t)y * W + x) * 3;
                out_img[idx + 0] = o0;
                out_img[idx + 1] = o1;
                out_img[idx + 2] = o2;
            }
        }
    });
}

void raster_forward_cpu(const Projection& pj, int W, int H, float* out_img) {
    // smooth mode disables bbox culling, so a Gaussian outside its tile box can still contribute:
    // fall back to the global-scan loop (only used by finite-difference gradient checks).
    raster_forward_impl(pj, W, H, out_img, !g_igs_smooth);
}
void raster_forward_cpu_ref(const Projection& pj, int W, int H, float* out_img) {
    raster_forward_impl(pj, W, H, out_img, false);
}

// ---------------------------------------------------------------------------
// Backward: given dL/d(raw render) per pixel, accumulate per-Gaussian grads
// ---------------------------------------------------------------------------
typedef std::vector<float> FVec;

static void accumulate_pixel_stack(float px, float py, const float* d_out3, const Projection& pj,
                                   bool smooth, bool tiled, int tile,
                                   FVec& dcol, FVec& dop, FVec& dm2d, FVec& dconic, FVec& dm2d_abs,
                                   std::vector<int>& gid, FVec& alph, FVec& Tb,
                                   std::vector<unsigned char>& hit) {
    const auto& proj = pj.proj;
    const auto& order = pj.order;
    const auto& tg = pj.tiles;
    const float d0 = d_out3[0], d1 = d_out3[1], d2 = d_out3[2];
    if (d0 == 0.f && d1 == 0.f && d2 == 0.f) return;

    // rebuild the exact same Gaussian stack the forward pass blended for this pixel
    gid.clear(); alph.clear(); Tb.clear();
    float T = 1.f;
    auto push = [&](int i) -> bool {
        const ProjGauss& p = proj[i];
        const float dx = px - p.mx, dy = py - p.my;
        if (!smooth && (std::fabs(dx) > p.radius || std::fabs(dy) > p.radius)) return true;
        const float power = -0.5f * (p.conic[0] * dx * dx + 2.f * p.conic[1] * dx * dy + p.conic[2] * dy * dy);
        if (power > 0.f) return true;
        float alpha = p.opacity * std::exp(power);
        if (!smooth) {
            if (alpha < 1.f / 255.f) return true;
            if (alpha > 0.99f) alpha = 0.99f;
        }
        gid.push_back(i); alph.push_back(alpha); Tb.push_back(T);
        hit[(size_t)i] |= 1;  // v0.5: visible/contributing flag (bit 0)
        T *= (1.f - alpha);
        return smooth || T >= 1e-4f;
    };
    if (tiled) {
        const int b = tg.offsets[(size_t)tile], e = tg.offsets[(size_t)tile + 1];
        for (int k = b; k < e; k++)
            if (!push(tg.gid[(size_t)k])) break;
    } else {
        for (size_t k = 0; k < order.size(); k++) {
            const int i = order[k];
            if (!proj[i].valid) break;
            if (!push(i)) break;
        }
    }

    float dT = 0.f;
    for (int t = (int)gid.size() - 1; t >= 0; t--) {
        const int i = gid[t];
        const ProjGauss& p = proj[i];
        const float a = alph[t], Tbefore = Tb[t];
        const float cdot = p.color[0] * d0 + p.color[1] * d1 + p.color[2] * d2;
        dcol[(size_t)i * 3 + 0] += Tbefore * a * d0;
        dcol[(size_t)i * 3 + 1] += Tbefore * a * d1;
        dcol[(size_t)i * 3 + 2] += Tbefore * a * d2;
        const float d_alpha = Tbefore * (cdot - dT);
        if (Tbefore > 0.9f) hit[(size_t)i] |= 2;  // upstream kCov2DMaxTHit: T > freq_transmittance_threshold (bit 1)

        const float dx = px - p.mx, dy = py - p.my;
        const float power = -0.5f * (p.conic[0] * dx * dx + 2.f * p.conic[1] * dx * dy + p.conic[2] * dy * dy);
        const float e = std::exp(power);
        const float ap = p.opacity * e;
        if (smooth || ap < 0.99f) {  // alpha was not clamped
            dop[(size_t)i] += d_alpha * e;
            const float dpower = d_alpha * ap;
            dconic[(size_t)i * 3 + 0] += dpower * (-0.5f * dx * dx);
            dconic[(size_t)i * 3 + 1] += dpower * (-dx * dy);
            dconic[(size_t)i * 3 + 2] += dpower * (-0.5f * dy * dy);
            const float gx2 = dpower * (p.conic[0] * dx + p.conic[1] * dy);
            const float gy2 = dpower * (p.conic[1] * dx + p.conic[2] * dy);
            dm2d[(size_t)i * 2 + 0] += gx2;
            dm2d[(size_t)i * 2 + 1] += gy2;
            dm2d_abs[(size_t)i * 2 + 0] += std::fabs(gx2);
            dm2d_abs[(size_t)i * 2 + 1] += std::fabs(gy2);
        }
        const float cdot_next = cdot;
        dT = a * cdot_next + (1.f - a) * dT;  // dL/dT_i: own term + T_{i+1}=T_i*(1-a_i) recursion
    }
}

// ---------------------------------------------------------------------------
// Chain rule: per-gaussian accumulator grads -> parameter grads
// ---------------------------------------------------------------------------
void chain_grads(const Gaussians& g, const Camera& cam, const Projection& pj,
                 const FVec& dcolor, const FVec& dopacity_pre,
                 const FVec& dm2d, const FVec& dconic, Grads& grads,
                 const std::vector<float>* dm2d_abs, const std::vector<unsigned char>* hit) {
    grads.resize(g);
    grads.zero(g);
    const int N = g.n;
    if (hit && hit->size() == (size_t)N)
        for (int i = 0; i < N; i++) grads.hit[(size_t)i] = (*hit)[(size_t)i];
    const float* Rc = cam.R;
    const auto& proj = pj.proj;

    float C[3];  // camera center
    for (int j = 0; j < 3; j++) C[j] = -(Rc[0 * 3 + j] * cam.t[0] + Rc[1 * 3 + j] * cam.t[1] + Rc[2 * 3 + j] * cam.t[2]);
    const int deg = active_deg(g);
    const int shN = sh_coeffs(deg);
    const int rest = g.rest_count();

    for (int i = 0; i < N; i++) {
        // mean2D accumulator is passed through for densification (screenspace grad)
        grads.m2d[(size_t)i * 2 + 0] = dm2d[(size_t)i * 2 + 0];
        grads.m2d[(size_t)i * 2 + 1] = dm2d[(size_t)i * 2 + 1];
        if (dm2d_abs) {
            grads.m2d_abs[(size_t)i * 2 + 0] = (*dm2d_abs)[(size_t)i * 2 + 0];
            grads.m2d_abs[(size_t)i * 2 + 1] = (*dm2d_abs)[(size_t)i * 2 + 1];
        }

        const ProjGauss& p = proj[i];
        if (!p.valid) continue;  // grads already zeroed by caller

        const float* mu = &g.mean[(size_t)i * 3];
        // ---- color / SH coefficients (+ exact direction gradient into mean) ----
        float gdir[3] = {0.f, 0.f, 0.f};  // dL/d(dir) for this Gaussian
        {
            float Yv[16], dY[48];
            if (deg > 0) {
                float v[3] = {mu[0] - C[0], mu[1] - C[1], mu[2] - C[2]};
                const float vlen = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                const float invlen = 1.f / std::max(vlen, 1e-8f);
                const float dir[3] = {v[0] * invlen, v[1] * invlen, v[2] * invlen};
                sh_basis_grad(dir, deg, Yv, dY);
            } else {
                Yv[0] = SH_C0;
            }
            for (int c = 0; c < 3; c++) {
                const float dc = dcolor[(size_t)i * 3 + c];
                grads.f_dc[(size_t)i * 3 + c] = dc * SH_C0;
                for (int k = 1; k < shN; k++) {
                    const size_t rk = (size_t)i * rest + (size_t)c * (shN - 1) + (k - 1);
                    grads.f_rest[rk] = dc * Yv[k];
                    const float coeff = g.f_rest[rk];
                    if (coeff != 0.f) {
                        gdir[0] += dc * coeff * dY[k * 3 + 0];
                        gdir[1] += dc * coeff * dY[k * 3 + 1];
                        gdir[2] += dc * coeff * dY[k * 3 + 2];
                    }
                }
            }
        }

        // ---- opacity (logit) ----
        grads.opacity_logit[i] = dopacity_pre[i] * p.opacity * (1.f - p.opacity);

        // ---- camera-space mean & projection Jacobian ----
        const float X = Rc[0] * mu[0] + Rc[1] * mu[1] + Rc[2] * mu[2] + cam.t[0];
        const float Y = Rc[3] * mu[0] + Rc[4] * mu[1] + Rc[5] * mu[2] + cam.t[1];
        const float Z = Rc[6] * mu[0] + Rc[7] * mu[1] + Rc[8] * mu[2] + cam.t[2];
        const bool eqb = (cam.model == 17);
        const bool fishb = (cam.model == 5);
        const float invz = 1.f / Z, invz2 = invz * invz, invz3 = invz2 * invz;
        float J[6];
        float dJ[3][6];
        if (eqb) {
            const float r2 = std::max(X * X + Z * Z, 1e-12f);
            const float r = std::sqrt(r2);
            const float n2 = std::max(r2 + Y * Y, 1e-12f);
            const float wl = (float)cam.width / (2.f * kPi);
            const float hl = (float)cam.height / kPi;
            const float r2i = 1.f / r2, n2i = 1.f / n2, ri = 1.f / r;
            J[0] = wl * Z * r2i;
            J[1] = 0.f;
            J[2] = -wl * X * r2i;
            J[3] = hl * Y * X * n2i * ri;
            J[4] = -hl * r * n2i;
            J[5] = hl * Y * Z * n2i * ri;
            const float kx = 1.f - 2.f * X * X * n2i - X * X * r2i;
            const float kz = 1.f - 2.f * Z * Z * n2i - Z * Z * r2i;
            const float ky = 1.f - 2.f * Y * Y * n2i;
            const float g4 = (Y * Y - r2) / (r * n2 * n2);   // common factor of dJ[:,4]
            // dJ[k][...] = d/d(X,Y,Z)_k of J[...]
            dJ[0][0] = -2.f * wl * X * Z * r2i * r2i;
            dJ[0][1] = 0.f;
            dJ[0][2] = wl * (X * X - Z * Z) * r2i * r2i;
            dJ[0][3] = hl * Y * n2i * ri * kx;
            dJ[0][4] = -hl * X * g4;
            dJ[0][5] = -hl * Y * Z * n2i * ri * X * (2.f * n2i + r2i);
            dJ[1][0] = 0.f;
            dJ[1][1] = 0.f;
            dJ[1][2] = 0.f;
            dJ[1][3] = hl * X * n2i * ri * ky;
            dJ[1][4] = 2.f * hl * r * Y * n2i * n2i;
            dJ[1][5] = hl * Z * n2i * ri * ky;
            dJ[2][0] = wl * (X * X - Z * Z) * r2i * r2i;
            dJ[2][1] = 0.f;
            dJ[2][2] = 2.f * wl * X * Z * r2i * r2i;
            dJ[2][3] = hl * Y * X * n2i * ri * (-2.f * Z * n2i - Z * r2i);
            dJ[2][4] = -hl * Z * g4;
            dJ[2][5] = hl * Y * n2i * ri * kz;
        } else if (fishb) {
            FishTerms ft;
            fish_terms(cam, X, Y, Z, ft);
            fish_jac(cam, ft, J);
            // dJ: central differences of the analytic Jacobian (3 extra cheap evaluations)
            const float sc = std::max(1.f, std::max(std::fabs(X), std::max(std::fabs(Y), std::fabs(Z))));
            const float he = 1e-3f * sc;
            for (int kk = 0; kk < 3; kk++) {
                float a[3] = {X, Y, Z}, bb[3] = {X, Y, Z};
                a[kk] += he; bb[kk] -= he;
                FishTerms fa, fb;
                float Ja[6] = {0, 0, 0, 0, 0, 0}, Jb[6] = {0, 0, 0, 0, 0, 0};
                if (fish_terms(cam, a[0], a[1], a[2], fa)) fish_jac(cam, fa, Ja);
                if (fish_terms(cam, bb[0], bb[1], bb[2], fb)) fish_jac(cam, fb, Jb);
                for (int jj = 0; jj < 6; jj++) dJ[kk][jj] = (Ja[jj] - Jb[jj]) / (2.f * he);
            }
        } else {
            J[0] = cam.fx * invz; J[1] = 0.f;            J[2] = -cam.fx * X * invz2;
            J[3] = 0.f;           J[4] = cam.fy * invz;  J[5] = -cam.fy * Y * invz2;
            dJ[0][0] = 0.f; dJ[0][1] = 0.f; dJ[0][2] = -cam.fx * invz2; dJ[0][3] = 0.f; dJ[0][4] = 0.f; dJ[0][5] = 0.f;
            dJ[1][0] = 0.f; dJ[1][1] = 0.f; dJ[1][2] = 0.f;             dJ[1][3] = 0.f; dJ[1][4] = 0.f; dJ[1][5] = -cam.fy * invz2;
            dJ[2][0] = -cam.fx * invz2; dJ[2][1] = 0.f; dJ[2][2] = 2.f * cam.fx * X * invz3;
            dJ[2][3] = 0.f; dJ[2][4] = -cam.fy * invz2; dJ[2][5] = 2.f * cam.fy * Y * invz3;
        }

        // path 1: mean2D position gradient -> camera-space mean
        const float dmx = dm2d[(size_t)i * 2 + 0], dmy = dm2d[(size_t)i * 2 + 1];
        float dX, dY, dZ;
        if (eqb) {
            dX = dmx * J[0] + dmy * J[3];
            dY = dmy * J[4];
            dZ = dmx * J[2] + dmy * J[5];
        } else if (fishb) {
            dX = dmx * J[0] + dmy * J[3];
            dY = dmx * J[1] + dmy * J[4];
            dZ = dmx * J[2] + dmy * J[5];
        } else {
            dX = dmx * cam.fx * invz;
            dY = dmy * cam.fy * invz;
            dZ = -(dmx * cam.fx * X + dmy * cam.fy * Y) * invz2;
        }

        // conic (K) gradients;  K = Sigma2D^{-1}  =>  dL/dSigma2D = -K (dL/dK) K  (symmetric-matrix inner product)
        const float A = p.conic[0], B = p.conic[1], Cc = p.conic[2];
        const float dA = dconic[(size_t)i * 3 + 0], dB = dconic[(size_t)i * 3 + 1], dC = dconic[(size_t)i * 3 + 2];
        const float hB = 0.5f * dB;
        const float t00 = A * dA + B * hB, t01 = A * hB + B * dC;
        const float t10 = B * dA + Cc * hB, t11 = B * hB + Cc * dC;
        const float dS00 = -(t00 * A + t01 * B);
        const float dS01 = -(t00 * B + t01 * Cc);
        const float dS11 = -(t10 * B + t11 * Cc);

        // rebuild Sigma_cam = Rc * (M M^T) * Rc^T
        float R[9];
        quat_to_R(&g.quat[(size_t)i * 4], R);
        const float s[3] = {std::exp(g.log_scale[(size_t)i * 3 + 0]),
                            std::exp(g.log_scale[(size_t)i * 3 + 1]),
                            std::exp(g.log_scale[(size_t)i * 3 + 2])};
        float M[9];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) M[3 * r + c] = R[3 * r + c] * s[c];
        float S3[9];
        mm3_ABt(M, M, S3);
        float tmp[9], Sc[9];
        mm3(Rc, S3, tmp);
        mm3_ABt(tmp, Rc, Sc);

        // G = J^T dS J  (3x3, symmetric)
        float G[9];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                float v = 0.f;
                for (int m = 0; m < 2; m++)
                    for (int nn = 0; nn < 2; nn++)
                        v += J[m * 3 + a] *
                             ((m == 0 && nn == 0) ? dS00 : (m == 0 && nn == 1) ? dS01 : (m == 1 && nn == 0) ? dS01 : dS11) *
                             J[nn * 3 + b];
                G[3 * a + b] = v;
            }

        // path 2: mean -> Sigma2D through J(Xc)
        {
            float JS[6];  // J * Sc  (2x3)
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 3; b++)
                    JS[3 * a + b] = J[3 * a + 0] * Sc[0 + b] + J[3 * a + 1] * Sc[3 + b] + J[3 * a + 2] * Sc[6 + b];
            float contrib[3] = {0.f, 0.f, 0.f};
            for (int k = 0; k < 3; k++) {
                float AS[6];  // dJ_k * Sc
                for (int a = 0; a < 2; a++)
                    for (int b = 0; b < 3; b++)
                        AS[3 * a + b] = dJ[k][3 * a + 0] * Sc[0 + b] + dJ[k][3 * a + 1] * Sc[3 + b] + dJ[k][3 * a + 2] * Sc[6 + b];
                float q00 = 0.f, q01 = 0.f, q11 = 0.f;
                for (int n = 0; n < 3; n++) {
                    q00 += AS[0 * 3 + n] * J[0 * 3 + n] + JS[0 * 3 + n] * dJ[k][0 * 3 + n];
                    q01 += AS[0 * 3 + n] * J[1 * 3 + n] + JS[0 * 3 + n] * dJ[k][1 * 3 + n];
                    q11 += AS[1 * 3 + n] * J[1 * 3 + n] + JS[1 * 3 + n] * dJ[k][1 * 3 + n];
                }
                contrib[k] = dS00 * q00 + 2.f * dS01 * q01 + dS11 * q11;
            }
            dX += contrib[0];
            dY += contrib[1];
            dZ += contrib[2];
        }

        // path 3: color -> view direction -> mean (SH degree > 0)
        if (deg > 0) {
            const float vx = mu[0] - C[0], vy = mu[1] - C[1], vz = mu[2] - C[2];
            const float vlen = std::sqrt(vx * vx + vy * vy + vz * vz);
            const float invlen = 1.f / std::max(vlen, 1e-8f);
            const float dir[3] = {vx * invlen, vy * invlen, vz * invlen};
            const float dd = gdir[0] * dir[0] + gdir[1] * dir[1] + gdir[2] * dir[2];
            // world-frame gradient: dL/dmean += (gdir - dir*(dir·gdir)) / |v|
            const float g3[3] = {(gdir[0] - dir[0] * dd) * invlen, (gdir[1] - dir[1] * dd) * invlen,
                                 (gdir[2] - dir[2] * dd) * invlen};
            // ...rotated into camera space (grads.mean = Rc^T * dXc below)
            dX += Rc[0] * g3[0] + Rc[1] * g3[1] + Rc[2] * g3[2];
            dY += Rc[3] * g3[0] + Rc[4] * g3[1] + Rc[5] * g3[2];
            dZ += Rc[6] * g3[0] + Rc[7] * g3[1] + Rc[8] * g3[2];
        }

        // world-space mean gradient: dL/dmu = Rc^T * (dX,dY,dZ)
        grads.mean[(size_t)i * 3 + 0] = Rc[0] * dX + Rc[3] * dY + Rc[6] * dZ;
        grads.mean[(size_t)i * 3 + 1] = Rc[1] * dX + Rc[4] * dY + Rc[7] * dZ;
        grads.mean[(size_t)i * 3 + 2] = Rc[2] * dX + Rc[5] * dY + Rc[8] * dZ;

        // Sigma_cam -> Sigma3D -> M -> (log_scale, quat)
        const float detK = A * Cc - B * B;
        if (!(detK > 1e-20f)) continue;
        float G3[9];  // G3 = Rc^T G Rc
        mm3_AtB(Rc, G, tmp);
        mm3(tmp, Rc, G3);
        float GM[9];  // dL/dM = 2 * G3 * M
        mm3(G3, M, GM);
        for (int k = 0; k < 9; k++) GM[k] *= 2.f;

        for (int k = 0; k < 3; k++) {
            float ds = 0.f;
            for (int j = 0; j < 3; j++) ds += GM[3 * j + k] * R[3 * j + k];
            grads.log_scale[(size_t)i * 3 + k] = ds * s[k];
        }
        float dR[9];  // dL/dR = GM * diag(s)
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) dR[3 * r + c] = GM[3 * r + c] * s[c];

        // dL/dq (normalized quat) via closed-form dR/dq, then un-normalize back to raw quat p
        const float* pw = &g.quat[(size_t)i * 4];
        float pn = std::sqrt(pw[0] * pw[0] + pw[1] * pw[1] + pw[2] * pw[2] + pw[3] * pw[3]);
        if (pn < 1e-12f) pn = 1e-12f;
        const float w = pw[0] / pn, xq = pw[1] / pn, yq = pw[2] / pn, zq = pw[3] / pn;
        const float dRdw[9] = {0, -zq, yq,  zq, 0, -xq,  -yq, xq, 0};
        const float dRdx[9] = {0, yq, zq,  yq, -2 * xq, -w,  zq, w, -2 * xq};
        const float dRdy[9] = {-2 * yq, xq, w,  xq, 0, zq,  -w, zq, -2 * yq};
        const float dRdz[9] = {-2 * zq, -w, xq,  w, -2 * zq, yq,  xq, yq, 0};
        float dq[4] = {0, 0, 0, 0};
        for (int k = 0; k < 9; k++) {
            dq[0] += 2.f * dR[k] * dRdw[k];
            dq[1] += 2.f * dR[k] * dRdx[k];
            dq[2] += 2.f * dR[k] * dRdy[k];
            dq[3] += 2.f * dR[k] * dRdz[k];
        }
        const float q[4] = {w, xq, yq, zq};
        const float qdq = q[0] * dq[0] + q[1] * dq[1] + q[2] * dq[2] + q[3] * dq[3];
        for (int k = 0; k < 4; k++) grads.quat[(size_t)i * 4 + k] = (dq[k] - q[k] * qdq) / pn;
    }
}

static void raster_backward_impl(const Gaussians& g, const Camera& cam, const Projection& pj,
                                 const float* d_out, Grads& grads, bool tiled) {
    const int N = g.n, W = cam.width, H = cam.height;
    const bool smooth = g_igs_smooth;
    const int nt = effective_threads(H);
    const int tiles_x = pj.tiles.tiles_x;

    std::vector<FVec> dcol_t(nt), dop_t(nt), dm2d_t(nt), dconic_t(nt), dm2d_abs_t(nt);
    std::vector<std::vector<unsigned char>> hit_t(nt);
    auto work = [&](int tid, int y_step) {
        FVec dcol((size_t)N * 3, 0.f), dop((size_t)N, 0.f);
        FVec dm2d((size_t)N * 2, 0.f), dconic((size_t)N * 3, 0.f), dm2d_abs((size_t)N * 2, 0.f);
        std::vector<unsigned char> hit((size_t)N, 0);
        std::vector<int> gid;
        FVec alph, Tb;
        gid.reserve(128); alph.reserve(128); Tb.reserve(128);
        for (int y = tid; y < H; y += y_step) {
            const float py = (float)y + 0.5f;
            const int tile_row = tiled ? (y / IGS_TILE) * tiles_x : 0;
            for (int x = 0; x < W; x++) {
                const float px = (float)x + 0.5f;
                const int tile = tile_row + x / IGS_TILE;
                accumulate_pixel_stack(px, py, &d_out[((size_t)y * W + x) * 3], pj, smooth, tiled, tile, dcol,
                                       dop, dm2d, dconic, dm2d_abs, gid, alph, Tb, hit);
            }
        }
        dcol_t[tid].swap(dcol);
        dop_t[tid].swap(dop);
        dm2d_t[tid].swap(dm2d);
        dconic_t[tid].swap(dconic);
        dm2d_abs_t[tid].swap(dm2d_abs);
        hit_t[tid].swap(hit);
    };

    if (nt <= 1) {
        work(0, 1);
    } else {
        std::vector<std::thread> th;
        th.reserve(nt);
        for (int t = 0; t < nt; t++) th.emplace_back([&work, t, nt]() { work(t, nt); });
        for (auto& x : th) x.join();
    }

    // deterministic reduction: sum per-thread buffers in thread order
    FVec dcol((size_t)N * 3, 0.f), dop((size_t)N, 0.f);
    FVec dm2d((size_t)N * 2, 0.f), dconic((size_t)N * 3, 0.f), dm2d_abs((size_t)N * 2, 0.f);
    for (int t = 0; t < nt; t++) {
        for (size_t k = 0; k < dcol.size(); k++) dcol[k] += dcol_t[t][k];
        for (size_t k = 0; k < dop.size(); k++) dop[k] += dop_t[t][k];
        for (size_t k = 0; k < dm2d.size(); k++) dm2d[k] += dm2d_t[t][k];
        for (size_t k = 0; k < dconic.size(); k++) dconic[k] += dconic_t[t][k];
        for (size_t k = 0; k < dm2d_abs.size(); k++) dm2d_abs[k] += dm2d_abs_t[t][k];
    }
    std::vector<unsigned char> hit((size_t)N, 0);
    for (int t = 0; t < nt; t++)
        for (size_t k = 0; k < hit.size(); k++) hit[k] |= hit_t[t][k];

    chain_grads(g, cam, pj, dcol, dop, dm2d, dconic, grads, &dm2d_abs, &hit);
}

void raster_backward_cpu(const Gaussians& g, const Camera& cam, const Projection& pj,
                         const float* d_out, Grads& grads) {
    raster_backward_impl(g, cam, pj, d_out, grads, !g_igs_smooth);
}
void raster_backward_cpu_ref(const Gaussians& g, const Camera& cam, const Projection& pj,
                             const float* d_out, Grads& grads) {
    raster_backward_impl(g, cam, pj, d_out, grads, false);
}

double raster_l1_step_cpu(const Gaussians& g, const Camera& cam, const float* gt,
                          float* out_img, Grads* grads) {
    const int W = cam.width, H = cam.height;
    const size_t n = (size_t)W * H * 3;
    Projection pj;
    build_proj(g, cam, pj);
    std::vector<float> tmp;
    float* out = out_img;
    if (!out) { tmp.resize(n); out = tmp.data(); }
    raster_forward_cpu(pj, W, H, out);
    FVec d_out(n);
    double loss_sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        const float diff = out[i] - gt[i];
        loss_sum += std::fabs(diff);
        d_out[i] = (diff > 0.f ? 1.f : (diff < 0.f ? -1.f : 0.f)) * (1.f / (float)n);
    }
    if (grads) raster_backward_cpu(g, cam, pj, d_out.data(), *grads);
    return loss_sum / (double)n;
}