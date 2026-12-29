// bwd_ab.cu — A/B check of the tiled rasterizer backward: reference per-pixel kernel vs the
// transposed chunk-parallel kernel (src/raster_bwd_chunk.cuh). Synthetic scene, synthetic tile
// lists, compares all 11 gradient buffers field by field.
//   build: make bin/bwd_ab   run: ./bin/bwd_ab [W] [H] [N] [seed]
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <vector>

#include "raster_bwd_chunk.cuh"
#include "raster_kernel.cuh"
#include "raster_rec.cuh"  // IGS_REC_AB

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::printf("[cuda] %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    int W = argc > 1 ? atoi(argv[1]) : 256, H = argc > 2 ? atoi(argv[2]) : 256;
    int N = argc > 3 ? atoi(argv[3]) : 3000;
    int seed = argc > 4 ? atoi(argv[4]) : 7;
    const bool single = argc > 5 && atoi(argv[5]) != 0;  // only pixel (0,0) contributes: isolates the warp reduction
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(0.f, 1.f);

    const int tx_n = (W + 15) / 16, ty_n = (H + 15) / 16, ntiles = tx_n * ty_n;
    std::vector<float> mx(N), my(N), cA(N), cB(N), cC(N), rad(N), op(N), r0(N), r1(N), r2(N), z(N);
    for (int i = 0; i < N; i++) {
        mx[i] = U(rng) * (float)W;
        my[i] = U(rng) * (float)H;
        const float sx = 6.f + 30.f * U(rng), sy = 6.f + 30.f * U(rng);
        cA[i] = 1.f / (sx * sx);
        cB[i] = (U(rng) - 0.5f) * 0.2f * cA[i];
        cC[i] = 1.f / (sy * sy);
        rad[i] = 3.f * std::fmax(sx, sy);
        op[i] = 0.05f + 0.9f * U(rng);
        r0[i] = U(rng);
        r1[i] = U(rng);
        r2[i] = U(rng);
        z[i] = U(rng);  // synthetic depth used to sort the tile lists
    }
    // tile lists: every gaussian whose disc touches the tile, sorted by z (front to back)
    std::vector<int> hoff(ntiles + 1, 0), hgid;
    for (int t = 0; t < ntiles; t++) {
        const float cx = (float)(t % tx_n) * 16.f + 8.f, cy = (float)(t / tx_n) * 16.f + 8.f;
        std::vector<int> v;
        for (int i = 0; i < N; i++) {
            const float dx = std::fmax(std::fabs(cx - mx[i]) - 11.3f, 0.f);
            const float dy = std::fmax(std::fabs(cy - my[i]) - 11.3f, 0.f);
            if (dx * dx + dy * dy <= rad[i] * rad[i]) v.push_back(i);
        }
        std::sort(v.begin(), v.end(), [&](int a, int b) { return z[a] < z[b]; });
        hoff[t + 1] = hoff[t] + (int)v.size();
        hgid.insert(hgid.end(), v.begin(), v.end());
    }
    const int total = hoff[ntiles];
    std::printf("scene %dx%d N=%d -> %d tiles, %d pairs (mean %.1f/tile, max ", W, H, N, ntiles, total,
                (double)total / ntiles);
    {
        int mxc = 0;
        for (int t = 0; t < ntiles; t++) mxc = std::max(mxc, hoff[t + 1] - hoff[t]);
        std::printf("%d)\n", mxc);
    }

    const size_t np = (size_t)W * H;
    std::vector<float> hdout(np * 3);
    for (auto& v : hdout) v = (U(rng) < 0.7f) ? (U(rng) - 0.5f) : 0.f;
    if (single) {
        for (auto& v : hdout) v = 0.f;
        hdout[0] = 0.3f; hdout[1] = -0.2f; hdout[2] = 0.5f;
        std::printf("single-pixel mode: only (0,0) has d_out\n");
    }

    // device buffers
    float *d_mx, *d_my, *d_cA, *d_cB, *d_cC, *d_rad, *d_op, *d_r0, *d_r1, *d_r2, *d_dout;
    int *d_off, *d_gid;
    auto alloc = [&](auto** p, size_t n, size_t esz, const void* src) {
        ck(cudaMalloc((void**)p, n * esz), "malloc");
        if (src) ck(cudaMemcpy(*p, src, n * esz, cudaMemcpyHostToDevice), "upload");
    };
    alloc(&d_mx, N, 4, mx.data()); alloc(&d_my, N, 4, my.data());
    alloc(&d_cA, N, 4, cA.data()); alloc(&d_cB, N, 4, cB.data()); alloc(&d_cC, N, 4, cC.data());
    alloc(&d_rad, N, 4, rad.data()); alloc(&d_op, N, 4, op.data());
    alloc(&d_r0, N, 4, r0.data()); alloc(&d_r1, N, 4, r1.data()); alloc(&d_r2, N, 4, r2.data());
    alloc(&d_off, (size_t)ntiles + 1, 4, hoff.data()); alloc(&d_gid, (size_t)total, 4, hgid.data());
    alloc(&d_dout, np * 3, 4, hdout.data());

    struct Grad {
        std::vector<float> dcol, dop, dm2d, dconic, dm2d_abs;
        std::vector<unsigned char> hit;
    } ga, gb, gd;
    auto run = [&](Grad& g, int mode) {
        g.dcol.assign((size_t)N * 3, 0.f);
        g.dop.assign(N, 0.f);
        g.dm2d.assign((size_t)N * 2, 0.f);
        g.dconic.assign((size_t)N * 3, 0.f);
        g.dm2d_abs.assign((size_t)N * 2, 0.f);
        g.hit.assign(N, 0);
        float *dc, *dp, *dm, *dk, *da;
        unsigned char* dh;
        ck(cudaMalloc((void**)&dc, (size_t)N * 3 * 4), "m1");
        ck(cudaMalloc((void**)&dp, (size_t)N * 4), "m2");
        ck(cudaMalloc((void**)&dm, (size_t)N * 2 * 4), "m3");
        ck(cudaMalloc((void**)&dk, (size_t)N * 3 * 4), "m4");
        ck(cudaMalloc((void**)&da, (size_t)N * 2 * 4), "m5");
        ck(cudaMalloc((void**)&dh, (size_t)N), "m6");
        ck(cudaMemset(dc, 0, (size_t)N * 3 * 4), "z1");
        ck(cudaMemset(dp, 0, (size_t)N * 4), "z2");
        ck(cudaMemset(dm, 0, (size_t)N * 2 * 4), "z3");
        ck(cudaMemset(dk, 0, (size_t)N * 3 * 4), "z4");
        ck(cudaMemset(da, 0, (size_t)N * 2 * 4), "z5");
        ck(cudaMemset(dh, 0, (size_t)N), "z6");
        if (mode == 1)
            igs_tile_backward_chunk_launch(W, H, tx_n, d_off, d_gid, d_mx, d_my, d_cA, d_cB, d_cC, d_rad, d_op, d_r0,
                                           d_r1, d_r2, 0, d_dout, dc, dp, dm, dk, da, dh);
        else if (mode == 3) {  // chunk kernel fed by the forward's aux tensors (single pass)
            const int ty_n2 = (H + 15) / 16;
            float* d_img; float* d_tbnd; int* d_stp; unsigned int* d_hf;
            ck(cudaMalloc((void**)&d_img, (size_t)np * 3 * sizeof(float)), "fa");
            ck(cudaMalloc((void**)&d_tbnd, (size_t)np * (IGS_AUX_NCH + 1) * sizeof(float)), "fb");
            ck(cudaMalloc((void**)&d_stp, (size_t)np * sizeof(int)), "fc");
            ck(cudaMalloc((void**)&d_hf, (size_t)tx_n * ty_n2 * IGS_AUX_CAP * sizeof(unsigned int)), "fd");
            ck(cudaMemset(d_hf, 0, (size_t)tx_n * ty_n2 * IGS_AUX_CAP * sizeof(unsigned int)), "fz");
            raster_kernel_tile_forward_blk_aux<<<dim3(tx_n, ty_n2), 256>>>(
                W, H, tx_n, d_off, d_gid, d_mx, d_my, d_cA, d_cB, d_cC, d_rad, d_op, d_r0, d_r1, d_r2, 0, d_img,
                d_tbnd, d_stp, d_hf, IGS_AUX_CAP);
            igs_tile_backward_chunk_launch_aux(W, H, tx_n, d_off, d_gid, d_mx, d_my, d_cA, d_cB, d_cC, d_rad, d_op,
                                               d_r0, d_r1, d_r2, 0, d_dout, dc, dp, dm, dk, da, dh, d_tbnd, d_stp,
                                               d_hf);
            ck(cudaDeviceSynchronize(), "sync_fwd_aux");
            {
                const int px0 = (H / 2) * W + (W / 2);
                float tbv[5];
                int stv = 0;
                ck(cudaMemcpy(tbv, d_tbnd + (size_t)px0 * (IGS_AUX_NCH + 1), sizeof(float) * 5,
                              cudaMemcpyDeviceToHost), "dbg_tb");
                ck(cudaMemcpy(&stv, d_stp + px0, sizeof(int), cudaMemcpyDeviceToHost), "dbg_st");
                std::printf("  [aux] pix(%d,%d) tbnd=%.6g %.6g %.6g %.6g %.6g stp=%d\n", W / 2, H / 2,
                            (double)tbv[0], (double)tbv[1], (double)tbv[2], (double)tbv[3], (double)tbv[4], stv);
            }
            ck(cudaDeviceSynchronize(), "sync_aux");
            cudaFree(d_img); cudaFree(d_tbnd); cudaFree(d_stp); cudaFree(d_hf);
        }
        else if (mode == 2) {
            float4* d_rec; float *d_tfin, *d_out; int* d_stop;
            ck(cudaMalloc((void**)&d_rec, (size_t)total * 3 * sizeof(float4)), "ra");
            ck(cudaMalloc((void**)&d_tfin, np * sizeof(float)), "rb");
            ck(cudaMalloc((void**)&d_stop, np * sizeof(int)), "rc");
            ck(cudaMalloc((void**)&d_out, np * 3 * sizeof(float)), "rd");
            igs_rec_pack_launch(total, d_gid, d_mx, d_my, d_cA, d_cB, d_cC, d_rad, d_op, d_r0, d_r1, d_r2, d_rec);
            igs_rec_fwd_launch(W, H, tx_n, d_off, d_rec, d_out, d_tfin, d_stop);
            igs_rec_bwd_launch(W, H, tx_n, d_off, d_gid, d_rec, d_dout, d_tfin, d_stop, d_mx, d_my, d_cA, d_cB,
                               d_cC, d_rad, d_op, d_r0, d_r1, d_r2, dc, dp, dm, dk, da, dh);
            ck(cudaDeviceSynchronize(), "sync_rec");
            cudaFree(d_rec); cudaFree(d_tfin); cudaFree(d_stop); cudaFree(d_out);
        }
        else
            raster_kernel_tile_backward<<<(np + 255) / 256, 256>>>(W, H, tx_n, d_off, d_gid, d_mx, d_my, d_cA, d_cB,
                                                                   d_cC, d_rad, d_op, d_r0, d_r1, d_r2, 0, d_dout,
                                                                   dc, dp, dm, dk, da, dh);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(g.dcol.data(), dc, (size_t)N * 3 * 4, cudaMemcpyDeviceToHost), "d1");
        ck(cudaMemcpy(g.dop.data(), dp, (size_t)N * 4, cudaMemcpyDeviceToHost), "d2");
        ck(cudaMemcpy(g.dm2d.data(), dm, (size_t)N * 2 * 4, cudaMemcpyDeviceToHost), "d3");
        ck(cudaMemcpy(g.dconic.data(), dk, (size_t)N * 3 * 4, cudaMemcpyDeviceToHost), "d4");
        ck(cudaMemcpy(g.dm2d_abs.data(), da, (size_t)N * 2 * 4, cudaMemcpyDeviceToHost), "d5");
        ck(cudaMemcpy(g.hit.data(), dh, (size_t)N, cudaMemcpyDeviceToHost), "d6");
        cudaFree(dc); cudaFree(dp); cudaFree(dm); cudaFree(dk); cudaFree(da); cudaFree(dh);
    };
    // ---- pure-kernel timing (no memset / no D2H): ./bin/bwd_ab W H N seed single iters
    const int iters = argc > 6 ? atoi(argv[6]) : 0;
    if (iters > 0) {
        float *dc, *dp, *dm, *dk, *da;
        unsigned char* dh;
        ck(cudaMalloc((void**)&dc, (size_t)N * 3 * 4), "m1");
        ck(cudaMalloc((void**)&dp, (size_t)N * 4), "m2");
        ck(cudaMalloc((void**)&dm, (size_t)N * 2 * 4), "m3");
        ck(cudaMalloc((void**)&dk, (size_t)N * 3 * 4), "m4");
        ck(cudaMalloc((void**)&da, (size_t)N * 2 * 4), "m5");
        ck(cudaMalloc((void**)&dh, (size_t)N), "m6");
        float4* b_rec; float *b_tfin, *b_out; int* b_stop;
        ck(cudaMalloc((void**)&b_rec, (size_t)total * 3 * sizeof(float4)), "ba");
        ck(cudaMalloc((void**)&b_tfin, np * sizeof(float)), "bb");
        ck(cudaMalloc((void**)&b_stop, np * sizeof(int)), "bc");
        ck(cudaMalloc((void**)&b_out, np * 3 * sizeof(float)), "bd");
        igs_rec_pack_launch(total, d_gid, d_mx, d_my, d_cA, d_cB, d_cC, d_rad, d_op, d_r0, d_r1, d_r2, b_rec);
        igs_rec_fwd_launch(W, H, tx_n, d_off, b_rec, b_out, b_tfin, b_stop);
        auto launch_only = [&](int mode) {
            if (mode == 1)
                igs_tile_backward_chunk_launch(W, H, tx_n, d_off, d_gid, d_mx, d_my, d_cA, d_cB, d_cC, d_rad, d_op,
                                               d_r0, d_r1, d_r2, 0, d_dout, dc, dp, dm, dk, da, dh);
            else if (mode == 2)
                igs_rec_bwd_launch(W, H, tx_n, d_off, d_gid, b_rec, d_dout, b_tfin, b_stop, d_mx, d_my, d_cA, d_cB,
                                   d_cC, d_rad, d_op, d_r0, d_r1, d_r2, dc, dp, dm, dk, da, dh);
            else
                raster_kernel_tile_backward<<<(np + 255) / 256, 256>>>(W, H, tx_n, d_off, d_gid, d_mx, d_my, d_cA,
                                                                       d_cB, d_cC, d_rad, d_op, d_r0, d_r1, d_r2, 0,
                                                                       d_dout, dc, dp, dm, dk, da, dh);
        };
        auto bench = [&](int mode, const char* nm) {
            for (int i = 0; i < 5; i++) launch_only(mode);
            ck(cudaDeviceSynchronize(), "sync");
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int i = 0; i < iters; i++) launch_only(mode);
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "evsync");
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  %-12s %8.3f ms  (%.2f ns/pair)\n", nm, ms / iters,
                        (double)ms * 1e6 / ((double)iters * (double)total));
        };
        std::printf("kernel-only timing, %d iters, %d pairs:\n", iters, total);
        bench(0, "ref");
        bench(1, "chunk");
        bench(2, "rec");
        cudaFree(dc); cudaFree(dp); cudaFree(dm); cudaFree(dk); cudaFree(da); cudaFree(dh);
    }
    run(ga, 0);
    run(gb, 1);
    Grad gc;
    run(gc, 2);

    auto cmp = [&](const char* nm, const std::vector<float>& a, const std::vector<float>& b) {
        double mxd = 0, sc = 0, sum = 0;
        int arg = -1;
        for (size_t i = 0; i < a.size(); i++) {
            const double d = std::fabs((double)a[i] - (double)b[i]);
            sum += d;
            sc = std::fmax(sc, std::fabs((double)a[i]));
            if (d > mxd) { mxd = d; arg = (int)i; }
        }
        std::printf("  %-9s maxabs=%.4e  (|ref|max=%.3e, rel=%.2e)  mean=%.2e", nm, mxd, sc,
                    sc > 0 ? mxd / sc : 0.0, sum / (double)a.size());
        if (arg >= 0)
            std::printf("  @%d ref=%.6g got=%.6g", arg, (double)a[arg], (double)b[arg]);
        std::printf("\n");
        return mxd;
    };
    run(gd, 3);
    std::printf("ref vs chunk:\n");
    cmp("dcol", ga.dcol, gb.dcol);
    cmp("dop", ga.dop, gb.dop);
    cmp("dm2d", ga.dm2d, gb.dm2d);
    cmp("dconic", ga.dconic, gb.dconic);
    cmp("dm2d_abs", ga.dm2d_abs, gb.dm2d_abs);
    int hd = 0;
    for (size_t i = 0; i < ga.hit.size(); i++) hd += (ga.hit[i] != gb.hit[i]) ? 1 : 0;
    std::printf("  hit      differing entries=%d\n", hd);
    std::printf("ref vs rec:\n");
    cmp("dcol", ga.dcol, gc.dcol);
    cmp("dop", ga.dop, gc.dop);
    cmp("dm2d", ga.dm2d, gc.dm2d);
    cmp("dconic", ga.dconic, gc.dconic);
    cmp("dm2d_abs", ga.dm2d_abs, gc.dm2d_abs);
    int hd2 = 0;
    for (size_t i = 0; i < ga.hit.size(); i++) hd2 += (ga.hit[i] != gc.hit[i]) ? 1 : 0;
    std::printf("  hit      differing entries=%d\n", hd2);
    std::printf("ref vs chunk_aux:\n");
    cmp("dcol", ga.dcol, gd.dcol);
    cmp("dop", ga.dop, gd.dop);
    cmp("dm2d", ga.dm2d, gd.dm2d);
    cmp("dconic", ga.dconic, gd.dconic);
    cmp("dm2d_abs", ga.dm2d_abs, gd.dm2d_abs);
    int hd3 = 0;
    for (size_t i = 0; i < ga.hit.size(); i++) hd3 += (ga.hit[i] != gd.hit[i]) ? 1 : 0;
    std::printf("  hit      differing entries=%d\n", hd3);
    return 0;
}
