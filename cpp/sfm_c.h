// C ABI of the CUDA kernels compiled into flashsfm/libflashsfm.so (csrc/*.cu, csrc/ra.cpp).
// Declared here so the C++ core does not depend on Python or ctypes.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {
void *fs_sift_create(int B, int W, int H, int K);
void fs_sift_destroy(void *p);
void fs_sift_run(void *p, const uint8_t *img, const int2 *size, int n, int imgBase, float4 *kp, uint8_t *desc,
                 int *cnt, float peak, float edge, int maxOri);

void fs_vote(const uint16_t *S, int k, int stride, int na, int nb, int ia, int ib, int N, const int *cnt, int *votes,
             float ratio, float maxd);
void fs_match(const uint16_t *S, int K, int P, int p0, const int2 *pairs, const int *cnt, unsigned *best,
              unsigned *col, int2 *match, int *nm, int M, float ratio, float maxd);

void fs_twoview(const float4 *kp, const float *foc, const float2 *pp, const int2 *pairs, const int2 *match,
                const int *nm, int P, int K, int M, float thr, int hyps, float *R, float *t, int *ninl, float *ang,
                float *score, uint8_t *inl, const int *sel, float fscale, const float *fsv, int fisheye, float fdist);

int fs_rotavg(int N, int P, const int *pairs, const float *Rel, const float *w, float *Rout, unsigned char *reg,
              float *err, float sigmaDeg, int l1, int gm);

void fs_tracks(int *L, int n, const int2 *pairs, const int2 *match, const uint8_t *inl, const int *nm,
               const uint8_t *use, int K, int M, int P);

void fs_ba_mode(int m);
void fs_ba_build(const int *ptr, const int *oc, const float2 *xy, const float *R, const float *c, const float *intr,
                 const int *ci, const float2 *pp, const float *X, int nt, int N, int n, float lam, float scale,
                 float *S, float *rhs, float *diag, float *Wo, float *Vi, double *cost, float *Z, int nd);
void fs_ba_update(const int *ptr, const int *oc, const int *ci, int nt, int N, int G, const float *dx,
                  const float *Wo, const float *Vi, const float *R, const float *c, const float *intr,
                  const float *X, float *R2, float *c2, float *intr2, float *X2);
void fs_triangulate(const int *ptr, const int *oc, const float2 *xy, const float *R, const float *c, const float *intr,
                    const int *ci, const float2 *pp, int nt, float scale, int iters, int init, float *X);
void fs_stats(const int *ptr, const int *oc, const float2 *xy, const float *R, const float *c, const float *intr,
              const int *ci, const float2 *pp, const float *X, int nt, float thr, uint8_t *keep, int *len,
              float *cosang, float *err);
}
