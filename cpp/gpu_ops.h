// GPU helpers used by the C++ SfM core: self-contained CUDA kernels for GEMM, SPD Cholesky /
// triangular solves and a few small elementwise operations (no cuBLAS / cuSOLVER dependency).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace fsfm {

// memory (all synchronous copies on the default stream; the buffer must be large enough)
void *gpu_alloc(size_t bytes);
void gpu_free(void *p);
void gpu_h2d(void *d, const void *h, size_t bytes);
void gpu_d2h(void *h, const void *d, size_t bytes);
void gpu_d2d(void *d, const void *s, size_t bytes);
void gpu_zero(void *d, size_t bytes);
void gpu_sync();

// SIFT post-processing: sort each photo's keypoints/descriptors by the order index and scale descriptors by 1/512
// kp_in [N*K] float4, desc_in [N*K*128] uint8 -> kp_out [N*K] float4, desc_out [N*K*128] __half
void permute_kp_desc(const float4 *kp_in, float4 *kp_out, const int *ord, int N, int K, const uint8_t *desc_in,
                     __half *desc_out);

// pinhole inverse lens distortion: kp[..., :2] = pp + (x - pp) / (1 + k * |x-pp|^2 / h^2)
void undistort_kp(const float4 *kp, float4 *out, const float2 *pp, int N, int K, float k, float h);

void scale_f32(float *x, long long n, float s);

// Row-major GEMM helpers; C = alpha * op(A) * op(B) + beta * C is only used as
// "gemm_nt" (A B^T) and "matmul" (A B) below.
bool half_gemm_nt(const __half *A, const __half *B, __half *C, int M, int N, int K);
// batched row-major C[b] = A[b] B[b]^T, A[b] M x K, B[b] N x K, C[b] M x N
bool half_gemm_nt_batched(const __half *A, const __half *B, __half *C, int batch, int M, int N, int K);
bool matmul_f32(const float *A, const float *B, float *C, int M, int N, int K, float alpha = 1.0f,
                float beta = 0.0f);
// row-major C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C
bool matmul_f32_abt(const float *A, const float *B, float *C, int M, int N, int K, float alpha = 1.0f,
                    float beta = 0.0f);

// Dense symmetric positive definite solves on the GPU (column-major; symmetric matrices are unchanged by the view)
// A: n*n (overwritten by the Cholesky factor), B: n*nrhs column-major (overwritten by the solution)
bool spd_solve(float *A, float *B, int n, int nrhs);
// A: n*n symmetric (overwritten by the factor), Inv: n*n output (symmetric, row/column-major identical)
bool spd_inverse(float *A, float *Inv, int n);

// Bundle adjustment system helpers: Awork = diag(s) S diag(s) + (lam + 1e-6) I, bwork = rhs * s,
// s_i = rsqrt(diag_i + eps * mean(diag) + 1e-20)
void ba_scale_system(const float *S, const float *rhs, const float *diag, int n, float lam, float *Awork,
                     float *bwork, float *s);
void ba_fix_system(float *S, float *rhs, float *diag, const int *idx, int cnt, int n);
void ba_unscale(const float *x, const float *s, float *out, int n);

}  // namespace fsfm
