// Pure-CUDA dense GPU helpers for the C++ SfM core (no cuBLAS / cuSOLVER).
//
// The dense linear algebra operations used by the pipeline are implemented here:
//   * half precision NT GEMM (tensor cores via WMMA) for descriptor matching / voting
//   * float32 GEMM (tiled shared-memory SGEMM, with transposes) for normal equations
//   * dense SPD Cholesky factorization + blocked triangular solves on the GPU for camera
//     positioning / bundle adjustment / inverse covariance
//
// All floating point matrices in this file follow the same convention as the original
// cuBLAS/cuSOLVER wrappers: matrices passed to the linear solvers are column-major
// (symmetric matrices look the same in either layout), and the public matmul helpers take
// row-major matrices and map them onto the column-major kernels by transposition.
#include "gpu_ops.h"

#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace fsfm {
namespace {

void ck(cudaError_t e, const char *what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    throw std::runtime_error("CUDA error");
  }
}

// ------------------------------------------------------------------ elementwise kernels

__global__ void k_permute_kp(const float4 *__restrict__ in, float4 *__restrict__ out,
                             const int *__restrict__ ord, int N, int K) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)N * K)
    return;
  out[i] = in[(long long)ord[i]];
}

__global__ void k_permute_desc(const uint8_t *__restrict__ in, __half *__restrict__ out,
                               const int *__restrict__ ord, long long total) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total)
    return; // total = N*K*128
  long long node = i / 128;
  int d = (int)(i % 128);
  long long row = ord[node];
  out[i] = __float2half((float)in[row * 128 + d] * (1.0f / 512.0f));
}

__global__ void k_undistort_kp2(const float4 *__restrict__ kp, float4 *__restrict__ out,
                                const float2 *__restrict__ pp, int N, int K, float k, float h) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)N * K)
    return;
  int im = (int)(i / K);
  float4 a = kp[i];
  float dx = a.x - pp[im].x, dy = a.y - pp[im].y;
  float q = (dx * dx + dy * dy) / (h * h);
  float s = 1.0f / (1.0f + k * q);
  out[i] = make_float4(pp[im].x + dx * s, pp[im].y + dy * s, a.z, a.w);
}

__global__ void k_scale(float *__restrict__ x, long long n, float s) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] *= s;
}

__global__ void k_identity(float *A, int n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (long long)n * n) {
    int r = (int)(i / n), c = (int)(i % n);
    A[i] = (r == c) ? 1.0f : 0.0f;
  }
}

__global__ void k_ba_scale_A(const float *__restrict__ S, const float *__restrict__ s, int n, float lam,
                             float *__restrict__ A) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)n * n)
    return;
  int i = (int)(idx / n), j = (int)(idx % n);
  float v = S[idx] * s[i] * s[j];
  if (i == j)
    v += lam + 1e-6f;
  A[idx] = v;
}

__global__ void k_ba_scale_rhs(const float *__restrict__ rhs, const float *__restrict__ s, int n,
                               float *__restrict__ b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    b[i] = rhs[i] * s[i];
}

__global__ void k_ba_unscale(const float *__restrict__ x, const float *__restrict__ s, int n,
                             float *__restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = x[i] * s[i];
}

__global__ void k_ba_fix(float *__restrict__ S, float *__restrict__ rhs, float *__restrict__ diag,
                         const int *__restrict__ idx, int n) {
  int k = blockIdx.x; // one block per fixed index
  int r = idx[k];
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    S[(size_t)r * n + j] = 0.0f;
    S[(size_t)j * n + r] = 0.0f;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    S[(size_t)r * n + r] = 1.0f;
    rhs[r] = 0.0f;
    diag[r] = 1.0f;
  }
}

// ------------------------------------------------------------------ float32 SGEMM
//
// Column-major C[M,N] = alpha * op(A)[M,K] * op(B)[K,N] + beta * C[M,N]
// TRA: A is stored K x M (op(A) = A^T); otherwise A is M x K.
// TRB: B is stored N x K (op(B) = B^T); otherwise B is K x N.
//
// 64 x 64 block tile, 16 x 16 threads, 4 x 4 outputs per thread, BK = 16.

constexpr int SG_BM = 64;
constexpr int SG_BN = 64;
constexpr int SG_BK = 16;

template <bool TRA, bool TRB>
__global__ void k_sgemm_col(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C,
                            int M, int N, int K, float alpha, float beta, int lda, int ldb, int ldc) {
  __shared__ float As[SG_BK][SG_BM + 1];
  __shared__ float Bs[SG_BK][SG_BN + 1];
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int m0 = blockIdx.x * SG_BM;
  const int n0 = blockIdx.y * SG_BN;
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = 0.0f;

  const int nk = (K + SG_BK - 1) / SG_BK;
  for (int kt = 0; kt < nk; kt++) {
    const int k0 = kt * SG_BK;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const int idx = tid + s * 256;
      const int k = idx / SG_BM;
      const int m = idx - k * SG_BM;
      const int gm = m0 + m, gk = k0 + k;
      float v = 0.0f;
      if (gm < M && gk < K)
        v = TRA ? A[(size_t)gk + (size_t)gm * lda] : A[(size_t)gm + (size_t)gk * lda];
      As[k][m] = v;
      const int n = idx - k * SG_BN;
      const int gn = n0 + n;
      float w = 0.0f;
      if (gn < N && gk < K)
        w = TRB ? B[(size_t)gn + (size_t)gk * ldb] : B[(size_t)gk + (size_t)gn * ldb];
      Bs[k][n] = w;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < SG_BK; k++) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        a[i] = As[k][threadIdx.x + i * 16];
#pragma unroll
      for (int j = 0; j < 4; j++)
        b[j] = Bs[k][threadIdx.y + j * 16];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
          acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int gm = m0 + threadIdx.x + i * 16;
    if (gm >= M)
      continue;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int gn = n0 + threadIdx.y + j * 16;
      if (gn >= N)
        continue;
      const size_t off = (size_t)gm + (size_t)gn * ldc;
      float v = alpha * acc[i][j];
      if (beta != 0.0f)
        v += beta * C[off];
      C[off] = v;
    }
  }
}

bool gemm_f32_col(bool tra, bool trb, int M, int N, int K, float alpha, const float *A, int lda,
                  const float *B, int ldb, float beta, float *C, int ldc) {
  if (M <= 0 || N <= 0 || K < 0)
    return true;
  dim3 block(16, 16);
  dim3 grid((M + SG_BM - 1) / SG_BM, (N + SG_BN - 1) / SG_BN);
  if (tra && trb)
    k_sgemm_col<true, true><<<grid, block>>>(A, B, C, M, N, K, alpha, beta, lda, ldb, ldc);
  else if (tra)
    k_sgemm_col<true, false><<<grid, block>>>(A, B, C, M, N, K, alpha, beta, lda, ldb, ldc);
  else if (trb)
    k_sgemm_col<false, true><<<grid, block>>>(A, B, C, M, N, K, alpha, beta, lda, ldb, ldc);
  else
    k_sgemm_col<false, false><<<grid, block>>>(A, B, C, M, N, K, alpha, beta, lda, ldb, ldc);
  return cudaGetLastError() == cudaSuccess;
}

// ------------------------------------------------------------------ half NT GEMM

// C[M,N] = A[M,K] * B[N,K]^T, half inputs, float accumulation, half output.
// Batched variant uses element strides sA/sB/sC between batches (batch 1: strides 0).

__global__ void k_half_nt_naive(const __half *__restrict__ A, const __half *__restrict__ B,
                                __half *__restrict__ C, int M, int N, int K, long long sA, long long sB,
                                long long sC) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y * blockDim.y + threadIdx.y;
  if (m >= M || n >= N)
    return;
  const long long b = blockIdx.z;
  const __half *Ab = A + b * sA;
  const __half *Bb = B + b * sB;
  __half *Cb = C + b * sC;
  float acc = 0.0f;
  for (int k = 0; k < K; k++)
    acc += __half2float(Ab[(size_t)m * K + k]) * __half2float(Bb[(size_t)n * K + k]);
  Cb[(size_t)m * N + n] = __float2half(acc);
}

// WMMA path: 64x64 block tile, 4 warps, each warp computes a 32x32 tile (2x2 fragments).
// Requires M % 64 == 0, N % 64 == 0, K % 16 == 0 so every fragment load is in bounds and
// 32-byte aligned (K and all row offsets are multiples of 16 halfs).
__global__ void k_half_nt_wmma(const __half *__restrict__ A, const __half *__restrict__ B,
                               __half *__restrict__ C, int M, int N, int K, long long sA, long long sB,
                               long long sC) {
  namespace wmma = nvcuda::wmma;
  const long long batch = blockIdx.z;
  const __half *Ab = A + batch * sA;
  const __half *Bb = B + batch * sB;
  __half *Cb = C + batch * sC;
  const int tid = threadIdx.x; // 128 threads
  const int warp = tid >> 5;
  const int wm = (warp >> 1) * 32;
  const int wn = (warp & 1) * 32;
  const int m0 = blockIdx.x * 64;
  const int n0 = blockIdx.y * 64;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++)
      wmma::fill_fragment(acc[i][j], 0.0f);

  for (int k0 = 0; k0 < K; k0 += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const __half *p = Ab + (size_t)(m0 + wm + i * 16) * K + k0;
      wmma::load_matrix_sync(a[i], p, K);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const __half *p = Bb + (size_t)(n0 + wn + j * 16) * K + k0;
      wmma::load_matrix_sync(b[j], p, K);
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int j = 0; j < 2; j++)
        wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
  }

  __shared__ __align__(32) float sc[64][64];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++)
      wmma::store_matrix_sync(&sc[wm + i * 16][wn + j * 16], acc[i][j], 64, wmma::mem_row_major);
  __syncthreads();
  for (int idx = tid; idx < 4096; idx += 128) {
    const int r = idx >> 6, c = idx & 63;
    const int gm = m0 + r, gn = n0 + c;
    if (gm < M && gn < N)
      Cb[(size_t)gm * N + gn] = __float2half(sc[r][c]);
  }
}

bool half_gemm_nt_impl(const __half *A, const __half *B, __half *C, int batch, int M, int N, int K,
                       long long sA, long long sB, long long sC) {
  if (batch <= 0 || M <= 0 || N <= 0)
    return true;
  if (K <= 0)
    return true;
  const bool wmma_ok = (M % 64 == 0) && (N % 64 == 0) && (K % 16 == 0);
  if (wmma_ok) {
    dim3 grid(M / 64, N / 64, batch);
    k_half_nt_wmma<<<grid, 128>>>(A, B, C, M, N, K, sA, sB, sC);
  } else {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16, batch);
    k_half_nt_naive<<<grid, block>>>(A, B, C, M, N, K, sA, sB, sC);
  }
  return cudaGetLastError() == cudaSuccess;
}

// ------------------------------------------------------------------ GPU Cholesky / triangular solves
//
// Column-major storage; only the lower triangle of A is referenced.
// Blocked right-looking Cholesky with block size CH_NB = 32:
//   factor diagonal block, solve the panel below it, rank-k update the trailing matrix.

constexpr int CH_NB = 32;

// Factor a small b x b SPD block (b <= 32) in place with a single warp.
__global__ void k_chol_diag(float *__restrict__ Ab, int ld, int b, int *__restrict__ info) {
  __shared__ float s[32][33];
  const int t = threadIdx.x;
  for (int idx = t; idx < b * b; idx += 32) {
    const int i = idx % b, j = idx / b;
    s[i][j] = (i >= j) ? Ab[(size_t)i + (size_t)j * ld] : 0.0f;
  }
  __syncwarp();
  for (int j = 0; j < b; j++) {
    float sum = 0.0f;
    for (int k = 0; k < j; k++) {
      const float v = s[j][k];
      sum += v * v;
    }
    if (t == 0) {
      const float d = s[j][j] - sum;
      if (!(d > 0.0f) || isinf(d)) {
        *info = 1;
        s[j][j] = 0.0f;
      } else {
        s[j][j] = sqrtf(d);
      }
    }
    __syncwarp();
    const float diag = s[j][j];
    const float inv = diag > 0.0f ? 1.0f / diag : 0.0f;
    for (int i = j + 1 + t; i < b; i += 32) {
      float dot = 0.0f;
      for (int k = 0; k < j; k++)
        dot += s[i][k] * s[j][k];
      s[i][j] = (s[i][j] - dot) * inv;
    }
    __syncwarp();
  }
  for (int idx = t; idx < b * b; idx += 32) {
    const int i = idx % b, j = idx / b;
    if (i >= j)
      Ab[(size_t)i + (size_t)j * ld] = s[i][j];
  }
}

// Panel solve: X = A21 * L11^{-T} for all rows below the diagonal block.
// One thread per row; L11 is cached in L1 (all threads read the same small block).
__global__ void k_chol_panel(float *__restrict__ A, int n, int kb, int b, int row0, int nrows,
                             const int *__restrict__ info) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= nrows || *info)
    return;
  const int R = row0 + r;
  float x[CH_NB];
  for (int j = 0; j < b; j++) {
    float acc = A[(size_t)R + (size_t)(kb + j) * n];
    for (int m = 0; m < j; m++)
      acc -= x[m] * A[(size_t)(kb + j) + (size_t)(kb + m) * n];
    x[j] = acc / A[(size_t)(kb + j) + (size_t)(kb + j) * n];
  }
  for (int j = 0; j < b; j++)
    A[(size_t)R + (size_t)(kb + j) * n] = x[j];
}

void chol_factor(float *A, int n, int *d_info) {
  for (int kb = 0; kb < n; kb += CH_NB) {
    const int b = std::min(CH_NB, n - kb);
    k_chol_diag<<<1, 32>>>(A + (size_t)kb + (size_t)kb * n, n, b, d_info);
    const int row0 = kb + b;
    const int nrows = n - row0;
    if (nrows <= 0)
      continue;
    const int t = 256;
    k_chol_panel<<<(nrows + t - 1) / t, t>>>(A, n, kb, b, row0, nrows, d_info);
    // Trailing update A22 -= L21 * L21^T.
    float *L21 = A + (size_t)row0 + (size_t)kb * n;
    float *A22 = A + (size_t)row0 + (size_t)row0 * n;
    gemm_f32_col(false, true, nrows, nrows, b, -1.0f, L21, n, L21, n, 1.0f, A22, n);
  }
}

// Solve L X = X for a b x b diagonal block, X is b x nrhs (column-major, ld = ldx).
__global__ void k_trsm_lower_diag(const float *__restrict__ L, int ld, int b, float *__restrict__ X,
                                  int ldx, int nrhs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nrhs)
    return;
  float *x = X + (size_t)c * ldx;
  for (int i = 0; i < b; i++) {
    float s = x[i];
    for (int j = 0; j < i; j++)
      s -= L[(size_t)i + (size_t)j * ld] * x[j];
    x[i] = s / L[(size_t)i + (size_t)i * ld];
  }
}

// Solve L^T X = X for a b x b diagonal block.
__global__ void k_trsm_upper_diag(const float *__restrict__ L, int ld, int b, float *__restrict__ X,
                                  int ldx, int nrhs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nrhs)
    return;
  float *x = X + (size_t)c * ldx;
  for (int i = b - 1; i >= 0; i--) {
    float s = x[i];
    for (int j = i + 1; j < b; j++)
      s -= L[(size_t)j + (size_t)i * ld] * x[j];
    x[i] = s / L[(size_t)i + (size_t)i * ld];
  }
}

void trsm_lower_blocked(const float *L, float *X, int n, int nrhs) {
  if (nrhs <= 0)
    return;
  const int t = 256;
  const int blocks = (nrhs + t - 1) / t;
  for (int kb = 0; kb < n; kb += CH_NB) {
    const int b = std::min(CH_NB, n - kb);
    if (kb > 0) {
      // X[kb:kb+b, :] -= L[kb:kb+b, 0:kb] * X[0:kb, :]
      gemm_f32_col(false, false, b, nrhs, kb, -1.0f, L + kb, n, X, n, 1.0f, X + kb, n);
    }
    k_trsm_lower_diag<<<blocks, t>>>(L + (size_t)kb + (size_t)kb * n, n, b, X + kb, n, nrhs);
  }
}

void trsm_upper_blocked(const float *L, float *X, int n, int nrhs) {
  if (nrhs <= 0)
    return;
  const int t = 256;
  const int blocks = (nrhs + t - 1) / t;
  const int nblk = (n + CH_NB - 1) / CH_NB;
  for (int blk = nblk - 1; blk >= 0; blk--) {
    const int kb = blk * CH_NB;
    const int b = std::min(CH_NB, n - kb);
    const int below = n - (kb + b);
    if (below > 0) {
      // X[kb:kb+b, :] -= L[kb+b:n, kb:kb+b]^T * X[kb+b:n, :]
      const float *L21 = L + (size_t)(kb + b) + (size_t)kb * n;
      gemm_f32_col(true, false, b, nrhs, below, -1.0f, L21, n, X + (kb + b), n, 1.0f, X + kb, n);
    }
    k_trsm_upper_diag<<<blocks, t>>>(L + (size_t)kb + (size_t)kb * n, n, b, X + kb, n, nrhs);
  }
}

int *solver_info() {
  static int *d = nullptr;
  if (!d)
    ck(cudaMalloc(&d, sizeof(int)), "solver_info");
  return d;
}

} // namespace

// ------------------------------------------------------------------ public helpers

void *gpu_alloc(size_t bytes) {
  void *p = nullptr;
  if (bytes) {
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
  }
  return p;
}
void gpu_free(void *p) {
  if (p)
    cudaFree(p);
}
void gpu_h2d(void *d, const void *h, size_t bytes) {
  if (bytes)
    ck(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice), "h2d");
}
void gpu_d2h(void *h, const void *d, size_t bytes) {
  if (bytes)
    ck(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost), "d2h");
}
void gpu_d2d(void *d, const void *s, size_t bytes) {
  if (bytes)
    ck(cudaMemcpy(d, s, bytes, cudaMemcpyDeviceToDevice), "d2d");
}
void gpu_zero(void *d, size_t bytes) {
  if (bytes)
    ck(cudaMemset(d, 0, bytes), "zero");
}
void gpu_sync() { ck(cudaDeviceSynchronize(), "sync"); }

void permute_kp_desc(const float4 *kp_in, float4 *kp_out, const int *ord, int N, int K, const uint8_t *desc_in,
                     __half *desc_out) {
  long long nk = (long long)N * K;
  int t = 256;
  k_permute_kp<<<(unsigned)((nk + t - 1) / t), t>>>(kp_in, kp_out, ord, N, K);
  long long total = nk * 128;
  k_permute_desc<<<(unsigned)((total + t - 1) / t), t>>>(desc_in, desc_out, ord, total);
}

void undistort_kp(const float4 *kp, float4 *out, const float2 *pp, int N, int K, float k, float h) {
  long long nk = (long long)N * K;
  int t = 256;
  k_undistort_kp2<<<(unsigned)((nk + t - 1) / t), t>>>(kp, out, pp, N, K, k, h);
}

void scale_f32(float *x, long long n, float s) {
  int t = 256;
  k_scale<<<(unsigned)((n + t - 1) / t), t>>>(x, n, s);
}

bool half_gemm_nt(const __half *A, const __half *B, __half *C, int M, int N, int K) {
  return half_gemm_nt_impl(A, B, C, 1, M, N, K, 0, 0, 0);
}

bool half_gemm_nt_batched(const __half *A, const __half *B, __half *C, int batch, int M, int N, int K) {
  return half_gemm_nt_impl(A, B, C, batch, M, N, K, (long long)M * K, (long long)N * K, (long long)M * N);
}

bool matmul_f32(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta) {
  // Row-major C[M,N] = alpha A[M,K] B[K,N] + beta C maps to the column-major transpose
  // C^T[N,M] = alpha B^T[N,K] A^T[K,M].
  if (M <= 0 || N <= 0)
    return true;
  return gemm_f32_col(false, false, N, M, K, alpha, B, N, A, K, beta, C, N);
}

bool matmul_f32_abt(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta) {
  // Row-major C[M,N] = alpha A[M,K] B[N,K]^T + beta C maps to
  // C^T[N,M] = alpha B[N,K] A^T[K,M] (B stored column-major is K x N, taken transposed).
  if (M <= 0 || N <= 0)
    return true;
  return gemm_f32_col(true, false, N, M, K, alpha, B, K, A, K, beta, C, N);
}

bool spd_solve(float *A, float *B, int n, int nrhs) {
  if (n <= 0)
    return true;
  int *d_info = solver_info();
  ck(cudaMemsetAsync(d_info, 0, sizeof(int)), "zero info");
  chol_factor(A, n, d_info);
  int info = 0;
  ck(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost), "chol info");
  if (info != 0)
    return false;
  trsm_lower_blocked(A, B, n, nrhs);
  trsm_upper_blocked(A, B, n, nrhs);
  return cudaGetLastError() == cudaSuccess;
}

bool spd_inverse(float *A, float *Inv, int n) {
  if (n <= 0)
    return true;
  int *d_info = solver_info();
  ck(cudaMemsetAsync(d_info, 0, sizeof(int)), "zero info");
  chol_factor(A, n, d_info);
  int info = 0;
  ck(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost), "chol info");
  if (info != 0)
    return false;
  long long nn = (long long)n * n;
  int t = 256;
  k_identity<<<(unsigned)((nn + t - 1) / t), t>>>(Inv, n);
  trsm_lower_blocked(A, Inv, n, n);
  trsm_upper_blocked(A, Inv, n, n);
  return cudaGetLastError() == cudaSuccess;
}

void ba_scale_system(const float *S, const float *rhs, const float *diag, int n, float lam, float *Awork,
                     float *bwork, float *s) {
  std::vector<float> hd(n);
  gpu_d2h(hd.data(), diag, (size_t)n * sizeof(float));
  double sum = 0;
  for (int i = 0; i < n; i++)
    sum += hd[i];
  float epsmean = 1e-20f + (float)(1e-8 * sum / (double)(n > 0 ? n : 1));
  std::vector<float> hs(n);
  for (int i = 0; i < n; i++)
    hs[i] = 1.0f / sqrtf(hd[i] + epsmean);
  gpu_h2d(s, hs.data(), (size_t)n * sizeof(float));
  long long nn = (long long)n * n;
  int t = 256;
  k_ba_scale_A<<<(unsigned)((nn + t - 1) / t), t>>>(S, s, n, lam, Awork);
  k_ba_scale_rhs<<<(n + t - 1) / t, t>>>(rhs, s, n, bwork);
}

void ba_fix_system(float *S, float *rhs, float *diag, const int *idx, int cnt, int n) {
  if (cnt <= 0)
    return;
  k_ba_fix<<<cnt, 256>>>(S, rhs, diag, idx, n);
}

void ba_unscale(const float *x, const float *s, float *out, int n) {
  int t = 256;
  k_ba_unscale<<<(n + t - 1) / t, t>>>(x, s, n, out);
}

} // namespace fsfm
