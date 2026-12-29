// cuBLAS / cuSOLVER wrappers and small elementwise kernels for the C++ SfM core.
#include "gpu_ops.h"
#include <cublas_v2.h>
#include <cusolverDn.h>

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

cublasHandle_t cb() {
  static cublasHandle_t h = nullptr;
  if (!h) {
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("cublasCreate failed");
  }
  return h;
}

cusolverDnHandle_t cs() {
  static cusolverDnHandle_t h = nullptr;
  if (!h) {
    if (cusolverDnCreate(&h) != CUSOLVER_STATUS_SUCCESS)
      throw std::runtime_error("cusolverDnCreate failed");
  }
  return h;
}

float *solver_ws(int lwork) {
  static float *ws = nullptr;
  static int cap = 0;
  if (lwork > cap) {
    if (ws)
      cudaFree(ws);
    int n = lwork < 1024 ? 1024 : lwork;
    ck(cudaMalloc(&ws, (size_t)n * sizeof(float)), "solver_ws");
    cap = n;
  }
  return ws;
}

int *solver_info() {
  static int *d = nullptr;
  if (!d)
    ck(cudaMalloc(&d, sizeof(int)), "solver_info");
  return d;
}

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
  if (i < (long long)n * n)
    A[i] = 0.0f;
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n)
    A[t * n + t] = 1.0f;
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

}  // namespace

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
  float al = 1.0f, be = 0.0f;
  // Row-major C[M,N] = A[M,K] B[N,K]^T. Column-major view: C^T(N,M) = B^T(N,K) A^T(K,M).
  cublasStatus_t st = cublasGemmEx(cb(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &al, B, CUDA_R_16F, K, A,
                                   CUDA_R_16F, K, &be, C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS;
}

bool half_gemm_nt_batched(const __half *A, const __half *B, __half *C, int batch, int M, int N, int K) {
  float al = 1.0f, be = 0.0f;
  long long sA = (long long)N * K; // stride (elements) of the B operand batch
  long long sB = (long long)M * K;
  long long sC = (long long)N * M;
  cublasStatus_t st =
      cublasGemmStridedBatchedEx(cb(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &al, B, CUDA_R_16F, K, sA, A,
                                 CUDA_R_16F, K, sB, &be, C, CUDA_R_16F, N, sC, batch, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS;
}

bool matmul_f32(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta) {
  // Row-major C[M,N] = alpha A[M,K] B[K,N] + beta C. Column-major view: C^T(N,M) = alpha B^T(N,K) A^T(K,M)
  cublasStatus_t st = cublasSgemm(cb(), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
  return st == CUBLAS_STATUS_SUCCESS;
}

bool matmul_f32_abt(const float *A, const float *B, float *C, int M, int N, int K, float alpha, float beta) {
  // Row-major C[M,N] = alpha A[M,K] B[N,K]^T + beta C. Column-major view: C^T(N,M) = B[N,K] A[M,K]^T
  cublasStatus_t st = cublasSgemm(cb(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, K, A, K, &beta, C, N);
  return st == CUBLAS_STATUS_SUCCESS;
}

bool spd_solve(float *A, float *B, int n, int nrhs) {
  if (n <= 0)
    return true;
  cusolverDnHandle_t h = cs();
  int lwork = 0;
  cusolverStatus_t st = cusolverDnSpotrf_bufferSize(h, CUBLAS_FILL_MODE_LOWER, n, A, n, &lwork);
  if (st != CUSOLVER_STATUS_SUCCESS)
    return false;
  float *ws = solver_ws(lwork);
  int *dinfo = solver_info();
  int info = 0;
  st = cusolverDnSpotrf(h, CUBLAS_FILL_MODE_LOWER, n, A, n, ws, lwork, dinfo);
  ck(cudaMemcpy(&info, dinfo, sizeof(int), cudaMemcpyDeviceToHost), "potrf info");
  if (st != CUSOLVER_STATUS_SUCCESS || info != 0)
    return false;
  st = cusolverDnSpotrs(h, CUBLAS_FILL_MODE_LOWER, n, nrhs, A, n, B, n, dinfo);
  ck(cudaMemcpy(&info, dinfo, sizeof(int), cudaMemcpyDeviceToHost), "potrs info");
  return st == CUSOLVER_STATUS_SUCCESS && info == 0;
}

bool spd_inverse(float *A, float *Inv, int n) {
  if (n <= 0)
    return true;
  cusolverDnHandle_t h = cs();
  int lwork = 0;
  cusolverStatus_t st = cusolverDnSpotrf_bufferSize(h, CUBLAS_FILL_MODE_LOWER, n, A, n, &lwork);
  if (st != CUSOLVER_STATUS_SUCCESS)
    return false;
  float *ws = solver_ws(lwork);
  int *dinfo = solver_info();
  int info = 0;
  st = cusolverDnSpotrf(h, CUBLAS_FILL_MODE_LOWER, n, A, n, ws, lwork, dinfo);
  ck(cudaMemcpy(&info, dinfo, sizeof(int), cudaMemcpyDeviceToHost), "potrf info");
  if (st != CUSOLVER_STATUS_SUCCESS || info != 0)
    return false;
  long long nn = (long long)n * n;
  int t = 256;
  k_identity<<<(unsigned)((nn + t - 1) / t), t>>>(Inv, n);
  st = cusolverDnSpotrs(h, CUBLAS_FILL_MODE_LOWER, n, n, A, n, Inv, n, dinfo);
  ck(cudaMemcpy(&info, dinfo, sizeof(int), cudaMemcpyDeviceToHost), "potrs info");
  return st == CUSOLVER_STATUS_SUCCESS && info == 0;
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

}  // namespace fsfm
