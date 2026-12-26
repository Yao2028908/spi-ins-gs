// aten_shim_kernels.cu — device helpers for the torch-free ATen shim.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include "aten_shim.h"

namespace {
template <class T>
__global__ void kContigCopy(T* __restrict__ dst, const char* __restrict__ src,
                            const int64_t* sizes, const int64_t* strides, int ndim, int64_t numel)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    int64_t rem = i, off = 0;
    for (int d = ndim - 1; d >= 0; --d) {
        int64_t idx = rem % sizes[d];
        rem /= sizes[d];
        off += idx * strides[d];
    }
    dst[i] = *reinterpret_cast<const T*>(src + off);
}

template <class T>
__global__ void kFill(T* p, T v, int64_t n) { int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] = v; }
template <class T>
__global__ void kArange(T* p, int64_t n) { int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] = (T)i; }
template <class D, class S>
__global__ void kCast(D* d, const S* s, int64_t n) { int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] = (D)s[i]; }

inline int blocks(int64_t n) { return (int)((n + 255) / 256); }

template <class T>
void fillT(void* p, double v, int64_t n, bool cuda)
{
    T val = (T)v;
    if (cuda) kFill<T><<<blocks(n), 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>((T*)p, val, n);
    else { T* h = (T*)p; for (int64_t i = 0; i < n; ++i) h[i] = val; }
}
template <class T>
void arangeT(void* p, int64_t n, bool cuda)
{
    if (cuda) kArange<T><<<blocks(n), 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>((T*)p, n);
    else { T* h = (T*)p; for (int64_t i = 0; i < n; ++i) h[i] = (T)i; }
}
template <class T>
void contigT(void* dst, const void* src, const int64_t* sz, const int64_t* st, int nd, int64_t n, bool cuda)
{
    if (cuda) {
        int64_t *d_sz, *d_st;
        cudaMalloc(&d_sz, nd * 8); cudaMalloc(&d_st, nd * 8);
        cudaMemcpy(d_sz, sz, nd * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_st, st, nd * 8, cudaMemcpyHostToDevice);
        kContigCopy<T><<<blocks(n), 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>((T*)dst, (const char*)src, d_sz, d_st, nd, n);
        cudaDeviceSynchronize();
        cudaFree(d_sz); cudaFree(d_st);
    } else {
        T* d = (T*)dst; const char* s = (const char*)src;
        std::vector<int64_t> idx(nd, 0);
        for (int64_t i = 0; i < n; ++i) {
            int64_t off = 0; for (int k = 0; k < nd; ++k) off += idx[k] * st[k];
            d[i] = *reinterpret_cast<const T*>(s + off);
            for (int k = nd - 1; k >= 0; --k) { if (++idx[k] < sz[k]) break; idx[k] = 0; }
        }
    }
}
template <class D, class S>
void castT(void* dst, const void* src, int64_t n, bool cuda)
{
    if (cuda) kCast<D, S><<<blocks(n), 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>((D*)dst, (const S*)src, n);
    else { D* d = (D*)dst; const S* s = (const S*)src; for (int64_t i = 0; i < n; ++i) d[i] = (D)s[i]; }
}
}  // namespace

using c10::ScalarType;

void shimFill(void* p, double value, ScalarType dtype, int64_t numel, bool cuda)
{
    if (numel == 0) return;
    switch (dtype) {
        case ScalarType::Byte: fillT<uint8_t>(p, value, numel, cuda); break;
        case ScalarType::Char: fillT<int8_t>(p, value, numel, cuda); break;
        case ScalarType::Short: fillT<int16_t>(p, value, numel, cuda); break;
        case ScalarType::Int: fillT<int32_t>(p, value, numel, cuda); break;
        case ScalarType::Long: fillT<int64_t>(p, value, numel, cuda); break;
        case ScalarType::Float: fillT<float>(p, value, numel, cuda); break;
        case ScalarType::Double: fillT<double>(p, value, numel, cuda); break;
        case ScalarType::Bool: fillT<uint8_t>(p, value, numel, cuda); break;
        case ScalarType::Half: fillT<uint16_t>(p, value, numel, cuda); break;
    }
    if (cuda) cudaDeviceSynchronize();
}
void shimArange(void* p, int64_t numel, ScalarType dtype, bool cuda)
{
    if (numel == 0) return;
    switch (dtype) {
        case ScalarType::Long: arangeT<int64_t>(p, numel, cuda); break;
        case ScalarType::Int: arangeT<int32_t>(p, numel, cuda); break;
        case ScalarType::Float: arangeT<float>(p, numel, cuda); break;
        case ScalarType::Double: arangeT<double>(p, numel, cuda); break;
        default: arangeT<int64_t>(p, numel, cuda); break;
    }
    if (cuda) cudaDeviceSynchronize();
}
void shimContigCopy(void* dst, const void* src, const int64_t* sizes, const int64_t* strides,
                    int64_t offset, size_t elem, int ndim, int64_t numel, bool cuda)
{
    if (numel == 0) return;
    const char* s = (const char*)src + offset * elem;
    switch (elem) {
        case 1: contigT<uint8_t>(dst, s, sizes, strides, ndim, numel, cuda); break;
        case 2: contigT<uint16_t>(dst, s, sizes, strides, ndim, numel, cuda); break;
        case 4: contigT<uint32_t>(dst, s, sizes, strides, ndim, numel, cuda); break;
        case 8: contigT<uint64_t>(dst, s, sizes, strides, ndim, numel, cuda); break;
    }
}
void shimCast(void* dst, const void* src, ScalarType from, ScalarType to, int64_t numel, bool cuda)
{
    if (numel == 0) return;
    // only the float-family conversions used upstream (half/float -> double)
    if (from == ScalarType::Float && to == ScalarType::Double) castT<double, float>(dst, src, numel, cuda);
    else if (from == ScalarType::Double && to == ScalarType::Float) castT<float, double>(dst, src, numel, cuda);
    else if (from == ScalarType::Half && to == ScalarType::Float) castT<float, uint16_t>(dst, src, numel, cuda);
    else if (from == ScalarType::Long && to == ScalarType::Double) castT<double, int64_t>(dst, src, numel, cuda);
    else if (from == ScalarType::Int && to == ScalarType::Long) castT<int64_t, int32_t>(dst, src, numel, cuda);
    else if (from == ScalarType::Long && to == ScalarType::Int) castT<int32_t, int64_t>(dst, src, numel, cuda);
    else if (from == to) { if (cuda) cudaMemcpy(dst, src, numel * c10::scalarTypeSize(from), cudaMemcpyDeviceToDevice); else std::memcpy(dst, src, numel * c10::scalarTypeSize(from)); }
    if (cuda) cudaDeviceSynchronize();
}