// glibc math builtins that CUDA crt headers expect but mingw lacks. Device+host overloads.
#ifndef _IGS_CUDA_MATH_SHIM_H
#define _IGS_CUDA_MATH_SHIM_H
#include <cstdint>
#include <cstring>
__device__ __host__ inline int __signbitf(float x){ uint32_t u; memcpy(&u,&x,4); return (u>>31)&1; }
__device__ __host__ inline int __signbit(double x){ uint64_t u; memcpy(&u,&x,8); return (u>>63)&1; }
__device__ __host__ inline int __signbitl(long double x){ return __signbit((double)x); }
__device__ __host__ inline int __isnanf(float x){ return x!=x; }
__device__ __host__ inline int __isnan(double x){ return x!=x; }
__device__ __host__ inline int __isinff(float x){ uint32_t u; memcpy(&u,&x,4); return ((u&0x7fffffffu)==0x7f800000u); }
__device__ __host__ inline int __isinf(double x){ uint64_t u; memcpy(&u,&x,8); return ((u&0x7fffffffffffffffull)==0x7ff0000000000000ull); }
#endif
