// Shadow math.h: pull real mingw math.h, then supply glibc-style __signbit/__isnan/__isinf
// as host+device overloads BEFORE CUDA crt/math_functions.hpp needs them.
#ifndef _IGS_WIN_MATH_SHIM_H
#define _IGS_WIN_MATH_SHIM_H
#include_next <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__CUDACC__) || defined(__CUDA__)
__attribute__((device)) __attribute__((host)) static inline int __signbitf(float x){ uint32_t u; memcpy(&u,&x,4); return (int)(u>>31); }
__attribute__((device)) __attribute__((host)) static inline int __signbit(double x){ uint64_t u; memcpy(&u,&x,8); return (int)(u>>63); }
__attribute__((device)) __attribute__((host)) static inline int __signbitl(long double x){ return __signbit((double)x); }
__attribute__((device)) __attribute__((host)) static inline int __isnanf(float x){ return x!=x; }
__attribute__((device)) __attribute__((host)) static inline int __isnan(double x){ return x!=x; }
__attribute__((device)) __attribute__((host)) static inline int __isinff(float x){ uint32_t u; memcpy(&u,&x,4); return (u&0x7fffffffu)==0x7f800000u; }
__attribute__((device)) __attribute__((host)) static inline int __isinf(double x){ uint64_t u; memcpy(&u,&x,8); return (u&0x7fffffffffffffffull)==0x7ff0000000000000ull; }
#endif
#endif
