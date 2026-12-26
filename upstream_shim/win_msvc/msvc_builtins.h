#pragma once
// MSVC portability shim (NOT an algorithm change).
//
// The verbatim upstream sources use a couple of GCC bit intrinsics that MSVC
// does not provide:
//   upstream/rasterizer/rasterizer.cpp : __builtin_clz(n)   (getHigherMsb)
// NVIDIA's nvcc front-end handles the device-side __builtin_* itself, so this
// header only matters for the plain C++ translation units compiled by cl.exe;
// the build forces it in with /FI.
#if defined(_MSC_VER)

#include <intrin.h>

static __forceinline int __igs_builtin_clz32(unsigned int n) {
    unsigned long idx;
    return _BitScanReverse(&idx, n) ? (int)(31u - idx) : 32;
}

#ifndef __builtin_clz
#define __builtin_clz(x) __igs_builtin_clz32((unsigned int)(x))
#endif

#ifndef __builtin_ctz
static __forceinline int __igs_builtin_ctz32(unsigned int n) {
    unsigned long idx;
    return _BitScanForward(&idx, n) ? (int)idx : 32;
}
#define __builtin_ctz(x) __igs_builtin_ctz32((unsigned int)(x))
#endif

#endif  // _MSC_VER
