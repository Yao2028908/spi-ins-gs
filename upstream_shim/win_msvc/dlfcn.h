#pragma once
// Windows portability shim for MSVC (NOT an algorithm change).
// The verbatim upstream tensors.cpp loads the CUDA driver via dlopen("libcuda.so.1").
// On Windows we map POSIX dlopen/dlsym onto Win32 LoadLibrary/GetProcAddress and
// translate the driver soname to nvcuda.dll, so upstream compiles UNCHANGED.
#include <windows.h>
#include <string.h>

#ifndef RTLD_NOW
#define RTLD_NOW 0
#endif
#ifndef RTLD_LAZY
#define RTLD_LAZY 0
#endif

static inline void* dlopen(const char* name, int flags) {
    (void)flags;
    const char* win = name;
    if (name && (strcmp(name, "libcuda.so.1") == 0 || strcmp(name, "libcuda.so") == 0))
        win = "nvcuda.dll";
    return (void*)LoadLibraryA(win);
}
static inline void* dlsym(void* handle, const char* symbol) {
    return (void*)GetProcAddress((HMODULE)handle, symbol);
}
static inline int dlclose(void* handle) { return FreeLibrary((HMODULE)handle) ? 0 : 1; }
static inline const char* dlerror() { return "win-dlfcn-shim"; }
