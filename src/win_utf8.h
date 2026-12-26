// win_utf8.h — UTF-8 path helpers (tiny portable shim).
//
// On Windows, narrow paths (fopen/stat/mkdir) are interpreted in the ANSI code
// page, so "C:\Users\张三\..." breaks as soon as it is not pure ASCII.  All
// file I/O in igs-native goes through these helpers: on Windows every path is
// widened from UTF-8 to UTF-16 and handled with the wide-char API; on POSIX
// they are plain pass-throughs.
#pragma once

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <shellapi.h>

// MSVC's <sys/stat.h> lacks the POSIX S_ISREG / S_ISDIR macros.
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif

inline std::wstring igs_win_widen(const char* s) {
    if (!s || !*s) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring w((size_t)(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &w[0], n);
    return w;
}

inline FILE* igs_fopen(const char* path, const char* mode) {
    std::wstring wp = igs_win_widen(path), wm = igs_win_widen(mode);
    if (wp.empty() || wm.empty()) return nullptr;
    return _wfopen(wp.c_str(), wm.c_str());
}

// Fills the fields callers look at (st_mode for S_ISREG / S_ISDIR).
inline int igs_stat(const char* path, struct stat* st) {
    std::wstring w = igs_win_widen(path);
    DWORD a = w.empty() ? INVALID_FILE_ATTRIBUTES : GetFileAttributesW(w.c_str());
    if (a == INVALID_FILE_ATTRIBUTES) return -1;
    std::memset(st, 0, sizeof(*st));
    st->st_mode = (a & FILE_ATTRIBUTE_DIRECTORY) ? (unsigned short)_S_IFDIR : (unsigned short)_S_IFREG;
    return 0;
}

inline int igs_mkdir(const char* path) {
    std::wstring w = igs_win_widen(path);
    if (w.empty()) return -1;
    return _wmkdir(w.c_str());
}

// Replace argc/argv with UTF-8 copies decoded from the wide command line, and
// switch the console to UTF-8 so Chinese output/paths print correctly.
inline void igs_utf8_argv(int& argc, char**& argv, std::vector<std::string>& store, std::vector<char*>& ptrs) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    int n = 0;
    LPWSTR* w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!w || n <= 0) return;
    store.clear();
    store.reserve((size_t)n);
    for (int i = 0; i < n; i++) {
        int len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s(len > 0 ? (size_t)(len - 1) : 0, '\0');
        if (len > 1) WideCharToMultiByte(CP_UTF8, 0, w[i], -1, &s[0], len, nullptr, nullptr);
        store.push_back(std::move(s));
    }
    LocalFree(w);
    ptrs.clear();
    ptrs.reserve((size_t)n);
    for (auto& s : store) ptrs.push_back(&s[0]);
    argc = n;
    argv = ptrs.data();
}
#else
inline FILE* igs_fopen(const char* path, const char* mode) { return std::fopen(path, mode); }
inline int igs_stat(const char* path, struct stat* st) { return ::stat(path, st); }
inline int igs_mkdir(const char* path) { return ::mkdir(path, 0755); }
inline void igs_utf8_argv(int&, char**&, std::vector<std::string>&, std::vector<char*>&) {}
#endif