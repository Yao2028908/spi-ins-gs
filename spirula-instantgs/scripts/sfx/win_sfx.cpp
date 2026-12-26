// win_sfx.cpp — self-extracting launcher for spgs-studio.exe (Windows x64, static, mingw)
//
// File layout of spgs-studio.exe:
//   [this stub PE] [payload.zip (deflate)] [uint64 zip_size LE] [8-byte magic "SPGSZIP1"]
//
// First run: extracts payload.zip into %LOCALAPPDATA%\spgs-studio\<version>\ (cached, marker ".complete").
// Then:
//   spgs-studio.exe                 -> launches spirula.exe (Spirula GUI)
//   spgs-studio.exe gui [args]      -> same
//   spgs-studio.exe <spgs args>     -> runs spgs.exe <args...> with PATH / SPIRULA_BIN / SPGS_IGS_NATIVE set
//   spgs-studio.exe --sfx-info      -> prints bundle version + extraction dir
//
// UTF-8/UTF-16: all paths handled as wide strings; argv is decoded from the wide command line.
// No external DLLs, no runtime, no installer.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cctype>
#include <direct.h>
#include <shellapi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "miniz.h"
}

#ifndef BUNDLE_VERSION
#define BUNDLE_VERSION "0.3.0"
#endif

static const char kMagic[8] = {'S', 'P', 'G', 'S', 'Z', 'I', 'P', '1'};

static std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], n);
    return w;
}

static std::string narrow(const std::wstring& w) {
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

static bool path_exists(const std::wstring& p) {
    return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES;
}

static bool is_dir(const std::wstring& p) {
    DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

// mkdir -p for wide paths (handles '/' and '\\').
static void mkdirs(const std::wstring& path) {
    std::wstring cur;
    for (size_t i = 0; i < path.size(); i++) {
        wchar_t c = path[i];
        cur.push_back(c);
        if ((c == L'\\' || c == L'/') && cur.size() > 1) {
            if (cur.size() == 3 && cur[1] == L':') continue;  // "C:\"
            _wmkdir(cur.c_str());
        }
    }
    if (!path.empty()) _wmkdir(path.c_str());
}

static std::wstring dirname_of(const std::wstring& p) {
    size_t k = p.find_last_of(L"\\/");
    return k == std::wstring::npos ? std::wstring(L".") : p.substr(0, k);
}

static std::wstring self_path() {
    std::vector<wchar_t> buf(1024);
    for (;;) {
        DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD)buf.size());
        if (n == 0) return std::wstring();
        if (n < buf.size() - 1) return std::wstring(buf.data(), n);
        buf.resize(buf.size() * 2);
    }
}

// Extract payload.zip (appended to self) into `target`. Returns true on success.
static bool extract_payload(const std::wstring& self, const std::wstring& target, std::string& err) {
    HANDLE h = CreateFileW(self.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "cannot open self"; return false; }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < 64) { CloseHandle(h); err = "self too small"; return false; }
    unsigned char footer[16];
    LARGE_INTEGER pos; pos.QuadPart = fsz.QuadPart - 16;
    DWORD got = 0;
    if (!SetFilePointerEx(h, pos, nullptr, FILE_BEGIN) || !ReadFile(h, footer, 16, &got, nullptr) || got != 16 ||
        std::memcmp(footer + 8, kMagic, 8) != 0) {
        CloseHandle(h);
        err = "payload footer not found (is this spgs-studio.exe truncated?)";
        return false;
    }
    uint64_t zip_size = 0;
    std::memcpy(&zip_size, footer, 8);
    if (zip_size == 0 || zip_size > (uint64_t)fsz.QuadPart - 16) { CloseHandle(h); err = "bad payload size"; return false; }
    LARGE_INTEGER zpos; zpos.QuadPart = fsz.QuadPart - 16 - (LONGLONG)zip_size;
    std::vector<unsigned char> data((size_t)zip_size);
    if (!SetFilePointerEx(h, zpos, nullptr, FILE_BEGIN)) { CloseHandle(h); err = "seek failed"; return false; }
    size_t total = 0;
    while (total < data.size()) {
        DWORD chunk = (DWORD)std::min<size_t>(data.size() - total, 1u << 24);
        DWORD r = 0;
        if (!ReadFile(h, data.data() + total, chunk, &r, nullptr) || r == 0) { CloseHandle(h); err = "read failed"; return false; }
        total += r;
    }
    CloseHandle(h);

    mz_zip_archive zip;
    std::memset(&zip, 0, sizeof(zip));
    if (!mz_zip_reader_init_mem(&zip, data.data(), data.size(), 0)) { err = "zip init failed"; return false; }
    mz_uint n = mz_zip_reader_get_num_files(&zip);
    mkdirs(target);
    for (mz_uint i = 0; i < n; i++) {
        mz_zip_archive_file_stat st;
        if (!mz_zip_reader_file_stat(&zip, i, &st)) { err = "zip stat failed"; mz_zip_reader_end(&zip); return false; }
        if (mz_zip_reader_is_file_a_directory(&zip, i)) continue;
        std::string name(st.m_filename);
        for (auto& c : name) if (c == '\\') c = '/';
        if (name.find("..") != std::string::npos) continue;  // refuse path traversal
        std::wstring wname = widen(name);
        for (auto& c : wname) if (c == L'/') c = L'\\';
        std::wstring out = target + L"\\" + wname;
        mkdirs(dirname_of(out));
        size_t sz = 0;
        void* buf = mz_zip_reader_extract_to_heap(&zip, i, &sz, 0);
        if (!buf && sz != 0) { err = "extract failed: " + name; mz_zip_reader_end(&zip); return false; }
        FILE* f = _wfopen(out.c_str(), L"wb");
        if (!f) { if (buf) mz_free(buf); err = "cannot write: " + name; mz_zip_reader_end(&zip); return false; }
        size_t wrote = sz ? std::fwrite(buf, 1, sz, f) : 0;
        std::fclose(f);
        if (buf) mz_free(buf);
        if (wrote != sz) { err = "short write: " + name; mz_zip_reader_end(&zip); return false; }
    }
    mz_zip_reader_end(&zip);
    return true;
}

// Quote one argument per the MSVC / CommandLineToArgvW rules.
static void append_arg(std::wstring& cmd, const std::wstring& a) {
    if (!cmd.empty()) cmd.push_back(L' ');
    if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos) { cmd += a; return; }
    cmd.push_back(L'"');
    for (size_t i = 0;; i++) {
        size_t backslashes = 0;
        while (i < a.size() && a[i] == L'\\') { backslashes++; i++; }
        if (i == a.size()) {
            cmd.append(backslashes * 2, L'\\');
            break;
        } else if (a[i] == L'"') {
            cmd.append(backslashes * 2 + 1, L'\\');
            cmd.push_back(L'"');
        } else {
            cmd.append(backslashes, L'\\');
            cmd.push_back(a[i]);
        }
    }
    cmd.push_back(L'"');
}

static int run_child(const std::wstring& exe, const std::vector<std::wstring>& args, bool hide_console) {
    std::wstring cmd;
    append_arg(cmd, exe);
    for (auto& a : args) append_arg(cmd, a);
    STARTUPINFOW si;
    std::memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi;
    std::memset(&pi, 0, sizeof(pi));
    DWORD flags = 0;
    if (hide_console) flags |= CREATE_NO_WINDOW;
    std::vector<wchar_t> mutable_cmd(cmd.begin(), cmd.end());
    mutable_cmd.push_back(L'\0');
    if (!CreateProcessW(exe.c_str(), mutable_cmd.data(), nullptr, nullptr, TRUE, flags, nullptr, nullptr, &si, &pi)) {
        DWORD e = GetLastError();
        std::fprintf(stderr, "spgs-studio: cannot launch %s (error %lu)\n", narrow(exe).c_str(), (unsigned long)e);
        return 127;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return (int)code;
}

static std::wstring get_env(const wchar_t* name) {
    DWORD n = GetEnvironmentVariableW(name, nullptr, 0);
    if (n == 0) return std::wstring();
    std::wstring s((size_t)n, L'\0');
    DWORD got = GetEnvironmentVariableW(name, &s[0], n);
    s.resize(got);
    return s;
}

int main() {
    // UTF-8 arguments decoded from the wide command line.
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return 2;
    std::vector<std::wstring> args;
    for (int i = 0; i < argc; i++) args.push_back(argv[i]);
    LocalFree(argv);

    if (argc >= 2 && (args[1] == L"--sfx-info" || args[1] == L"--sfx-version")) {
        std::printf("spgs-studio %s (Windows self-extracting single file)\n", BUNDLE_VERSION);
        return 0;
    }

    std::wstring self = self_path();
    std::wstring home = get_env(L"SPGS_STUDIO_HOME");
    if (home.empty()) {
        std::wstring local = get_env(L"LOCALAPPDATA");
        if (local.empty()) local = dirname_of(self) + L"\\spgs-studio-data";
        home = local + L"\\spgs-studio\\" + widen(BUNDLE_VERSION);
    }
    std::wstring marker = home + L"\\.complete";
    if (!path_exists(marker)) {
        std::fprintf(stderr, "spgs-studio: first run — extracting payload to %s ...\n", narrow(home).c_str());
        std::wstring tmp = home + L".tmp";
        std::string err;
        if (!extract_payload(self, tmp, err)) {
            std::fprintf(stderr, "spgs-studio: extraction failed: %s\n", err.c_str());
            return 3;
        }
        // move tmp -> home (replace a stale half-extracted dir)
        if (path_exists(home)) {
            std::wstring old = home + L".old";
            MoveFileExW(home.c_str(), old.c_str(), MOVEFILE_REPLACE_EXISTING);
        }
        if (!MoveFileExW(tmp.c_str(), home.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            std::fprintf(stderr, "spgs-studio: cannot finalise extraction at %s\n", narrow(home).c_str());
            return 3;
        }
        FILE* mf = _wfopen(marker.c_str(), L"wb");
        if (mf) { std::fprintf(mf, "spgs-studio %s\n", BUNDLE_VERSION); std::fclose(mf); }
        std::fprintf(stderr, "spgs-studio: extracted.\n");
    }

    // Environment for the children: bundled tools first on PATH, explicit tool paths.
    {
        std::wstring oldpath = get_env(L"PATH");
        std::wstring newpath = home + L";" + oldpath;
        SetEnvironmentVariableW(L"PATH", newpath.c_str());
        SetEnvironmentVariableW(L"SPGS_STUDIO_HOME", home.c_str());
        SetEnvironmentVariableW(L"SPIRULA_BIN", (home + L"\\spirula.exe").c_str());
        SetEnvironmentVariableW(L"SPGS_IGS_NATIVE", (home + L"\\igs-native.exe").c_str());
    }

    const wchar_t* exe_spgs = L"spgs.exe";
    const wchar_t* exe_spirula = L"spirula.exe";

    bool gui_mode = (argc == 1) || (args[1] == L"gui") || (args[1] == L"studio");
    if (gui_mode) {
        // Double-clicked from Explorer: the console we got is ours alone -> hide it.
        DWORD pids[2] = {0, 0};
        if (GetConsoleProcessList(pids, 2) <= 1) FreeConsole();
        std::vector<std::wstring> ga;
        for (size_t i = 2; i < args.size(); i++) ga.push_back(args[i]);
        return run_child(home + L"\\" + exe_spirula, ga, false);
    }
    std::vector<std::wstring> ca;
    for (size_t i = 1; i < args.size(); i++) ca.push_back(args[i]);
    return run_child(home + L"\\" + exe_spgs, ca, false);
}