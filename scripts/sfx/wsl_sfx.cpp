// wsl_sfx.cpp — Windows single-file launcher that runs the bundled Linux CUDA engine via WSL2.
// Layout: [stub PE][payload.zip][uint64 zip_size LE]["IGSWSL01"]
// First run extracts to %LOCALAPPDATA%\igs-cuda-wsl\<ver>\, then invokes wsl.exe to run the
// Linux CUDA binary inside WSL2 (NVIDIA WSL2 driver provides libcuda.so.1 -> real GPU CUDA).
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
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
#define BUNDLE_VERSION "1.0.0"
#endif
static const char kMagic[8] = {'I','G','S','W','S','L','0','1'};
static std::wstring widen(const std::string& s){ if(s.empty())return std::wstring(); int n=MultiByteToWideChar(CP_UTF8,0,s.c_str(),(int)s.size(),nullptr,0); std::wstring w((size_t)n,L'\0'); MultiByteToWideChar(CP_UTF8,0,s.c_str(),(int)s.size(),&w[0],n); return w; }
static std::string narrow(const std::wstring& w){ if(w.empty())return std::string(); int n=WideCharToMultiByte(CP_UTF8,0,w.c_str(),(int)w.size(),nullptr,0,nullptr,nullptr); std::string s((size_t)n,'\0'); WideCharToMultiByte(CP_UTF8,0,w.c_str(),(int)w.size(),&s[0],n,nullptr,nullptr); return s; }
static bool path_exists(const std::wstring& p){ return GetFileAttributesW(p.c_str())!=INVALID_FILE_ATTRIBUTES; }
static void mkdirs(const std::wstring& path){ std::wstring cur; for(size_t i=0;i<path.size();i++){ wchar_t c=path[i]; cur.push_back(c); if((c==L'\\'||c==L'/')&&cur.size()>1){ if(cur.size()==3&&cur[1]==L':')continue; _wmkdir(cur.c_str()); } } if(!path.empty())_wmkdir(path.c_str()); }
static std::wstring dirname_of(const std::wstring& p){ size_t k=p.find_last_of(L"\\/"); return k==std::wstring::npos?std::wstring(L"."):p.substr(0,k); }
static std::wstring self_path(){ std::vector<wchar_t> buf(1024); for(;;){ DWORD n=GetModuleFileNameW(nullptr,buf.data(),(DWORD)buf.size()); if(n==0)return std::wstring(); if(n<buf.size()-1)return std::wstring(buf.data(),n); buf.resize(buf.size()*2); } }
static std::wstring get_env(const wchar_t* name){ DWORD n=GetEnvironmentVariableW(name,nullptr,0); if(n==0)return std::wstring(); std::wstring s((size_t)n,L'\0'); DWORD got=GetEnvironmentVariableW(name,&s[0],n); s.resize(got); return s; }
static bool extract_payload(const std::wstring& self,const std::wstring& target,std::string& err){
    HANDLE h=CreateFileW(self.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(h==INVALID_HANDLE_VALUE){err="cannot open self";return false;}
    LARGE_INTEGER fsz; if(!GetFileSizeEx(h,&fsz)||fsz.QuadPart<64){CloseHandle(h);err="self too small";return false;}
    unsigned char footer[16]; LARGE_INTEGER pos; pos.QuadPart=fsz.QuadPart-16; DWORD got=0;
    if(!SetFilePointerEx(h,pos,nullptr,FILE_BEGIN)||!ReadFile(h,footer,16,&got,nullptr)||got!=16||std::memcmp(footer+8,kMagic,8)!=0){CloseHandle(h);err="payload footer not found";return false;}
    uint64_t zip_size=0; std::memcpy(&zip_size,footer,8);
    if(zip_size==0||zip_size>(uint64_t)fsz.QuadPart-16){CloseHandle(h);err="bad payload size";return false;}
    LARGE_INTEGER zpos; zpos.QuadPart=fsz.QuadPart-16-(LONGLONG)zip_size;
    std::vector<unsigned char> data((size_t)zip_size);
    if(!SetFilePointerEx(h,zpos,nullptr,FILE_BEGIN)){CloseHandle(h);err="seek failed";return false;}
    size_t total=0; while(total<data.size()){ DWORD chunk=(DWORD)std::min<size_t>(data.size()-total,1u<<24); DWORD r=0; if(!ReadFile(h,data.data()+total,chunk,&r,nullptr)||r==0){CloseHandle(h);err="read failed";return false;} total+=r; }
    CloseHandle(h);
    mz_zip_archive zip; std::memset(&zip,0,sizeof(zip));
    if(!mz_zip_reader_init_mem(&zip,data.data(),data.size(),0)){err="zip init failed";return false;}
    mz_uint n=mz_zip_reader_get_num_files(&zip); mkdirs(target);
    for(mz_uint i=0;i<n;i++){ mz_zip_archive_file_stat st; if(!mz_zip_reader_file_stat(&zip,i,&st)){err="zip stat";mz_zip_reader_end(&zip);return false;}
        if(mz_zip_reader_is_file_a_directory(&zip,i))continue;
        std::string name(st.m_filename); for(auto&c:name)if(c=='\\')c='/';
        if(name.find("..")!=std::string::npos)continue;
        std::wstring wname=widen(name); for(auto&c:wname)if(c==L'/')c=L'\\';
        std::wstring out=target+L"\\"+wname; mkdirs(dirname_of(out));
        size_t sz=0; void* buf=mz_zip_reader_extract_to_heap(&zip,i,&sz,0);
        if(!buf&&sz!=0){err="extract failed";mz_zip_reader_end(&zip);return false;}
        FILE* f=_wfopen(out.c_str(),L"wb"); if(!f){if(buf)mz_free(buf);err="cannot write";mz_zip_reader_end(&zip);return false;}
        size_t wrote=sz?std::fwrite(buf,1,sz,f):0; std::fclose(f); if(buf)mz_free(buf);
        if(wrote!=sz){err="short write";mz_zip_reader_end(&zip);return false;} }
    mz_zip_reader_end(&zip); return true;
}
// C:\Users\... -> /mnt/c/Users/...
static std::string to_wsl_path(const std::wstring& w){
    std::string s=narrow(w); if(s.size()>=2&&s[1]==':'){ char d=(char)tolower(s[0]); s="/mnt/"+std::string(1,d)+s.substr(2); }
    for(auto&c:s)if(c=='\\')c='/';
    return s;
}
int main(){
    int argc=0; LPWSTR* argv=CommandLineToArgvW(GetCommandLineW(),&argc); if(!argv)return 2;
    std::vector<std::wstring> args; for(int i=0;i<argc;i++)args.push_back(argv[i]); LocalFree(argv);
    if(argc>=2&&(args[1]==L"--sfx-info")){ std::printf("igs-cuda-wsl %s (Windows SFX -> WSL2 CUDA)\n",BUNDLE_VERSION); return 0; }
    std::wstring self=self_path();
    std::wstring local=get_env(L"LOCALAPPDATA"); if(local.empty())local=dirname_of(self)+L"\\igs-cuda-wsl-data";
    std::wstring home=local+L"\\igs-cuda-wsl\\"+widen(BUNDLE_VERSION);
    std::wstring marker=home+L"\\.complete";
    if(!path_exists(marker)){
        std::fprintf(stderr,"igs-cuda-wsl: first run - extracting to %s ...\n",narrow(home).c_str());
        std::wstring tmp=home+L".tmp"; std::string err;
        if(!extract_payload(self,tmp,err)){ std::fprintf(stderr,"extract failed: %s\n",err.c_str()); return 3; }
        if(path_exists(home)){ std::wstring old=home+L".old"; MoveFileExW(home.c_str(),old.c_str(),MOVEFILE_REPLACE_EXISTING); }
        if(!MoveFileExW(tmp.c_str(),home.c_str(),MOVEFILE_REPLACE_EXISTING)){ std::fprintf(stderr,"cannot finalise\n"); return 3; }
        FILE* mf=_wfopen(marker.c_str(),L"wb"); if(mf){std::fprintf(mf,"igs-cuda-wsl %s\n",BUNDLE_VERSION);std::fclose(mf);}
        std::fprintf(stderr,"extracted.\n");
    }
    std::string wslhome=to_wsl_path(home);
    // build: wsl.exe --exec bash -lc "cd '<home>' && bash run_wsl.sh <args...>"
    std::string inner="cd '"+wslhome+"' && bash run_wsl.sh";
    for(size_t i=1;i<args.size();i++){ std::string a=narrow(args[i]); inner+=" '"+a+"'"; }
    std::wstring cmd=L"wsl.exe --exec bash -lc \""+widen(inner)+L"\"";
    std::vector<wchar_t> mc(cmd.begin(),cmd.end()); mc.push_back(L'\0');
    STARTUPINFOW si; std::memset(&si,0,sizeof(si)); si.cb=sizeof(si);
    PROCESS_INFORMATION pi; std::memset(&pi,0,sizeof(pi));
    if(!CreateProcessW(L"wsl.exe",mc.data(),nullptr,nullptr,TRUE,0,nullptr,nullptr,&si,&pi)){
        std::fprintf(stderr,"igs-cuda-wsl: WSL2 not available (error %lu).\nInstall WSL2 + Ubuntu + NVIDIA WSL driver, then retry.\n",(unsigned long)GetLastError());
        return 127;
    }
    WaitForSingleObject(pi.hProcess,INFINITE); DWORD code=0; GetExitCodeProcess(pi.hProcess,&code);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread); return (int)code;
}