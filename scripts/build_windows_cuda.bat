@echo off
REM ============================================================================
REM  InstantGS-Native  Windows CUDA build (verbatim upstream core, torch-free).
REM  Requires: CUDA Toolkit 12.8+ (nvcc) and Visual Studio 2019/2022 (MSVC).
REM  Run from a "x64 Native Tools Command Prompt for VS" (or let it call vcvars).
REM  Produces: igs-upstream.exe  (static cudart; only NVIDIA driver needed at run).
REM  Arch: sm_80/86/89/90/100/120 + compute_120 PTX (30/40/50系 + Blackwell).
REM ============================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0.."
set ROOT=%CD%
set UP=%ROOT%\upstream
set SHIM=%ROOT%\upstream_shim
set OUT=%ROOT%\build_win
if not exist "%OUT%" mkdir "%OUT%"

if "%CUDA_PATH%"=="" set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set NVCC="%CUDA_PATH%\bin\nvcc.exe"

REM --- locate MSVC if cl not on PATH ---
where cl >nul 2>nul
if errorlevel 1 (
  for %%V in (2022 2019) do (
    for %%E in (Community Professional Enterprise BuildTools) do (
      if exist "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
      )
    )
  )
)
where cl >nul 2>nul || (echo [error] MSVC cl.exe not found. Install VS C++ workload. & exit /b 1)

set GENCODE=-gencode arch=compute_70,code=sm_70 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120
set DEFINES=-DNOMINMAX -DWIN32_LEAN_AND_MEAN -D_USE_MATH_DEFINES -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__
REM MSVC uses the win_msvc shims (dlfcn + __builtin_* intrinsics).  The mingw-only
REM shadow headers under upstream_shim\win (math.h / features.h) rely on
REM #include_next, which cl.exe rejects, so they must stay off the include path.
set INC=-I"%UP%" -I"%SHIM%" -I"%SHIM%\win_msvc" -I"%ROOT%\src" -I"%CUDA_PATH%\include"
set FI=/FI"%SHIM%\win_msvc\msvc_builtins.h"
REM C++20 is required: the verbatim upstream sources use designated initializers.
set HOSTCXX=/O2 /std:c++20 /EHsc /fp:precise
set NVFLAGS=-O3 -std=c++20 --expt-relaxed-constexpr -Xcompiler "/O2 /std:c++20 /EHsc /fp:precise" %GENCODE% %DEFINES% %INC%

echo [1/3] nvcc compile upstream .cu + shim kernels ...
for /r "%UP%" %%f in (*.cu) do (
  %NVCC% %NVFLAGS% -c "%%f" -o "%OUT%\%%~nf.cu.obj" || exit /b 1
)
%NVCC% %NVFLAGS% -c "%SHIM%\aten_shim_kernels.cu" -o "%OUT%\aten_shim_kernels.cu.obj" || exit /b 1

echo [2/3] cl compile upstream .cpp + driver ...
for /r "%UP%" %%f in (*.cpp) do (
  cl /nologo %HOSTCXX% %DEFINES% %INC% %FI% /c "%%f" /Fo"%OUT%\%%~nf.cpp.obj" || exit /b 1
)
cl /nologo %HOSTCXX% %DEFINES% %INC% %FI% /c "%ROOT%\src\upstream_main.cpp" /Fo"%OUT%\upstream_main.obj" || exit /b 1
cl /nologo %HOSTCXX% %DEFINES% %INC% %FI% /c "%ROOT%\src\colmap_io.cpp" /Fo"%OUT%\colmap_io.obj" || exit /b 1

echo [3/3] link (static cudart) ...
REM cmd.exe does not glob, so nvlink would see a literal "*.cu.obj" -- build the list explicitly.
set OBJS=
for %%f in ("%OUT%\*.cu.obj")  do set OBJS=!OBJS! "%%~ff"
for %%f in ("%OUT%\*.cpp.obj") do set OBJS=!OBJS! "%%~ff"
set OBJS=!OBJS! "%OUT%\upstream_main.obj" "%OUT%\colmap_io.obj"
%NVCC% -O3 -std=c++20 %GENCODE% -cudart static -Xcompiler "/O2" ^
  !OBJS! -o "%OUT%\igs-upstream.exe" -Xlinker "/STACK:8388608" || exit /b 1

echo.
echo OK %OUT%\igs-upstream.exe
echo Run: igs-upstream.exe -s ^<COLMAP_scene^> --images images -m out --iterations 1000 --structure-interval 100000 --eval
endlocal