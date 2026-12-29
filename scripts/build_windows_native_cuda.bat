@echo off
REM ============================================================================
REM  igs-native.exe  Windows CUDA build (v0.5 InstantGS-aligned, glue-compatible
REM  with spgs: `igs-native train ...`). Requires CUDA 12.8+ nvcc + MSVC 2019/2022.
REM  Arch: sm_80/86/89/90/100/120 + compute_100/120 PTX. Static cudart.
REM ============================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0.."
set ROOT=%CD%
set OUT=%ROOT%\build_win_cuda
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%ROOT%\bin" mkdir "%ROOT%\bin"
if "%CUDA_PATH%"=="" set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set NVCC="%CUDA_PATH%\bin\nvcc.exe"
where cl >nul 2>nul
if errorlevel 1 (
  for %%V in (2022 2019) do (
    for %%E in (Community Professional Enterprise BuildTools) do (
      if exist "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" call "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
    )
  )
)
where cl >nul 2>nul || (echo [error] MSVC cl.exe not found & exit /b 1)
set GENCODE=-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_100,code=compute_100 -gencode arch=compute_120,code=compute_120
set HOST=/O2 /std:c++17 /EHsc /fp:precise /DIGS_WITH_CUDA /I"%ROOT%\src"
set NVF=-O3 -std=c++17 -DIGS_WITH_CUDA %GENCODE% -Xcompiler "/O2 /std:c++17 /EHsc /fp:precise" -I"%ROOT%\src"
echo [1/3] nvcc CUDA kernels ...
%NVCC% %NVF% -c "%ROOT%\src\raster_cuda.cu"    -o "%OUT%\raster_cuda.obj"    || exit /b 1
%NVCC% %NVF% -c "%ROOT%\src\structure_cuda.cu" -o "%OUT%\structure_cuda.obj" || exit /b 1
%NVCC% %NVF% -c "%ROOT%\src\train_cuda.cu"     -o "%OUT%\train_cuda.obj"     || exit /b 1
%NVCC% %NVF% -c "%ROOT%\src\loss_cuda.cu"      -o "%OUT%\loss_cuda.obj"      || exit /b 1
%NVCC% %NVF% -c "%ROOT%\src\freq_cuda.cu"      -o "%OUT%\freq_cuda.obj"      || exit /b 1
%NVCC% %NVF% -c "%ROOT%\src\event_cuda.cu"     -o "%OUT%\event_cuda.obj"     || exit /b 1
echo [2/3] cl host (CUDA-enabled) ...
for %%f in (raster_cpu loss pipeline densify colmap_io image_io ply_io train_core upstream structure structure_densify main) do (
  cl /nologo %HOST% /c "%ROOT%\src\%%f.cpp" /Fo"%OUT%\%%f.obj" || exit /b 1
)
echo [3/3] link static cudart ...
%NVCC% -O3 -std=c++17 %GENCODE% -cudart static -Xcompiler "/O2" ^
  "%OUT%\raster_cuda.obj" "%OUT%\structure_cuda.obj" "%OUT%\train_cuda.obj" ^
  "%OUT%\loss_cuda.obj" "%OUT%\freq_cuda.obj" "%OUT%\event_cuda.obj" ^
  "%OUT%\raster_cpu.obj" "%OUT%\loss.obj" "%OUT%\pipeline.obj" "%OUT%\densify.obj" ^
  "%OUT%\colmap_io.obj" "%OUT%\image_io.obj" "%OUT%\ply_io.obj" "%OUT%\train_core.obj" ^
  "%OUT%\upstream.obj" "%OUT%\structure.obj" "%OUT%\structure_densify.obj" "%OUT%\main.obj" ^
  -o "%ROOT%\bin\igs-native.exe" -Xlinker "/STACK:8388608" shell32.lib advapi32.lib || exit /b 1
echo OK %ROOT%\bin\igs-native.exe  (Windows CUDA, glue-compatible)
endlocal