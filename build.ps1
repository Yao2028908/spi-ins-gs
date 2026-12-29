# Native Windows build of the C++ SfM executable (MSVC + CUDA Toolkit + vcpkg libjpeg-turbo).
# Run from a "x64 Native Tools Command Prompt for VS 2022" (or after ilammy/msvc-dev-cmd):
#   vcpkg install libjpeg-turbo:x64-windows-static
#   pwsh -File build.ps1
param(
  [string]$CudaPath = $env:CUDA_PATH,
  [string]$VcpkgRoot = $env:VCPKG_INSTALLATION_ROOT,
  [string]$Arch = "sm_89",
  [string]$OutDir = "build_win"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
if (-not $CudaPath) { $CudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6" }
if (-not $VcpkgRoot) { $VcpkgRoot = "C:\vcpkg" }
$nvcc = Join-Path $CudaPath "bin\nvcc.exe"
$cudaInc = Join-Path $CudaPath "include"
$cudaLib = Join-Path $CudaPath "lib\x64"
$triplet = "x64-windows-static"
$vcpkgInc = Join-Path $VcpkgRoot "installed\$triplet\include"
$vcpkgLib = Join-Path $VcpkgRoot "installed\$triplet\lib"
if (-not (Test-Path $nvcc)) { throw "nvcc not found at $nvcc (set CUDA_PATH)" }
if (-not (Test-Path (Join-Path $vcpkgInc "turbojpeg.h"))) {
  throw "turbojpeg.h not found in $vcpkgInc; run: vcpkg install 'libjpeg-turbo[turbojpeg]:$triplet'"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$out = (Resolve-Path $OutDir).Path

$clFlags = @("/nologo", "/O2", "/MT", "/EHsc", "/std:c++17", "/utf-8", "/DNOMINMAX", "/D_USE_MATH_DEFINES",
             "/D_CRT_SECURE_NO_WARNINGS", "/Icpp", "/I$cudaInc", "/I$vcpkgInc")
$nvccFlags = @("-O3", "-std=c++17", "-arch=$Arch", "--use_fast_math", "-Xcompiler", "/O2,/MT,/EHsc,/utf-8,/DNOMINMAX")

$objs = @()
function Compile-Cu([string]$src, [string]$name) {
  $obj = Join-Path $out "$name.obj"
  & $nvcc @nvccFlags "-I$cudaInc" "-Icpp" "-c" $src "-o" $obj
  if ($LASTEXITCODE -ne 0) { throw "nvcc failed: $src" }
  $script:objs += $obj
}
function Compile-Cpp([string]$src, [string]$name) {
  $obj = Join-Path $out "$name.obj"
  & cl @clFlags "/c" $src "/Fo$obj"
  if ($LASTEXITCODE -ne 0) { throw "cl failed: $src" }
  $script:objs += $obj
}

# CUDA kernels (csrc/*.cu, ra.cpp) - linked statically into the executable on Windows
foreach ($f in @("sift", "match", "twoview", "ba", "dense")) {
  Compile-Cu "csrc\$f.cu" "csrc_$f"
}
Compile-Cpp "csrc\ra.cpp" "csrc_ra"

# C++ SfM core
Compile-Cu "cpp\gpu_ops.cu" "gpu_ops"
foreach ($f in @("pipeline", "export", "image", "main")) {
  Compile-Cpp "cpp\$f.cpp" "cpp_$f"
}

# link with link.exe (static CRT + static libjpeg-turbo)
$exe = Join-Path $out "flashsfm_sfm.exe"
# every static library vcpkg installed for libjpeg-turbo[turbojpeg] (jpeg, turbojpeg, spng, zlib)
$jpgLibs = Get-ChildItem $vcpkgLib -Filter "*.lib" | ForEach-Object { $_.FullName }
if (-not ($jpgLibs | Where-Object { $_ -match '(?i)turbojpeg' })) {
  throw "TurboJPEG import/static library not found in $vcpkgLib; install libjpeg-turbo[turbojpeg]:x64-windows-static"
}
Write-Host ("vcpkg libs: " + (($jpgLibs | ForEach-Object { Split-Path $_ -Leaf }) -join ", "))
$linkArgs = @("/NOLOGO", "/OUT:$exe", "/LIBPATH:$cudaLib", "/LIBPATH:$vcpkgLib") + $objs +
  @("cublas.lib", "cusolver.lib", "cudart.lib") + $jpgLibs
& link.exe @linkArgs
if ($LASTEXITCODE -ne 0) { throw "link failed" }

# CUDA runtime DLLs needed next to the exe
$patterns = @("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll", "cusolver64_*.dll",
              "cusparse64_*.dll", "nvJitLink*.dll")
foreach ($pat in $patterns) {
  Get-ChildItem (Join-Path $CudaPath "bin") -Filter $pat -ErrorAction SilentlyContinue |
    Copy-Item -Destination $out -Force
}
$zip = Join-Path $out "flashsfm_sfm-windows-x64-cuda12.6.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path $out "flashsfm_sfm.exe"), (Join-Path $out "*.dll") -DestinationPath $zip
Write-Host "built: $exe"
Write-Host "zip:   $zip"
Get-ChildItem $out | Select-Object Name, Length | Format-Table -AutoSize
