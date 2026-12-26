# spi-ins-gs — Spirula + InstantGS 统一单文件（torch-free）
Spirula GUI/SfM + spgs 胶水 + 原生 InstantGS 训练器 + ffmpeg，封成一个自解压单文件。
- Linux: scripts(build_bundle_native.sh) → spgs-studio-0.4.0.run（CUDA 训练）
- Windows: Actions「build-windows-studio-cuda」→ spgs-studio-0.4.0.exe（CUDA 训练）
  依赖 release tag `prebuilt` 里的 spirula.exe / ffmpeg.exe（已上传）。
- 逐字原版上游引擎: instantgs-native/scripts/build_windows_cuda.bat + build-windows-cuda.yml
