# spi-ins-gs — Spirula + InstantGS 统一单文件（torch-free）
Spirula GUI/SfM + spgs 胶水 + 原生 InstantGS 训练器 + ffmpeg，封成一个自解压单文件。
- Linux: scripts(build_bundle_native.sh) → spgs-studio-0.4.0.run（CUDA 训练）
- Windows: Actions「build-windows-studio-cuda」→ spgs-studio-0.4.0.exe（CUDA 训练）
  依赖 release tag `prebuilt` 里的 spirula.exe / ffmpeg.exe（已上传）。
- 逐字原版上游引擎: instantgs-native/scripts/build_windows_cuda.bat + build-windows-cuda.yml

## 相机模型支持（native 后端）
`igs-native` 的 native 光栅化器支持三种 COLMAP 相机模型。投影与 3D 链式梯度都在 host 的
`src/raster_cpu.cpp` 里完成，CUDA kernel 只消费已投影好的 `mx/my/conic`，所以 CPU 与 CUDA
两条后端行为一致，加相机模型不需要碰任何 `.cu`。

| COLMAP model | id | 参数 | 用途 |
|---|---|---|---|
| SIMPLE_PINHOLE | 0 | f cx cy | 常规输入 |
| PINHOLE | 1 | fx fy cx cy | 常规针孔 |
| OPENCV_FISHEYE | 5 | fx fy cx cy k1 k2 k3 k4 | Insta360 `.insv` 双鱼眼（θ 多项式畸变） |
| EQUIRECTANGULAR | 17 | W H（fx=fy=0） | 已拼接的 `.360` 等距柱状全景 |

- 只有 `--algo native` 支持 model 5 / 17；`--algo upstream`（verbatim InstantGS 内核）只认针孔，
  遇到宽相机直接报错并提示改用 native。
- 宽相机下自动关闭结构致密化：`structure_densify` 用 `width/(2fx)`，equirect 的 `fx=0` 会除零。
- 鱼眼黑边仍走 `--mask-dir`：圆外像素不该参与 loss。
- 自检：`make gradcheck && ./bin/gradcheck && ./bin/gradcheck e && ./bin/gradcheck f`

## Windows GUI 训练按钮走 InstantGS
`patches/spirula-external-trainer/` 把 spirula 的 Train 按钮改为优先调用同目录的 `igs-native.exe`：
找到就外部训练，并用正则把 `iter/loss/n` 进度回流到 GUI，结束检查 `point_cloud.ply`；找不到才回退到
内置 Vulkan 训练器。构建：`.github/workflows/build-windows-spirula-instantgs.yml`。
Windows 的 `igs-native.exe` 由 `scripts/build_windows_native_cuda.bat` 编 native CUDA 后端（static cudart，
含上述宽相机支持），而不是 verbatim upstream 内核。
