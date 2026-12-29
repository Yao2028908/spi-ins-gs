# spi-ins-gs 算子提速研究（RTX 4090 D 实测）

仓库：`https://github.com/Yao2028908/spi-ins-gs`（v0.6.1，克隆走 gh-proxy 镜像）
测试机：AutoDL 单卡 **RTX 4090 D 24 GB**，CUDA 13.0.88；`make cuda CUDA_GENCODE="-gencode arch=compute_89,code=sm_89"` 单架构编译约 41 s。
配套补丁：`spi-ins-gs-perf.patch`。

> **测量条件**：测量期间同一块 GPU 上一直有另一个 `flashsfm` 作业（约 25–30% 占用，5.5 GB）在跑，且会自行重启。
> 所以本报告所有 before/after 都是**同一时段、同一份二进制、只用环境变量切开关**取到的，比值可信、绝对毫秒数偏高。
> `ncu` 因 `ERR_NVGPUCTRPERM` 无权限，所有归因都靠"编译期消融 + 分段计时"，不是靠性能计数器。

---

## 0. 结论先行

| 场景 | 原始代码 | 本轮之后 | 加速 |
|---|---|---|---|
| 1920×1080, N=200k（322 高斯/tile） | **59.4 ms/view** | **5.67 ms/view** | **10.5×** |
| 3840×2160, N=500k（706 高斯/tile） | **226.0 ms/view** | **18.93 ms/view** | **12×** |

拆到算子级（同场次对照，只切开关）：

| 算子 | 1080p 原始 → 现在 | 4K 原始 → 现在 |
|---|---|---|
| loss | 26.97 → **0.25 ms**（108×） | 110.0 → **0.78 ms**（141×） |
| backward | 28.7 → **3.77 ms**（7.6×） | 102 → **13.9 ms**（7.3×） |
| forward / chain / project 等 | 未动（合计 < 2.5 ms） | 未动（合计 < 4 ms） |

两刀切在两个不同的病根上：loss 是**kernel 启动数 + fp64 原子**（第 3 节），backward 是**每像素散点全局原子 + 逐像素串行**（第 4 节）。
全部改动都过数值对拍：单步梯度逐字段相对误差 1e-6 量级，`make check` 全绿，训练收敛到小数第 6 位一致。

---

## 1. 先修 bug：tile 前缀和的 off-by-one（不修基线必崩）

现象：`/root/w12`（12 帧 INSV / 72 张 256² 立方体面 / 4375 高斯）跑 `--algo upstream --backend cuda` 必崩，`compute-sanitizer` 指向 `k_tfill` 越界写。

根因：`view_step` 里两处
`cub::DeviceScan::ExclusiveSum(..., s.tcnt, s.toff + 1, ntiles)`。
ExclusiveSum 写到 `d_out[i] = 前 i 项和`，写得下 `ntiles+1` 个值、但**只保证 `d_out[n]` 是总和**；传 `ntiles` 当元素个数时，`toff[ntiles]` 这一格没有被写入，仍是上一帧的旧值（实测 tcnt 总和 7145 vs total 6595，差 550 个 pair）。
改成 `InclusiveSum` 并右移一格后正常（补丁里带中文注释）。

---

## 2. 热点在哪：先装分段计时器

`IGS_PROFILE=1`（`IGS_PROFILE_EVERY=N` 每 N 帧打印一次）把 `view_step` 切成 11 段：
`project → sort_depth → tile_count → tile_scan → tile_fill → tile_sort → forward → loss → backward → chain → stats`。
热点一眼可见：**loss 和 backward 吃掉 85% 以上**，其余各项都在 1 ms 内。

---

## 3. 优化一：loss 从 66 次 kernel 启动 + 每像素 fp64 原子 → 1 个 SMEM 融合 kernel（130×+）

### 原实现为什么慢（三个叠加）

1. **66 次 kernel 启动**：22 个 kernel × 3 个颜色通道，每个都只处理一个 256 线程/块的薄活；
2. **每像素 fp64 原子**：`atomicAdd(double*)` 在 4090 上吞吐只有 fp32 原子的约 1/32，而每个像素每通道至少一次；
3. 每个通道都要把整幅图重新读一遍（3 次全图 DRAM 往返）。

### 新实现（`src/loss_cuda.cu`，`k_loss_fused`）

一个 16×16 的块管一个 loss tile，**三个通道一次算完**，中间量全在 SMEM：

- 前向平面 16×16 + 每边 2 像素 halo = **20×20 SMEM**（零填充边界，保证 tile 内 5×5 窗口的 bilinear/sobel 与整图一致）；
- 梯度平面独立 18×18，由 68 个指定线程**重算 1 像素边界环**；
- 每个 block 只在最后对 `dz` 做一次 warp→SMEM→**每块一次 fp64 原子**（原来是每像素一次）。

### 踩到的坑（值得记下来）

**只清 halo 会丢掉邻块的梯度贡献。** 第一版把梯度平面的边界当"清零即可"，结果 `d_img` 误差 80.85（相对 1.0）。
正确做法是：边界环必须用邻域像素的**真实 d_out** 重新算一遍贡献，而不是置零。改完 d_img 相对误差降到 7.8e-8。

### 数值与速度（`tools/loss_check`，随机数据 + 非 16 倍数尺寸）

| 尺寸 | loss 相对误差 | d_img 相对误差 |
|---|---|---|
| 63×41 | 2.2e-9 | 7.8e-8 |
| 1920×1080 | 3.5e-11 | 1.2e-7 |

loss 本身 **26.97 → 0.21 ms（130×）@1080p**、**110.0 → 0.80 ms（138×）@4K**。旧链保留在 `IGS_LOSS_LEGACY=1` 下做 A/B。

---

## 4. 优化二：backward 从"逐像素散点原子"改成"分块转置"（7.3–7.6×）

### 4.1 先定量确认瓶颈，再动手

原始 backward 是"一个线程一个像素，沿该 tile 的高斯链表走一遍，每个混合项对 11 个梯度缓冲各发一次全局原子"。
4K、N=500k 时 22.86M pair × 每 pair 11 次原子 ≈ 2.5e8 次，而地址只有 500k 个分量 —— 同地址被同 tile 的 256 个线程反复撞。

消融（编译期开关，同一份代码只关掉某些成分）：

| 变体 | backward @4K |
|---|---|
| 原样 | 73.0 ms |
| 去掉全部全局原子（保留数学） | **9.07 ms** |
| 去掉 5 层 warp shuffle 归约 | 21.9 ms |
| 去掉整个前向 pass1 | 73.1 ms（≈0，被 pass2 的延迟完全掩盖） |

结论：**原子与归约就是全部（合计 > 85%），数学（expf、local-memory 栈、除法反推）都不是瓶颈**。
另外单独测过：把 96 项栈数组改成 `T_before = T_after/(1-α)` 反推，20.84 vs 20.67 ms，无差别。

顺带否掉一版"块内 SMEM 原子归约"（`src/raster_bwd_smem.cuh`，`IGS_BWD_SMEM=1`）：
空载 1080p 29.7→20.7（+30%），但 4K 退化到 105.9 ms、有旁载时 4K 147.5 ms。
原因：256 个线程撞同一 slot 时 SMEM 原子同样按 bank 串行，只是把 L2 冲突搬到 SMEM；11 字段 × 896 slot = 42 KB 还把 occupancy 压到 2 block/SM。

### 4.2 新实现：一个 block 一个 tile，按 slot 转置（`src/raster_bwd_chunk.cuh`）

核心：**tile 的高斯链表是 256 个像素共享的**，所以不要再"每像素各走一遍"，而是**所有像素同一时刻处理同一个 slot**：

1. **pass 1（纯前向，无梯度）**：算出每个像素在**每个 chunk 边界**的透射率 `Tbnd[nchunk+1][256]`、break 位置 `stp`、以及每个 slot 的命中位（`hf[slot]`）；
2. **pass 2（从最后一个 chunk 倒着走，chunk 内 slot 也倒着走）**：`T_before` 用 `T_after/(1-α)` 反推，11 个偏导留在寄存器；
3. **归约**：11 个字段写进 SMEM `sred[11][256]`，8 个 warp **分摊 11 个字段**（每 warp 管 1–2 个），每 lane 先合 8 个像素、再 5 次 shuffle → **整个 block 每 slot 只发 11 次原子**（原来 2816 次）；
4. **空 slot 直接跳过**：`hf[slot]==0` 说明这个 slot 对 tile 内 256 个像素全无贡献，整 block 一起跳过（`continue` 在所有线程上一致，跳过是安全的），连两次 `__syncthreads()` 都省了。

### 4.3 三个 bug，每个都让结果"看起来能跑但其实是错的"

**（a）`Tbnd` 边界只在"当前 slot 被接受"时才写。**
第一版把边界写入放在"接受分支"里。如果某个 chunk 的最后一个 slot 恰好没通过接受测试（`a < 1/255` 或 `power > 0`），这个边界就**永远不会被写**，而循环结束后的补填 `for (c = wb+1; c<=nchunk; c++) Tbnd[c] = T` 会用**链尾的 T** 覆盖它 —— 于是反推出来的 `T_before` 系统性偏小。
症状极具辨识度：**11 个梯度字段的相对误差是同一个数（0.872）** —— 只可能是某个标量整体缩放。单像素模式（只让 (0,0) 有 d_out）一测就露馅。
修法：改成按 chunk 外层循环，**每个 chunk 结束无条件写一次边界**。

**（b）`__shfl_down_sync` 被包在 `if (work)` 里。**
`work = inside && d_out 非零`，图外像素和 d_out 全零的像素直接不进 pass2 循环，于是 warp 里只有部分 lane 到达 shuffle → 归约结果错乱（3.3e-5 级，比 (a) 隐蔽得多）。
修法：**所有线程都进循环**，把条件改成 `if (work && k < stp)`，不满足时寄存器保持 0。

**（c）构建系统坑（不是代码 bug，但浪费了三轮测试）。**
`Makefile` 的 `HDRS := $(wildcard src/*.h) src/raster_kernel.cuh` 只列了一个 `.cuh`，新增的 `raster_bwd_chunk.cuh` 改了**不会触发重编**；`bench_ops` 还走独立的 `bin/bench_train_cuda.o`，`make bench_ops` 也不会因为头文件变化而重建。
结果就是：改完代码、跑出来数字一模一样，反复怀疑算法。已改成 `$(wildcard src/*.cuh)`。

### 4.4 验收

| 检查 | 结果 |
|---|---|
| `tools/bwd_ab`（合成场景，逐字段对拍 ref） | dcol/dop/dm2d/dconic/dm2d_abs 相对误差 **1e-6 ~ 5e-6**，`hit` 位**完全一致** |
| 训练 `/root/w12` 61 iter 首末 loss | chunk **0.434496** vs ref **0.434497** |
| `make check`（15 项） | 全绿：`KERNEL_SIM` / `TILE_CHECK` / `PLY_CHECK` / `GRADCHECK` / `DENSIFY` / `SMOKE` / `upstream_check` / `structure_check` 全 PASS |

剩下 1e-6 级的差异来自 fp32 求和顺序（原子加法本来也是顺序不确定的），不是算法差异。

### 4.5 三轮迭代的速度曲线（同一场景）

| 版本 | 4K backward | 1080p backward | 做了什么 |
|---|---|---|---|
| 原始（逐像素 + 11 原子/项） | 102 ms | 28.7 ms | — |
| chunk 基础版（8 warp × 55 shuffle） | 78.9 ms | 10.48 ms | 原子 2816 → 88 /slot |
| + 转置归约（8 warp 分摊 11 字段） | 48.1 ms | 7.32 ms | shuffle 440 → 55 /slot，原子 88 → 11 |
| + 空 slot 跳过 | **13.9 ms** | **3.77 ms** | 真实场景约 2/3 的 slot 对整 tile 无贡献，直接跳过 |

**空 slot 跳过是收益最大的一步**（48.1 → 13.9）：链表是按"高斯圆盘与 tile 相交"粗筛的，4K 下平均 705 个 slot 里只有约 1/3 有像素真正命中。

纯 kernel 计时（`tools/bwd_ab ... iters`，合成数据，不含 memset/D2H）：1080p 规模 3.62M pair，ref 40.6 ms → chunk 5.77 ms（**7.0×**）。

### 4.6 还能不能继续压

现在 4K backward 13.9 ms ≈ **每命中 slot 3.5 ns**（block 级），已经贴近"每 slot 两次 `__syncthreads()` + 11 次原子"的下限（`pass1` 单独只占 12%：P1ONLY 3.44 ms vs FULL 29.8 ms@同时段）。
要再往下只有两条路，收益都在 10–20% 量级：

- `sred` 双缓冲 → 把每 slot 的 2 次同步压到 1 次；代价是 SMEM +11 KB（需同时把 `IGS_BWD_C` 从 128 提到 256 把 `Tbnd` 压回 4 KB，才能保住 3 block/SM）；
- 链表按 tile 内 4×4 子块再分桶，进一步减少"命中 slot"数；代价是改动 `k_tfill` 的输出结构，风险和回归面都大。

再往下（深度排序键 64→32 bit、adam 的 `powf`、`total` 的 D2H 阻塞同步）合计 <0.5 ms，性价比太低，不做。

---

## 5. 顺手确认"不用管"的部分

| 项 | 实测 | 结论 |
|---|---|---|
| forward（tile 前向） | 0.79 ms @1080p / 2.24 ms @4K | 现在占比最大（4K 约 12%），但它是另一套 kernel，动它要重新对拍前向 |
| chain 链式法则 | 0.46 / 1.09 ms | 可忽略 |
| project + depth sort | 0.22 / 0.37 ms | 可忽略 |
| tile 计数 + scan + `total` D2H | 0.10+0.02 / 0.46+0.02 ms | 性价比低 |
| Adam 的 `powf(b,t)` | 0.025 ms/view | 别改 |
| loss 的 gt 上传（25 MB pageable H2D） | 稳态 0.21–0.25 ms | 侧流异步流水线**无可测收益**，已回退 |
| `tile_fill`/`tile_sort` 段显示 0 | profiler 少打了一个 `kPTSort` 标记 | 不影响结论（合计 <1 ms） |

---

## 6. 交付内容与用法

**补丁**：`spi-ins-gs-perf.patch`（`git apply` 即可）。改动文件：

| 文件 | 内容 |
|---|---|
| `src/train_cuda.cu` | InclusiveSum 修复；11 段 profiler；loss 换融合调用；backward 三路分发（chunk/ref/smem） |
| `src/loss_cuda.h` / `src/loss_cuda.cu` | 融合 loss（含 legacy 逐 kernel 链做 A/B） |
| `src/raster_bwd_chunk.cuh` | **新的转置 backward（默认路径）** |
| `src/raster_bwd_smem.cuh` | SMEM 归约 backward（默认关，试验版） |
| `tools/bench_ops.cpp` | 逐算子基准，直接驱动 `view_step` 热路径 |
| `tools/loss_check.cpp` | loss 数值对拍 + 计时 |
| `tools/bwd_ab.cu` | **ref vs chunk 逐字段对拍 + 纯 kernel 计时** |
| `Makefile` | `cuda/bench_ops/loss_check/bwd_ab` 目标；`.cuh` 依赖修正 |

**环境变量开关**（默认零开销）：

```bash
IGS_PROFILE=1 IGS_PROFILE_EVERY=10 ./bin/bench_ops 1920 1080 200000 20 3   # 分段计时
IGS_TILE_STATS=1 ...              # 打印每 tile 链表长度
IGS_LOSS_LEGACY=1 ...             # 旧 22-kernel ×3 通道 loss（A/B）
IGS_BWD_CHUNK=0 ...               # 退回逐像素参考 backward（A/B，默认走 chunk）
IGS_BWD_SMEM=1 ...                # SMEM 归约 backward（试验版，默认关）
```

**编译期消融开关**（只用于测时间，开了结果就是错的）：

```bash
make -B bench_ops CUDA_GENCODE="-gencode arch=compute_89,code=sm_89 -DIGS_BWD_NOATOMIC"   # 去掉全局原子
make -B bench_ops CUDA_GENCODE="... -DIGS_BWD_LEGACY_SHUFFLE"   # 退回旧的 per-warp shuffle 归约
make -B bench_ops CUDA_GENCODE="... -DIGS_BWD_NOPASS1"          # 跳过前向 pass1
make -B bench_ops CUDA_GENCODE="... -DIGS_BWD_P1ONLY"           # 只跑 pass1
make -B bench_ops CUDA_GENCODE="... -DIGS_BWD_P2ONLY"           # 只跑 pass2（mask 强制全命中，是上界）
```

> 注意：`bench_ops` 用的是独立的 `bin/bench_train_cuda.o`，改编译宏后**必须 `make -B bench_ops`** 才是新的；只 `make cuda` 只会更新 `igs-native-cuda`。

**验收命令**：

```bash
./bin/bwd_ab 256 256 3000 7            # ref vs chunk 逐字段对拍
./bin/bwd_ab 3840 2160 300000 5 0 15   # 纯 kernel 计时（最后一个参数 = 迭代数）
./bin/loss_check                       # loss/d_img 对拍 + 1080p/4K 计时
make check                             # 全部回归
```

## AoS 记录版光栅（raster_rec.cuh）实测与结论

| 场景 | 参考 | chunk | rec |
|---|---|---|---|
| 合成 1200² / N=60000 / 6.14M 对（每 tile 均 1091 槽） | 22.76 ms | 17.51 ms | **2.71 ms** |
| 真实 insv50（1200²、n≈268k、全分辨率、每像素均 363 槽） | - | **8.28 ms/视角** | 13.06 ms/视角 |

真实数据 kernel 分布（nsys, rec=1, 100 iter, 396 视角）：`raster_kernel_bwd_rec` 13.06 ms/视角 74.8%、
`raster_kernel_fwd_rec` 1.50 ms 8.6%、`k_tfill` 1.08 ms、`k_pack_records` 0.49 ms。

**结论**：
1. 真实数据每像素平均扫 **363 槽**（最大 1100），tile 内 256 像素的 stop 分布很宽；不是早期设想的
   "每 tile 只有几十对"。
2. rec 版每槽要做 8 个 warp 各 11 个字段的 5 步归约（每槽 440 次 shuffle），而 chunk 版把 11 个字段
   分摊到 8 个 warp（每槽约 240 次操作）——真实数据下 rec 的归约开销超过它省掉的屏障与标量 load。
   rec 只在**极长列表**（≥1000 槽/tile）时有压倒性优势。
3. 该光栅是**延迟受限**而非吞吐受限：每视角 522M 个 pixel-slot 操作，chunk 版 8.28 ms 对应每 SM
   约 0.35 op/cycle，即 99% 时间在等依赖链（每槽 load→cull→expf→T 更新是串行链）。
   因此继续优化归约/原子加没有意义，真正的杠杆是**每线程多像素的 ILP**（4 条独立 T 链）与减少屏障。
4. 开关默认已改为 **OFF**（`IGS_RASTER_REC=1` 显式开启），主路径回到已验证的 chunk 内核。

## 主机侧清零 + ballot pass1 实测

**设备端常驻参考图（`IGS_GT_CACHE`，默认开）**
真实 insv50、1200² 全分辨率、200 iter：

| 版本 | 时间 | 末点 loss |
|---|---|---|
| 每视角 pageable H2D 上传 17MB | 21.29 s | 0.301459 |
| 设备端缓存（每视角只传一次） | **17.91 / 18.30 s** | 0.300270 / 0.300329 |

热态每视角（IGS_HOSTPROF）：`gt_upload` 由 **2.10 ms → 0.001 ms**。整视角 8.1 ms 里主机只占约
0.1 ms（tilebin 1.5 / forward 1.2 / backward 5.2 全是 GPU）。缓存键为 (view_id, W, H)，预算取首次
调用时可用显存的 40%（`IGS_GT_CACHE_MB` 可限），超预算自动回退到临时缓冲不驱逐在用数据。

**warp-ballot 版 pass 1（`IGS_BWD_BALLOT`，默认关）**
把 pass1 的“每像素对同一 SMEM 字 atomicOr 两次（256 路同址）”换成“整块统一槽位循环 + 每 warp 一次
ballot + 每槽 1 次 atomicOr”，原子操作少 32 倍。结果：数值与参考内核一致（3e-6），但真实数据
**慢约 4%**（18.76 vs 17.91 s）。原因：统一循环必须扫满整条列表（均 363 槽），而原版在 ~30 槽后
T < 1e-4 就 break；省下的原子操作抵不过多扫的 340 槽 cull 测试。结论：SMEM 原子在 sm_89 上不是瓶颈，
pass1 的瓶颈是 cull + expf 本身。

> 记录一次误判：中途我曾把“BALLOT=0 时 ref vs chunk 相对误差 1.01”判断成原版内核的 bug，
> 实际是我把原分支 `int stp = kb;` 重排成块内局部变量、遮蔽了外层变量，pass2 拿不到 stp。
> 修正后原版路径恢复 3e-6。教训：重排 pass1/pass2 共享变量前先确认作用域。

## 2026-12-29 (later): 两个结构性瓶颈 —— 长列表慢路径、配对排序

### 1) 24% 的采样对一直在跑最慢的反向内核

`IGS_BWD_CAP = 1024` 之外，`raster_kernel_tile_backward_chunk` 直接退回
`igs_pixel_backward_full`（逐像素 + 每 pair 11 次全局原子）。用 `IGS_STP_DUMP=1` 把某一视角的
`stp` + `toff` 落盘统计（insv50_pin，1200²，268k 高斯）：

| CAP | 超限瓦片 | 超限瓦片里的采样对占比 |
|---|---|---|
| 1024 | 394 (7.0%) | **24.4%** |
| 2048 | 78 (1.4%) | 7.95% |
| 4096 | 1 | 0.16% |
| 8192 | 0 | 0 |

把 CAP 与 chunk 尺寸同时提到 2048（`IGS_AUX_C` 必须同步，`static_assert` 会拦）：

- 200 iter，insv50，全分辨率，AUX=1：**17.5 s → 10.69 s**（1.64×），loss 0.3014 不变。
- 每视角：backward **4.90 → 2.13 ms**。

推论：这个内核的分块路径本身没问题，问题是"列表一长就退化成原子散写"，属于设计缺陷而不是调参。

### 2) tile 配对根本不需要排序

旧路径：`k_tfill` 用 per-tile `atomicAdd(cursor)` 散写 `(tile<<32 | depth_rank)` 键，再跑
`cub::DeviceRadixSort::SortPairs`（64 bit，8 趟）。实测 insv50 1200²、2.6M 对：
`k_tfill` **1.13 ms** + radix **0.67 ms**，全是结构开销。

新路径（`IGS_TILE_BAND`，默认 1<<10）：`order[k]` 本身就是深度序，于是按 `k >> shift` 把
每个瓦片的列表切成"深度带"，只做前缀不做排序：

1. `k_bcount`：per-(tile, band) 计数（原子争用从每瓦片 466 次降到每桶 ~1.8 次）。
2. `k_bscan`：每瓦片一个 block，SMEM 里扫 256 宽的 Hillis-Steele，带进位。
3. `k_badd`：加上瓦片级全局基址（`toff` 复用上一步 InclusiveSum 的结果，省掉第二次 scan 和 D2H 同步）。
4. `k_bfill`：`gid[boff[b*ntiles+t] + atomicAdd(cur,1)]`。

布局改成 **band-major**（`idx = b*ntiles + t`），这样一次 bbox 行扫描里 `(tile,band)` 槽位连续。

实测（每视角，事件计时，第 100 视角）：

| 步骤 | ms |
|---|---|
| memset + k_bcount | 0.172 |
| k_bscan | 0.016 |
| k_badd + memset | 0.007 |
| **k_bfill** | **0.950** |

`k_bfill` 的 0.95 ms 已经贴着访存下限：把原子去掉（`-DIGS_BFILL_NOATOMIC`）、把写改成顺序
（`-DIGS_BFILL_SEQ`）都是 0.95 ms —— 说明 260 万次 4B 散写本身就是墙，不是原子延迟。

端到端 A/B（200 iter，各两轮）：

| 分箱 | 时间 | loss | 高斯数 | PSNR(100 视角) |
|---|---|---|---|---|
| 旧 scatter + radix | 10.59 / 10.48 s | 0.3011 / 0.3013 | 268k | 17.173 |
| **band-prefix** | **9.43 / 9.53 s** | 0.2974 / 0.2984 | 307k | 17.157 |

深度带把瓦片内深度序松弛到 1024 个秩以内，PSNR/SSIM 与精确排序持平（17.173 vs 17.157 / 0.5244 vs 0.5244）。

### 累计

insv50_pin，1200²，200 iter，`IGS_FULLRES=1 IGS_FWD_AUX=1`：**17.5 s → 9.4 s（1.86×）**。
当前每视角分解：tilebin 1.36（其中 fill 0.95 是下限）、forward 1.73、backward 1.99、loss 0.14。

`make check`：`ALL PASS (upstream_check)` / `ALL PASS (gradcheck_loss_up)` / `STRUCTURE_CHECK PASS`；
`bwd_ab 1200 1200 20000 7 single 1` 的 `ref vs chunk_aux` 仍是 rel≈4e-6（与改动前同量级）。
