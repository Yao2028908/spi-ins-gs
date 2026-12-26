"""Full-surface bridges: **every** Spirula Studio tool and **every** InstantGS entry
point behind the single ``spgs`` command (arguments passed verbatim, exit code
returned unchanged).

spgs' own chained commands (``frames -> sfm auto -> adapt -> train -> export ->
run``) only cover the main 3DGS line.  Everything else the two upstreams ship is
reachable here:

    spgs spirula <tool> [args...]      -> spirula <tool> <args...>          (all 17 tools)
    spgs <tool> [args...]              -> spirula <tool> <args...>          (shortcut, non-clashing tools)
    spgs instantgs <entry> [args...]   -> <python> <InstantGS>/<entry> <args...>
    spgs eval [args...]                -> <python> <InstantGS>/full_eval.py <args...>
    spgs viewer [args...]              -> <InstantGS>/viewer/instantgs-viewer <args...>

Native curated commands take precedence when a name would clash:
``spgs sfm`` (spirula sfm auto + workspace), ``spgs train`` (InstantGS train.py
with presets), ``spgs render`` (InstantGS render.py), ``spgs export`` (copy the
trained ply).  The upstream tool of the same name is still one word away:
``spgs spirula sfm|train|render|export ...``.

**Not bridged on purpose:** Spirula's own Vulkan/Metal/CUDA kernels (the GPU
backend).  They live inside the compiled ``spirula`` executable and are called
as a subprocess; spgs never re-implements, re-links or wraps any of that math.
Likewise InstantGS' CUDA extension (``instantgs/``) is compiled by InstantGS'
own ``setup.py`` when you create its conda env.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .stages import resolve_instantgs_dir, resolve_python, resolve_spirula
from .util import SpgsError

# --------------------------------------------------------------------------- #
# upstream command surface
# --------------------------------------------------------------------------- #
# name -> one-line (Chinese) summary, taken from spirula's own i18n catalog.
SPIRULA_TOOLS: Dict[str, str] = {
    "gui": "图形界面应用（默认；需显示器 + Vulkan）",
    "render": "将相机项目 (.json) 渲染为视频 / 帧序列 / 照片",
    "sfm": "运动恢复结构：auto / extract / match / map / merge / ba",
    "train": "Spirula 自带 Vulkan 训练器（可挂 HTTP/桌面 viewer）",
    "sam": "分割、跟踪与抽帧（AI mask / SAM）",
    "geometry": "单目深度与表面法线估计",
    "dense": "稠密点云（多视图稠密重建）",
    "mesh": "从训练好的模型提取网格",
    "e57": "从 E57 激光扫描直接生成训练数据集",
    "lidar": "把重建与激光扫描（E57 / LAS / PLY）对齐并融合",
    "rosbag": "列出 ROS bag 的相机、IMU、GNSS 与时钟",
    "encode": "用 GPU 把原始 RGB 帧编码为视频",
    "partition": "把重建拆成可分别训练的分区并合并",
    "marker": "检测 AprilTag 基准标记（对齐坐标 / 尺度 / 裁剪）",
    "export": "导出模型为 PLY / 压缩 PLY / SPZ / GLB / SOG / USD",
    "weights": "列出 / 管理可下载的模型权重（SAM、深度、抠图等）",
    "export-bg": "导出等距柱状投影 SH 背景",
}

# Tools that already have a *native* spgs / InstantGS command under the same
# name -> the native command wins, upstream is reachable via `spgs spirula X`.
CLASHING_TOOLS = ("sfm", "train", "export", "render")
SPIRULA_SHORTCUTS: Dict[str, str] = {
    k: v for k, v in SPIRULA_TOOLS.items() if k not in CLASHING_TOOLS
}

# InstantGS entry points (relative to the checkout).  Any other .py in the
# checkout works too via `spgs instantgs <entry> ...` (e.g. utils/xxx.py).
INSTANTGS_ENTRIES: Dict[str, str] = {
    "train.py": "训练 3DGS（torch + CUDA 扩展）；`spgs train` 是带预设参数的包装",
    "render.py": "渲染 test/train 视角并算 PSNR/SSIM/LPIPS；`spgs render` 是它的包装",
    "full_eval.py": "论文基准全量评测（Mip-NeRF 360 / Tanks&Temples / Deep Blending）；`spgs eval`",
    "viewer/instantgs-viewer": "交互式 Vulkan 实时查看器；`spgs viewer`（先 `pip install .` 编出来）",
}

_LEADING_OPTS = ("--spirula-bin", "--instantgs-dir", "--python")


# --------------------------------------------------------------------------- #
# argv helpers
# --------------------------------------------------------------------------- #
def pop_leading_opts(args: Sequence[str]) -> Tuple[dict, List[str]]:
    """Eat leading ``--python P`` / ``--instantgs-dir D`` / ``--spirula-bin B``.

    Values can be ``--opt value`` or ``--opt=value``.  Everything after the
    first non-option token is left untouched (upstream's own flags).
    """
    opts: dict = {}
    rest = list(args)
    while rest:
        tok = rest[0]
        matched = False
        for name in _LEADING_OPTS:
            key = name.lstrip("-").replace("-", "_")
            if tok == name and len(rest) >= 2:
                opts[key] = rest[1]
                rest = rest[2:]
                matched = True
                break
            if tok.startswith(name + "="):
                opts[key] = tok.split("=", 1)[1]
                rest = rest[1:]
                matched = True
                break
        if not matched:
            break
    return opts, rest


def spirula_argv(exe: Path, tool: str, args: Sequence[str]) -> List[str]:
    """``spirula <tool> <args...>``; handles an argv0 alias binary (spirula-<tool>)."""
    exe_path = Path(exe)
    if exe_path.name.startswith("spirula-"):
        alias_tool = exe_path.name[len("spirula-"):]
        if alias_tool == tool:
            return [str(exe_path), *args]
        sibling = exe_path.with_name("spirula")
        if sibling.is_file():
            return [str(sibling), tool, *args]
    return [str(exe_path), tool, *args]


def instantgs_argv(python: str, ig_dir: Path, entry: str, args: Sequence[str]) -> Tuple[List[str], Path]:
    """Build argv for an InstantGS entry; returns (argv, cwd)."""
    ig_dir = Path(ig_dir).resolve()
    cand = Path(entry)
    if not cand.is_absolute():
        cand = (ig_dir / entry).resolve()
    if not cand.is_file():
        known = ", ".join(INSTANTGS_ENTRIES)
        raise SpgsError(f"{entry}: no such file in InstantGS checkout {ig_dir} (known entries: {known})")
    try:
        cand.relative_to(ig_dir)
        cwd = ig_dir
    except ValueError:
        cwd = cand.parent
    if cand.suffix.lower() == ".py":
        return [python, str(cand), *args], cwd
    return [str(cand), *args], cwd          # a built binary (instantgs-viewer[.exe])


def _forward(argv: Sequence[str], *, cwd: Optional[Path] = None, label: str = "[spgs]") -> int:
    print(f"{label} $ {' '.join(str(a) for a in argv)}", flush=True)
    try:
        return int(subprocess.call([str(a) for a in argv], cwd=str(cwd) if cwd else None))
    except FileNotFoundError:
        raise SpgsError(f"executable not found: {argv[0]}")
    except KeyboardInterrupt:
        return 130


# --------------------------------------------------------------------------- #
# runners (importable API)
# --------------------------------------------------------------------------- #
def run_spirula_tool(tool: str, args: Sequence[str], *, spirula_bin: Optional[str] = None) -> int:
    exe = resolve_spirula(spirula_bin)
    return _forward(spirula_argv(exe, tool, args))


def run_instantgs_entry(entry: str, args: Sequence[str], *, python: Optional[str] = None,
                        instantgs_dir: Optional[str] = None) -> int:
    ig_dir = resolve_instantgs_dir(instantgs_dir)
    py = resolve_python(python)
    argv, cwd = instantgs_argv(py, ig_dir, entry, args)
    return _forward(argv, cwd=cwd)


def run_full_eval(args: Sequence[str], *, python: Optional[str] = None,
                  instantgs_dir: Optional[str] = None) -> int:
    return run_instantgs_entry("full_eval.py", args, python=python, instantgs_dir=instantgs_dir)


def viewer_binary(ig_dir: Path) -> Path:
    name = "instantgs-viewer.exe" if os.name == "nt" else "instantgs-viewer"
    return Path(ig_dir) / "viewer" / name


def run_viewer(args: Sequence[str], *, instantgs_dir: Optional[str] = None) -> int:
    ig_dir = resolve_instantgs_dir(instantgs_dir)
    exe = viewer_binary(ig_dir)
    if not exe.is_file():
        raise SpgsError(
            f"{exe} not found — the viewer is built by InstantGS' own setup.py: "
            f"cd {ig_dir} && pip install .  (needs CUDA toolkit + Vulkan headers)"
        )
    return _forward([str(exe), *args])


# --------------------------------------------------------------------------- #
# dispatch (called from cli.main before argparse)
# --------------------------------------------------------------------------- #
def print_tool_surface() -> int:
    print("spirula tools (use `spgs spirula <tool> [args...]`, or the shortcut):")
    for name, desc in SPIRULA_TOOLS.items():
        shortcut = "spgs " + name if name in SPIRULA_SHORTCUTS else f"(spgs spirula {name})"
        print(f"  {name:<10} {shortcut:<22} {desc}")
    print("\nInstantGS entry points (use `spgs instantgs <entry> [args...]`, or the shortcut):")
    for name, desc in INSTANTGS_ENTRIES.items():
        print(f"  {name:<26} {desc}")
    return 0


def dispatch_upstream(argv: Sequence[str]) -> Optional[int]:
    """Handle passthrough commands; return None when argv is a native spgs command."""
    if not argv:
        return None
    head, rest = argv[0], list(argv[1:])

    if head == "spirula":
        opts, rest = pop_leading_opts(rest)
        if not rest or rest[0] in ("-h", "--help", "--list"):
            print_tool_surface()
            return 0
        tool = rest[0]
        if tool.startswith("-"):            # spgs spirula --version / --licenses
            exe = resolve_spirula(opts.get("spirula_bin"))
            return _forward([str(exe), *rest])
        return run_spirula_tool(tool, rest[1:], spirula_bin=opts.get("spirula_bin"))

    if head == "instantgs":
        opts, rest = pop_leading_opts(rest)
        if not rest or rest[0] in ("-h", "--help", "--list"):
            ig_dir = resolve_instantgs_dir(opts.get("instantgs_dir"))
            print(f"InstantGS checkout: {ig_dir}")
            print("entry points: " + ", ".join(INSTANTGS_ENTRIES))
            print("usage: spgs instantgs [--python PY] [--instantgs-dir DIR] <entry> [args...]")
            return 0
        return run_instantgs_entry(rest[0], rest[1:], python=opts.get("python"),
                                   instantgs_dir=opts.get("instantgs_dir"))

    if head == "eval":
        opts, rest = pop_leading_opts(rest)
        return run_full_eval(rest, python=opts.get("python"), instantgs_dir=opts.get("instantgs_dir"))

    if head == "viewer":
        opts, rest = pop_leading_opts(rest)
        return run_viewer(rest, instantgs_dir=opts.get("instantgs_dir"))

    if head in SPIRULA_SHORTCUTS:
        opts, rest = pop_leading_opts(rest)
        return run_spirula_tool(head, rest, spirula_bin=opts.get("spirula_bin"))

    return None


# --------------------------------------------------------------------------- #
# metrics read-back (for `spgs render`)
# --------------------------------------------------------------------------- #
def print_results_json(model_dir: Path) -> None:
    """Print the PSNR/SSIM/LPIPS table InstantGS render.py writes to results.json."""
    path = Path(model_dir) / "results.json"
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return

    def fmt(v) -> str:
        try:
            return f"{float(v):.3f}"
        except (TypeError, ValueError):
            return str(v)

    print("\nresults.json:")
    print(f"  {'method':<14}{'PSNR':>9}{'SSIM':>9}{'LPIPS':>9}")
    for method, metrics in data.items():
        if not isinstance(metrics, dict):
            continue
        print(f"  {method:<14}{fmt(metrics.get('PSNR', '-')):>9}{fmt(metrics.get('SSIM', '-')):>9}"
              f"{fmt(metrics.get('LPIPS', '-')):>9}")