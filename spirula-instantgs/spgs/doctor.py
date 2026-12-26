"""Environment check for the combined pipeline.

The two halves have different hardware requirements and people trip on this:
  * Spirula SfM is a **Vulkan** tool (any Vulkan GPU). A CUDA-only build of
    spirula does NOT contain `spirula sfm` (SS_BUILD_SFM=OFF for cuda).
  * InstantGS training needs **NVIDIA Ampere+ (CC >= 8.0), driver >= 575** and
    the conda env from its environment.yml (CUDA 12.9 / PyTorch 2.8).
Both must be true on the same machine, so the pipeline targets an NVIDIA box
with Vulkan drivers (the stock NVIDIA driver ships Vulkan).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .stages import resolve_instantgs_dir, resolve_python, resolve_spirula
from .upstream import SPIRULA_TOOLS
from .util import SpgsError


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str


@dataclass
class DoctorReport:
    ok: bool
    checks: List[Check] = field(default_factory=list)
    facts: dict = field(default_factory=dict)


def _run(argv: List[str], timeout: float = 30.0, env: Optional[dict] = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              timeout=timeout, env=env)
        return proc.returncode, proc.stdout
    except FileNotFoundError:
        return 127, "not found"
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def run_doctor(spirula_arg: Optional[str] = None, instantgs_arg: Optional[str] = None,
               python_arg: Optional[str] = None, trainer: str = "auto",
               igs_native_arg: Optional[str] = None) -> DoctorReport:
    checks: List[Check] = []
    facts: dict = {}
    frozen = bool(getattr(sys, "frozen", False))

    # ---- native trainer (igs-native, C++/CUDA, torch-free) ----------------
    from .native_trainer import igs_native_version, resolve_igs_native
    igs_bin: Optional[Path] = None
    try:
        igs_bin = resolve_igs_native(igs_native_arg)
    except SpgsError as exc:
        checks.append(Check("native trainer", "fail", str(exc)))
    if trainer == "upstream":
        checks.append(Check("native trainer", "warn", "--trainer upstream: using InstantGS train.py (python+torch)"))
    elif igs_bin is not None:
        facts["igs_native"] = str(igs_bin)
        ver = igs_native_version(igs_bin)
        checks.append(Check("native trainer", "ok", f"{igs_bin} · {ver or 'version unknown'}"))
    elif trainer == "native":
        checks.append(Check("native trainer", "fail",
                            "igs-native not found (--igs-native PATH / $SPGS_IGS_NATIVE / next to spgs / PATH)"))
    else:
        checks.append(Check("native trainer", "warn",
                            "igs-native not found — auto falls back to InstantGS train.py (python+torch)"))
    native_active = (trainer == "native") or (trainer == "auto" and igs_bin is not None)
    facts["trainer"] = "native (igs-native)" if native_active else "upstream (InstantGS train.py)"

    # ---- python side ------------------------------------------------------
    py = ""
    if frozen:
        # the single-file binary carries its own CPython + numpy/Pillow/OpenCV: no host python needed for adapt
        info = {"version": "bundled"}
        for m in ("numpy", "PIL", "cv2"):
            try:
                mod = __import__(m)
                info[m] = getattr(mod, "__version__", "yes")
            except Exception:  # noqa: BLE001
                info[m] = None
        facts["deps"] = info
        missing = [m for m in ("numpy", "PIL", "cv2") if not info.get(m)]
        if missing:
            checks.append(Check("python deps", "warn", f"frozen spgs: bundled missing {', '.join(missing)}"))
        else:
            checks.append(Check("python deps", "ok",
                                f"bundled CPython · numpy {info['numpy']} · Pillow {info['PIL']} · opencv {info['cv2']}"))
    else:
        py = resolve_python(python_arg)
        facts["python"] = py
        code = (
            "import sys, json\n"
            "d = {'version': sys.version.split()[0]}\n"
            "for m in ('numpy', 'PIL', 'cv2'):\n"
            "    try:\n"
            "        mod = __import__(m); d[m] = getattr(mod, '__version__', 'yes')\n"
            "    except Exception as e:\n"
            "        d[m] = None\n"
            "print(json.dumps(d))\n"
        )
        rc, out = _run([py, "-c", code], timeout=30)
        if rc == 0:
            import json
            info = json.loads(out.strip().splitlines()[-1])
            facts["deps"] = info
            missing = [m for m in ("numpy", "PIL", "cv2") if not info.get(m)]
            if missing:
                checks.append(Check("python deps", "warn",
                                    f"python {info['version']}: missing {', '.join(missing)} "
                                    "(numpy+Pillow needed, opencv-python strongly recommended for rectification speed)"))
            else:
                checks.append(Check("python deps", "ok",
                                    f"python {info['version']} · numpy {info['numpy']} · Pillow {info['PIL']} · "
                                    f"opencv {info['cv2']}"))
        else:
            checks.append(Check("python deps", "fail", f"{py}: {out.strip()[:200]}"))

    ffmpeg = shutil.which("ffmpeg")
    checks.append(Check("ffmpeg", "ok" if ffmpeg else "warn",
                        ffmpeg or "not on PATH — only needed when the input is a video (image folders work)"))
    facts["ffmpeg"] = ffmpeg

    # ---- spirula ----------------------------------------------------------
    spirula_path: Optional[Path] = None
    try:
        spirula_path = resolve_spirula(spirula_arg)
        facts["spirula_bin"] = str(spirula_path)
        rc, out = _run([str(spirula_path), "--help"], timeout=20)
        has_sfm = "sfm" in out
        found_tools = [t for t in SPIRULA_TOOLS if re.search(r"^\s+" + re.escape(t) + r"\b", out, re.M)]
        facts["spirula_tools"] = found_tools
        if rc == 0 and has_sfm:
            checks.append(Check("spirula", "ok",
                                f"{spirula_path} · tools {len(found_tools)}/{len(SPIRULA_TOOLS)}: "
                                f"{', '.join(found_tools) or '?'}"))
            missing = [t for t in SPIRULA_TOOLS if t not in found_tools]
            if missing:
                checks.append(Check("spirula tools", "warn",
                                    f"this binary lacks: {', '.join(missing)} "
                                    "(rebuild without SS_TOOL_* exclusions; default builds ship all of them)"))
        elif rc == 0 and not has_sfm:
            checks.append(Check("spirula", "fail",
                                f"{spirula_path} has no `sfm` subcommand — this looks like a CUDA build "
                                "(SS_BUILD_SFM=OFF for cuda). Build the Vulkan tree: "
                                "`bash build_develop.bash -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF`"))
        else:
            checks.append(Check("spirula", "warn", f"{spirula_path}: `--help` exited {rc}: {out.strip()[:160]}"))
    except SpgsError as exc:
        checks.append(Check("spirula", "fail", str(exc).splitlines()[0]))

    # ---- InstantGS (python + torch) ---------------------------------------
    if native_active:
        # training is done by igs-native: the python/torch InstantGS env is optional (only used by
        # `spgs instantgs ...` passthrough / upstream-mode `spgs render`)
        try:
            ig_dir = resolve_instantgs_dir(instantgs_arg)
            facts["instantgs_dir"] = str(ig_dir)
            checks.append(Check("InstantGS checkout", "ok", f"{ig_dir} (optional with the native trainer)"))
        except SpgsError:
            checks.append(Check("InstantGS checkout", "ok",
                                "not bundled — not needed: training runs on the native igs-native trainer"))
    else:
        _doctor_instantgs_python(checks, facts, py, instantgs_arg, frozen)
    _doctor_rest(checks, facts, spirula_arg, igs_native=igs_bin, native_active=native_active)
    report = DoctorReport(ok=not any(c.status == "fail" for c in checks), checks=checks, facts=facts)
    return report


def _doctor_instantgs_python(checks: List[Check], facts: dict, py: str, instantgs_arg: Optional[str],
                             frozen: bool) -> None:
    try:
        ig_dir = resolve_instantgs_dir(instantgs_arg)
        facts["instantgs_dir"] = str(ig_dir)
        checks.append(Check("InstantGS checkout", "ok", str(ig_dir)))
        entries = [e for e in ("train.py", "render.py", "full_eval.py") if (ig_dir / e).is_file()]
        vw = ig_dir / "viewer" / ("instantgs-viewer.exe" if os.name == "nt" else "instantgs-viewer")
        checks.append(Check("InstantGS entries", "ok" if len(entries) == 3 else "warn",
                            f"scripts: {', '.join(entries) or 'none'}; "
                            f"viewer: {'built' if vw.is_file() else 'not built (pip install . -> spgs viewer)'}"))
        rc, out = _run([py, "-c", "import torch; print(torch.__version__, int(torch.cuda.is_available()))"],
                       timeout=180)
        if rc == 0 and out.strip():
            parts = out.strip().split()
            torch_ver = parts[0]
            cuda_ok = len(parts) > 1 and parts[1] == "1"
            facts["torch"] = torch_ver
            facts["torch_cuda"] = cuda_ok
            if cuda_ok:
                checks.append(Check("InstantGS env", "ok", f"torch {torch_ver}, CUDA available in {py}"))
            else:
                checks.append(Check("InstantGS env", "fail",
                                    f"torch {torch_ver} in {py} sees no CUDA device — training will fail; "
                                    "run with --python /path/to/conda/envs/instantgs/bin/python "
                                    "or $SPGS_INSTANTGS_PYTHON"))
        else:
            if os.environ.get("SPGS_STUDIO_HOME"):
                hint = ("Run `spgs-studio setup` (single-file studio bundle, no conda needed) to provision "
                        "its private torch/CUDA runtime, then re-run doctor.")
            else:
                hint = ("Run `spgs-studio setup` (studio single file, no conda) or create an env: "
                        "`conda env create -f third_party/InstantGS/environment.yml` and point --python at it.")
            checks.append(Check("InstantGS env", "fail",
                                f"torch is not importable from {py}: {out.strip()[:160]}. " + hint))
    except SpgsError as exc:
        checks.append(Check("InstantGS checkout", "fail", str(exc).splitlines()[0]))


def _doctor_rest(checks: List[Check], facts: dict, spirula_arg: Optional[str], *,
                 igs_native: Optional[Path], native_active: bool) -> None:
    # ---- GPU / driver -----------------------------------------------------
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        rc, out = _run([nvidia_smi, "--query-gpu=name,driver_version,compute_cap,memory.total",
                        "--format=csv,noheader"], timeout=20)
        if rc == 0 and out.strip():
            rows = [r.strip() for r in out.strip().splitlines() if r.strip()]
            facts["gpus"] = rows
            good = []
            for r in rows:
                cols = [c.strip() for c in r.split(",")]
                try:
                    drv = float(cols[1].split(".")[0] + "." + cols[1].split(".")[1][:2]) if "." in cols[1] else 0.0
                    cc = float(cols[2]) if cols[2] else 0.0
                except Exception:
                    drv, cc = 0.0, 0.0
                if cc >= 8.0 and drv >= 575.0:
                    good.append(f"{cols[0]} (CC {cc}, driver {cols[1]}, {cols[3]})")
            if good:
                checks.append(Check("GPU", "ok", "; ".join(good)))
            elif native_active:
                checks.append(Check("GPU", "warn",
                                    "GPU present but not Ampere (CC>=8.0) / driver>=575; the bundled igs-native CUDA "
                                    "kernels target sm_80/sm_86/sm_89 + PTX — training may need `--backend cpu`: "
                                    + "; ".join(rows)))
            else:
                checks.append(Check("GPU", "fail",
                                    "no GPU meets InstantGS requirements (Ampere CC>=8.0 and driver>=575): "
                                    + "; ".join(rows)))
        else:
            checks.append(Check("GPU", "warn", "nvidia-smi failed"))
    else:
        checks.append(Check("GPU", "fail",
                            "nvidia-smi not found: training needs an NVIDIA GPU "
                            "(a machine without one can still use `spgs adapt` + Spirula's own `spirula train`)"))
    facts["nvidia_smi"] = nvidia_smi

    # ---- Vulkan -----------------------------------------------------------
    icd_dirs = [Path("/usr/share/vulkan/icd.d"), Path("/etc/vulkan/icd.d")]
    icds: List[str] = []
    for d in icd_dirs:
        if d.is_dir():
            icds += [p.name for p in sorted(d.glob("*.json"))]
    nv_icd = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
    if icds:
        checks.append(Check("Vulkan ICD", "ok", ", ".join(icds)))
    elif (Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists() or shutil.which("vulkaninfo")):
        checks.append(Check("Vulkan ICD", "warn", "libvulkan present but no ICD json in /usr/share/vulkan/icd.d"))
    else:
        checks.append(Check("Vulkan ICD", "warn",
                            "no Vulkan ICD found — Spirula SfM needs a Vulkan driver (NVIDIA driver ships one)"))
    if nv_icd.exists():
        facts["nvidia_vulkan_icd"] = str(nv_icd)

    ok = all(c.status != "fail" for c in checks)
    return DoctorReport(ok, checks, facts)


def print_doctor(report: DoctorReport) -> None:
    for c in report.checks:
        tag = {"ok": "[ ok ]", "warn": "[warn]", "fail": "[FAIL]"}[c.status]
        print(f"{tag} {c.name}: {c.detail}")
    if report.ok:
        print("\nEnvironment looks usable for `spgs run`.")
    else:
        print("\nSome checks failed; fix them before `spgs run` (see messages above).")