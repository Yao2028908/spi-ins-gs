"""Command line interface: `spgs <command> ...` (also `python -m spgs`)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from . import __version__
from .adapt import adapt_scene, find_sparse_model_dir
from .doctor import print_doctor, run_doctor
from .native_trainer import resolve_igs_native, run_eval_native, run_train_native
from .stages import (IMAGE_EXTS, VIDEO_EXTS, export_ply, extract_frames, find_latest_ply, find_third_party_dir,
                     resolve_instantgs_dir, resolve_python, resolve_spirula, run_sfm, run_train)
from .upstream import (INSTANTGS_ENTRIES, SPIRULA_SHORTCUTS, SPIRULA_TOOLS, dispatch_upstream,
                       print_results_json, print_tool_surface, run_instantgs_entry)
from .util import SpgsError, git_commit, human_seconds, read_json, write_json
from .validate import validate_scene


def _split_extra(values: Optional[List[str]]) -> List[str]:
    """Allow both `--extra a b` and repeated `--extra a --extra b`."""
    return list(values or [])


def _count_images(folder: Path) -> int:
    return sum(
        1 for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        and "masks" not in p.relative_to(folder).parts
    )


def _images_dir_from_input(input_path: Path) -> Path:
    if input_path.is_file():
        raise SpgsError(f"{input_path} is a file, not an image folder")
    if _count_images(input_path) > 0:
        return input_path
    nested = input_path / "images"
    if nested.is_dir() and _count_images(nested) > 0:
        return nested
    raise SpgsError(f"{input_path}: no images ({', '.join(sorted(IMAGE_EXTS))}) found at top level or in images/")


# --------------------------------------------------------------------------- #
# trainer selection: native igs-native (C++/CUDA, torch-free) vs upstream InstantGS train.py
# --------------------------------------------------------------------------- #
def _select_trainer(args):
    """Return (use_native, igs_bin) from --trainer auto|native|upstream (+ --igs-native PATH).

    auto: native when an igs-native binary is found next to spgs / in the bundle, else upstream train.py.
    """
    choice = getattr(args, "trainer", "auto") or "auto"
    explicit = getattr(args, "igs_native", None)
    igs = None
    if choice in ("auto", "native"):
        igs = resolve_igs_native(explicit)
    if choice == "native":
        if igs is None:
            raise SpgsError("--trainer native: igs-native binary not found "
                            "(pass --igs-native PATH, set $SPGS_IGS_NATIVE, or put igs-native next to spgs)")
        return True, igs
    if choice == "upstream":
        return False, None
    return (igs is not None), igs


def _validate_dir_tolerant(instantgs_dir_env, args_instantgs_dir):
    """InstantGS checkout for validate_scene()'s optional upstream-reader cross-check (None if absent)."""
    try:
        return resolve_instantgs_dir(args_instantgs_dir)
    except SpgsError:
        return None


def _describe_trainer(use_native: bool, igs_bin) -> str:
    if use_native:
        from .native_trainer import igs_native_version
        return f"native igs-native ({igs_native_version(igs_bin) or igs_bin})"
    return "upstream InstantGS train.py (python)"


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_doctor(args) -> int:
    report = run_doctor(args.spirula_bin, args.instantgs_dir, args.python, trainer=args.trainer,
                        igs_native_arg=args.igs_native)
    print_doctor(report)
    return 0 if report.ok else 1


def cmd_frames(args) -> int:
    info = extract_frames(
        Path(args.video), Path(args.out), fps=args.fps, max_side=args.max_side,
        pick_sharpest=args.pick_sharpest, start=args.start, end=args.end, force=args.force,
    )
    print(f"frames: {info['count']} -> {info['dir']}")
    return 0


def cmd_sfm(args) -> int:
    exe = resolve_spirula(args.spirula_bin)
    info = run_sfm(
        exe, Path(args.images), Path(args.out), quality=args.quality,
        camera_model=args.camera_model, extra=_split_extra(args.extra), force=args.force,
    )
    print(f"sparse model: {info['sparse']}")
    return 0


def cmd_adapt(args) -> int:
    ws = Path(args.workspace)
    sparse = Path(args.sparse) if args.sparse else find_sparse_model_dir(ws)
    roots = [Path(p) for p in (args.images or [])]
    if not roots:
        # sensible defaults: <workspace>/images, <workspace>
        for cand in (ws / "images", ws):
            if cand.is_dir():
                roots.append(cand)
    if not roots:
        raise SpgsError("no images roots: pass --images <frames dir>")
    rep = adapt_scene(
        sparse, roots, Path(args.out), max_side=args.scene_max_side,
        jpeg_quality=args.jpeg_quality, border=args.border, margin=args.margin, force=args.force,
    )
    print(f"scene: {rep.scene_dir} ({rep.num_images} views, {rep.num_points} points)")
    return 0


def cmd_check(args) -> int:
    ig = None
    try:
        ig = resolve_instantgs_dir(args.instantgs_dir)
    except SpgsError:
        pass
    res = validate_scene(Path(args.scene), args.images, instantgs_dir=ig)
    for w in res.warnings:
        print(f"[warn] {w}")
    for e in res.errors:
        print(f"[FAIL] {e}")
    if res.ok:
        print(f"[ ok ] {args.scene}: {res.info['images']} views, {res.info['cameras']} cameras "
              f"({', '.join(res.info['camera_models'])}), {res.info['points']} points"
              + (" · verified with InstantGS' own readers" if res.info.get("upstream_checked") else ""))
    return 0 if res.ok else 1


def cmd_train(args) -> int:
    use_native, igs_bin = _select_trainer(args)
    if use_native:
        print(f"[train] trainer: {_describe_trainer(True, igs_bin)}")
        info = run_train_native(
            igs_bin, Path(args.scene), Path(args.out),
            preset=args.preset, iterations=args.iterations,
            extra=_split_extra(args.extra), force=args.force,
        )
    else:
        ig_dir = resolve_instantgs_dir(args.instantgs_dir)
        python = resolve_python(args.python)
        info = run_train(
            python, ig_dir, Path(args.scene), Path(args.out),
            preset=args.preset, iterations=args.iterations,
            compact_box_mult=args.compact_box_mult, lambda_dssim=args.lambda_dssim,
            extra=_split_extra(args.extra), force=args.force,
        )
    print(f"ply: {info['ply']}")
    return 0


def cmd_export(args) -> int:
    ply = export_ply(Path(args.model), Path(args.out), iteration=args.iteration, force=args.force)
    print(f"exported: {ply}")
    return 0


def cmd_render(args) -> int:
    """InstantGS render.py: render test (and optionally train) views + metrics.

    With the native trainer (--trainer auto|native) this is `igs-native eval` on the trained PLY:
    per-camera PSNR / SSIM / L1 (+ PPM renders when `--save DIR` is given).
    """
    use_native, igs_bin = _select_trainer(args)
    if use_native:
        model = Path(args.model).expanduser().resolve()
        if args.iteration is not None:
            ply = model / "point_cloud" / f"iteration_{int(args.iteration)}" / "point_cloud.ply"
        else:
            ply = find_latest_ply(model)
        if ply is None or not Path(ply).is_file():
            raise SpgsError(f"{model}: no trained point_cloud.ply found (run `spgs train` first)")
        if not args.source:
            raise SpgsError("native render needs the adapted scene: pass -s/--source <scene dir>")
        run_eval_native(
            igs_bin, Path(ply), Path(args.source).expanduser().resolve(),
            threads=0, max_images=args.max_images, save_dir=Path(args.save).expanduser().resolve() if args.save else None,
            echo=True,
        )
        return 0
    ig_dir = resolve_instantgs_dir(args.instantgs_dir)
    python = resolve_python(args.python)
    model = Path(args.model).expanduser().resolve()
    argv: List[str] = ["-m", str(model)]
    if args.iteration is not None:
        argv += ["--iteration", str(args.iteration)]
    if args.render_train:
        argv.append("--render_train")
    if args.skip_test:
        argv.append("--skip_test")
    if args.skip_metrics:
        argv.append("--skip_metrics")
    if args.fp16_image:
        argv.append("--fp16_image")
    if args.quiet:
        argv.append("--quiet")
    if args.source:
        argv += ["-s", str(Path(args.source).expanduser().resolve())]
    argv += _split_extra(args.extra)
    rc = run_instantgs_entry("render.py", argv, python=python, instantgs_dir=str(ig_dir))
    if rc == 0:
        print_results_json(model)
    return rc


def cmd_tools(args) -> int:
    print("native spgs pipeline:")
    print("  doctor  环境自检（GPU / Vulkan / spirula / InstantGS）")
    print("  frames  视频 -> 帧（ffmpeg）")
    print("  sfm     spirula sfm auto（+ 结果定位）")
    print("  adapt   Spirula 工作区 -> InstantGS 场景（去畸变 / PINHOLE / 扁平命名）")
    print("  check   用 InstantGS 自己的读取器校验场景")
    print("  train   igs-native 原生训练（--trainer auto：有 igs-native 就走它；否则 InstantGS train.py）")
    print("  render  igs-native eval（PSNR/SSIM/L1）或 InstantGS render.py")
    print("  export  拷出训练好的 point_cloud.ply")
    print("  run     一条龙：video/images -> frames -> sfm -> adapt -> train -> ply")
    print("  from-workspace WS -o OUT   Spirula GUI 工作区 -> adapt -> check -> InstantGS train -> ply")
    print("  tools   本清单")
    print()
    print_tool_surface()
    print("\nspirula's own train / sfm / render / export / gui are reachable verbatim as:")
    print("  spgs spirula train|sfm|render|export|gui [args...]")
    return 0


def cmd_run(args) -> int:
    t_all = time.perf_counter()
    inp = Path(args.input).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run.json"
    manifest: dict = read_json(manifest_path) if manifest_path.exists() else {}
    manifest.update({
        "spgs_version": __version__,
        "input": str(inp),
        "out": str(out),
        "preset": args.preset,
        "started": manifest.get("started") or time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    manifest["upstream"] = {
        "spirula-studio": git_commit(find_third_party_dir("spirula-studio")),
        "InstantGS": git_commit(find_third_party_dir("InstantGS")),
    }

    # ---- 1. frames --------------------------------------------------------
    if inp.is_file() and inp.suffix.lower() in VIDEO_EXTS:
        frames_dir = out / "frames"
        t0 = time.perf_counter()
        frames = extract_frames(
            inp, frames_dir, fps=args.fps, max_side=args.frame_max_side,
            pick_sharpest=args.pick_sharpest, start=args.start, end=args.end, force=args.force,
        )
        frames["wall_seconds"] = round(time.perf_counter() - t0, 3)
    elif inp.is_dir():
        frames_dir = _images_dir_from_input(inp)
        frames = {"dir": str(frames_dir), "count": _count_images(frames_dir), "reused": True, "seconds": 0.0}
        print(f"[frames] using image folder {frames_dir} ({frames['count']} images)")
    else:
        raise SpgsError(f"input must be a video ({', '.join(sorted(VIDEO_EXTS))}) or an image folder: {inp}")
    manifest["frames"] = frames
    write_json(manifest_path, manifest)

    # ---- 2. SfM -----------------------------------------------------------
    sfm_ws = out / "sfm"
    spirula = resolve_spirula(args.spirula_bin)
    sfm = run_sfm(
        spirula, frames_dir, sfm_ws, quality=args.sfm_quality, camera_model=args.camera_model,
        extra=_split_extra(args.sfm_extra), force=args.force,
    )
    manifest["sfm"] = sfm
    write_json(manifest_path, manifest)

    # ---- 3. adapt ---------------------------------------------------------
    scene_dir = out / "scene"
    t0 = time.perf_counter()
    if not (scene_dir / "adapt_report.json").exists():
        report = adapt_scene(
            Path(sfm["sparse"]), [frames_dir, sfm_ws], scene_dir,
            max_side=args.scene_max_side, jpeg_quality=args.jpeg_quality,
            border=args.border, force=True,
        )
        adapt_info = report.__dict__
    else:
        import json
        adapt_info = json.loads((scene_dir / "adapt_report.json").read_text())
        print(f"[adapt] reusing existing scene {scene_dir} (use --force to rebuild)")
    adapt_info["wall_seconds"] = round(time.perf_counter() - t0, 3)
    manifest["adapt"] = adapt_info
    write_json(manifest_path, manifest)

    # ---- 4. validate ------------------------------------------------------
    ig_dir = _validate_dir_tolerant(os.environ.get("SPGS_INSTANTGS_DIR"), args.instantgs_dir)
    check = validate_scene(scene_dir, "images", instantgs_dir=ig_dir)
    for w in check.warnings:
        print(f"[check][warn] {w}")
    if not check.ok:
        for e in check.errors:
            print(f"[check][FAIL] {e}")
        raise SpgsError(f"adapted scene failed validation ({len(check.errors)} errors) — see above")
    print(f"[check] ok: {check.info['images']} views, {check.info['points']} points, "
          f"cameras {', '.join(check.info['camera_models'])}")
    manifest["check"] = {"ok": True, "info": check.info}
    write_json(manifest_path, manifest)

    if args.prepare_only:
        print(f"[run] prepare-only done in {human_seconds(time.perf_counter() - t_all)}; scene at {scene_dir}")
        return 0

    # ---- 5. train ---------------------------------------------------------
    use_native, igs_bin = _select_trainer(args)
    print(f"[train] trainer: {_describe_trainer(use_native, igs_bin)}")
    if use_native:
        train = run_train_native(
            igs_bin, scene_dir, out / "model", preset=args.preset, iterations=args.iterations,
            extra=_split_extra(args.train_extra), force=args.force,
        )
    else:
        python = resolve_python(args.python)
        train = run_train(
            python, ig_dir, scene_dir, out / "model", preset=args.preset, iterations=args.iterations,
            compact_box_mult=args.compact_box_mult, lambda_dssim=args.lambda_dssim,
            extra=_split_extra(args.train_extra), force=args.force,
        )
    manifest["train"] = train
    write_json(manifest_path, manifest)

    # ---- 6. export --------------------------------------------------------
    ply_out = Path(args.export).resolve() if args.export else (out / "scene.ply")
    if not (ply_out.exists() and not args.force):
        export_ply(Path(train["model_dir"]), ply_out, force=True)

    total = time.perf_counter() - t_all
    manifest["total_seconds"] = round(total, 3)
    manifest["ply"] = str(ply_out)
    write_json(manifest_path, manifest)

    print("\n=== spgs run summary ===")
    print(f"  frames : {frames['count']} images" + (f" ({frames['seconds']:.2f}s)" if frames.get("seconds") else " (reused)"))
    print(f"  sfm    : " + ("reused" if sfm.get("reused") else f"{sfm['seconds']:.2f}s")
          + f" · {sfm.get('registered_images')} registered views")
    print(f"  adapt  : {adapt_info.get('link_mode', {})} · {adapt_info.get('seconds', 0):.2f}s")
    tt = train.get("train_time_sec")
    print(f"  train  : " + ("reused" if train.get("reused") else
                            (f"{tt:.3f}s trainer · " if tt is not None else "") + f"{train.get('wall_seconds', 0):.2f}s wall")
          + f" · {train.get('gaussian_number') or '?'} gaussians · preset {args.preset}")
    print(f"  ply    : {ply_out}")
    print(f"  total  : {human_seconds(total)}  · manifest {manifest_path}")
    return 0


def cmd_from_workspace(args) -> int:
    """Spirula GUI workspace -> adapt -> check -> InstantGS train -> ply.

    The GUI half: open `spgs-studio gui` (or `spirula`), make a dataset + run
    SfM there; the result is a folder with `images/` + `sparse/0/` (or
    `colmap/sparse/0/`).  This command takes that folder and trains it with
    InstantGS instead of Spirula's own trainer.
    """
    import json
    t_all = time.perf_counter()
    ws = Path(args.workspace).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run.json"
    manifest: dict = read_json(manifest_path) if manifest_path.exists() else {}
    manifest.update({
        "spgs_version": __version__,
        "mode": "from-workspace",
        "workspace": str(ws),
        "out": str(out),
        "preset": args.preset,
        "started": manifest.get("started") or time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    manifest["upstream"] = {
        "spirula-studio": git_commit(find_third_party_dir("spirula-studio")),
        "InstantGS": git_commit(find_third_party_dir("InstantGS")),
    }

    # ---- 1. locate the GUI workspace --------------------------------------
    if args.sparse:
        sparse = Path(args.sparse).expanduser().resolve()
        if not (sparse / "images.bin").exists():
            raise SpgsError(f"{sparse}: images.bin missing (not a COLMAP sparse model dir)")
    else:
        sparse = find_sparse_model_dir(ws)
    roots = [Path(p).expanduser().resolve() for p in (args.images or [])]
    if not roots:
        for cand in (ws / "images", ws):
            if cand.is_dir():
                roots.append(cand)
    print(f"[from-workspace] workspace {ws} · sparse {sparse}")
    manifest["sparse"] = str(sparse)
    write_json(manifest_path, manifest)

    # ---- 2. adapt ----------------------------------------------------------
    scene_dir = out / "scene"
    t0 = time.perf_counter()
    if (scene_dir / "adapt_report.json").exists() and not args.force:
        adapt_info = json.loads((scene_dir / "adapt_report.json").read_text())
        print(f"[adapt] reusing existing scene {scene_dir} (use --force to rebuild)")
    else:
        report = adapt_scene(
            sparse, roots, scene_dir, max_side=args.scene_max_side,
            jpeg_quality=args.jpeg_quality, border=args.border, force=True,
        )
        adapt_info = report.__dict__
    adapt_info["wall_seconds"] = round(time.perf_counter() - t0, 3)
    manifest["adapt"] = adapt_info
    write_json(manifest_path, manifest)

    # ---- 3. validate -------------------------------------------------------
    ig_dir = _validate_dir_tolerant(os.environ.get("SPGS_INSTANTGS_DIR"), args.instantgs_dir)
    check = validate_scene(scene_dir, "images", instantgs_dir=ig_dir)
    for w in check.warnings:
        print(f"[check][warn] {w}")
    if not check.ok:
        for e in check.errors:
            print(f"[check][FAIL] {e}")
        raise SpgsError(f"adapted scene failed validation ({len(check.errors)} errors) — see above")
    print(f"[check] ok: {check.info['images']} views, {check.info['points']} points, "
          f"cameras {', '.join(check.info['camera_models'])}")
    manifest["check"] = {"ok": True, "info": check.info}
    write_json(manifest_path, manifest)

    if args.prepare_only:
        print(f"[from-workspace] prepare-only done in {human_seconds(time.perf_counter() - t_all)}; "
              f"scene at {scene_dir}")
        return 0

    # ---- 4. train (native igs-native or upstream InstantGS train.py) --------
    use_native, igs_bin = _select_trainer(args)
    print(f"[train] trainer: {_describe_trainer(use_native, igs_bin)}")
    if use_native:
        train = run_train_native(
            igs_bin, scene_dir, out / "model", preset=args.preset, iterations=args.iterations,
            extra=_split_extra(args.extra), force=args.force,
        )
    else:
        python = resolve_python(args.python)
        train = run_train(
            python, ig_dir, scene_dir, out / "model", preset=args.preset, iterations=args.iterations,
            compact_box_mult=args.compact_box_mult, lambda_dssim=args.lambda_dssim,
            extra=_split_extra(args.extra), force=args.force,
        )
    manifest["train"] = train
    write_json(manifest_path, manifest)

    # ---- 5. export ----------------------------------------------------------
    ply_out = Path(args.export).expanduser().resolve() if args.export else (out / "scene.ply")
    if not (ply_out.exists() and not args.force):
        export_ply(Path(train["model_dir"]), ply_out, force=True)

    total = time.perf_counter() - t_all
    manifest["total_seconds"] = round(total, 3)
    manifest["ply"] = str(ply_out)
    write_json(manifest_path, manifest)

    print("\n=== spgs from-workspace summary ===")
    print(f"  sparse : {sparse}")
    print(f"  adapt  : {adapt_info.get('link_mode', {})} · {adapt_info.get('seconds', 0):.2f}s")
    tt = train.get("train_time_sec")
    print(f"  train  : " + ("reused" if train.get("reused") else
                            (f"{tt:.3f}s trainer · " if tt is not None else "") + f"{train.get('wall_seconds', 0):.2f}s wall")
          + f" · {train.get('gaussian_number') or '?'} gaussians · preset {args.preset}")
    print(f"  ply    : {ply_out}")
    print(f"  total  : {human_seconds(total)}  · manifest {manifest_path}")
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    epilog = (
        "upstream passthrough (all args verbatim, exit code preserved):\n"
        "  spgs spirula <tool> [args...]     any Spirula tool: " + ", ".join(SPIRULA_TOOLS) + "\n"
        "  spgs <tool> [args...]             shortcut for: " + ", ".join(SPIRULA_SHORTCUTS) + "\n"
        "  spgs instantgs <entry> [args...]  InstantGS: " + ", ".join(INSTANTGS_ENTRIES) + "\n"
        "  spgs eval [args...]               InstantGS full_eval.py (benchmark suite)\n"
        "  spgs viewer [args...]             InstantGS interactive Vulkan viewer\n"
        "  spgs from-workspace WS -o OUT     GUI-made workspace -> adapt -> check -> InstantGS train -> ply\n"
        "  spgs tools                        print this whole surface\n"
        "clashing names: native `spgs sfm|train|render|export` win; upstream is `spgs spirula <tool>`."
    )
    p = argparse.ArgumentParser(
        prog="spgs",
        description="Spirula Studio fast SfM x InstantGS subsecond 3DGS training — end-to-end glue, "
                    "one CLI for every Spirula CLI tool and every InstantGS entry point.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"spgs {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_tools(sp):
        sp.add_argument("--spirula-bin", help="path to spirula executable (default: $SPIRULA_BIN, third_party build, PATH)")
        sp.add_argument("--instantgs-dir", help="path to InstantGS checkout (default: $SPGS_INSTANTGS_DIR, third_party/InstantGS)")
        sp.add_argument("--python", help="python interpreter with InstantGS env (default: $SPGS_INSTANTGS_PYTHON, current)")

    def trainer_opts(sp):
        sp.add_argument("--trainer", choices=["auto", "native", "upstream"], default="auto",
                        help="training backend: native = bundled igs-native (C++/CUDA, torch-free, InstantGS-aligned); "
                             "upstream = InstantGS train.py (python+torch); auto = native if igs-native is found (default)")
        sp.add_argument("--igs-native", help="path to the igs-native executable (default: $SPGS_IGS_NATIVE, next to spgs, PATH)")

    sp = sub.add_parser("doctor", help="check GPU / Vulkan / spirula / trainer environment")
    common_tools(sp)
    trainer_opts(sp)
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("frames", help="video -> JPEG frames (ffmpeg)")
    sp.add_argument("video")
    sp.add_argument("-o", "--out", required=True)
    sp.add_argument("--fps", type=float, default=2.0)
    sp.add_argument("--max-side", type=int, default=None, help="downscale frames so max(w,h) <= this")
    sp.add_argument("--pick-sharpest", type=int, default=1, metavar="K",
                    help="extract K candidates per frame and keep the sharpest (default 1 = off)")
    sp.add_argument("--start"); sp.add_argument("--end")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_frames)

    sp = sub.add_parser("sfm", help="run `spirula sfm auto` on an image folder")
    common_tools(sp)
    sp.add_argument("images")
    sp.add_argument("-o", "--out", required=True, help="workspace dir (writes sparse/0/...)")
    sp.add_argument("--quality", default="high", choices=["low", "medium", "high", "extreme"])
    sp.add_argument("--camera-model", default="opencv",
                    choices=["simple-pinhole", "pinhole", "radial", "opencv", "full-opencv", "opencv-fisheye", "thin-prism-fisheye"])
    sp.add_argument("--extra", nargs=argparse.REMAINDER, help="extra args passed verbatim to `spirula sfm auto`")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_sfm)

    sp = sub.add_parser("adapt", help="Spirula workspace -> InstantGS-ready scene (undistort, PINHOLE, flat names)")
    sp.add_argument("workspace", help="Spirula workspace (or pass --sparse)")
    sp.add_argument("--sparse", help="explicit sparse model dir (default: auto-detect under workspace)")
    sp.add_argument("--images", action="append", help="image root(s) to resolve the model's image names against")
    sp.add_argument("-o", "--out", required=True, help="scene dir to create")
    sp.add_argument("--scene-max-side", type=int, default=None, help="downscale rectified images so max(w,h) <= this")
    sp.add_argument("--jpeg-quality", type=int, default=95)
    sp.add_argument("--border", default="replicate", choices=["replicate", "black"])
    sp.add_argument("--margin", type=float, default=0.01, help="fraction of frame kept as border after rectification")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_adapt)

    sp = sub.add_parser("check", help="validate a scene against InstantGS' reader constraints")
    sp.add_argument("scene")
    sp.add_argument("--images", default="images")
    common_tools(sp)
    sp.set_defaults(func=cmd_check)

    sp = sub.add_parser("train", help="run InstantGS train.py on an adapted scene")
    sp.add_argument("scene")
    sp.add_argument("-o", "--out", required=True, help="model output dir")
    sp.add_argument("--preset", default="fast", choices=["fast", "default", "quality"])
    sp.add_argument("--iterations", type=int, default=None)
    sp.add_argument("--compact-box-mult", type=float, default=0.25,
                    help="InstantGS geometry knob (default 0.25; use -1 to leave InstantGS' own default)")
    sp.add_argument("--lambda-dssim", type=float, default=0.65,
                    help="InstantGS geometry knob (default 0.65; use -1 to leave InstantGS' own default)")
    sp.add_argument("--extra", nargs=argparse.REMAINDER, help="extra args passed verbatim to trainer (train.py / igs-native train)")
    sp.add_argument("--force", action="store_true")
    common_tools(sp)
    trainer_opts(sp)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("export", help="copy the trained point_cloud.ply out of a model dir")
    sp.add_argument("model")
    sp.add_argument("-o", "--out", required=True)
    sp.add_argument("--iteration", type=int, default=None)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("from-workspace", aliases=["fw"],
                        help="Spirula GUI workspace -> adapt -> check -> InstantGS train -> ply")
    sp.add_argument("workspace", help="workspace/dataset folder made by Spirula GUI or `spgs sfm` (has images/ + sparse/0/)")
    sp.add_argument("-o", "--out", required=True, help="run output dir")
    sp.add_argument("--sparse", help="explicit COLMAP model dir (default: auto-detect sparse/0, colmap/sparse/0, …)")
    sp.add_argument("--images", action="append", help="image root(s) (default: <ws>/images, <ws>)")
    sp.add_argument("--preset", default="fast", choices=["fast", "default", "quality"])
    sp.add_argument("--iterations", type=int, default=None)
    sp.add_argument("--compact-box-mult", type=float, default=0.25)
    sp.add_argument("--lambda-dssim", type=float, default=0.65)
    sp.add_argument("--scene-max-side", type=int, default=None)
    sp.add_argument("--jpeg-quality", type=int, default=95)
    sp.add_argument("--border", default="replicate", choices=["replicate", "black"])
    sp.add_argument("--extra", nargs=argparse.REMAINDER, help="extra args passed verbatim to InstantGS train.py")
    sp.add_argument("--prepare-only", action="store_true", help="stop after adapt+check (no GPU needed)")
    sp.add_argument("--export", default=None, help="ply path (default <out>/scene.ply)")
    sp.add_argument("--force", action="store_true")
    common_tools(sp)
    trainer_opts(sp)
    sp.set_defaults(func=cmd_from_workspace)

    sp = sub.add_parser("render", help="render views + PSNR/SSIM/LPIPS (InstantGS render.py)")
    sp.add_argument("model", help="model dir written by `spgs train`")
    sp.add_argument("-s", "--source", default=None, help="scene dir (optional; render.py reads cameras from the model)")
    sp.add_argument("--iteration", type=int, default=None, help="iteration to render (default: latest)")
    sp.add_argument("--render-train", action="store_true", help="also render training views")
    sp.add_argument("--skip-test", action="store_true")
    sp.add_argument("--skip-metrics", action="store_true", help="skip PSNR/SSIM/LPIPS")
    sp.add_argument("--fp16-image", action="store_true")
    sp.add_argument("--quiet", action="store_true")
    sp.add_argument("--max-images", type=int, default=None, help="native render: only the first N cameras")
    sp.add_argument("--save", default=None, help="native render: also write per-camera renders render_0000.ppm ... here")
    sp.add_argument("--extra", nargs=argparse.REMAINDER, help="extra args passed verbatim to render.py")
    common_tools(sp)
    trainer_opts(sp)
    sp.set_defaults(func=cmd_render)

    sp = sub.add_parser("tools", help="list the full command surface (native + all upstream tools)")
    sp.set_defaults(func=cmd_tools)

    sp = sub.add_parser("run", help="end-to-end: video/images -> frames -> sfm -> adapt -> train -> ply")
    sp.add_argument("input", help="video file or image folder")
    sp.add_argument("-o", "--out", required=True, help="run output dir")
    sp.add_argument("--preset", default="fast", choices=["fast", "default", "quality"])
    sp.add_argument("--iterations", type=int, default=None)
    sp.add_argument("--compact-box-mult", type=float, default=0.25)
    sp.add_argument("--lambda-dssim", type=float, default=0.65)
    # frames
    sp.add_argument("--fps", type=float, default=2.0, help="frame sampling rate for video input")
    sp.add_argument("--frame-max-side", type=int, default=None)
    sp.add_argument("--pick-sharpest", type=int, default=1, metavar="K")
    sp.add_argument("--start"); sp.add_argument("--end")
    # sfm
    sp.add_argument("--sfm-quality", default="high", choices=["low", "medium", "high", "extreme"])
    sp.add_argument("--camera-model", default="opencv",
                    choices=["simple-pinhole", "pinhole", "radial", "opencv", "full-opencv", "opencv-fisheye", "thin-prism-fisheye"])
    sp.add_argument("--sfm-extra", nargs=argparse.REMAINDER)
    # adapt
    sp.add_argument("--scene-max-side", type=int, default=None,
                    help="downscale the adapted scene's images (e.g. 1600) — also speeds up InstantGS")
    sp.add_argument("--jpeg-quality", type=int, default=95)
    sp.add_argument("--border", default="replicate", choices=["replicate", "black"])
    # misc
    sp.add_argument("--train-extra", nargs=argparse.REMAINDER)
    sp.add_argument("--prepare-only", action="store_true", help="stop after adapt+check (no GPU needed)")
    sp.add_argument("--export", default=None, help="ply path (default <out>/scene.ply)")
    sp.add_argument("--force", action="store_true", help="redo stages even if outputs exist")
    common_tools(sp)
    trainer_opts(sp)
    sp.set_defaults(func=cmd_run)
    return p


def _ensure_utf8_stdio() -> None:
    """Windows: a piped stdout uses the ANSI code page (cp1252/cp936...) and
    printing Chinese (`spgs tools`, `--help`, doctor) would raise
    UnicodeEncodeError.  Reconfigure to UTF-8 with replacement as a safety net
    (a real Windows console already goes through UTF-16 console I/O)."""
    if os.name != "nt":
        return
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        try:
            enc = (getattr(stream, "encoding", "") or "").lower().replace("-", "").replace("_", "")
            if stream is not None and enc != "utf8":
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_utf8_stdio()
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        # Passthrough surface first: `spgs spirula ...`, `spgs instantgs ...`,
        # `spgs eval|viewer|dense|mesh|...` need argv verbatim (incl. -h/--help).
        hit = dispatch_upstream(raw)
        if hit is not None:
            return hit
        parser = build_parser()
        args = parser.parse_args(raw)
        # -1 means "leave InstantGS' default" for the two geometry knobs
        for key in ("compact_box_mult", "lambda_dssim"):
            if getattr(args, key, None) is not None and getattr(args, key) < 0:
                setattr(args, key, None)
        return int(args.func(args) or 0)
    except SpgsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())