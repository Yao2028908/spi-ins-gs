"""InstantGS training presets, copied from its own ``full_eval.py`` so the
numbers stay in sync with the upstream benchmark rather than being invented.
"""
from __future__ import annotations

# full_eval.py::quality_args
QUALITY_ARGS = [
    "--batch_sizes", "8", "2", "--batch_size_until_iter", "900",
    "--res_downscales", "8", "4", "2", "--res_downscale_until_iter", "400", "500", "750",
    "--sh_degree_iterations", "50", "150", "300",
    "--structure_densification_interval", "100", "--densify_until_iter", "900",
    "--prune_iterations", "400", "450", "500", "550", "600", "650", "700", "750",
    "800", "850", "900", "950", "1000", "--prune_min_opacity", "0.01",
    "--optimizer_prune_fraction", "0.1", "--lambda_opacity_entropy", "0.001",
    "--densify_grad_consistency_threshold_mult", "1.15",
    "--structure_child_scale_power", "0.5", "--densify_child_shrink", "0.2",
    "--densify_child_opacity_scale", "0.5", "--position_lr_final", "0.000001",
    "--scaling_lr_init", "0.02", "--scaling_lr_final", "0.005",
]

# full_eval.py: default preset = 1000 iters, quality = 1600 iters + QUALITY_ARGS
PRESETS = {
    "fast": {"iterations": 1000, "args": []},
    "default": {"iterations": None, "args": []},  # train.py's own defaults (1000 iters)
    "quality": {"iterations": 1600, "args": list(QUALITY_ARGS)},
}

# Capture-level geometry knobs. full_eval.py picks these per dataset; for an
# arbitrary capture the Mip-NeRF360 / DeepBlending values (compact_box_mult
# 0.25, lambda_dssim 0.65) are the closest general default. Pass
# --instantgs-defaults to drop them, or override with --compact-box-mult /
# --lambda-dssim.
DEFAULT_GEOMETRY_ARGS = ["--compact_box_mult", "0.25", "--lambda_dssim", "0.65"]


def build_train_args(preset: str, *, iterations: int | None = None,
                     compact_box_mult: float | None = 0.25,
                     lambda_dssim: float | None = 0.65,
                     extra: list[str] | None = None) -> tuple[list[str], int]:
    """Return ``(argv tail, expected_iteration)`` for InstantGS ``train.py``."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r} (choose from {', '.join(PRESETS)})")
    spec = PRESETS[preset]
    args = list(spec["args"])
    if compact_box_mult is not None:
        args += ["--compact_box_mult", str(compact_box_mult)]
    if lambda_dssim is not None:
        args += ["--lambda_dssim", str(lambda_dssim)]
    final_iters = int(iterations) if iterations is not None else int(spec["iterations"] or 1000)
    if iterations is not None or spec["iterations"] is not None:
        # `quality` changes the iteration count, so it must reach train.py
        args += ["--iterations", str(final_iters)]
    if extra:
        args += [str(a) for a in extra]
    return args, final_iters