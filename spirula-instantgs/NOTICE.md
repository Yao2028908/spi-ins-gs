# NOTICE — third-party components

`spgs` itself (everything under `spgs/`, `tests/`, `examples/`, `scripts/`, `docs/`)
is licensed under the Apache License, Version 2.0 (see `LICENSE`).

This repository is an *aggregation* that also vendors two unmodified upstream
repositories under `third_party/`. Each keeps its own license and copyright:

| Component | Location | Upstream | Commit | License | How `spgs` uses it |
|---|---|---|---|---|---|
| InstantGS | `third_party/InstantGS` | https://github.com/jonggul2/InstantGS | `e2a14b9df502f1dc5222d28f2b1e26707de389a2` | Apache-2.0 (`third_party/InstantGS/LICENSE`) | child process: `python train.py ...`; its `utils/colmap.py` readers are imported by `spgs validate` / tests for verification; its `full_eval.py` constants are mirrored in `spgs/presets.py` |
| Spirula Studio | `third_party/spirula-studio` | https://github.com/harry7557558/spirula-studio | `d2a4b46ee7d9c99616de4a9895d6f9e744a867b5` | **GPL-3.0** (`third_party/spirula-studio/LICENSE`) | child process only: `spirula sfm auto ...`. No source of spirula is linked, copied or modified by `spgs` |

Notes on GPL-3.0 compliance:

- `spgs` is a separate program that invokes the `spirula` executable via the
  command line and exchanges COLMAP-format data files with it; it does not
  link against Spirula code, so `spgs` itself is not a derivative work.
- If you **redistribute** a built `spirula` binary (or a bundle containing
  `third_party/spirula-studio`) together with `spgs`, that distribution must
  comply with GPL-3.0 for the Spirula part (ship the corresponding source and
  license, as already present under `third_party/spirula-studio`).
- Apache-2.0 (InstantGS and `spgs`) and GPL-3.0 are one-way compatible: a
  combined work may be distributed under GPL-3.0, never the reverse.

Runtime dependencies installed separately (not vendored): NumPy (BSD-3-Clause),
Pillow (HPND), OpenCV (Apache-2.0), PyInstaller (GPL-2.0 with the bootloader
exception, build-time only), ffmpeg (LGPL/GPL depending on build, invoked as a
child process), PyTorch/CUDA (InstantGS' own environment).