"""spgs — Spirula Studio (fast SfM) x InstantGS (subsecond 3DGS training) glue.

The two upstream projects are kept unmodified under ``third_party/`` and are
driven as child processes; this package only adds the missing middle:
video -> frames, ``spirula sfm auto``, COLMAP camera normalisation
(undistort + PINHOLE + flat image names), then training.

0.3.0: the training stage routes to the bundled native trainer ``igs-native``
(instantgs-native: C++17 / CUDA, torch-free, InstantGS e2a14b9-aligned) when
it is present; ``--trainer upstream`` keeps the old ``InstantGS/train.py`` path.
"""

__version__ = "0.3.0"