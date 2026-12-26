"""PyInstaller entry point for the single-file `spgs` CLI binary."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spgs.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())