"""Reproduce the MC-dropout analysis from the project root.

Examples:
    python -B outputs/mc_dropout_forward/reproduce.py pilot
    python -B outputs/mc_dropout_forward/reproduce.py full
    python -B outputs/mc_dropout_forward/reproduce.py analyze
"""

import runpy
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("pilot", "full", "analyze"):
        raise SystemExit("Usage: reproduce.py {pilot|full|analyze}")
    command = sys.argv[1]
    root = Path(__file__).resolve().parents[2]
    source = root / "src"
    sys.path.insert(0, str(source))
    if command == "analyze":
        sys.argv = [str(source / "analyze_mc_dropout.py")]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        sys.argv = [str(source / "run_mc_dropout.py"), "--" + command]
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
