"""Atajo para correr una simulación sin instalar el paquete.

Uso:
    python scripts/run_sim.py --events 5000
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muontoy.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]]))
