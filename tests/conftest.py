"""pytest configuration: make the repository root importable.

The experiment scripts do ``sys.path.append(<repo root>)`` and then import
``ising_simulation.<package>``. The tests do the same through this file so they
work with both ``pytest`` and ``python -m pytest``.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# ising_simulation/tests/test_core.py imports ``from ising.core import ...``, so the
# ising_simulation directory must be importable too for a bare ``pytest -q`` at the root.
if str(ROOT / "ising_simulation") not in sys.path:
    sys.path.insert(0, str(ROOT / "ising_simulation"))
