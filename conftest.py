"""Pytest bootstrap: make ``import muthu`` work in a ``Muthu`` checkout."""

from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent

try:  # pragma: no cover
    import muthu  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    package = types.ModuleType("muthu")
    package.__path__ = [str(ROOT)]
    package.__package__ = "muthu"
    sys.modules["muthu"] = package
