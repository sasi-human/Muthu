#!/usr/bin/env python3
"""Run the MUTHU test suite from any checkout spelling.

The repository is commonly cloned as ``Muthu`` while the Python package is
imported as ``muthu``. On case-sensitive filesystems that fails unless the
package is installed. This runner aliases the checkout directory to ``muthu``
so ``python run_tests.py`` works without an install.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent

try:  # pragma: no cover - depends on local checkout layout
    import muthu  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    package = types.ModuleType("muthu")
    package.__path__ = [str(ROOT)]
    package.__package__ = "muthu"
    sys.modules["muthu"] = package


def main() -> int:
    loader = unittest.defaultTestLoader
    suite = loader.discover(
        start_dir=str(ROOT / "tests"),
        top_level_dir=str(ROOT / "tests"),
    )
    # The standalone P0 tracer keeps its own test file at the repo root.
    standalone = ROOT / "test_phase0_tracer.py"
    if standalone.exists():
        suite.addTests(
            loader.discover(
                start_dir=str(ROOT),
                pattern=standalone.name,
                top_level_dir=str(ROOT),
            )
        )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
