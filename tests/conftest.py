"""Test path setup for source checkout and local RCAEval integration tests."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = PROJECT_ROOT.parent

for path in (PROJECT_ROOT / "src", BENCHMARK_ROOT):
    resolved = str(path.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
