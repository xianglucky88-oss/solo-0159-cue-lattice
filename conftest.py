"""Pytest bootstrap: ensure the repository root is importable when collecting.

The project is dependency-free and uses the in-tree ``cuelattice`` package.
This file also makes ``pytest`` add /workspace to ``sys.path`` in prepend
import mode regardless of the invocation directory.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
