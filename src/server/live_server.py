"""Compatibility entrypoint for Frame Tint v2.

Delegates to the modular `frametint` package in `src/frametint/` (or `<ROOT>/lib/frametint/`).
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
for _p in (_HERE, _SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frametint.pipeline import main

if __name__ == "__main__":
    main()
