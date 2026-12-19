#!/usr/bin/env python3
"""Compatibility entry point for the offline NNUE trainer.

The trainer lives in arsenic_nnue.py. This wrapper keeps the old train.py
command line and module imports working.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arsenic_nnue import *  # noqa: E402,F401,F403
from arsenic_nnue import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
