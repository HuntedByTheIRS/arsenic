#!/usr/bin/env python3
"""Create a static archive for Ninja, replacing any previous file."""

from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: archive.py OUTPUT OBJECT...")
    output = sys.argv[1]
    inputs = sys.argv[2:]
    try:
        os.remove(output)
    except FileNotFoundError:
        pass
    ar = os.environ.get("AR", "ar")
    return subprocess.call([ar, "rcs", output, *inputs])


if __name__ == "__main__":
    raise SystemExit(main())
