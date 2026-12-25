#!/usr/bin/env python3
"""Check that the C++ and Python TACT layout schemas agree."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tact"))
import trace_schema  # noqa: E402

binary = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).resolve().parents[2] / "build" / "tact" / (
        "tact.exe" if sys.platform == "win32" else "tact"
    )
)
if not binary.is_file():
    raise SystemExit(f"missing tact binary: {binary}")
data = json.loads(subprocess.check_output([str(binary), "schema"], text=True))
expected = trace_schema.schema_json()
if data != expected:
    print("schema mismatch", file=sys.stderr)
    print(json.dumps(data, indent=2, sort_keys=True), file=sys.stderr)
    print(json.dumps(expected, indent=2, sort_keys=True), file=sys.stderr)
    raise SystemExit(1)
print("tact schema parity passed")
