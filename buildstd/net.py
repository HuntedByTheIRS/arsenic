#!/usr/bin/env python3
"""Public self-play dataset download subsystem used by build.py."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def download_positions(root: Path, build_dir: Path) -> int:
    python = os.environ.get("PYTHON") or sys.executable
    if not shutil.which(python):
        print(
            f"error: build.py net needs python to run tools/nnue/arsenic_nnue.py",
            file=sys.stderr,
        )
        return 1
    helper = root / "tools" / "nnue" / "arsenic_nnue.py"
    if not helper.is_file():
        print(f"error: missing dataset helper: {helper}", file=sys.stderr)
        return 1
    server = os.environ.get("NET_SERVER") or "https://ttest.spectoria.dev"
    fmt = os.environ.get("NET_FORMAT") or "bullet"
    if fmt == "bullet":
        default_out = build_dir / "nnue" / "public-selfplay.data"
    elif fmt == "text":
        default_out = build_dir / "nnue" / "public-selfplay.txt"
    elif fmt == "arsp":
        default_out = build_dir / "nnue" / "public-selfplay.arsp"
    else:
        print(
            f"error: NET_FORMAT must be bullet, text, or arsp, got: {fmt}",
            file=sys.stderr,
        )
        return 1
    out = Path(os.environ.get("NET_OUT") or default_out)
    manifest = Path(
        os.environ.get("NET_MANIFEST")
        or (build_dir / "nnue" / "public-selfplay.manifest.json")
    )
    args = [
        python,
        str(helper),
        "dataset",
        "--server",
        server,
        "--format",
        fmt,
        "--out",
        str(out),
        "--manifest",
        str(manifest),
    ]
    if os.environ.get("NET_INCREMENTAL", "1") != "0":
        args.append("--incremental")
    if os.environ.get("NET_ALLOW_EMPTY", "0") == "1":
        args.append("--allow-empty")
    jobs = os.environ.get("NET_JOBS")
    if jobs:
        args.extend(["--jobs", jobs])
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.call(args)
