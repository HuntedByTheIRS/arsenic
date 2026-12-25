#!/usr/bin/env python3
"""Exercise the TACT CLI commands and exit codes."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

binary = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/tact/tact")
if not binary.is_file():
    raise SystemExit(f"missing tact binary: {binary}")

start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def run(*args: str, expect: int = 0) -> str:
    result = subprocess.run(
        [str(binary), *args], text=True, capture_output=True, check=False
    )
    if result.returncode != expect:
        raise SystemExit(
            f"tact {' '.join(args)} exited {result.returncode}, expected {expect}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result.stdout


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    v1 = root / "v1.tact"
    v2 = root / "v2.tact"
    calibrated = root / "calibrated.tact"

    output = run("init", "--out", str(v1))
    assert "3 feature groups" in output and "901 rows" in output, output
    inspected = run("inspect", "--net", str(v1))
    assert "format_version 1" in inspected, inspected
    assert "bucket_rule 1" in inspected, inspected
    assert "input_rows 901" in inspected, inspected
    assert "hidden 512" in inspected, inspected
    assert "feature_groups 3" in inspected, inspected
    assert "  score flags=0" in inspected, inspected
    assert run("eval", "--net", str(v1), start).strip() == "0"
    trace = run("trace", "--net", str(v1), start)
    assert "TACT trace: bucket=7/8 heads=1" in trace, trace
    assert "score 0" in trace, trace

    output = run("init", "--out", str(v2), "--layout", "v2", "--hidden", "64")
    assert "4 feature groups" in output and "909 rows" in output, output
    inspected = run("inspect", "--net", str(v2))
    assert "input_rows 909" in inspected and "hidden 64" in inspected, inspected
    assert "extractor 4 v1 rows 901..908" in inspected, inspected

    multi = root / "multi.tact"
    output = run("init", "--out", str(multi), "--hidden", "8", "--heads", "3")
    assert "3 heads" in output, output
    inspected = run("inspect", "--net", str(multi))
    assert "hidden 8" in inspected and "  head2 flags=0" in inspected, inspected
    trace = run("trace", "--net", str(multi), start)
    assert "heads=3" in trace and "head0" in trace and "head2" in trace, trace
    run("init", "--heads", "0", "--out", str(root / "bad_heads.tact"), expect=2)
    run("init", "--heads", "64", "--out", str(root / "bad_heads2.tact"), expect=2)

    run(
        "init",
        "--out",
        str(calibrated),
        "--calibration",
        "-1000:100,0:500,1000:900",
    )
    inspected = run("inspect", "--net", str(calibrated))
    assert "calibration 3" in inspected, inspected
    assert "win_permille 500" in run(
        "calibrate", "--net", str(calibrated), "--score", "0"
    )
    assert "win_permille 700" in run(
        "calibrate", "--net", str(calibrated), "--score", "500"
    )
    trace = run("trace", "--net", str(calibrated), start)
    assert "win_permille 500" in trace, trace

    schema = json.loads(run("schema"))
    assert schema["format_version"] == 1, schema
    assert schema["bucket_rule"] == 1, schema
    assert schema["bucket_divisors"]["7"] == 5, schema

    run("init", "--hidden", "512junk", "--out", str(root / "bad.tact"), expect=2)
    run("inspect", "--net", expect=2)
    run("calibrate", "--net", str(v1), "--score", "0", expect=1)
    run("eval", "--net", str(root / "missing.tact"), start, expect=1)
    run(
        "init",
        "--out",
        str(root / "bad_calibration.tact"),
        "--calibration",
        "0:500",
        expect=2,
    )

print("tact cli_test passed")
