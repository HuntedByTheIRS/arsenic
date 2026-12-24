#!/usr/bin/env python3
"""Check that the C++ and Python SCENT layout schemas agree."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scent"))
import scent_schema  # noqa: E402

binary = ROOT / "build" / "scent" / ("scent.exe" if sys.platform == "win32" else "scent")
if not binary.is_file():
    raise SystemExit(f"missing scent binary: {binary}")
data = json.loads(subprocess.check_output([str(binary), "schema"], text=True))
assert data["input_count"] == scent_schema.INPUT_COUNT
assert data["v2_input_count"] == scent_schema.INPUT_COUNT_V2
assert data["quantization"] == {
    "activation": scent_schema.QA,
    "output": scent_schema.QB,
    "denominator": scent_schema.OUTPUT_DENOMINATOR,
}
assert data["feature_groups"] == [
    {
        "extractor_id": group[0],
        "extractor_version": group[1],
        "row_offset": group[2],
        "row_count": group[3],
    }
    for group in scent_schema.FEATURE_GROUPS
]
assert data["concepts"] == [
    {
        "name": concept["name"],
        "hidden": concept["hidden"],
        "row_offset": concept["row_offset"],
        "row_count": concept["row_count"],
        "bound": concept["bound"],
    }
    for concept in scent_schema.CONCEPTS
]
assert data["v2_feature_groups"] == [
    {
        "extractor_id": group[0],
        "extractor_version": group[1],
        "row_offset": group[2],
        "row_count": group[3],
    }
    for group in scent_schema.FEATURE_GROUPS_V2
]
assert data["v2_concepts"] == [
    {
        "name": concept["name"],
        "hidden": concept["hidden"],
        "row_offset": concept["row_offset"],
        "row_count": concept["row_count"],
        "bound": concept["bound"],
    }
    for concept in scent_schema.CONCEPTS_V2
]
print("scent schema parity passed")
