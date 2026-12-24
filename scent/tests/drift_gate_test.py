#!/usr/bin/env python3
"""Check SCENT quantization drift gate thresholds."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scent"))
from scent_drift import drift_gate_violations  # noqa: E402

report = {
    "material": {"mean_signed_cp": 1.0, "max_abs_cp": 9.0, "saturated_fraction": 0.04},
    "pawns": {"mean_signed_cp": -0.5, "max_abs_cp": 7.0, "saturated_fraction": 0.01},
}
assert drift_gate_violations(report, 2.0, 20.0, 0.1) == []
bad = {
    "material": {"mean_signed_cp": -2.5, "max_abs_cp": 25.0, "saturated_fraction": 0.2},
}
violations = drift_gate_violations(bad, 2.0, 20.0, 0.1)
assert {item["metric"] for item in violations} == {
    "mean_signed_cp",
    "max_abs_cp",
    "saturated_fraction",
}
print("scent drift_gate_test passed")
