"""Quantization drift gate checks for SCENT v2 exports."""

from __future__ import annotations


def drift_gate_violations(
    report: dict,
    max_mean_cp: float,
    max_abs_cp: float,
    max_saturated: float,
) -> list[dict]:
    violations: list[dict] = []
    for concept, values in report.items():
        mean_cp = float(values.get("mean_signed_cp", 0.0))
        max_cp = float(values.get("max_abs_cp", 0.0))
        saturation = float(values.get("saturated_fraction", 0.0))
        if abs(mean_cp) > max_mean_cp:
            violations.append({
                "concept": concept,
                "metric": "mean_signed_cp",
                "value": mean_cp,
                "threshold": max_mean_cp,
            })
        if max_cp > max_abs_cp:
            violations.append({
                "concept": concept,
                "metric": "max_abs_cp",
                "value": max_cp,
                "threshold": max_abs_cp,
            })
        if saturation > max_saturated:
            violations.append({
                "concept": concept,
                "metric": "saturated_fraction",
                "value": saturation,
                "threshold": max_saturated,
            })
    return violations
