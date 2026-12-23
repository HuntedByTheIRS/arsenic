#!/usr/bin/env python3
"""Standard-library tests for the NNUE recipe helper and Bullet exporter.

Run with:

  python3 tools/nnue/test_nnue.py
"""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

NNUE = Path(__file__).resolve().parent
sys.path.insert(0, str(NNUE))

import bullet_export  # noqa: E402
import recipe  # noqa: E402


class RecipeTests(unittest.TestCase):
    def test_snapshot_811_matches_measured_run(self) -> None:
        plan = recipe.compute_recipe(32_438_586, 330_000_000)
        self.assertEqual(plan.batches_per_superbatch, 1980)
        self.assertEqual(plan.positions_per_superbatch, 32_440_320)
        self.assertEqual(plan.superbatches, 10)
        self.assertEqual(plan.total_positions, 324_403_200)
        self.assertAlmostEqual(plan.passes, 10.0005, places=3)

    def test_v488_matches_measured_run(self) -> None:
        plan = recipe.compute_recipe(13_885_109, 333_000_000)
        self.assertEqual(plan.batches_per_superbatch, 847)
        self.assertEqual(plan.superbatches, 24)

    def test_rounds_to_nearest_superbatch_and_keeps_at_least_one(self) -> None:
        plan = recipe.compute_recipe(1_000_000, 1)
        self.assertEqual(plan.batches_per_superbatch, 61)
        self.assertEqual(plan.superbatches, 1)
        plan = recipe.compute_recipe(1_000_000, 5_000_000)
        self.assertEqual(plan.superbatches, 5)

    def test_ceiling_rejects_long_target_and_can_be_raised(self) -> None:
        with self.assertRaises(recipe.RecipeError) as caught:
            recipe.compute_recipe(1_000_000, 330_000_000)
        self.assertIn("epoch ceiling", str(caught.exception))
        plan = recipe.compute_recipe(1_000_000, 330_000_000, max_epochs=400)
        self.assertEqual(plan.superbatches, 330)

    def test_rejects_invalid_inputs(self) -> None:
        for args in (
            (0, 1_000_000),
            (1_000_000, 0),
            (1_000_000, 1_000_000, 0),
        ):
            with self.subTest(args=args), self.assertRaises(recipe.RecipeError):
                recipe.compute_recipe(*args)
        with self.assertRaises(recipe.RecipeError):
            recipe.compute_recipe(1_000_000, 1_000_000, max_epochs=0)

    def test_reads_manifest_and_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "dataset"
            dataset.mkdir()
            (dataset / "manifest.json").write_text(
                json.dumps({"positions": 32_438_586}), encoding="utf-8"
            )
            self.assertEqual(recipe.read_dataset_positions(dataset), 32_438_586)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = recipe.main(
                    [
                        "--dataset",
                        str(dataset),
                        "--target-positions",
                        "330000000",
                        "--json",
                    ]
                )
            self.assertEqual(code, 0)
            data = json.loads(stdout.getvalue())
            self.assertEqual(data["superbatches"], 10)
            self.assertEqual(data["batches_per_superbatch"], 1980)

    def test_reports_missing_or_empty_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            with self.assertRaises(recipe.RecipeError):
                recipe.read_dataset_positions(dataset)
            (dataset / "manifest.json").write_text(
                json.dumps({"positions": 0}), encoding="utf-8"
            )
            with self.assertRaises(recipe.RecipeError):
                recipe.read_dataset_positions(dataset)


def write_quantised(path: Path, hidden: int, buckets: int, output_weights: list[int]) -> None:
    feature_weights = [0] * (bullet_export.INPUTS * hidden)
    feature_bias = [0] * hidden
    output_biases = [0] * buckets
    data = (
        struct.pack(f"<{len(feature_weights)}h", *feature_weights)
        + struct.pack(f"<{hidden}h", *feature_bias)
        + struct.pack(f"<{len(output_weights)}h", *output_weights)
        + struct.pack(f"<{buckets}h", *output_biases)
    )
    padding = (64 - len(data) % 64) % 64
    data += bytes(b"bullet"[index % 6] for index in range(padding))
    path.write_bytes(data)


class ExportSaturationTests(unittest.TestCase):
    def convert_outputs(self, output_weights: list[int]) -> tuple[str, str]:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "quantised.bin"
            target = Path(temporary) / "net.nnue"
            write_quantised(source, hidden=2, buckets=8, output_weights=output_weights)
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                bullet_export.convert(source, target, hidden=2, buckets=8, eval_scale=400.0)
            self.assertTrue(target.is_file())
            return stdout.getvalue(), stderr.getvalue()

    def test_reports_maximum_without_warning(self) -> None:
        weights = [0] * (8 * 2 * 2)
        weights[3] = -80
        stdout, stderr = self.convert_outputs(weights)
        self.assertIn("max_output_weight=80", stdout)
        self.assertIn("output_weight_near_limit=0", stdout)
        self.assertEqual(stderr, "")

    def test_warns_when_approaching_limit(self) -> None:
        weights = [0] * (8 * 2 * 2)
        weights[2] = 120
        stdout, stderr = self.convert_outputs(weights)
        self.assertIn("output_weight_near_limit=1", stdout)
        self.assertIn("approaching the +-127 fast-kernel limit", stderr)

    def test_warns_when_limit_is_reached(self) -> None:
        weights = [0] * (8 * 2 * 2)
        weights[0] = -127
        stdout, stderr = self.convert_outputs(weights)
        self.assertIn("output_weight_at_limit=1", stdout)
        self.assertIn("reached the +-127 fast-kernel limit", stderr)
        self.assertNotIn("exceed +-127", stderr)

    def test_warns_when_limit_is_exceeded(self) -> None:
        weights = [0] * (8 * 2 * 2)
        weights[0] = 128
        stdout, stderr = self.convert_outputs(weights)
        self.assertIn("output_weight_above_limit=1", stdout)
        self.assertIn("output weights exceed +-127", stderr)
        self.assertIn("wide dual kernel", stderr)


if __name__ == "__main__":
    unittest.main()
