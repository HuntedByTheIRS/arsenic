#!/usr/bin/env python3
"""Tests for the v5 initial-weight builder.

Run with:

  ~/.venvs/nnue/bin/python tools/nnue/tests/test_make_v5_init.py
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

NNUE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NNUE))

import make_v5_init  # noqa: E402


def synthetic_weights(hidden: int = 4) -> dict[str, np.ndarray]:
    feature = np.arange(768 * hidden, dtype=np.float32).reshape(768, hidden)
    output = np.arange(8 * 2 * hidden, dtype=np.float32).reshape(8, 2 * hidden)
    return {
        "feature_weights": feature,
        "feature_bias": np.arange(hidden, dtype=np.float32),
        "output_weights": output,
        "output_biases": np.arange(8, dtype=np.float32),
    }


class MakeV5InitTests(unittest.TestCase):
    def test_symmetrises_and_repeats_rows(self) -> None:
        weights = synthetic_weights()
        entries = make_v5_init.build_init_weights(weights, king_buckets=4)
        self.assertEqual(entries["l0w"].shape, (4 * 768, 4))
        self.assertTrue(np.array_equal(entries["l0b"], weights["feature_bias"]))
        self.assertTrue(np.array_equal(entries["l1b"], weights["output_biases"]))
        expected_l1w = weights["output_weights"].T.reshape(-1)
        self.assertTrue(np.array_equal(entries["l1w"], expected_l1w))
        for file_index in range(8):
            left = weights["feature_weights"].reshape(12, 64, 4)[:, file_index, :]
            right = weights["feature_weights"].reshape(12, 64, 4)[:, file_index ^ 7, :]
            mirrored = entries["l0w"].reshape(4, 768, 4)[0].reshape(12, 64, 4)[:, file_index, :]
            self.assertTrue(np.allclose(mirrored, 0.5 * (left + right)))
        for bucket in range(1, 4):
            self.assertTrue(
                np.array_equal(
                    entries["l0w"][bucket * 768 : (bucket + 1) * 768],
                    entries["l0w"][:768],
                )
            )

    def test_cli_writes_weights_file(self) -> None:
        net_path = Path(__file__).resolve().parents[3] / "build/nnue/arsenic.nnue"
        if not net_path.is_file():
            self.skipTest("embedded network is not built")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "init.bin"
            code = __import__("contextlib").redirect_stdout
            import io

            with code(io.StringIO()):
                sys.argv = [
                    "make_v5_init.py",
                    "--source",
                    str(net_path),
                    "--king-buckets",
                    "4",
                    "--output",
                    str(output),
                ]
                make_v5_init.main()
            data = output.read_bytes()
            self.assertIn(b"l0w\n", data)
            self.assertTrue(data.startswith(b"l0b\n"))


if __name__ == "__main__":
    unittest.main()
