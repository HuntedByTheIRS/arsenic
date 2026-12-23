#!/usr/bin/env python3
"""Tests for low-data dataset curation and recipe helpers.

Run with the NNUE virtual environment so NumPy is available:

  ~/.venvs/nnue/bin/python tools/nnue/tests/test_lowdata.py
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NNUE = ROOT / "tools" / "nnue"
sys.path.insert(0, str(NNUE))

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised without NumPy
    np = None

import board_key  # noqa: E402
import bullet_data  # noqa: E402
import make_validation_set  # noqa: E402
import recipe  # noqa: E402


def king_square(fen: str, piece: str) -> int:
    ranks = fen.split()[0].split("/")
    for row, rank in enumerate(ranks):
        file = 0
        for char in rank:
            if char in "12345678":
                file += int(char)
            else:
                if char == piece:
                    return (7 - row) * 8 + file
                file += 1
    raise ValueError(f"{piece} not found in {fen}")


def make_record(fen: str, score: int = 0, result: int = 1) -> bytes:
    occupancy, packed = board_key.board_key(fen)
    white_king = king_square(fen, "K")
    black_king = king_square(fen, "k")
    record = (
        occupancy.to_bytes(8, "little")
        + packed
        + struct.pack("<hB", score, result)
        + bytes([white_king, black_king])
        + b"\0\0\0"
    )
    assert len(record) == bullet_data.BULLET_RECORD_BYTES
    return record


def unpack_record(record: bytes) -> dict:
    occupancy = int.from_bytes(record[:8], "little")
    return {
        "occupancy": occupancy,
        "packed": record[8:24],
        "score": struct.unpack_from("<h", record, 24)[0],
        "result": record[26],
        "ksq": record[27],
        "opp_ksq": record[28],
        "extra": record[29:32],
    }


@unittest.skipUnless(np is not None, "NumPy is required for curation tests")
class CurationTests(unittest.TestCase):
    FEN_A = "4k3/8/8/8/8/8/8/4K2R w - - 0 1"
    FEN_B = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"

    def test_dedup_drop_mates_mirror_and_stats(self) -> None:
        rec_a = make_record(self.FEN_A, score=120, result=1)
        rec_a_dup = make_record(self.FEN_A, score=250, result=0)
        rec_b = make_record(self.FEN_B, score=10000, result=1)
        rec_c = make_record("8/8/8/8/8/8/4k3/4K3 w - - 0 1", score=-10000, result=0)
        rec_d = make_record("4k3/8/8/8/3P4/8/8/4K3 w - - 0 1", score=9999, result=1)
        records = [rec_a, rec_a_dup, rec_b, rec_c, rec_d]
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "input.data"
            target = Path(temporary) / "output.data"
            source.write_bytes(b"".join(records))
            stats = bullet_data.curate_records(
                source,
                target,
                dedup=True,
                drop_mates=True,
                mirror=True,
                shuffle_seed=11,
            )
            self.assertEqual(stats["input_records"], 5)
            self.assertEqual(stats["duplicates_removed"], 1)
            self.assertEqual(stats["mate_labels_removed"], 2)
            self.assertEqual(stats["mirrored_records_added"], 2)
            self.assertEqual(stats["output_records"], 4)
            self.assertEqual(stats["output_bytes"], 4 * 32)
            payload = target.read_bytes()
            self.assertEqual(len(payload), 4 * 32)
            self.assertEqual(
                stats["output_sha256"], hashlib.sha256(payload).hexdigest()
            )

    def test_mirror_copies_horizontal_board_and_fields(self) -> None:
        record = make_record(self.FEN_A, score=-34, result=1)
        mirrored_fen = make_validation_set.mirror_fen(self.FEN_A)
        expected_occupancy, expected_packed = board_key.board_key(mirrored_fen)
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "input.data"
            target = Path(temporary) / "output.data"
            source.write_bytes(record)
            bullet_data.curate_records(source, target, mirror=True)
            payload = target.read_bytes()
        self.assertEqual(len(payload), 64)
        original = unpack_record(payload[:32])
        mirrored = unpack_record(payload[32:])
        self.assertEqual(original, unpack_record(record))
        self.assertEqual(mirrored["occupancy"], expected_occupancy)
        self.assertEqual(mirrored["packed"], expected_packed)
        self.assertEqual(mirrored["score"], -34)
        self.assertEqual(mirrored["result"], 1)
        self.assertEqual(mirrored["ksq"], king_square(self.FEN_A, "K") ^ 7)
        self.assertEqual(mirrored["opp_ksq"], king_square(self.FEN_A, "k") ^ 7)
        self.assertEqual(mirrored["extra"], b"\0\0\0")

    def test_shuffle_is_deterministic_and_limit_applies(self) -> None:
        fens = [
            "4k3/8/8/8/8/8/8/4K2R w - - 0 1",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "4k3/8/8/8/3P4/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/1N2K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K1B1 w - - 0 1",
        ]
        records = b"".join(make_record(fen, score=index) for index, fen in enumerate(fens))
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "input.data"
            source.write_bytes(records)
            first = Path(temporary) / "first.data"
            second = Path(temporary) / "second.data"
            other = Path(temporary) / "other.data"
            limited = Path(temporary) / "limited.data"
            bullet_data.curate_records(source, first, shuffle_seed=5)
            bullet_data.curate_records(source, second, shuffle_seed=5)
            bullet_data.curate_records(source, other, shuffle_seed=6)
            stats = bullet_data.curate_records(source, limited, limit=2)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertNotEqual(first.read_bytes(), other.read_bytes())
            self.assertEqual(stats["input_records"], 2)
            self.assertEqual(stats["input_file_records"], 5)
            self.assertEqual(limited.read_bytes(), records[:64])

    def test_cli_curate_and_convert(self) -> None:
        record = make_record(self.FEN_A, score=10, result=1)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "input.data"
            target = base / "output.data"
            stats_path = base / "stats.json"
            source.write_bytes(record)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = bullet_data.main(
                    [
                        "--curate",
                        "--mirror",
                        "--shuffle-seed",
                        "1",
                        "--stats",
                        str(stats_path),
                        str(source),
                        str(target),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("curated 1 -> 2 records", stdout.getvalue())
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(stats["output_records"], 2)
            self.assertEqual(target.stat().st_size, 64)

            text = base / "input.txt"
            converted = base / "output.txt"
            text.write_text(
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 | 0.5\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(bullet_data.main([str(text), str(converted)]), 0)
            self.assertEqual(
                converted.read_text(encoding="utf-8"),
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 "
                "| 0 | 0.5\n",
            )


class RecipeLowDataTests(unittest.TestCase):
    def test_low_data_target_curve_and_ceiling(self) -> None:
        self.assertEqual(recipe.low_data_target_positions(200_000), 5_500_000)
        self.assertEqual(recipe.low_data_target_positions(377_420), 7_274_200)
        self.assertEqual(recipe.low_data_target_positions(1_835_624), 21_856_240)
        self.assertEqual(recipe.low_data_target_positions(8_000_000), 83_500_000)
        with self.assertRaises(recipe.RecipeError):
            recipe.low_data_target_positions(8_000_001)
        with self.assertRaises(recipe.RecipeError):
            recipe.low_data_target_positions(0)

    def test_reads_bullet_data_record_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pool.data"
            path.write_bytes(b"\0" * (32 * 7))
            self.assertEqual(recipe.read_dataset_positions(path), 7)
            path.write_bytes(b"\0" * 33)
            with self.assertRaises(recipe.RecipeError):
                recipe.read_dataset_positions(path)

    def test_cli_low_data_profile(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = recipe.main(
                ["--positions", "1000000", "--profile", "low-data", "--json"]
            )
        self.assertEqual(code, 0)
        data = json.loads(stdout.getvalue())
        self.assertEqual(data["target_positions"], 13_500_000)
        self.assertEqual(data["superbatches"], 14)


class ValidationMirrorTests(unittest.TestCase):
    def test_mirror_fen_reverses_files_and_roundtrips(self) -> None:
        fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 5"
        mirrored = make_validation_set.mirror_fen(fen)
        self.assertEqual(
            mirrored,
            "r2kqb1r/ppp1pppp/2n2n2/3p1b2/3P1B2/2N5/PPP1PPPP/R2KQBNR w KQkq - 4 5",
        )
        self.assertEqual(make_validation_set.mirror_fen(mirrored), fen)


if __name__ == "__main__":
    unittest.main()
