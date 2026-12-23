#!/usr/bin/env python3
"""Convert Arsenic FEN | target data to Bullet's text format.

Each input line is either ``<FEN> | <white-relative probability>`` or
``<FEN> | <result>`` where result is ``1-0``, ``0-1``, ``1/2-1/2``, ``draw``,
or a number in [0, 1]. Probabilities and results are converted to
white-relative centipawn scores with the Arsenic WDL scale, and the output is
``<FEN> | <score> | <result>`` for ``arsenic-bullet convert``.

Train probability targets with ``--wdl 0.0`` and an eval scale equal to
``1 / WDL_SCALE`` (271.5856).

With ``--curate`` the input and output are 32-byte BulletFormat ``.data``
records instead of text.  The curation stages run in a fixed order: dedup by
canonical NNUE board key, drop mate labels clamped at +/-10000, append
horizontal mirror copies, and deterministically shuffle.  The stages are
independent so a caller can enable only the ones it needs.  ``--stats`` writes
the record counts and output SHA-256 as JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from labels import BULLET_SCORE_CLIP

WDL_SCALE = 0.00368208
BULLET_RECORD_BYTES = 32

RESULT_TOKENS = {
    "1-0": 1.0,
    "0-1": 0.0,
    "1/2-1/2": 0.5,
    "draw": 0.5,
}


def parse_target(token: str, wdl_scale: float) -> tuple[int, bool]:
    key = token.strip().lower()
    probability: float
    if key in RESULT_TOKENS:
        probability = RESULT_TOKENS[key]
    else:
        try:
            probability = float(key)
        except ValueError as error:
            raise ValueError(f"invalid target '{token}'") from error
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"target out of range '{token}'")
    clamped = min(max(probability, 1e-4), 1.0 - 1e-4)
    score = round(math.log(clamped / (1.0 - clamped)) / wdl_scale)
    return score, clamped != probability


def convert(input_path: Path, output_path: Path, wdl_scale: float,
            score_clip: int, limit: int | None) -> None:
    written = 0
    clamped_count = 0
    with input_path.open("r", encoding="utf-8") as source, \
            output_path.open("w", encoding="utf-8") as target:
        for line_number, raw in enumerate(source, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = [part.strip() for part in line.split("|")]
            if len(fields) == 3:
                fen, score_text, result_text = fields
                try:
                    score = int(score_text)
                except ValueError as error:
                    raise SystemExit(
                        f"{input_path}:{line_number}: {error}"
                    ) from error
                key = result_text.strip().lower()
                if key in RESULT_TOKENS:
                    result = RESULT_TOKENS[key]
                else:
                    try:
                        result = float(key)
                    except ValueError as error:
                        raise SystemExit(
                            f"{input_path}:{line_number}: invalid result"
                        ) from error
                    if not 0.0 <= result <= 1.0:
                        raise SystemExit(
                            f"{input_path}:{line_number}: result out of range"
                        )
                result_token = (
                    "1.0" if result >= 0.75 else
                    "0.0" if result <= 0.25 else "0.5"
                )
            elif len(fields) == 2:
                fen, target_text = fields
                try:
                    score, clamped = parse_target(target_text, wdl_scale)
                except ValueError as error:
                    raise SystemExit(
                        f"{input_path}:{line_number}: {error}"
                    ) from error
                if clamped:
                    clamped_count += 1
                result_token = "0.5"
            else:
                raise SystemExit(
                    f"{input_path}:{line_number}: expected 2 or 3 fields"
                )
            score = max(-score_clip, min(score_clip, int(score)))
            target.write(f"{fen} | {score} | {result_token}\n")
            written += 1
            if limit is not None and written >= limit:
                break
    print(
        f"wrote {written} positions to {output_path}"
        + (f" ({clamped_count} saturated targets clamped)" if clamped_count else "")
    )


def _require_numpy():
    try:
        import numpy as np
    except ImportError as error:
        raise SystemExit(
            "curating BulletFormat data needs NumPy; "
            "install tools/nnue/requirements.txt"
        ) from error
    return np


def _mirror_records(np: Any, records: Any, chunk: int = 500_000) -> Any:
    """Return horizontal mirror copies of 32-byte BulletFormat records.

    The packed piece nibbles are ordered by ascending square, so a mirror
    reverses the piece codes within each rank and bit-reverses each rank byte
    of the occupancy bitboard.  King squares and the score/result fields stay
    in the same layout; the extra bytes are cleared.
    """
    reverse_byte = np.array(
        [int(f"{value:08b}"[::-1], 2) for value in range(256)], dtype=np.uint8
    )
    popcount = np.array(
        [bin(value).count("1") for value in range(256)], dtype=np.uint8
    )
    total = len(records)
    out = np.empty_like(records)
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        source = records[start:end]
        count = end - start
        occupancy = np.ascontiguousarray(source[:, 0:8]).view("<u8").reshape(count)
        mirrored_occupancy = np.zeros(count, dtype=np.uint64)
        for rank in range(8):
            byte = (
                (occupancy >> np.uint64(8 * rank)) & np.uint64(0xFF)
            ).astype(np.uint8)
            mirrored_occupancy |= (
                reverse_byte[byte].astype(np.uint64) << np.uint64(8 * rank)
            )
        packed = source[:, 8:24]
        nibbles = np.empty((count, 32), dtype=np.uint8)
        nibbles[:, 0::2] = packed & np.uint8(0x0F)
        nibbles[:, 1::2] = packed >> np.uint8(4)
        mirrored_nibbles = np.zeros((count, 32), dtype=np.uint8)
        rows = np.arange(count)
        offset = np.zeros(count, dtype=np.int64)
        for rank in range(8):
            byte = (
                (occupancy >> np.uint64(8 * rank)) & np.uint64(0xFF)
            ).astype(np.uint8)
            rank_count = popcount[byte].astype(np.int64)
            for slot in range(8):
                valid = slot < rank_count
                if not valid.any():
                    continue
                selected_rows = rows[valid]
                source_index = offset[valid] + slot
                destination_index = (
                    offset[valid] + (rank_count[valid] - 1 - slot)
                )
                mirrored_nibbles[selected_rows, destination_index] = nibbles[
                    selected_rows, source_index
                ]
            offset += rank_count
        mirrored_packed = np.empty((count, 16), dtype=np.uint8)
        mirrored_packed[:, :] = (
            (mirrored_nibbles[:, 0::2] & np.uint8(0x0F))
            | (mirrored_nibbles[:, 1::2] << np.uint8(4))
        )
        target = out[start:end]
        target[:, 0:8] = mirrored_occupancy.view(np.uint8).reshape(count, 8)
        target[:, 8:24] = mirrored_packed
        target[:, 24:27] = source[:, 24:27]
        target[:, 27] = source[:, 27] ^ np.uint8(7)
        target[:, 28] = source[:, 28] ^ np.uint8(7)
        target[:, 29:32] = 0
    return out


def curate_records(
    input_path: Path,
    output_path: Path,
    *,
    dedup: bool = False,
    drop_mates: bool = False,
    mirror: bool = False,
    shuffle_seed: int | None = None,
    limit: int | None = None,
    chunk_records: int = 500_000,
) -> dict[str, Any]:
    """Curate 32-byte BulletFormat records and write a new ``.data`` file."""
    np = _require_numpy()
    file_size = input_path.stat().st_size
    if file_size % BULLET_RECORD_BYTES:
        raise SystemExit(
            f"{input_path}: BulletFormat file size {file_size} is not a "
            f"multiple of {BULLET_RECORD_BYTES} bytes"
        )
    available = file_size // BULLET_RECORD_BYTES
    count = available if limit is None else min(available, max(0, limit))
    if available == 0:
        raw = np.zeros((0,), dtype=np.uint8)
    else:
        raw = np.memmap(input_path, dtype=np.uint8, mode="r")
    records = raw[: count * BULLET_RECORD_BYTES].reshape(count, BULLET_RECORD_BYTES)
    stats: dict[str, Any] = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "input_records": count,
        "input_file_records": available,
        "dedup": dedup,
        "drop_mates": drop_mates,
        "mirror": mirror,
        "shuffle_seed": shuffle_seed,
        "limit": limit,
        "duplicates_removed": 0,
        "mate_labels_removed": 0,
        "mirrored_records_added": 0,
    }
    if dedup and count > 0:
        keys = np.ascontiguousarray(records[:, :24]).view("V24").ravel()
        _, keep = np.unique(keys, return_index=True)
        keep.sort()
        stats["duplicates_removed"] = int(count - len(keep))
        records = records[keep]
        count = len(records)
    if drop_mates and count > 0:
        scores = np.frombuffer(
            np.ascontiguousarray(records[:, 24:26]).tobytes(), dtype="<i2"
        ).reshape(count)
        keep_mask = np.abs(scores.astype(np.int32)) < BULLET_SCORE_CLIP
        if not keep_mask.all():
            stats["mate_labels_removed"] = int(count - np.count_nonzero(keep_mask))
            records = records[keep_mask]
            count = len(records)
    if mirror and count > 0:
        mirrored = _mirror_records(np, records, chunk=chunk_records)
        combined = np.empty((count * 2, BULLET_RECORD_BYTES), dtype=np.uint8)
        combined[:count] = records
        combined[count:] = mirrored
        stats["mirrored_records_added"] = count
        records = combined
        count = len(records)
    permutation = None
    if shuffle_seed is not None and count > 1:
        rng = np.random.default_rng(shuffle_seed)
        permutation = rng.permutation(count)
    stats["output_records"] = count
    stats["output_bytes"] = count * BULLET_RECORD_BYTES
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f"{output_path.name}.tmp.{os.getpid()}")
    digest = hashlib.sha256()
    try:
        with temporary.open("wb") as handle:
            for start in range(0, count, chunk_records):
                end = min(count, start + chunk_records)
                if permutation is not None:
                    block = records[permutation[start:end]]
                else:
                    block = records[start:end]
                data = np.ascontiguousarray(block).tobytes()
                handle.write(data)
                digest.update(data)
        stats["output_sha256"] = digest.hexdigest()
        del records
        del raw
        os.replace(temporary, output_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wdl-scale", type=float, default=WDL_SCALE)
    parser.add_argument("--score-clip", type=int, default=10000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--curate",
        action="store_true",
        help="curate 32-byte BulletFormat .data records",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="with --curate, drop duplicate positions by normalized board key",
    )
    parser.add_argument(
        "--drop-mates",
        action="store_true",
        help="with --curate, drop labels at the +/-10000 mate clip",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="with --curate, append horizontal mirror copies",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        help="with --curate, shuffle records deterministically with this seed",
    )
    parser.add_argument(
        "--stats",
        type=Path,
        default=None,
        help="with --curate, write curation statistics as JSON",
    )
    args = parser.parse_args(argv)
    if args.curate:
        stats = curate_records(
            args.input,
            args.output,
            dedup=args.dedup,
            drop_mates=args.drop_mates,
            mirror=args.mirror,
            shuffle_seed=args.shuffle_seed,
            limit=args.limit,
        )
        if args.stats is not None:
            args.stats.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.stats.with_name(
                f"{args.stats.name}.tmp.{os.getpid()}"
            )
            temporary.write_text(
                json.dumps(stats, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, args.stats)
        print(
            f"curated {stats['input_records']} -> {stats['output_records']} "
            f"records to {args.output} "
            f"(duplicates {stats['duplicates_removed']}, "
            f"mates {stats['mate_labels_removed']}, "
            f"mirrored {stats['mirrored_records_added']}, "
            f"shuffle_seed {stats['shuffle_seed']})"
        )
        return 0
    if args.dedup or args.drop_mates or args.mirror or args.shuffle_seed is not None:
        parser.error("--dedup, --drop-mates, --mirror, and --shuffle-seed require --curate")
    if args.stats is not None:
        parser.error("--stats requires --curate")
    convert(
        args.input,
        args.output,
        args.wdl_scale,
        args.score_clip,
        args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
