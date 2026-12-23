#!/usr/bin/env python3
"""Check or filter validation text against a training dataset by board key.

FEN text comparisons miss overlap because decoded ARSP/BulletFormat positions
reset move counters and repeat opening positions across seeds.  This tool
compares the canonical NNUE board key instead: the side-to-move normalized
occupancy and packed piece nibbles, ignoring castling rights, en passant, and
move counters.

Supported targets are 32-byte BulletFormat ``.data`` files and ARSP dataset
directories.  ARSP datasets are decoded to a temporary BulletFormat file with
the native ``arsp bullet`` command before scanning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from board_key import (
    BULLET_RECORD_BYTES,
    FenError,
    board_key,
    key_hash,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised where NumPy is unavailable
    np = None

BULLET_DTYPE = np.dtype(
    [
        ("occ", "<u8"),
        ("pcs", "V16"),
        ("score", "<i2"),
        ("result", "u1"),
        ("ksq", "u1"),
        ("opp_ksq", "u1"),
        ("extra", "V3"),
    ]
) if np is not None else None

MASK64 = (1 << 64) - 1


def _splitmix_np(values: Any) -> Any:
    values = values + np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def _hash_np(occ: Any, low: Any, high: Any) -> Any:
    with np.errstate(over="ignore"):
        return (
            _splitmix_np(occ)
            ^ (_splitmix_np(low) ^ np.uint64(0x517CC1B727220A95))
            ^ _splitmix_np(high ^ np.uint64(0xA5A5A5A5A5A5A5A5))
        )


def load_validation(path: Path) -> tuple[list[str], list[bytes]]:
    lines: list[str] = []
    keys: list[bytes] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fen = line.split("|")[0].strip()
            try:
                occupancy, packed = board_key(fen)
            except FenError as error:
                raise SystemExit(f"{path}:{line_number}: {error}") from error
            lines.append(line)
            keys.append(occupancy.to_bytes(8, "little") + packed)
    return lines, keys


def resolve_arsp_binary(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    for variable in ("ARSP_BINARY", "TTEST_ARSP_BINARY"):
        value = os.environ.get(variable)
        if value:
            candidates.append(Path(value))
    executable = "arsp.exe" if os.name == "nt" else "arsp"
    root = Path(__file__).resolve().parents[2]
    candidates.append(root / "build" / "arsp" / executable)
    found = shutil.which("arsp")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file() and (
            os.name == "nt" or os.access(candidate, os.X_OK)
        ):
            return candidate
    raise SystemExit(
        "cannot find the arsp binary; build it with python3 build.py arsp "
        "or pass --arsp-binary"
    )


def _scan_bullet_numpy(
    data_path: Path,
    hash_to_keys: dict[int, list[bytes]],
    key_indices: dict[bytes, list[int]],
) -> set[bytes]:
    matched: set[bytes] = set()
    if not hash_to_keys:
        return matched
    sorted_hashes = np.array(sorted(hash_to_keys), dtype=np.uint64)
    record_count = data_path.stat().st_size // BULLET_RECORD_BYTES
    records = np.memmap(data_path, dtype=BULLET_DTYPE, mode="r", shape=(record_count,))
    chunk_size = 1_000_000
    for start in range(0, record_count, chunk_size):
        end = min(record_count, start + chunk_size)
        chunk = records[start:end]
        size = end - start
        occ = np.asarray(chunk["occ"], dtype=np.uint64)
        pcs_bytes = chunk["pcs"].tobytes()
        pcs64 = np.frombuffer(pcs_bytes, dtype="<u8").reshape(size, 2)
        hashes = _hash_np(occ, pcs64[:, 0], pcs64[:, 1])
        positions = np.searchsorted(sorted_hashes, hashes)
        clipped = np.clip(positions, 0, len(sorted_hashes) - 1)
        hits = sorted_hashes[clipped] == hashes
        if not hits.any():
            continue
        hit_hashes = np.unique(hashes[hits])
        for hash_value in hit_hashes.tolist():
            candidates = hash_to_keys[int(hash_value)]
            for local in np.nonzero(hashes == np.uint64(hash_value))[0].tolist():
                key = (
                    int(occ[local]).to_bytes(8, "little")
                    + pcs_bytes[local * 16 : (local + 1) * 16]
                )
                if key in candidates and key in key_indices:
                    matched.add(key)
    return matched


def _scan_bullet_python(
    data_path: Path,
    key_indices: dict[bytes, list[int]],
) -> set[bytes]:
    matched: set[bytes] = set()
    size = data_path.stat().st_size
    if size % BULLET_RECORD_BYTES:
        raise SystemExit(
            f"{data_path}: BulletFormat file size is not a multiple of 32 bytes"
        )
    with data_path.open("rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            usable = len(chunk) - (len(chunk) % BULLET_RECORD_BYTES)
            for offset in range(0, usable, BULLET_RECORD_BYTES):
                key = chunk[offset : offset + 24]
                if key in key_indices:
                    matched.add(key)
    return matched


def scan_bullet_target(
    data_path: Path, validation_keys: list[bytes]
) -> set[bytes]:
    if data_path.stat().st_size % BULLET_RECORD_BYTES:
        raise SystemExit(
            f"{data_path}: BulletFormat file size is not a multiple of 32 bytes"
        )
    key_indices: dict[bytes, list[int]] = {}
    for index, key in enumerate(validation_keys):
        key_indices.setdefault(key, []).append(index)
    if np is not None:
        hash_to_keys: dict[int, list[bytes]] = {}
        for key in key_indices:
            occupancy = int.from_bytes(key[:8], "little")
            packed = key[8:]
            hash_value = key_hash(occupancy, packed)
            hash_to_keys.setdefault(hash_value, []).append(key)
        return _scan_bullet_numpy(data_path, hash_to_keys, key_indices)
    return _scan_bullet_python(data_path, key_indices)


def analyze(
    validation_path: Path,
    *,
    data_path: Path | None = None,
    arsp_path: Path | None = None,
    arsp_binary: str | None = None,
) -> tuple[list[str], list[bytes], set[bytes], dict[str, Any]]:
    lines, keys = load_validation(validation_path)
    unique_keys = set(keys)
    target_format = "data" if data_path is not None else "arsp"
    if data_path is not None:
        matched = scan_bullet_target(data_path, keys)
        target_records = data_path.stat().st_size // BULLET_RECORD_BYTES
        target_name = str(data_path)
    else:
        assert arsp_path is not None
        binary = resolve_arsp_binary(arsp_binary)
        with tempfile.TemporaryDirectory(prefix="arsenic-overlap-") as temp_dir:
            decoded = Path(temp_dir) / "dataset.data"
            result = subprocess.run(
                [
                    str(binary),
                    "bullet",
                    "--dataset",
                    str(arsp_path),
                    "--output",
                    str(decoded),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip()
                raise SystemExit(f"arsp bullet failed: {detail}")
            matched = scan_bullet_target(decoded, keys)
            target_records = decoded.stat().st_size // BULLET_RECORD_BYTES
        target_name = str(arsp_path)
    matched_lines = sum(1 for key in keys if key in matched)
    stats: dict[str, Any] = {
        "validation": {
            "path": str(validation_path),
            "lines": len(lines),
            "unique_board_keys": len(unique_keys),
            "duplicate_lines": len(lines) - len(unique_keys),
        },
        "target": {
            "format": target_format,
            "path": target_name,
            "records": target_records,
        },
        "matched_lines": matched_lines,
        "matched_unique_keys": len(matched),
        "disjoint_lines": len(lines) - matched_lines,
        "overlap_fraction": (
            len(matched) / len(unique_keys) if unique_keys else 0.0
        ),
    }
    return lines, keys, matched, stats


def filter_lines(
    lines: list[str], keys: list[bytes], matched: set[bytes]
) -> list[str]:
    return [line for line, key in zip(lines, keys) if key not in matched]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--data", type=Path, help="BulletFormat .data file")
    target.add_argument("--arsp", type=Path, help="ARSP dataset directory")
    parser.add_argument("--out", type=Path, default=None,
                        help="write validation lines with matching keys removed")
    parser.add_argument("--stats", type=Path, default=None,
                        help="write machine-readable JSON stats")
    parser.add_argument("--arsp-binary", default=None)
    args = parser.parse_args(argv)

    lines, keys, matched, stats = analyze(
        args.val,
        data_path=args.data,
        arsp_path=args.arsp,
        arsp_binary=args.arsp_binary,
    )
    if args.out is not None:
        disjoint = filter_lines(lines, keys, matched)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        data = ("\n".join(disjoint) + ("\n" if disjoint else "")).encode("utf-8")
        temporary = args.out.with_name(args.out.name + f".tmp.{os.getpid()}")
        temporary.write_bytes(data)
        os.replace(temporary, args.out)
        stats["output"] = {
            "path": str(args.out),
            "lines": len(disjoint),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    if args.stats is not None:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(
            json.dumps(stats, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    validation = stats["validation"]
    target_stats = stats["target"]
    print(
        f"lines={validation['lines']} "
        f"unique_board_keys={validation['unique_board_keys']} "
        f"duplicate_lines={validation['duplicate_lines']} "
        f"target={target_stats['format']} "
        f"target_records={target_stats['records']} "
        f"matched_lines={stats['matched_lines']} "
        f"matched_unique_keys={stats['matched_unique_keys']} "
        f"disjoint_lines={stats['disjoint_lines']} "
        f"overlap_fraction={stats['overlap_fraction']:.6f}"
        + (
            f" output_lines={stats['output']['lines']} "
            f"output_sha256={stats['output']['sha256']}"
            if "output" in stats
            else ""
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
