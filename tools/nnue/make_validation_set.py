#!/usr/bin/env python3
"""Rebuild the frozen held-out validation set from its metadata recipe.

The committed metadata in ``tools/nnue/val_deep.json`` records the datagen
command, filtering rules, position count, and SHA-256 checksum for
``build/nnue/val_deep.txt``.  This script runs datagen with that recipe, filters
board-key overlaps against an ARSP dataset or BulletFormat data, and checks the
resulting checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from check_overlap import analyze, filter_lines

ROOT = Path(__file__).resolve().parents[2]


def datagen_command(
    binary: Path, recipe: dict, output: Path, workers: int | None
) -> list[str]:
    command = [
        str(binary),
        "--out",
        str(output),
        "--games",
        str(int(recipe["games"])),
        "--depth",
        str(int(recipe["depth"])),
        "--label-depth",
        str(int(recipe["label_depth"])),
        "--label-interval",
        str(int(recipe["label_interval"])),
        "--positions-per-game",
        str(int(recipe["positions_per_game"])),
        "--skip-plies",
        str(int(recipe["skip_plies"])),
        "--random-plies",
        str(int(recipe["random_plies"])),
        "--random-move-permille",
        str(int(recipe["random_move_permille"])),
        "--workers",
        str(int(workers if workers is not None else recipe["workers"])),
        "--seed",
        str(int(recipe["seed"])),
        "--eval",
        str(recipe["eval"]),
        "--openings",
        str(recipe["openings"]),
    ]
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path(__file__).resolve().parent / "val_deep.json",
    )
    parser.add_argument("--datagen", type=Path, default=None)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--arsp", type=Path)
    target.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--arsp-binary", default=None)
    parser.add_argument("--stats", type=Path, default=None)
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="keep the filtered output even when its checksum differs from metadata",
    )
    args = parser.parse_args(argv)

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    recipe = metadata["recipe"]
    datagen = args.datagen or (ROOT / str(recipe["engine"]))
    if not datagen.is_file():
        raise SystemExit(
            f"datagen binary not found at {datagen}; run python3 build.py --release --native datagen"
        )
    output = args.out or (ROOT / str(metadata["output"]))
    with tempfile.TemporaryDirectory(prefix="arsenic-val-") as temp_dir:
        raw = Path(temp_dir) / "raw.txt"
        command = datagen_command(datagen, recipe, raw, args.workers)
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise SystemExit(f"datagen failed: {detail}")
        raw_digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        if metadata.get("raw_sha256") and raw_digest != metadata["raw_sha256"]:
            print(
                f"warning: raw datagen output sha256 {raw_digest} "
                f"does not match metadata {metadata['raw_sha256']}",
                file=sys.stderr,
            )
        lines, keys, matched, stats = analyze(
            raw,
            data_path=args.data,
            arsp_path=args.arsp,
            arsp_binary=args.arsp_binary,
        )
        disjoint = filter_lines(lines, keys, matched)
        output.parent.mkdir(parents=True, exist_ok=True)
        data = ("\n".join(disjoint) + ("\n" if disjoint else "")).encode("utf-8")
        temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
        temporary.write_bytes(data)
        os.replace(temporary, output)
        digest = hashlib.sha256(data).hexdigest()
        stats["output"] = {
            "path": str(output),
            "lines": len(disjoint),
            "sha256": digest,
        }
        if args.stats is not None:
            args.stats.parent.mkdir(parents=True, exist_ok=True)
            args.stats.write_text(
                json.dumps(stats, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(
            f"wrote {len(disjoint)} positions to {output} "
            f"(sha256 {digest}, matched {stats['matched_lines']} lines)"
        )
        if not args.allow_mismatch:
            expected_positions = int(metadata["positions"])
            expected_sha = str(metadata["sha256"])
            if len(disjoint) != expected_positions or digest != expected_sha:
                raise SystemExit(
                    "filtered validation set does not match metadata: "
                    f"got {len(disjoint)} positions sha256 {digest}, "
                    f"expected {expected_positions} sha256 {expected_sha}; "
                    "use a snapshot matching the metadata or pass --allow-mismatch"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
