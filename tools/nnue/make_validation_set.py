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


def mirror_fen(fen: str) -> str:
    """Mirror a FEN horizontally while preserving side to move and counters."""
    fields = fen.split()
    if len(fields) < 2:
        raise ValueError("FEN must contain a placement and side to move")
    ranks = fields[0].split("/")
    if len(ranks) != 8:
        raise ValueError("FEN placement must have eight ranks")
    mirrored_ranks = []
    for rank in ranks:
        cells = []
        for char in rank:
            if char in "12345678":
                cells.extend(["."] * int(char))
            else:
                cells.append(char)
        if len(cells) != 8:
            raise ValueError("FEN rank width must be eight squares")
        compressed = []
        empty = 0
        for cell in reversed(cells):
            if cell == ".":
                empty += 1
            else:
                if empty:
                    compressed.append(str(empty))
                    empty = 0
                compressed.append(cell)
        if empty:
            compressed.append(str(empty))
        mirrored_ranks.append("".join(compressed))
    return " ".join(["/".join(mirrored_ranks), *fields[1:]])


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
    parser.add_argument(
        "--mirror-disjoint",
        action="store_true",
        help="also drop positions whose horizontal mirror shares a board key with the target dataset",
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
        if args.mirror_disjoint:
            mirror_path = Path(temp_dir) / "mirrored.txt"
            mirror_lines = []
            for line in lines:
                placement = line.split("|")[0].strip()
                mirror_lines.append(f"{mirror_fen(placement)} | 0 | 0.5")
            mirror_path.write_text("\n".join(mirror_lines) + "\n", encoding="utf-8")
            _, mirror_keys, mirror_matched, _ = analyze(
                mirror_path,
                data_path=args.data,
                arsp_path=args.arsp,
                arsp_binary=args.arsp_binary,
            )
            mirror_hits = sum(
                1 for key in mirror_keys if key in mirror_matched
            )
            disjoint = [
                line
                for line, key, mirror_key in zip(lines, keys, mirror_keys)
                if key not in matched and mirror_key not in mirror_matched
            ]
            stats["mirror_matched_lines"] = mirror_hits
            stats["mirror_disjoint_lines"] = len(disjoint)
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
            f"(sha256 {digest}, matched {stats['matched_lines']} lines"
            + (
                f", mirror matched {stats['mirror_matched_lines']} lines"
                if "mirror_matched_lines" in stats
                else ""
            )
            + ")"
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
