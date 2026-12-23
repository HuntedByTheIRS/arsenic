#!/usr/bin/env python3
"""Compute a dataset-size-aware Bullet training recipe.

The trainer counts training length in superbatches, and a superbatch should
be about one pass over the dataset.  This helper converts a target total
number of training positions into ``--superbatches`` and
``--batches-per-superbatch`` values using the ARSP dataset position count.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_BATCH_SIZE = 16_384
DEFAULT_TARGET_POSITIONS = 330_000_000
DEFAULT_MAX_EPOCHS = 100
LOW_DATA_TARGET_FLOOR = 4_000_000
LOW_DATA_TARGET_SLOPE = 10
LOW_DATA_TARGET_OFFSET = 3_500_000
LOW_DATA_DATASET_CEILING = 8_000_000
BULLET_RECORD_BYTES = 32


class RecipeError(ValueError):
    """Raised when a recipe request is invalid or exceeds its ceiling."""


@dataclass(frozen=True)
class TrainingRecipe:
    dataset_positions: int
    target_positions: int
    batch_size: int
    max_epochs: int
    batches_per_superbatch: int
    positions_per_superbatch: int
    superbatches: int
    total_positions: int
    passes: float

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _round_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator // 2) // denominator


def compute_recipe(
    dataset_positions: int,
    target_positions: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
) -> TrainingRecipe:
    """Return trainer settings for a target total position count.

    ``batches_per_superbatch`` is the dataset size rounded to the nearest
    batch, so one superbatch is about one pass over the data.  The number of
    superbatches is likewise the target divided by one superbatch, rounded
    to the nearest whole superbatch.  At least one superbatch is always
    returned.  The default ceiling is ``max_epochs`` superbatches, which is
    about ``max_epochs`` passes over the dataset.
    """
    if dataset_positions <= 0:
        raise RecipeError(f"dataset positions must be positive, got {dataset_positions}")
    if target_positions <= 0:
        raise RecipeError(f"target positions must be positive, got {target_positions}")
    if batch_size <= 0:
        raise RecipeError(f"batch size must be positive, got {batch_size}")
    if max_epochs <= 0:
        raise RecipeError(f"max epochs must be positive, got {max_epochs}")

    batches_per_superbatch = max(1, _round_div(dataset_positions, batch_size))
    positions_per_superbatch = batches_per_superbatch * batch_size
    superbatches = max(1, _round_div(target_positions, positions_per_superbatch))
    if superbatches > max_epochs:
        raise RecipeError(
            f"target {target_positions} positions needs {superbatches} superbatches "
            f"of {positions_per_superbatch} positions on a {dataset_positions}-position "
            f"dataset, above the {max_epochs} epoch ceiling; lower --target-positions "
            f"or raise --max-epochs"
        )
    total_positions = superbatches * positions_per_superbatch
    passes = total_positions / dataset_positions
    if passes > max_epochs:
        raise RecipeError(
            f"target {target_positions} positions trains {passes:.2f} passes over the "
            f"{dataset_positions}-position dataset, above the {max_epochs} epoch "
            f"ceiling; lower --target-positions or raise --max-epochs"
        )
    return TrainingRecipe(
        dataset_positions=dataset_positions,
        target_positions=target_positions,
        batch_size=batch_size,
        max_epochs=max_epochs,
        batches_per_superbatch=batches_per_superbatch,
        positions_per_superbatch=positions_per_superbatch,
        superbatches=superbatches,
        total_positions=total_positions,
        passes=passes,
    )


def low_data_target_positions(dataset_positions: int) -> int:
    """Return a measured low-data target total training position count.

    Small pools overfit sooner than the full public dataset, and curation
    changes the record count, so the target scales with the pool: ten passes
    plus a 3.5M position floor, bounded below at 4M positions.  The profile
    rejects pools above 8M positions, where the public 330M target applies.
    """
    if dataset_positions <= 0:
        raise RecipeError(f"dataset positions must be positive, got {dataset_positions}")
    if dataset_positions > LOW_DATA_DATASET_CEILING:
        raise RecipeError(
            f"low-data profile targets pools up to {LOW_DATA_DATASET_CEILING} "
            f"positions, got {dataset_positions}; pass --target-positions for "
            "a larger dataset"
        )
    target = dataset_positions * LOW_DATA_TARGET_SLOPE + LOW_DATA_TARGET_OFFSET
    return min(DEFAULT_TARGET_POSITIONS, max(LOW_DATA_TARGET_FLOOR, target))


def read_dataset_positions(path: Path) -> int:
    """Read positions from an ARSP manifest or a BulletFormat ``.data`` file."""
    if path.is_file() and path.suffix == ".data":
        size = path.stat().st_size
        if size % BULLET_RECORD_BYTES:
            raise RecipeError(
                f"BulletFormat file {path} size {size} is not a multiple of "
                f"{BULLET_RECORD_BYTES} bytes"
            )
        positions = size // BULLET_RECORD_BYTES
        if positions <= 0:
            raise RecipeError(f"BulletFormat file {path} has no positions")
        return positions
    manifest = path if path.is_file() else path / "manifest.json"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except OSError as error:
        raise RecipeError(f"cannot read ARSP manifest {manifest}: {error}") from error
    except ValueError as error:
        raise RecipeError(f"invalid ARSP manifest {manifest}: {error}") from error
    if not isinstance(data, dict):
        raise RecipeError(f"invalid ARSP manifest {manifest}: expected a JSON object")
    positions = data.get("positions")
    if not isinstance(positions, int) or isinstance(positions, bool) or positions <= 0:
        raise RecipeError(f"ARSP manifest {manifest} has no positive positions count")
    return positions


def format_recipe(recipe: TrainingRecipe) -> str:
    flags = (
        f"--batch-size {recipe.batch_size} "
        f"--batches-per-superbatch {recipe.batches_per_superbatch} "
        f"--superbatches {recipe.superbatches}"
    )
    return (
        f"dataset positions: {recipe.dataset_positions}\n"
        f"target positions: {recipe.target_positions}\n"
        f"superbatches: {recipe.superbatches}\n"
        f"batches per superbatch: {recipe.batches_per_superbatch}\n"
        f"positions per superbatch: {recipe.positions_per_superbatch}\n"
        f"total training positions: {recipe.total_positions} "
        f"({recipe.passes:.2f} passes over the dataset)\n"
        f"trainer flags: {flags}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--dataset",
        type=Path,
        help="ARSP dataset directory containing manifest.json",
    )
    source.add_argument(
        "--positions",
        type=int,
        help="dataset position count when no ARSP manifest is available",
    )
    parser.add_argument(
        "--target-positions",
        type=int,
        default=None,
        help=f"target total training positions (default: {DEFAULT_TARGET_POSITIONS}, "
        "or the low-data profile value with --profile low-data)",
    )
    parser.add_argument(
        "--profile",
        choices=("default", "low-data"),
        default="default",
        help="recipe profile; low-data selects a pool-size target up to 8M positions",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"positions per batch (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=DEFAULT_MAX_EPOCHS,
        help=f"ceiling on computed superbatches (default: {DEFAULT_MAX_EPOCHS})",
    )
    parser.add_argument("--json", action="store_true", help="print the recipe as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        positions = (
            read_dataset_positions(args.dataset)
            if args.dataset is not None
            else args.positions
        )
        if args.target_positions is not None and args.profile == "low-data":
            raise RecipeError(
                "--target-positions cannot be combined with --profile low-data"
            )
        target_positions = args.target_positions
        if target_positions is None:
            target_positions = (
                low_data_target_positions(positions)
                if args.profile == "low-data"
                else DEFAULT_TARGET_POSITIONS
            )
        recipe = compute_recipe(
            positions,
            target_positions,
            args.batch_size,
            args.max_epochs,
        )
    except RecipeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(recipe.as_dict(), indent=2, sort_keys=True))
    else:
        print(format_recipe(recipe))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
