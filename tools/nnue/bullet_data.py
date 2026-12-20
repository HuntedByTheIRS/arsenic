#!/usr/bin/env python3
"""Convert Arsenic FEN | probability data to Bullet's text format.

Each input line is ``<FEN> | <white-relative probability>``. The probability
is converted to a white-relative centipawn score using the Arsenic WDL scale
and written as ``<FEN> | <score> | <result>`` for Bullet's text converter.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

WDL_SCALE = 0.00368208


def convert(input_path: Path, output_path: Path, wdl_scale: float,
            score_clip: int, limit: int | None) -> None:
    written = 0
    skipped = 0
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
                    result = float(result_text)
                except ValueError as error:
                    raise SystemExit(
                        f"{input_path}:{line_number}: {error}"
                    ) from error
            elif len(fields) == 2:
                fen, probability_text = fields
                try:
                    probability = float(probability_text)
                except ValueError as error:
                    raise SystemExit(
                        f"{input_path}:{line_number}: invalid probability"
                    ) from error
                if not 0.0 < probability < 1.0:
                    skipped += 1
                    continue
                score = round(
                    math.log(probability / (1.0 - probability)) / wdl_scale
                )
                result = 0.5
            else:
                raise SystemExit(
                    f"{input_path}:{line_number}: expected 2 or 3 fields"
                )
            score = max(-score_clip, min(score_clip, int(score)))
            if result >= 0.75:
                result_token = "1.0"
            elif result <= 0.25:
                result_token = "0.0"
            else:
                result_token = "0.5"
            target.write(f"{fen} | {score} | {result_token}\n")
            written += 1
            if limit is not None and written >= limit:
                break
    print(
        f"wrote {written} positions to {output_path}"
        + (f" (skipped {skipped} saturated labels)" if skipped else "")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wdl-scale", type=float, default=WDL_SCALE)
    parser.add_argument("--score-clip", type=int, default=10000)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    convert(args.input, args.output, args.wdl_scale, args.score_clip,
            args.limit)


if __name__ == "__main__":
    main()
