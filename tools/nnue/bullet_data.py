#!/usr/bin/env python3
"""Convert Arsenic FEN | target data to Bullet's text format.

Each input line is either ``<FEN> | <white-relative probability>`` or
``<FEN> | <result>`` where result is ``1-0``, ``0-1``, ``1/2-1/2``, ``draw``,
or a number in [0, 1]. Probabilities and results are converted to
white-relative centipawn scores with the Arsenic WDL scale, and the output is
``<FEN> | <score> | <result>`` for ``arsenic-bullet convert``.

Train probability targets with ``--wdl 0.0`` and an eval scale equal to
``1 / WDL_SCALE`` (271.5856).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

WDL_SCALE = 0.00368208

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
