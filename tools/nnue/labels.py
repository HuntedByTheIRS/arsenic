#!/usr/bin/env python3
"""Score-label classification shared by validation and tooling.

Raw datagen and AXCP text store mate scores near +/-30000. BulletFormat
ChessBoard records store an i16 score and both the C++ AXCP exporter and
Bullet's text parser clip labels to [-10000, 10000], so a mate label exported
through BulletFormat appears at exactly +/-10000. Validation calls this module
to keep mate labels out of centipawn error metrics with an explicit threshold.
"""

from __future__ import annotations

from typing import Iterable

DEFAULT_MATE_THRESHOLD = 29000
BULLET_SCORE_CLIP = 10000


def resolve_mate_threshold(
    mate_threshold: int | None, bullet_labels: bool
) -> int:
    """Return the mate threshold and reject conflicting explicit settings."""
    if bullet_labels:
        if (
            mate_threshold is not None
            and mate_threshold != BULLET_SCORE_CLIP
        ):
            raise ValueError(
                "--bullet-labels uses --mate-threshold 10000 and conflicts "
                f"with {mate_threshold}"
            )
        return BULLET_SCORE_CLIP
    if mate_threshold is None:
        return DEFAULT_MATE_THRESHOLD
    if mate_threshold < 1:
        raise ValueError("--mate-threshold must be positive")
    return int(mate_threshold)


def is_mate_label(score: float, threshold: int) -> bool:
    return abs(score) >= threshold


def nonmate_mask(scores: Iterable[float], threshold: int) -> list[bool]:
    return [not is_mate_label(score, threshold) for score in scores]


def clipped_label_count(scores: Iterable[float]) -> int:
    return sum(1 for score in scores if abs(score) == BULLET_SCORE_CLIP)
