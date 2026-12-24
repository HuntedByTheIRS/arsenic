"""Shared SCENT v1 layout and quantization schema for Python tools."""

from __future__ import annotations

EXTRACTOR_PIECE_SQUARE = 1
EXTRACTOR_PIECE_COUNT = 2
EXTRACTOR_SIDE_TO_MOVE = 3

PIECE_SQUARE_ROWS = 768
PIECE_COUNT_ROWS = 132
INPUT_COUNT = PIECE_SQUARE_ROWS + PIECE_COUNT_ROWS + 1
MATERIAL_OFFSET = PIECE_SQUARE_ROWS
TEMPO_ROW = MATERIAL_OFFSET + PIECE_COUNT_ROWS
MAX_ACTIVE_ROWS = 64

QA = 255
QB = 64
OUTPUT_DENOMINATOR = QA * QB * 256

FEATURE_GROUPS = [
    (EXTRACTOR_PIECE_SQUARE, 1, 0, PIECE_SQUARE_ROWS),
    (EXTRACTOR_PIECE_COUNT, 1, MATERIAL_OFFSET, PIECE_COUNT_ROWS),
    (EXTRACTOR_SIDE_TO_MOVE, 1, TEMPO_ROW, 1),
]

CONCEPTS = [
    {"name": "material", "hidden": 48, "row_offset": MATERIAL_OFFSET, "row_count": PIECE_COUNT_ROWS, "bound": 100},
    {"name": "pawns", "hidden": 96, "row_offset": 0, "row_count": 128, "bound": 60},
    {"name": "minors", "hidden": 128, "row_offset": 128, "row_count": 256, "bound": 80},
    {"name": "heavies", "hidden": 128, "row_offset": 384, "row_count": 256, "bound": 80},
    {"name": "king", "hidden": 96, "row_offset": 640, "row_count": 128, "bound": 120},
    {"name": "activity", "hidden": 0, "row_offset": 0, "row_count": 0, "bound": 0},
    {"name": "tempo", "hidden": 16, "row_offset": TEMPO_ROW, "row_count": 1, "bound": 20},
    {"name": "endgame", "hidden": 0, "row_offset": 0, "row_count": 0, "bound": 0},
]

PIECE_TYPE = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}


def piece_square_row(piece: str, square: int, white_perspective: bool) -> int:
    white = piece.isupper()
    kind = PIECE_TYPE[piece.lower()]
    own = white == white_perspective
    relative_square = square if white_perspective else square ^ 56
    if kind == 0:
        base = 0 + (0 if own else 64)
    elif kind == 1:
        base = 128 + (0 if own else 64)
    elif kind == 2:
        base = 128 + (128 if own else 192)
    elif kind == 3:
        base = 384 + (0 if own else 64)
    elif kind == 4:
        base = 384 + (128 if own else 192)
    else:
        base = 640 + (0 if own else 64)
    return base + relative_square


def active_rows(pieces: list[tuple[int, str]], perspective_white: bool) -> list[int]:
    rows: list[int] = []
    counts = [0] * 12
    for square, piece in pieces:
        rows.append(piece_square_row(piece, square, perspective_white))
        white = piece.isupper()
        own = white == perspective_white
        counts[PIECE_TYPE[piece.lower()] + (0 if own else 6)] += 1
    for relative_type, count in enumerate(counts):
        rows.append(MATERIAL_OFFSET + relative_type * 11 + min(count, 10))
    rows.append(TEMPO_ROW)
    return rows
