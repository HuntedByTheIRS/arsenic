"""Shared SCENT v1 layout and quantization schema for Python tools."""

from __future__ import annotations

EXTRACTOR_PIECE_SQUARE = 1
EXTRACTOR_PIECE_COUNT = 2
EXTRACTOR_SIDE_TO_MOVE = 3
EXTRACTOR_ACTIVITY_MOTIFS = 4

PIECE_SQUARE_ROWS = 768
PIECE_COUNT_ROWS = 132
INPUT_COUNT = PIECE_SQUARE_ROWS + PIECE_COUNT_ROWS + 1
ACTIVITY_MOTIF_ROWS = 8
INPUT_COUNT_V2 = INPUT_COUNT + ACTIVITY_MOTIF_ROWS
MATERIAL_OFFSET = PIECE_SQUARE_ROWS
TEMPO_ROW = MATERIAL_OFFSET + PIECE_COUNT_ROWS
ACTIVITY_ROW_OFFSET = TEMPO_ROW + 1
MAX_ACTIVE_ROWS = 64

QA = 255
QB = 64
OUTPUT_DENOMINATOR = QA * QB * 256

FEATURE_GROUPS = [
    (EXTRACTOR_PIECE_SQUARE, 1, 0, PIECE_SQUARE_ROWS),
    (EXTRACTOR_PIECE_COUNT, 1, MATERIAL_OFFSET, PIECE_COUNT_ROWS),
    (EXTRACTOR_SIDE_TO_MOVE, 1, TEMPO_ROW, 1),
]

FEATURE_GROUPS_V2 = FEATURE_GROUPS + [
    (EXTRACTOR_ACTIVITY_MOTIFS, 1, ACTIVITY_ROW_OFFSET, ACTIVITY_MOTIF_ROWS),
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

CONCEPTS_V2 = [
    entry if entry["name"] != "activity"
    else {"name": "activity", "hidden": 64, "row_offset": ACTIVITY_ROW_OFFSET, "row_count": ACTIVITY_MOTIF_ROWS, "bound": 60}
    for entry in CONCEPTS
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


def active_rows(
    pieces: list[tuple[int, str]],
    perspective_white: bool,
    with_activity: bool = False,
) -> list[int]:
    rows: list[int] = []
    counts = [0] * 12
    pawn_files = [[False] * 8 for _ in range(2)]
    rook_files = [[False] * 8 for _ in range(2)]
    for square, piece in pieces:
        rows.append(piece_square_row(piece, square, perspective_white))
        white = piece.isupper()
        own = white == perspective_white
        kind = piece.lower()
        counts[PIECE_TYPE[kind] + (0 if own else 6)] += 1
        color_index = 0 if white else 1
        file = square & 7
        if kind == "p":
            pawn_files[color_index][file] = True
        elif kind == "r":
            rook_files[color_index][file] = True
    for relative_type, count in enumerate(counts):
        rows.append(MATERIAL_OFFSET + relative_type * 11 + min(count, 10))
    rows.append(TEMPO_ROW)
    if with_activity:
        own_color = 0 if perspective_white else 1
        enemy_color = 1 - own_color
        for side, color_index in enumerate((own_color, enemy_color)):
            semi_open = 0
            rook_semi_open = False
            for file in range(8):
                if not pawn_files[color_index][file]:
                    semi_open += 1
                    if rook_files[color_index][file]:
                        rook_semi_open = True
            bucket = min(semi_open, 2)
            rows.append(ACTIVITY_ROW_OFFSET + side * 3 + bucket)
            if rook_semi_open:
                rows.append(ACTIVITY_ROW_OFFSET + 6 + side)
    return rows
