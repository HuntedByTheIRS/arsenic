"""Self-play position dataset helpers for distributed contributions."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

from .selfplay_quality import PIECE_VALUES, QualityAccumulator

RESULT_TOKENS = frozenset({"1-0", "0-1", "1/2-1/2", "draw"})
PIECES = frozenset("pnbrqkPNBRQK")
MAX_LINE_CHARS = 512
MAX_ABS_SCORE = 32000
CASTLING_ORDER = "KQkq"
PIECE_CODES = {
    "P": 0,
    "N": 1,
    "B": 2,
    "R": 3,
    "Q": 4,
    "K": 5,
    "p": 8,
    "n": 9,
    "b": 10,
    "r": 11,
    "q": 12,
    "k": 13,
}


class PositionFormatError(ValueError):
    """Raised when a submitted self-play line is malformed."""


def _square_attacked(
    board: dict[tuple[int, int], str],
    file_index: int,
    rank_index: int,
    by_white: bool,
) -> bool:
    pawn = "P" if by_white else "p"
    pawn_rank = rank_index - 1 if by_white else rank_index + 1
    for file_offset in (-1, 1):
        if board.get((file_index + file_offset, pawn_rank)) == pawn:
            return True
    knight = "N" if by_white else "n"
    for file_offset, rank_offset in (
        (1, 2), (2, 1), (2, -1), (1, -2),
        (-1, -2), (-2, -1), (-2, 1), (-1, 2),
    ):
        if board.get((file_index + file_offset, rank_index + rank_offset)) == knight:
            return True
    king = "K" if by_white else "k"
    for file_offset in (-1, 0, 1):
        for rank_offset in (-1, 0, 1):
            if (file_offset != 0 or rank_offset != 0) and board.get(
                (file_index + file_offset, rank_index + rank_offset)
            ) == king:
                return True
    rook_sliders = ("R", "Q") if by_white else ("r", "q")
    bishop_sliders = ("B", "Q") if by_white else ("b", "q")
    for file_offset, rank_offset in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        file_pos = file_index + file_offset
        rank_pos = rank_index + rank_offset
        while 0 <= file_pos < 8 and 0 <= rank_pos < 8:
            piece = board.get((file_pos, rank_pos))
            if piece is not None:
                if piece in rook_sliders:
                    return True
                break
            file_pos += file_offset
            rank_pos += rank_offset
    for file_offset, rank_offset in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        file_pos = file_index + file_offset
        rank_pos = rank_index + rank_offset
        while 0 <= file_pos < 8 and 0 <= rank_pos < 8:
            piece = board.get((file_pos, rank_pos))
            if piece is not None:
                if piece in bishop_sliders:
                    return True
                break
            file_pos += file_offset
            rank_pos += rank_offset
    return False


def _validate_board_position(fields: list[str]) -> dict[str, int]:
    board: dict[tuple[int, int], str] = {}
    for row_index, rank in enumerate(reversed(fields[0].split("/"))):
        file_index = 0
        for char in rank:
            if char in "12345678":
                file_index += int(char)
                continue
            if file_index >= 8:
                raise PositionFormatError("FEN rank width must be eight squares")
            board[(file_index, row_index)] = char
            file_index += 1
        if file_index != 8:
            raise PositionFormatError("FEN rank width must be eight squares")
    if len(board) > 32:
        raise PositionFormatError("position has more than 32 pieces")
    white_king = [square for square, piece in board.items() if piece == "K"]
    black_king = [square for square, piece in board.items() if piece == "k"]
    if len(white_king) != 1 or len(black_king) != 1:
        raise PositionFormatError("position must have exactly one king per side")
    for (file_index, rank_index), piece in board.items():
        if piece in "Pp" and rank_index in (0, 7):
            raise PositionFormatError("pawns may not stand on the first or eighth rank")
    white_pawns = 0
    black_pawns = 0
    white_pieces = 0
    black_pieces = 0
    white_material = 0
    black_material = 0
    for piece in board.values():
        if piece == "P":
            white_pawns += 1
        elif piece == "p":
            black_pawns += 1
        if piece.isupper():
            white_pieces += 1
            white_material += PIECE_VALUES.get(piece, 0)
        else:
            black_pieces += 1
            black_material += PIECE_VALUES.get(piece, 0)
    if white_pawns > 8 or black_pawns > 8:
        raise PositionFormatError("position has too many pawns")
    if white_pieces > 16 or black_pieces > 16:
        raise PositionFormatError("position has too many pieces for one side")
    castling = fields[2]
    if castling != "-":
        if any(char not in CASTLING_ORDER for char in castling) or len(set(castling)) != len(castling):
            raise PositionFormatError("invalid FEN castling rights")
        rank_one = {(file_index, 0): piece for (file_index, rank_index), piece in board.items() if rank_index == 0}
        rank_eight = {(file_index, rank_index): piece for (file_index, rank_index), piece in board.items() if rank_index == 7}
        if "K" in castling and (rank_one.get((4, 0)) != "K" or rank_one.get((7, 0)) != "R"):
            raise PositionFormatError("castling right K needs king e1 and rook h1")
        if "Q" in castling and (rank_one.get((4, 0)) != "K" or rank_one.get((0, 0)) != "R"):
            raise PositionFormatError("castling right Q needs king e1 and rook a1")
        if "k" in castling and (rank_eight.get((4, 7)) != "k" or rank_eight.get((7, 7)) != "r"):
            raise PositionFormatError("castling right k needs king e8 and rook h8")
        if "q" in castling and (rank_eight.get((4, 7)) != "k" or rank_eight.get((0, 7)) != "r"):
            raise PositionFormatError("castling right q needs king e8 and rook a8")
    ep = fields[3]
    if ep != "-":
        if len(ep) != 2 or ep[0] not in "abcdefgh" or ep[1] not in "12345678":
            raise PositionFormatError("invalid FEN en passant square")
        ep_file = ord(ep[0]) - ord("a")
        ep_rank = int(ep[1]) - 1
        if fields[1] == "w":
            if ep_rank != 5 or board.get((ep_file, 5)) is not None or board.get((ep_file, 4)) != "p":
                raise PositionFormatError("en passant square is inconsistent with a black double push")
        else:
            if ep_rank != 2 or board.get((ep_file, 2)) is not None or board.get((ep_file, 3)) != "P":
                raise PositionFormatError("en passant square is inconsistent with a white double push")
    opponent_king = black_king[0] if fields[1] == "w" else white_king[0]
    if _square_attacked(board, opponent_king[0], opponent_king[1], fields[1] == "w"):
        raise PositionFormatError("side not to move is in check")
    return {
        "pieces": len(board),
        "material_total": white_material + black_material,
        "material_diff": white_material - black_material,
    }


def _validate_fen(fen: str) -> tuple[list[str], dict[str, int]]:
    fields = fen.split()
    if len(fields) != 6:
        raise PositionFormatError("FEN must have six fields")
    if fields[1] not in ("w", "b"):
        raise PositionFormatError("FEN active color must be w or b")
    castling = fields[2]
    if castling != "-":
        if any(char not in CASTLING_ORDER for char in castling) or len(set(castling)) != len(castling):
            raise PositionFormatError("invalid FEN castling rights")
        fields[2] = "".join(char for char in CASTLING_ORDER if char in castling)
    ep = fields[3]
    if ep != "-":
        if len(ep) != 2 or ep[0] not in "abcdefgh" or ep[1] not in "12345678":
            raise PositionFormatError("invalid FEN en passant square")
        fields[3] = ep.lower()
    if not fields[4].isdigit() or not fields[5].isdigit():
        raise PositionFormatError("FEN move clocks must be non-negative integers")
    ranks = fields[0].split("/")
    if len(ranks) != 8:
        raise PositionFormatError("FEN piece placement must have eight ranks")
    for rank in ranks:
        width = 0
        for char in rank:
            if char in "12345678":
                width += int(char)
            elif char in PIECES:
                width += 1
            else:
                raise PositionFormatError(f"invalid FEN placement character '{char}'")
        if width != 8:
            raise PositionFormatError("FEN rank width must be eight squares")
    info = _validate_board_position(fields)
    return fields, info


def nnue_board_key(fen: str) -> str:
    """Return the 48-character NNUE board key for a validated FEN.

    The key is the side-to-move normalized occupancy and packed piece nibbles
    used by ARSP and BulletFormat. Castling rights, en passant, and move
    counters do not contribute.
    """
    fields = fen.split()
    placement, side = fields[0], fields[1]
    pieces: list[tuple[int, int]] = []
    for row, rank_text in enumerate(placement.split("/")):
        rank = 7 - row
        file_index = 0
        for char in rank_text:
            if char in "12345678":
                file_index += int(char)
            else:
                square = rank * 8 + file_index
                code = PIECE_CODES[char]
                if side == "b":
                    square ^= 56
                    code ^= 8
                pieces.append((square, code))
                file_index += 1
    pieces.sort(key=lambda item: item[0])
    occupancy = 0
    packed = bytearray(16)
    for index, (square, code) in enumerate(pieces):
        occupancy |= 1 << square
        packed[index // 2] |= code << (4 * (index & 1))
    return (occupancy.to_bytes(8, "little") + bytes(packed)).hex()


def _parse_position(
    line: str,
) -> tuple[str, str, str, int, str, float, dict[str, int]]:
    text = " ".join(str(line).strip().split())
    if not text:
        raise PositionFormatError("empty position line")
    if len(text) > MAX_LINE_CHARS:
        raise PositionFormatError("position line is too long")
    parts = [part.strip() for part in text.split("|")]
    if len(parts) != 3:
        raise PositionFormatError("expected FEN | score | result")
    fen, score_text, result_text = parts
    fields, info = _validate_fen(fen)
    try:
        score = int(score_text)
    except ValueError as error:
        raise PositionFormatError(f"invalid score '{score_text}'") from error
    if abs(score) > MAX_ABS_SCORE:
        raise PositionFormatError(f"score must be between -{MAX_ABS_SCORE} and {MAX_ABS_SCORE}")
    result_key = result_text.lower()
    if result_key == "1-0":
        result_kind, result_value = "white_win", 1.0
    elif result_key == "0-1":
        result_kind, result_value = "black_win", 0.0
    elif result_key in ("1/2-1/2", "draw"):
        result_kind, result_value = "draw", 0.5
    else:
        if not re.fullmatch(r"[01](?:\.\d{1,4})?", result_key):
            raise PositionFormatError(f"invalid result '{result_text}'")
        value = float(result_key)
        if not 0.0 <= value <= 1.0:
            raise PositionFormatError("numeric result must be in [0, 1]")
        result_kind, result_value = "numeric", value
    key = " ".join(fields[:4])
    canonical_fen = " ".join(fields)
    board_key = nnue_board_key(canonical_fen)
    return (
        key,
        f"{canonical_fen} | {score} | {result_text}",
        board_key,
        score,
        result_kind,
        result_value,
        info,
    )


def parse_position_line(line: str) -> tuple[str, str]:
    """Validate one ``FEN | score | result`` line and return ``(key, line)``."""
    key, normalized, *_ = _parse_position(line)
    return key, normalized


def parse_submission_text_with_stats(
    text: str,
    max_positions: int | None = None,
    quality: QualityAccumulator | None = None,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Validate text, deduplicate positions, and report NNUE board duplicates.

    Exact-key duplicates are skipped as before. Lines that share a normalized
    NNUE board key with an earlier line but differ in castling or en passant
    are also skipped and counted in the returned board metrics.
    """
    seen: set[str] = set()
    parsed: list[tuple[str, str]] = []
    board_first: dict[str, tuple[int, float]] = {}
    board_group_counted: set[str] = set()
    board_conflict_counted: set[str] = set()
    duplicate_groups = 0
    duplicate_lines = 0
    conflict_groups = 0
    for line_number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            (
                key,
                normalized,
                board_key,
                score,
                result_kind,
                result_value,
                info,
            ) = _parse_position(raw)
        except PositionFormatError as error:
            raise PositionFormatError(f"line {line_number}: {error}") from error
        if key in seen:
            continue
        if board_key in board_first:
            duplicate_lines += 1
            if board_key not in board_group_counted:
                duplicate_groups += 1
                board_group_counted.add(board_key)
            first_score, first_result = board_first[board_key]
            if (
                board_key not in board_conflict_counted
                and (score != first_score or result_value != first_result)
            ):
                conflict_groups += 1
                board_conflict_counted.add(board_key)
            continue
        if max_positions is not None and len(parsed) >= max_positions:
            raise PositionFormatError(
                f"submission exceeds the maximum of {max_positions} positions for this batch"
            )
        seen.add(key)
        board_first[board_key] = (score, result_value)
        parsed.append((key, normalized))
        if quality is not None:
            quality.add(
                score=score,
                result_kind=result_kind,
                result_value=result_value,
                board_key=board_key,
                pieces=info["pieces"],
                material_total=info["material_total"],
                material_diff=info["material_diff"],
            )
    stats = {
        "board_duplicate_groups": duplicate_groups,
        "board_duplicate_lines": duplicate_lines,
        "board_conflict_groups": conflict_groups,
    }
    return parsed, stats


def parse_submission_text(
    text: str,
    max_positions: int | None = None,
    quality: QualityAccumulator | None = None,
) -> list[tuple[str, str]]:
    """Validate text data and deduplicate positions within the submission."""
    parsed, _ = parse_submission_text_with_stats(
        text, max_positions=max_positions, quality=quality
    )
    return parsed


def read_gzip_text(data: bytes, limit: int) -> str:
    """Decompress gzip bytes with a hard size limit."""
    import io

    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as archive:
            payload = archive.read(limit + 1)
    except (OSError, EOFError) as error:
        raise PositionFormatError(f"invalid gzip data: {error}") from error
    if len(payload) > limit:
        raise PositionFormatError("decompressed submission exceeds the size limit")
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise PositionFormatError("submission text is not valid UTF-8") from error
