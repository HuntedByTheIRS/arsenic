"""Self-play position dataset helpers for distributed contributions."""

from __future__ import annotations

import gzip
import os
import re
import struct
from pathlib import Path

RESULT_TOKENS = frozenset({"1-0", "0-1", "1/2-1/2", "draw"})
PIECES = frozenset("pnbrqkPNBRQK")
MAX_LINE_CHARS = 512
MAX_ABS_SCORE = 32000
BULLET_FORMAT = "bullet-chessboard-v1"
BULLET_RECORD_BYTES = 32
BULLET_SCORE_CLIP = 10000
CASTLING_ORDER = "KQkq"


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


def _validate_board_position(fields: list[str]) -> None:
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
    white_pawns = sum(1 for piece in board.values() if piece == "P")
    black_pawns = sum(1 for piece in board.values() if piece == "p")
    if white_pawns > 8 or black_pawns > 8:
        raise PositionFormatError("position has too many pawns")
    white_pieces = sum(1 for piece in board.values() if piece.isupper())
    black_pieces = sum(1 for piece in board.values() if piece.islower())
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


def _validate_fen(fen: str) -> list[str]:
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
    _validate_board_position(fields)
    return fields


def parse_position_line(line: str) -> tuple[str, str]:
    """Validate one ``FEN | score | result`` line and return ``(key, line)``."""
    text = " ".join(str(line).strip().split())
    if not text:
        raise PositionFormatError("empty position line")
    if len(text) > MAX_LINE_CHARS:
        raise PositionFormatError("position line is too long")
    parts = [part.strip() for part in text.split("|")]
    if len(parts) != 3:
        raise PositionFormatError("expected FEN | score | result")
    fen, score_text, result_text = parts
    fields = _validate_fen(fen)
    try:
        score = int(score_text)
    except ValueError as error:
        raise PositionFormatError(f"invalid score '{score_text}'") from error
    if abs(score) > MAX_ABS_SCORE:
        raise PositionFormatError(f"score must be between -{MAX_ABS_SCORE} and {MAX_ABS_SCORE}")
    result_key = result_text.lower()
    if result_key not in RESULT_TOKENS:
        if not re.fullmatch(r"[01](?:\.\d{1,4})?", result_key):
            raise PositionFormatError(f"invalid result '{result_text}'")
        value = float(result_key)
        if not 0.0 <= value <= 1.0:
            raise PositionFormatError("numeric result must be in [0, 1]")
    key = " ".join(fields[:4])
    canonical_fen = " ".join(fields)
    return key, f"{canonical_fen} | {score} | {result_text}"


def parse_submission_text(
    text: str, max_positions: int | None = None
) -> list[tuple[str, str]]:
    """Validate text data and deduplicate positions within the submission."""
    seen: set[str] = set()
    parsed: list[tuple[str, str]] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            key, normalized = parse_position_line(raw)
        except PositionFormatError as error:
            raise PositionFormatError(f"line {line_number}: {error}") from error
        if key in seen:
            continue
        if max_positions is not None and len(parsed) >= max_positions:
            raise PositionFormatError(
                f"submission exceeds the maximum of {max_positions} positions for this batch"
            )
        seen.add(key)
        parsed.append((key, normalized))
    return parsed


def write_shard_gzip(path: Path, lines: list[str]) -> int:
    """Write normalized lines as a deterministic gzip shard; return raw bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    raw_bytes = 0
    try:
        with temporary.open("wb") as handle:
            with gzip.GzipFile(
                filename="", fileobj=handle, mode="wb", mtime=0, compresslevel=6
            ) as archive:
                for line in lines:
                    payload = (line + "\n").encode("utf-8")
                    raw_bytes += len(payload)
                    archive.write(payload)
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return raw_bytes


def _bullet_result(result_text: str) -> int:
    key = result_text.strip().lower()
    if key == "1-0":
        probability = 1.0
    elif key == "0-1":
        probability = 0.0
    elif key in ("1/2-1/2", "draw"):
        probability = 0.5
    else:
        try:
            probability = float(key)
        except ValueError as error:
            raise PositionFormatError(f"invalid result '{result_text}'") from error
        if not 0.0 <= probability <= 1.0:
            raise PositionFormatError("numeric result must be in [0, 1]")
    if probability >= 0.75:
        return 2
    if probability <= 0.25:
        return 0
    return 1


def encode_bullet_record(line: str) -> bytes:
    """Encode one position line as a 32-byte BulletFormat ChessBoard record.

    The record layout matches bulletformat::ChessBoard (occ, 16 nibbles of
    piece codes, i16 score, u8 result, u8 own king square, u8 opponent king
    square, 3 reserved bytes) and matches ``bullet_data.py`` followed by
    ``arsenic-bullet convert`` byte for byte, including score clipping and
    side-to-move orientation.
    """
    text = " ".join(str(line).strip().split())
    parts = [part.strip() for part in text.split("|")]
    if len(parts) != 3:
        raise PositionFormatError("expected FEN | score | result")
    fen, score_text, result_text = parts
    fields = _validate_fen(fen)
    try:
        score = int(score_text)
    except ValueError as error:
        raise PositionFormatError(f"invalid score '{score_text}'") from error
    score = max(-BULLET_SCORE_CLIP, min(BULLET_SCORE_CLIP, score))
    result = _bullet_result(result_text)
    black_to_move = fields[1] == "b"
    rank_rows = fields[0].split("/")
    pieces: list[tuple[int, int]] = []
    own_king = 0
    opp_king = 0
    for row_index, row in enumerate(reversed(rank_rows)):
        col = 0
        for char in row:
            if char in "12345678":
                col += int(char)
                continue
            piece_index = "PNBRQKpnbrqk".index(char)
            code = ((piece_index // 6) << 3) | (piece_index % 6)
            square = row_index * 8 + col
            if black_to_move:
                code ^= 8
                square ^= 56
            if code == 5:
                own_king = square
            elif code == 13:
                opp_king = square ^ 56
            pieces.append((square, code))
            col += 1
    if len(pieces) > 32:
        raise PositionFormatError("position has more than 32 pieces")
    if black_to_move:
        score = -score
        result = 2 - result
    pieces.sort(key=lambda item: item[0])
    occ = 0
    pcs = bytearray(16)
    for index, (square, code) in enumerate(pieces):
        occ |= 1 << square
        pcs[index // 2] |= code << (4 * (index & 1))
    return struct.pack(
        "<Q16sh6B", occ, bytes(pcs), score, result, own_king, opp_king, 0, 0, 0
    )


def write_bullet_shard_gzip(path: Path, lines: list[str]) -> int:
    """Write lines as a deterministic 32-byte BulletFormat gzip shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    raw_bytes = 0
    try:
        with temporary.open("wb") as handle:
            with gzip.GzipFile(
                filename="", fileobj=handle, mode="wb", mtime=0, compresslevel=6
            ) as archive:
                for line in lines:
                    payload = encode_bullet_record(line)
                    raw_bytes += len(payload)
                    archive.write(payload)
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return raw_bytes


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
