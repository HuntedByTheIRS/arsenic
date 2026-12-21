"""Self-play position dataset helpers for distributed contributions."""

from __future__ import annotations

import gzip
import os
import struct
from pathlib import Path

RESULT_TOKENS = frozenset({"1-0", "0-1", "1/2-1/2", "draw"})
PIECES = frozenset("pnbrqkPNBRQK")
MAX_LINE_CHARS = 512
BULLET_FORMAT = "bullet-chessboard-v1"
BULLET_RECORD_BYTES = 32
BULLET_SCORE_CLIP = 10000


class PositionFormatError(ValueError):
    """Raised when a submitted self-play line is malformed."""


def _validate_fen(fen: str) -> list[str]:
    fields = fen.split()
    if len(fields) != 6:
        raise PositionFormatError("FEN must have six fields")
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
    if fields[1] not in ("w", "b"):
        raise PositionFormatError("FEN active color must be w or b")
    castling = fields[2]
    if castling != "-":
        if any(char not in "KQkq" for char in castling) or len(set(castling)) != len(castling):
            raise PositionFormatError("invalid FEN castling rights")
    ep = fields[3]
    if ep != "-":
        if len(ep) != 2 or ep[0] not in "abcdefgh" or ep[1] not in "12345678":
            raise PositionFormatError("invalid FEN en passant square")
    if not fields[4].isdigit() or not fields[5].isdigit():
        raise PositionFormatError("FEN move clocks must be non-negative integers")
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
    result_key = result_text.lower()
    if result_key not in RESULT_TOKENS:
        try:
            value = float(result_key)
        except ValueError as error:
            raise PositionFormatError(f"invalid result '{result_text}'") from error
        if not 0.0 <= value <= 1.0:
            raise PositionFormatError("numeric result must be in [0, 1]")
    key = " ".join(fields[:4])
    return key, f"{fen} | {score} | {result_text}"


def parse_submission_text(text: str) -> list[tuple[str, str]]:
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
