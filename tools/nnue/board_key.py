#!/usr/bin/env python3
"""Canonical NNUE board keys for FEN positions.

The NNUE input ignores castling rights, en passant, and move counters, and
ARSP/BulletFormat normalize positions to white to move.  This module implements
that same side-to-move normalized key with only the standard library so other
tools and tests can share the exact key.

A key is the 8-byte little-endian occupancy bitboard followed by the 16-byte
packed piece array (two 4-bit BulletFormat piece codes per byte, lower nibble
first, pieces ordered by ascending square).  White pieces use codes 0..5 for
P N B R Q K and black pieces use codes 8..13 for p n b r q k.  For a black to
move FEN the ranks are flipped and piece colors are swapped before packing.
"""

from __future__ import annotations

from typing import Iterable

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

MASK64 = (1 << 64) - 1
KEY_BYTES = 24
BULLET_RECORD_BYTES = 32


class FenError(ValueError):
    """Raised when a FEN placement or side to move cannot be parsed."""


def board_key(fen: str) -> tuple[int, bytes]:
    """Return ``(occupancy, packed_pieces)`` for a FEN, normalized to white to move."""
    fields = fen.split()
    if len(fields) < 2:
        raise FenError("FEN must contain a placement and side to move")
    placement, side = fields[0], fields[1]
    if side not in ("w", "b"):
        raise FenError("FEN side to move must be w or b")
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise FenError("FEN placement must have eight ranks")

    pieces: list[tuple[int, int]] = []
    for row, rank_text in enumerate(ranks):
        rank = 7 - row
        file = 0
        for char in rank_text:
            if char in "12345678":
                file += int(char)
            elif char in PIECE_CODES:
                if file >= 8:
                    raise FenError("FEN rank width must be eight squares")
                square = rank * 8 + file
                code = PIECE_CODES[char]
                if side == "b":
                    square ^= 56
                    code ^= 8
                pieces.append((square, code))
                file += 1
            else:
                raise FenError(f"invalid FEN placement character {char!r}")
        if file != 8:
            raise FenError("FEN rank width must be eight squares")

    pieces.sort(key=lambda item: item[0])
    occupancy = 0
    packed = bytearray(16)
    for index, (square, code) in enumerate(pieces):
        if index >= 32:
            raise FenError("position has more than 32 pieces")
        occupancy |= 1 << square
        packed[index // 2] |= code << (4 * (index & 1))
    return occupancy, bytes(packed)


def board_key_bytes(fen: str) -> bytes:
    """Return the 24-byte canonical key for a FEN."""
    occupancy, packed = board_key(fen)
    return occupancy.to_bytes(8, "little") + packed


def board_key_text(fen: str) -> str:
    """Return the 48-character lowercase hex form of a FEN's board key."""
    return board_key_bytes(fen).hex()


def splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def key_hash(occupancy: int, packed: bytes) -> int:
    """Return a deterministic 64-bit hash of a canonical board key."""
    low = int.from_bytes(packed[:8], "little")
    high = int.from_bytes(packed[8:], "little")
    return (
        splitmix64(occupancy)
        ^ (splitmix64(low) ^ 0x517CC1B727220A95)
        ^ splitmix64(high ^ 0xA5A5A5A5A5A5A5A5)
    ) & MASK64


def bullet_record_key(record: bytes) -> tuple[int, bytes]:
    """Extract the canonical key from one 32-byte BulletFormat record."""
    if len(record) != BULLET_RECORD_BYTES:
        raise ValueError("BulletFormat record must be 32 bytes")
    occupancy = int.from_bytes(record[:8], "little")
    return occupancy, bytes(record[8:24])


def iter_bullet_keys(handle, chunk_records: int = 1 << 16) -> Iterable[tuple[int, bytes]]:
    """Yield canonical keys from a binary file of 32-byte BulletFormat records."""
    remainder = b""
    while True:
        chunk = handle.read(chunk_records * BULLET_RECORD_BYTES)
        if not chunk:
            break
        data = remainder + chunk
        usable = len(data) - (len(data) % BULLET_RECORD_BYTES)
        for offset in range(0, usable, BULLET_RECORD_BYTES):
            yield bullet_record_key(data[offset : offset + BULLET_RECORD_BYTES])
        remainder = data[usable:]
    if remainder:
        raise ValueError("BulletFormat file size is not a multiple of 32 bytes")
