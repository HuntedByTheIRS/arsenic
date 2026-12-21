#!/usr/bin/env python3
"""UCI chess match runner for Arsenic and Ratsbane.

Runs a match between two UCI engines with alternating colors, a small set of
opening lines (or a user-supplied opening file), and simple adjudication for
mate, stalemate, repetition, the fifty-move rule, insufficient material, and a
move limit. Only the Python standard library is required.

Engine arguments may be an executable path, the alias `arsenic` or `ratsbane`
(resolved under build/ in this repository), or `stockfish` (resolved from the
STOCKFISH environment variable, the user's org.encroissant.app engines
directory, PATH, and common install locations).

Examples:
  tools/match.py --a arsenic --b stockfish --games 10 --a-movetime 150 --b-depth 2
  tools/match.py --a arsenic --b stockfish --games 2 --a-tc 5+0.05 --b-tc 5+0.05
  tools/match.py --a build/arsenic/arsenic --b build/ratsbane/ratsbane \\
      --games 2 --a-movetime 100 --b-movetime 100
  tools/match.py --list-openings
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import datetime
import math
import os
import queue
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Built-in openings (UCI move sequences from the start position)
# ---------------------------------------------------------------------------

BUILTIN_OPENINGS = [
    ("italian", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5"),
    ("italian-pianissimo", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 d2d3 d7d6"),
    ("two-knights", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"),
    ("petrov", "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6"),
    ("philidor", "e2e4 e7e5 g1f3 d7d6 d2d4 g8f6"),
    ("scotch", "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4"),
    ("ruy-lopez-morphy", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6"),
    ("ruy-lopez-exchange", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6"),
    ("ruy-lopez-berlin", "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4"),
    ("ruy-lopez-closed", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7"),
    ("sicilian-najdorf", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"),
    ("sicilian-dragon", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6"),
    ("sicilian-sveshnikov", "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5"),
    ("sicilian-taimanov", "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6"),
    ("sicilian-alapin", "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5"),
    ("french", "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6"),
    ("french-winawer", "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4"),
    ("french-advance", "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5"),
    ("caro-kann", "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4"),
    ("caro-kann-advance", "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5"),
    ("scandinavian", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5"),
    ("scandinavian-nf6", "e2e4 d7d5 e4d5 g8f6 d2d4 f6d5"),
    ("alekhine", "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6"),
    ("pirc", "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6"),
    ("modern", "e2e4 g7g6 d2d4 f8g7 b1c3 d7d6"),
    ("vienna", "e2e4 e7e5 b1c3 g8f6 f2f4 d7d5"),
    ("kings-gambit", "e2e4 e7e5 f2f4 e5f4 g1f3 g8f6"),
    ("queens-gambit", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"),
    ("queens-gambit-declined", "d2d4 d7d5 c2c4 e7e6 g1f3 g8f6"),
    ("queens-gambit-accepted", "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6"),
    ("london", "d2d4 d7d5 g1f3 g8f6 c1f4 e7e6"),
    ("catalan", "d2d4 g8f6 g1f3 e7e6 c2c4 d7d5 g2g3 f8e7"),
    ("trompowsky", "d2d4 g8f6 c1g5 e7e6"),
    ("kings-indian", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6"),
    ("nimzo-indian", "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4"),
    ("grunfeld", "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5"),
    ("slav", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6"),
    ("semi-slav", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6"),
    ("benko-gambit", "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5"),
    ("benoni", "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6"),
    ("dutch", "d2d4 f7f5 g1f3 g8f6 c2c4 e7e6"),
    ("dutch-stonewall", "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6"),
    ("nimzowitsch", "d2d4 b8c6 e2e4 d7d5 e4e5 c8f5"),
    ("queens-indian", "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6"),
    ("bogo-indian", "d2d4 g8f6 c2c4 e7e6 g1f3 f8b4"),
    ("old-indian", "d2d4 g8f6 c2c4 d7d6 b1c3 e7e5"),
    ("tarrasch", "d2d4 d7d5 c2c4 e7e6 b1c3 c7c5"),
    ("english", "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6"),
    ("english-symmetrical", "c2c4 c7c5 b1c3 b8c6 g1f3 g8f6"),
    ("english-reversed-sicilian", "c2c4 e7e5 g1f3 b8c6 d2d4 e5d4"),
    ("reti", "g1f3 d7d5 c2c4 e7e6"),
    ("reti-kings-indian", "g1f3 g8f6 c2c4 g7g6"),
    ("bird", "f2f4 d7d5 g1f3 g8f6 e2e3 e7e6"),
    ("bird-from-gambit", "f2f4 e7e5 f4e5 d7d6"),
    ("polish", "b2b4 e7e5 c1b2 f8b4"),
]

# ---------------------------------------------------------------------------
# Minimal chess rules (stdlib only)
# ---------------------------------------------------------------------------

FILES = "abcdefgh"
RANKS = "12345678"
SQUARE_NAMES = [f + r for r in RANKS for f in FILES]

KNIGHT_DELTAS = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
KING_DELTAS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
BISHOP_DIRS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
ROOK_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
QUEEN_DIRS = BISHOP_DIRS + ROOK_DIRS
PROMO_PIECES = ("q", "r", "b", "n")
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ROOK_RIGHTS = {0: "Q", 7: "K", 56: "q", 63: "k"}


def _build_attack_tables() -> tuple:
    knight_targets = []
    king_targets = []
    pawn_white_sources = []
    pawn_black_sources = []
    bishop_rays = []
    rook_rays = []
    for sq in range(64):
        rank, file = divmod(sq, 8)
        knight_targets.append(tuple(
            (rank + dr) * 8 + file + df
            for df, dr in KNIGHT_DELTAS
            if 0 <= file + df < 8 and 0 <= rank + dr < 8
        ))
        king_targets.append(tuple(
            (rank + dr) * 8 + file + df
            for df, dr in KING_DELTAS
            if 0 <= file + df < 8 and 0 <= rank + dr < 8
        ))
        pawn_white_sources.append(tuple(
            (rank - 1) * 8 + file + df
            for df in (-1, 1)
            if 0 <= file + df < 8 and 0 <= rank - 1 < 8
        ))
        pawn_black_sources.append(tuple(
            (rank + 1) * 8 + file + df
            for df in (-1, 1)
            if 0 <= file + df < 8 and 0 <= rank + 1 < 8
        ))

        def build_rays(directions):
            rays = []
            for df, dr in directions:
                ray = []
                nf, nr = file + df, rank + dr
                while 0 <= nf < 8 and 0 <= nr < 8:
                    ray.append(nr * 8 + nf)
                    nf += df
                    nr += dr
                rays.append(tuple(ray))
            return tuple(rays)

        bishop_rays.append(build_rays(BISHOP_DIRS))
        rook_rays.append(build_rays(ROOK_DIRS))
    return (
        knight_targets, king_targets, pawn_white_sources, pawn_black_sources,
        bishop_rays, rook_rays,
    )


(
    _KNIGHT_TARGETS,
    _KING_TARGETS,
    _PAWN_WHITE_SOURCES,
    _PAWN_BLACK_SOURCES,
    _BISHOP_RAYS,
    _ROOK_RAYS,
) = _build_attack_tables()


class OpeningError(Exception):
    pass


def square_name(sq: int) -> str:
    return SQUARE_NAMES[sq]


def parse_square(text: str) -> int:
    if len(text) != 2 or text[0] not in FILES or text[1] not in RANKS:
        raise ValueError(f"invalid square: {text}")
    return (int(text[1]) - 1) * 8 + FILES.index(text[0])


def move_to_uci(move: tuple[int, int, str | None]) -> str:
    frm, to, promo = move
    text = SQUARE_NAMES[frm] + SQUARE_NAMES[to]
    if promo:
        text += promo
    return text


def parse_uci_move(text: str) -> tuple[int, int, str | None] | None:
    text = text.strip().lower()
    if len(text) not in (4, 5):
        return None
    try:
        frm = parse_square(text[0:2])
        to = parse_square(text[2:4])
    except ValueError:
        return None
    promo = None
    if len(text) == 5:
        if text[4] not in PROMO_PIECES:
            return None
        promo = text[4]
    return (frm, to, promo)


class Board:
    __slots__ = ("board", "side", "castling", "ep", "halfmove", "fullmove", "history")

    def __init__(
        self,
        board: list[str],
        side: str,
        castling: str,
        ep: int | None,
        halfmove: int,
        fullmove: int,
        history: list[tuple] | None = None,
    ) -> None:
        self.board = board
        self.side = side
        self.castling = castling
        self.ep = ep
        self.halfmove = halfmove
        self.fullmove = fullmove
        self.history = history if history is not None else []

    @classmethod
    def startpos(cls) -> "Board":
        return cls.from_fen(START_FEN)

    @classmethod
    def from_fen(cls, fen: str) -> "Board":
        parts = fen.strip().split()
        if len(parts) < 4:
            raise ValueError(f"invalid FEN: {fen}")
        board = [""] * 64
        rows = parts[0].split("/")
        if len(rows) != 8:
            raise ValueError(f"invalid FEN placement: {fen}")
        for ri, row in enumerate(rows):
            rank = 7 - ri
            file = 0
            for ch in row:
                if ch.isdigit():
                    file += int(ch)
                elif ch in "pnbrqkPNBRQK":
                    if file >= 8:
                        raise ValueError(f"invalid FEN placement: {fen}")
                    board[rank * 8 + file] = ch
                    file += 1
                else:
                    raise ValueError(f"invalid FEN character {ch!r}: {fen}")
            if file != 8:
                raise ValueError(f"invalid FEN rank width: {fen}")
        side = parts[1]
        if side not in ("w", "b"):
            raise ValueError(f"invalid FEN side to move: {fen}")
        castling = "" if parts[2] == "-" else "".join(c for c in "KQkq" if c in parts[2])
        if parts[3] == "-":
            ep = None
        else:
            ep = parse_square(parts[3])
        halfmove = int(parts[4]) if len(parts) > 4 else 0
        fullmove = int(parts[5]) if len(parts) > 5 else 1
        result = cls(board, side, castling, ep, halfmove, fullmove, [])
        result.history = [result.position_key()]
        return result

    def position_key(self) -> tuple:
        return (tuple(self.board), self.side, self.castling, self.ep)

    def copy(self) -> "Board":
        return Board(
            self.board[:],
            self.side,
            self.castling,
            self.ep,
            self.halfmove,
            self.fullmove,
            self.history[:],
        )

    def is_check(self, color: str) -> bool:
        king = "K" if color == "w" else "k"
        try:
            king_sq = self.board.index(king)
        except ValueError:
            return False
        return is_attacked(self.board, king_sq, "b" if color == "w" else "w")

    def _board_after(self, move: tuple[int, int, str | None]) -> list[str]:
        frm, to, promo = move
        board = self.board[:]
        piece = board[frm]
        is_white = piece.isupper()
        if piece.upper() == "P" and to == self.ep and board[to] == "":
            board[to - (8 if is_white else -8)] = ""
        if piece.upper() == "K" and abs(to - frm) == 2:
            if to > frm:
                rook_from, rook_to = frm + 3, frm + 1
            else:
                rook_from, rook_to = frm - 4, frm - 1
            board[rook_to] = board[rook_from]
            board[rook_from] = ""
        board[frm] = ""
        if promo:
            board[to] = promo.upper() if is_white else promo.lower()
        else:
            board[to] = piece
        return board

    def legal_moves(self) -> list[tuple[int, int, str | None]]:
        side = self.side
        king = "K" if side == "w" else "k"
        enemy = "b" if side == "w" else "w"
        moves = []
        for move in generate_pseudo(self):
            board = self._board_after(move)
            try:
                ksq = board.index(king)
            except ValueError:
                continue
            if not is_attacked(board, ksq, enemy):
                moves.append(move)
        return moves

    def apply(self, move: tuple[int, int, str | None]) -> "Board":
        frm, to, promo = move
        board = self.board[:]
        nb = Board(
            board,
            "b" if self.side == "w" else "w",
            self.castling,
            None,
            self.halfmove + 1,
            self.fullmove + (1 if self.side == "b" else 0),
            self.history[:],
        )
        piece = board[frm]
        is_white = piece.isupper()
        captured = board[to] != ""

        if piece.upper() == "P" and to == self.ep and board[to] == "":
            cap_sq = to - (8 if is_white else -8)
            board[cap_sq] = ""
            captured = True

        if piece.upper() == "K" and abs(to - frm) == 2:
            if to > frm:
                rook_from, rook_to = frm + 3, frm + 1
            else:
                rook_from, rook_to = frm - 4, frm - 1
            board[rook_to] = board[rook_from]
            board[rook_from] = ""

        board[frm] = ""
        if promo:
            board[to] = promo.upper() if is_white else promo.lower()
        else:
            board[to] = piece

        rights = nb.castling
        if piece == "K":
            rights = rights.replace("K", "").replace("Q", "")
        elif piece == "k":
            rights = rights.replace("k", "").replace("q", "")
        if frm in ROOK_RIGHTS:
            rights = rights.replace(ROOK_RIGHTS[frm], "")
        if to in ROOK_RIGHTS:
            rights = rights.replace(ROOK_RIGHTS[to], "")
        nb.castling = rights

        if piece.upper() == "P" and abs(to - frm) == 16:
            nb.ep = (frm + to) // 2

        if piece.upper() == "P" or captured:
            nb.halfmove = 0
        else:
            nb.halfmove = self.halfmove + 1

        nb.history.append(nb.position_key())
        return nb

    def is_insufficient_material(self) -> bool:
        pieces = []
        for sq, piece in enumerate(self.board):
            if not piece or piece.upper() == "K":
                continue
            if piece.upper() in "PQR":
                return False
            pieces.append((piece, sq))
        if len(pieces) <= 1:
            return True
        if all(piece.upper() == "B" for piece, _ in pieces):
            colors = {((sq // 8) + (sq % 8)) % 2 for _, sq in pieces}
            return len(colors) == 1
        return False

    def is_threefold(self) -> bool:
        key = self.position_key()
        return self.history.count(key) >= 3

    def san(
        self,
        move: tuple[int, int, str | None],
        legal: list[tuple[int, int, str | None]] | None = None,
        next_board: "Board | None" = None,
        in_check: bool | None = None,
        opponent_has_legal: bool | None = None,
    ) -> str:
        frm, to, promo = move
        piece = self.board[frm]
        piece_type = piece.upper()
        if legal is None:
            legal = self.legal_moves()
        capture = self.board[to] != "" or (
            piece_type == "P" and to == self.ep and self.board[to] == ""
        )
        if piece_type == "K" and abs(to - frm) == 2:
            text = "O-O" if to > frm else "O-O-O"
        elif piece_type == "P":
            text = ""
            if capture:
                text += FILES[frm % 8] + "x"
            text += SQUARE_NAMES[to]
            if promo:
                text += "=" + promo.upper()
        else:
            text = piece_type
            others = [
                m
                for m in legal
                if m != move and self.board[m[0]] == piece and m[1] == to
            ]
            if others:
                same_file = any(m[0] % 8 == frm % 8 for m in others)
                same_rank = any(m[0] // 8 == frm // 8 for m in others)
                if not same_file:
                    text += FILES[frm % 8]
                elif not same_rank:
                    text += RANKS[frm // 8]
                else:
                    text += SQUARE_NAMES[frm]
            if capture:
                text += "x"
            text += SQUARE_NAMES[to]
        if next_board is None:
            next_board = self.apply(move)
        if in_check is None:
            in_check = next_board.is_check(next_board.side)
        if in_check:
            if opponent_has_legal is None:
                opponent_has_legal = bool(next_board.legal_moves())
            text += "+" if opponent_has_legal else "#"
        return text


def is_attacked(board: list[str], sq: int, by: str) -> bool:
    if by == "w":
        pawn_sources = _PAWN_WHITE_SOURCES[sq]
        pawn = "P"
    else:
        pawn_sources = _PAWN_BLACK_SOURCES[sq]
        pawn = "p"
    for source in pawn_sources:
        if board[source] == pawn:
            return True

    knight = "N" if by == "w" else "n"
    for target in _KNIGHT_TARGETS[sq]:
        if board[target] == knight:
            return True

    king = "K" if by == "w" else "k"
    for target in _KING_TARGETS[sq]:
        if board[target] == king:
            return True

    bishop = "B" if by == "w" else "b"
    rook = "R" if by == "w" else "r"
    queen = "Q" if by == "w" else "q"
    for ray in _BISHOP_RAYS[sq]:
        for target in ray:
            p = board[target]
            if p:
                if p == bishop or p == queen:
                    return True
                break
    for ray in _ROOK_RAYS[sq]:
        for target in ray:
            p = board[target]
            if p:
                if p == rook or p == queen:
                    return True
                break
    return False


def generate_pseudo(b: Board) -> list[tuple[int, int, str | None]]:
    board = b.board
    side = b.side
    white = side == "w"
    forward = 8 if white else -8
    start_rank = 1 if white else 6
    promo_rank = 7 if white else 0
    moves: list[tuple[int, int, str | None]] = []

    for sq, piece in enumerate(board):
        if not piece or piece.isupper() != white:
            continue
        piece_type = piece.upper()
        rank, file = divmod(sq, 8)

        if piece_type == "P":
            one = sq + forward
            if 0 <= one < 64:
                if board[one] == "":
                    if one // 8 == promo_rank:
                        for pr in PROMO_PIECES:
                            moves.append((sq, one, pr))
                    else:
                        moves.append((sq, one, None))
                        two = one + forward
                        if rank == start_rank and board[two] == "":
                            moves.append((sq, two, None))
                for df in (-1, 1):
                    nf = file + df
                    if not 0 <= nf < 8:
                        continue
                    csq = (rank + (1 if white else -1)) * 8 + nf
                    target = board[csq]
                    enemy = target != "" and target.isupper() != white
                    if enemy:
                        if csq // 8 == promo_rank:
                            for pr in PROMO_PIECES:
                                moves.append((sq, csq, pr))
                        else:
                            moves.append((sq, csq, None))
                    elif b.ep is not None and csq == b.ep:
                        moves.append((sq, csq, None))
        elif piece_type == "N":
            for df, dr in KNIGHT_DELTAS:
                nf, nr = file + df, rank + dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    t = nr * 8 + nf
                    tp = board[t]
                    if tp == "" or tp.isupper() != white:
                        moves.append((sq, t, None))
        elif piece_type == "K":
            for df, dr in KING_DELTAS:
                nf, nr = file + df, rank + dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    t = nr * 8 + nf
                    tp = board[t]
                    if tp == "" or tp.isupper() != white:
                        moves.append((sq, t, None))
            rights = b.castling
            if white and sq == 4:
                if (
                    "K" in rights
                    and board[5] == ""
                    and board[6] == ""
                    and board[7] == "R"
                    and not any(is_attacked(board, s, "b") for s in (4, 5, 6))
                ):
                    moves.append((4, 6, None))
                if (
                    "Q" in rights
                    and board[1] == ""
                    and board[2] == ""
                    and board[3] == ""
                    and board[0] == "R"
                    and not any(is_attacked(board, s, "b") for s in (4, 3, 2))
                ):
                    moves.append((4, 2, None))
            elif not white and sq == 60:
                if (
                    "k" in rights
                    and board[61] == ""
                    and board[62] == ""
                    and board[63] == "r"
                    and not any(is_attacked(board, s, "w") for s in (60, 61, 62))
                ):
                    moves.append((60, 62, None))
                if (
                    "q" in rights
                    and board[57] == ""
                    and board[58] == ""
                    and board[59] == ""
                    and board[56] == "r"
                    and not any(is_attacked(board, s, "w") for s in (60, 59, 58))
                ):
                    moves.append((60, 58, None))
        else:
            if piece_type == "B":
                dirs = BISHOP_DIRS
            elif piece_type == "R":
                dirs = ROOK_DIRS
            else:
                dirs = QUEEN_DIRS
            for df, dr in dirs:
                nf, nr = file + df, rank + dr
                while 0 <= nf < 8 and 0 <= nr < 8:
                    t = nr * 8 + nf
                    tp = board[t]
                    if tp == "":
                        moves.append((sq, t, None))
                    else:
                        if tp.isupper() != white:
                            moves.append((sq, t, None))
                        break
                    nf += df
                    nr += dr
    return moves


# ---------------------------------------------------------------------------
# Openings
# ---------------------------------------------------------------------------


def load_openings(path: str | None, seed: int | None) -> list[dict]:
    """Return a list of {name, fen, moves, san}.

    Each entry starts either from the initial position (fen None, moves from
    start) or from a FEN position. `san` is computed when the opening is
    applied to a board.
    """
    entries: list[dict] = []
    if path is None:
        for name, moves_text in BUILTIN_OPENINGS:
            entries.append({"name": name, "fen": None, "moves": moves_text.split()})
    else:
        try:
            lines = Path(path).read_text().splitlines()
        except OSError as exc:
            raise OpeningError(f"cannot read opening file {path}: {exc}") from exc
        for lineno, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "/" in line:
                entries.append({"name": f"line {lineno}", "fen": line, "moves": []})
                continue
            if line.startswith("startpos"):
                line = line[len("startpos") :].strip()
                if line.startswith("moves"):
                    line = line[len("moves") :].strip()
            moves = line.split()
            # Allow a leading name token followed by moves, e.g.
            # "italian: e2e4 e7e5 ..." or "italian e2e4 e7e5 ...".
            name = f"line {lineno}"
            if moves and moves[0].endswith(":"):
                name = moves[0][:-1]
                moves = moves[1:]
            elif moves and parse_uci_move(moves[0]) is None:
                if len(moves) > 1 and all(parse_uci_move(m) for m in moves[1:]):
                    name = moves[0]
                    moves = moves[1:]
            if not moves:
                raise OpeningError(f"opening file {path}:{lineno}: no moves")
            entries.append({"name": name, "fen": None, "moves": moves})

    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(entries)
    return entries


def prepare_opening(entry: dict) -> dict:
    """Validate an opening and return its board, move list, SAN, and base FEN."""
    if entry["fen"]:
        try:
            board = Board.from_fen(entry["fen"])
        except ValueError as exc:
            raise OpeningError(f"invalid FEN in opening {entry['name']}: {exc}") from exc
        base_fen = entry["fen"].strip()
    else:
        board = Board.startpos()
        base_fen = None
    initial_side = board.side
    initial_fullmove = board.fullmove
    uci_moves: list[str] = []
    san_moves: list[str] = []
    tokens = entry["moves"]
    legal = board.legal_moves()
    for index, token in enumerate(tokens):
        move = parse_uci_move(token)
        if move is None:
            raise OpeningError(f"opening {entry['name']}: invalid move {token!r}")
        if move not in legal:
            raise OpeningError(f"opening {entry['name']}: illegal move {token!r}")
        next_board = board.apply(move)
        in_check = next_board.is_check(next_board.side)
        last = index + 1 == len(tokens)
        if in_check or not last:
            next_legal = next_board.legal_moves()
        else:
            next_legal = []
        san_moves.append(
            board.san(
                move,
                legal=legal,
                next_board=next_board,
                in_check=in_check,
                opponent_has_legal=bool(next_legal) if in_check else True,
            )
        )
        board = next_board
        legal = next_legal
        uci_moves.append(token.lower())
    return {
        "name": entry["name"],
        "base_fen": base_fen,
        "board": board,
        "uci_moves": uci_moves,
        "san_moves": san_moves,
        "initial_side": initial_side,
        "initial_fullmove": initial_fullmove,
        "initial_fen": base_fen or START_FEN,
    }


# ---------------------------------------------------------------------------
# UCI engine process wrapper
# ---------------------------------------------------------------------------


class EngineError(Exception):
    pass


class GameAborted(Exception):
    pass


class EngineTimeout(EngineError):
    pass


class EngineCrash(EngineError):
    pass


class EngineProtocolError(EngineError):
    pass


_ACTIVE_ENGINES: list["Engine"] = []
_ACTIVE_ENGINES_LOCK = threading.Lock()


def _cleanup_engines() -> None:
    with _ACTIVE_ENGINES_LOCK:
        engines = list(_ACTIVE_ENGINES)
    for engine in engines:
        try:
            engine.close()
        except Exception:
            pass


atexit.register(_cleanup_engines)


class Engine:
    def __init__(self, label: str, path: str, options: list[tuple[str, str]] | None = None):
        self.label = label
        self.path = path
        self.options = options or []
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()
        self.log: list[str] = []
        self.reader: threading.Thread | None = None
        self.id_name: str | None = None
        self._close_lock = threading.Lock()

    def start(self, timeout: float = 20.0) -> None:
        try:
            self.proc = subprocess.Popen(
                [self.path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise EngineError(f"failed to start {self.path}: {exc}") from exc
        with _ACTIVE_ENGINES_LOCK:
            _ACTIVE_ENGINES.append(self)
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()

        self.send("uci")
        self.wait_for(lambda line: line.strip() == "uciok", timeout, "uciok")
        for name, value in self.options:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.wait_for(lambda line: line.strip() == "readyok", timeout, "readyok")

    def _read_loop(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            self.lines.put(None)
            return
        try:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if line.startswith("id name "):
                    self.id_name = line[len("id name ") :].strip()
                self.lines.put(line)
        except (ValueError, OSError):
            pass
        finally:
            self.lines.put(None)

    def send(self, command: str) -> None:
        proc = self.proc
        if proc is None or proc.stdin is None:
            raise EngineCrash("engine is not running")
        if proc.poll() is not None:
            raise EngineCrash(f"engine exited with code {proc.returncode}")
        try:
            proc.stdin.write(command + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise EngineCrash(f"engine pipe closed: {exc}") from exc

    def wait_for(self, predicate, timeout: float, what: str) -> str:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineTimeout(
                    f"timed out after {timeout:.1f}s waiting for {what}; last output: {self.tail()}"
                )
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty:
                raise EngineTimeout(
                    f"timed out after {timeout:.1f}s waiting for {what}; last output: {self.tail()}"
                )
            if line is None:
                rc = self.proc.poll() if self.proc else None
                if rc is None and self.proc is not None:
                    try:
                        rc = self.proc.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        rc = None
                raise EngineCrash(
                    f"engine exited with code {rc} before {what}; last output: {self.tail()}"
                )
            self.log.append(line)
            if len(self.log) > 200:
                del self.log[:100]
            if predicate(line):
                return line

    def tail(self) -> str:
        recent = [line for line in self.log[-3:] if line.strip()]
        return " | ".join(recent) if recent else "(no output)"

    def read_bestmove(self, timeout: float) -> str | None:
        line = self.wait_for(
            lambda text: text.strip().startswith("bestmove"), timeout, "bestmove"
        )
        tokens = line.strip().split()
        if len(tokens) < 2 or tokens[1] == "(none)":
            return None
        return tokens[1]

    def close(self) -> None:
        with self._close_lock:
            proc = self.proc
            self.proc = None
            if proc is None:
                return
            try:
                if proc.poll() is None and proc.stdin is not None:
                    try:
                        proc.stdin.write("quit\n")
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            try:
                                proc.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                pass
            finally:
                for stream in (proc.stdin, proc.stdout):
                    try:
                        if stream is not None:
                            stream.close()
                    except Exception:
                        pass
                with _ACTIVE_ENGINES_LOCK:
                    try:
                        _ACTIVE_ENGINES.remove(self)
                    except ValueError:
                        pass


# ---------------------------------------------------------------------------
# Engine specification and controls
# ---------------------------------------------------------------------------


class EngineSpec:
    def __init__(self, arg: str, label: str, path: str, is_stockfish: bool):
        self.arg = arg
        self.label = label
        self.path = path
        self.is_stockfish = is_stockfish


def _stockfish_dir_candidates(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    try:
        entries = sorted(directory.glob("stockfish*"))
    except OSError:
        return []
    return [
        str(entry)
        for entry in entries
        if entry.is_file() and os.access(entry, os.X_OK)
    ]


def resolve_stockfish() -> str | None:
    env = os.environ.get("STOCKFISH")
    candidates = []
    if env:
        candidates.append(os.path.expanduser(env))
    candidates.extend(
        _stockfish_dir_candidates(
            Path.home()
            / ".local"
            / "share"
            / "org.encroissant.app"
            / "engines"
            / "stockfish"
        )
    )
    found = shutil.which("stockfish")
    if found:
        candidates.append(found)
    candidates.extend(
        [
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
            "/opt/stockfish/stockfish",
            str(ROOT / "tools" / "stockfish"),
            str(ROOT / "stockfish"),
        ]
    )
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def resolve_engine(arg: str) -> EngineSpec:
    lowered = arg.lower()
    if lowered == "stockfish":
        path = resolve_stockfish()
        if path is None:
            raise SystemExit(
                "error: stockfish not found. Install it (for example "
                "`sudo pacman -S stockfish` on Arch, or download a release binary "
                "from https://github.com/official-stockfish/Stockfish/releases), "
                "add it to PATH, or set STOCKFISH=/path/to/stockfish."
            )
        return EngineSpec(arg, "stockfish", path, True)
    if lowered in ("arsenic", "ratsbane"):
        path = str(ROOT / "build" / lowered / lowered)
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            raise SystemExit(
                f"error: {lowered} binary not found at {path}; "
                "run python3 build.py --release first"
            )
        return EngineSpec(arg, lowered, path, False)
    path = os.path.abspath(os.path.expanduser(arg))
    if not os.path.isfile(path):
        raise SystemExit(f"error: engine not found: {arg}")
    if not os.access(path, os.X_OK):
        raise SystemExit(f"error: engine is not executable: {arg}")
    label = os.path.basename(path)
    return EngineSpec(arg, label, path, False)


def parse_option(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise SystemExit(f"error: option must be NAME=VALUE, got {text!r}")
    name, value = text.split("=", 1)
    if not name.strip():
        raise SystemExit(f"error: option name is empty in {text!r}")
    return name.strip(), value.strip()


TC_GRACE_MS = 100.0


class Control:
    __slots__ = ("kind", "value", "base_ms", "inc_ms")

    def __init__(
        self,
        kind: str,
        value: int | None = None,
        base_ms: int = 0,
        inc_ms: int = 0,
    ) -> None:
        self.kind = kind
        self.value = value
        self.base_ms = base_ms
        self.inc_ms = inc_ms


def parse_tc(text: str) -> tuple[int, int]:
    raw = text.strip().lower()
    if "+" not in raw:
        raise SystemExit(
            f"error: time control must look like SECONDS+INCREMENT, got {text!r}"
        )
    base_text, inc_text = raw.split("+", 1)
    try:
        base = float(base_text)
        inc = float(inc_text)
    except ValueError as exc:
        raise SystemExit(
            f"error: time control must look like SECONDS+INCREMENT, got {text!r}"
        ) from exc
    if not math.isfinite(base) or not math.isfinite(inc):
        raise SystemExit(f"error: time control has a non-finite value: {text!r}")
    if base <= 0:
        raise SystemExit("error: time control base must be positive")
    if inc < 0:
        raise SystemExit("error: time control increment must be non-negative")
    return round(base * 1000), round(inc * 1000)


def effective_control(
    depth: int | None,
    movetime: int | None,
    tc_text: str | None,
    is_stockfish: bool,
) -> Control:
    chosen = [name for name, value in (("depth", depth), ("movetime", movetime), ("tc", tc_text)) if value is not None]
    if len(chosen) > 1:
        if "tc" in chosen:
            other = "depth" if depth is not None else "movetime"
            raise SystemExit(
                f"error: cannot combine tc with {other} for the same engine"
            )
        raise SystemExit("error: cannot set both depth and movetime for the same engine")
    if depth is not None:
        if depth < 1:
            raise SystemExit("error: depth must be positive")
        return Control("depth", value=depth)
    if movetime is not None:
        if movetime < 1:
            raise SystemExit("error: movetime must be positive")
        return Control("movetime", value=movetime)
    if tc_text is not None:
        base_ms, inc_ms = parse_tc(tc_text)
        return Control("tc", base_ms=base_ms, inc_ms=inc_ms)
    if is_stockfish:
        return Control("depth", value=2)
    return Control("movetime", value=200)


def _format_ms(ms: int) -> str:
    text = f"{ms / 1000.0:.3f}".rstrip("0").rstrip(".")
    return text or "0"


def go_command(control: Control, clocks: dict[str, float] | None = None) -> str:
    if control.kind == "tc":
        if clocks is None:
            white_ms = black_ms = control.base_ms
        else:
            white_ms = clocks["w"]
            black_ms = clocks["b"]
        wtime = max(0, round(white_ms))
        btime = max(0, round(black_ms))
        return (
            f"go wtime {wtime} btime {btime} "
            f"winc {control.inc_ms} binc {control.inc_ms}"
        )
    return f"go {control.kind} {control.value}"


def describe_control(control: Control) -> str:
    if control.kind == "tc":
        return f"tc {_format_ms(control.base_ms)}+{_format_ms(control.inc_ms)}"
    return go_command(control)


def move_timeout(
    control: Control,
    override: float | None,
    remaining_ms: float | None = None,
    grace_ms: float = TC_GRACE_MS,
) -> float:
    if override is not None:
        return override
    if control.kind == "movetime":
        assert control.value is not None
        return max(10.0, control.value / 1000.0 * 3.0 + 5.0)
    if control.kind == "tc":
        remaining = remaining_ms if remaining_ms is not None else control.base_ms
        return max(5.0, max(0.0, remaining) / 1000.0 + grace_ms / 1000.0 + 2.0)
    return 30.0


# ---------------------------------------------------------------------------
# PGN formatting
# ---------------------------------------------------------------------------


def format_pgn_moves(san_moves: list[str], initial_side: str, fullmove: int) -> str:
    tokens: list[str] = []
    side = initial_side
    number = fullmove
    for i, san in enumerate(san_moves):
        if side == "w":
            tokens.append(f"{number}.")
            tokens.append(san)
            side = "b"
        else:
            if i == 0:
                tokens.append(f"{number}...")
            tokens.append(san)
            side = "w"
            number += 1
    lines: list[str] = []
    current = ""
    for token in tokens:
        if not current:
            current = token
        elif len(current) + 1 + len(token) > 80:
            lines.append(current)
            current = token
        else:
            current += " " + token
    if current:
        lines.append(current)
    return "\n".join(lines)


def pgn_game(
    round_no: int,
    white: str,
    black: str,
    result: str,
    san_moves: list[str],
    initial_side: str,
    fullmove: int,
    base_fen: str | None,
    termination: str,
) -> str:
    date = datetime.date.today().strftime("%Y.%m.%d")
    headers = [
        ("Event", "Arsenic match"),
        ("Site", "local"),
        ("Date", date),
        ("Round", str(round_no)),
        ("White", white),
        ("Black", black),
        ("Result", result),
        ("Termination", termination),
    ]
    if base_fen:
        headers.append(("SetUp", "1"))
        headers.append(("FEN", base_fen))
    text = "\n".join(f'[{key} "{value}"]' for key, value in headers)
    moves = format_pgn_moves(san_moves, initial_side, fullmove)
    body = moves + (" " if moves else "") + result
    return text + "\n\n" + body + "\n\n"


# ---------------------------------------------------------------------------
# Game and match execution
# ---------------------------------------------------------------------------


def play_game(
    game_no: int,
    spec_a: EngineSpec,
    spec_b: EngineSpec,
    a_is_white: bool,
    control_a: Control,
    control_b: Control,
    options_a: list[tuple[str, str]],
    options_b: list[tuple[str, str]],
    opening_entry: dict,
    max_plies: int | None,
    timeout_override: float | None,
    abort_event: threading.Event | None = None,
) -> dict:
    if abort_event is not None and abort_event.is_set():
        raise GameAborted()
    opening = opening_entry.get("_prepared")
    if opening is None:
        opening = prepare_opening(opening_entry)
    board: Board = opening["board"]
    base_fen = opening["base_fen"]
    base_command = f"position startpos" if base_fen is None else f"position fen {base_fen}"
    all_uci = list(opening["uci_moves"])
    all_san = list(opening["san_moves"])
    initial_side = opening["initial_side"]
    initial_fullmove = opening["initial_fullmove"]

    start_time = time.monotonic()
    winner: str | None = None
    reason = ""
    termination = "normal"
    engines: dict[str, Engine | None] = {"A": None, "B": None}
    specs = {"A": spec_a, "B": spec_b}
    controls = {"A": control_a, "B": control_b}
    options = {"A": options_a, "B": options_b}
    default_base = 0
    for candidate in (control_a, control_b):
        if candidate.kind == "tc":
            default_base = candidate.base_ms
            break
    clocks: dict[str, float] = {"w": float(default_base), "b": float(default_base)}
    color_a = "w" if a_is_white else "b"
    color_b = "b" if a_is_white else "w"
    if control_a.kind == "tc":
        clocks[color_a] = float(control_a.base_ms)
    if control_b.kind == "tc":
        clocks[color_b] = float(control_b.base_ms)

    def loser_result(loser: str, why: str, term: str) -> None:
        nonlocal winner, reason, termination
        winner = "B" if loser == "A" else "A"
        reason = why
        termination = term

    try:
        # Start engines and handshake.
        for side in ("A", "B"):
            engine = Engine(specs[side].label, specs[side].path, options[side])
            engines[side] = engine
            try:
                engine.start()
            except EngineError as exc:
                if abort_event is not None and abort_event.is_set():
                    raise GameAborted()
                loser_result(side, f"{engine.label} failed to start: {exc}", "abandoned")
                return _finish_game(
                    game_no, spec_a, spec_b, a_is_white, opening, board,
                    all_uci, all_san, winner, reason, termination,
                    start_time, initial_side, initial_fullmove,
                    base_fen,
                )
            try:
                engine.send("ucinewgame")
            except EngineError as exc:
                if abort_event is not None and abort_event.is_set():
                    raise GameAborted()
                loser_result(side, f"{engine.label} protocol error: {exc}", "abandoned")
                return _finish_game(
                    game_no, spec_a, spec_b, a_is_white, opening, board,
                    all_uci, all_san, winner, reason, termination,
                    start_time, initial_side, initial_fullmove,
                    base_fen,
                )

        # If the opening already ends the game, adjudicate it right away.
        legal = board.legal_moves()
        if not legal:
            if board.is_check(board.side):
                # Side to move is mated; the other engine wins.
                mover = "A" if (board.side == "w") == a_is_white else "B"
                winner = "B" if mover == "A" else "A"
                reason = "checkmate (opening)"
            else:
                reason = "stalemate (opening)"
            return _finish_game(
                game_no, spec_a, spec_b, a_is_white, opening, board,
                all_uci, all_san, winner, reason, termination,
                start_time, initial_side, initial_fullmove,
                base_fen,
            )

        while True:
            if abort_event is not None and abort_event.is_set():
                raise GameAborted()
            if max_plies is not None and len(all_uci) >= max_plies:
                reason = f"move limit ({max_plies // 2} moves)"
                termination = "adjudication"
                break

            mover = "A" if (board.side == "w") == a_is_white else "B"
            engine = engines[mover]
            assert engine is not None
            control = controls[mover]
            side_color = board.side
            remaining_ms = clocks[side_color] if control.kind == "tc" else None
            go = go_command(control, clocks if control.kind == "tc" else None)
            position = base_command
            if all_uci:
                position += " moves " + " ".join(all_uci)
            try:
                engine.send(position)
                move_started = time.monotonic()
                engine.send(go)
                best = engine.read_bestmove(
                    move_timeout(control, timeout_override, remaining_ms)
                )
            except EngineTimeout as exc:
                if abort_event is not None and abort_event.is_set():
                    raise GameAborted()
                loser_result(mover, f"{engine.label} timeout: {exc}", "time forfeit")
                break
            except EngineCrash as exc:
                if abort_event is not None and abort_event.is_set():
                    raise GameAborted()
                loser_result(mover, f"{engine.label} crash: {exc}", "abandoned")
                break
            except EngineError as exc:
                if abort_event is not None and abort_event.is_set():
                    raise GameAborted()
                loser_result(mover, f"{engine.label} protocol error: {exc}", "abandoned")
                break

            elapsed_ms = (time.monotonic() - move_started) * 1000.0
            if control.kind == "tc":
                clocks[side_color] -= elapsed_ms
                if clocks[side_color] < -TC_GRACE_MS:
                    loser_result(
                        mover,
                        f"{engine.label} lost on time "
                        f"(had {remaining_ms:.0f} ms, move took {elapsed_ms:.0f} ms, "
                        f"grace {TC_GRACE_MS:.0f} ms)",
                        "time forfeit",
                    )
                    break
                clocks[side_color] = max(0.0, clocks[side_color]) + control.inc_ms

            if best is None:
                loser_result(mover, f"{engine.label} returned no move (bestmove (none))", "illegal move")
                break
            move = parse_uci_move(best)
            legal_map = {move_to_uci(m): m for m in legal}
            if move is None or best.strip().lower() not in legal_map:
                loser_result(mover, f"{engine.label} illegal move: {best.strip()}", "illegal move")
                break
            move = legal_map[best.strip().lower()]

            next_board = board.apply(move)
            opponent = next_board.side
            opponent_legal = next_board.legal_moves()
            opponent_in_check = next_board.is_check(opponent)
            san = board.san(
                move,
                legal=legal,
                next_board=next_board,
                in_check=opponent_in_check,
                opponent_has_legal=bool(opponent_legal),
            )
            board = next_board
            all_uci.append(best.strip().lower())
            all_san.append(san)

            if not opponent_legal:
                if opponent_in_check:
                    winner = mover
                    reason = "checkmate"
                else:
                    winner = None
                    reason = "stalemate"
                break
            if board.halfmove >= 100:
                winner = None
                reason = "fifty-move rule"
                termination = "adjudication"
                break
            if board.is_insufficient_material():
                winner = None
                reason = "insufficient material"
                termination = "adjudication"
                break
            if board.is_threefold():
                winner = None
                reason = "threefold repetition"
                termination = "adjudication"
                break
            legal = opponent_legal

    finally:
        for engine in engines.values():
            if engine is not None:
                engine.close()

    return _finish_game(
        game_no, spec_a, spec_b, a_is_white, opening, board,
        all_uci, all_san, winner, reason, termination,
        start_time, initial_side, initial_fullmove,
        base_fen,
    )


def _finish_game(
    game_no: int,
    spec_a: EngineSpec,
    spec_b: EngineSpec,
    a_is_white: bool,
    opening: dict,
    board: Board,
    all_uci: list[str],
    all_san: list[str],
    winner: str | None,
    reason: str,
    termination: str,
    start_time: float,
    initial_side: str,
    initial_fullmove: int,
    base_fen: str | None,
) -> dict:
    elapsed = time.monotonic() - start_time
    if winner == "A":
        pgn_result = "1-0" if a_is_white else "0-1"
    elif winner == "B":
        pgn_result = "0-1" if a_is_white else "1-0"
    else:
        pgn_result = "1/2-1/2"

    white_name = spec_a.label if a_is_white else spec_b.label
    black_name = spec_b.label if a_is_white else spec_a.label
    pgn_text = pgn_game(
        game_no, white_name, black_name, pgn_result, all_san,
        initial_side, initial_fullmove, base_fen,
        termination if termination else "normal",
    )

    a_color = "W" if a_is_white else "B"
    b_color = "B" if a_is_white else "W"
    if winner == "A":
        outcome = f"{spec_a.label} wins"
    elif winner == "B":
        outcome = f"{spec_b.label} wins"
    else:
        outcome = "draw"
    moves_played = len(all_san)
    line = (
        f"game {game_no}: {spec_a.label} ({a_color}) vs {spec_b.label} ({b_color})"
        f" | {opening['name']} | {pgn_result} {outcome} ({reason or 'unknown'})"
        f" | {moves_played} plies | {elapsed:.1f}s"
    )
    return {
        "game": game_no,
        "winner": winner,
        "result": pgn_result,
        "reason": reason,
        "termination": termination,
        "elapsed": elapsed,
        "moves": moves_played,
        "opening": opening["name"],
        "a_is_white": a_is_white,
        "san": all_san,
        "uci": all_uci,
        "pgn": pgn_text,
        "line": line,
    }


def estimated_elo(score_fraction: float) -> tuple[float | None, str]:
    if score_fraction <= 0.0:
        return None, "unbounded (-inf): 0% score; play more games for a finite estimate"
    if score_fraction >= 1.0:
        return None, "unbounded (+inf): 100% score; play more games for a finite estimate"
    diff = -400.0 * math.log10(1.0 / score_fraction - 1.0)
    if abs(diff) < 0.05:
        diff = 0.0
    return diff, f"{diff:+.1f}"


def wilson_interval(p: float, n: int, z: float) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def elo_from_score(score_fraction: float) -> float | None:
    if score_fraction <= 0.0 or score_fraction >= 1.0:
        return None
    return -400.0 * math.log10(1.0 / score_fraction - 1.0)


def logistic_expected_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


class Sprt:
    """Sequential probability ratio test on per-game scores.

    The likelihood uses a logistic score model: a game score of 1, 0.5, or 0
    has probability p^s * (1 - p)^(1 - s) under p = logistic(Elo). The SPRT
    compares H0: Elo = elo0 against H1: Elo = elo1.
    """

    def __init__(
        self,
        elo0: float,
        elo1: float,
        alpha: float = 0.05,
        beta: float = 0.05,
    ) -> None:
        if not (math.isfinite(elo0) and math.isfinite(elo1)):
            raise ValueError("SPRT Elo bounds must be finite")
        if elo0 >= elo1:
            raise ValueError("SPRT requires elo0 < elo1")
        if not (0.0 < alpha < 1.0):
            raise ValueError("SPRT alpha must be between 0 and 1")
        if not (0.0 < beta < 1.0):
            raise ValueError("SPRT beta must be between 0 and 1")
        self.elo0 = float(elo0)
        self.elo1 = float(elo1)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.p0 = logistic_expected_score(self.elo0)
        self.p1 = logistic_expected_score(self.elo1)
        self.lower = math.log(self.beta / (1.0 - self.alpha))
        self.upper = math.log((1.0 - self.beta) / self.alpha)
        self._win_term = math.log(self.p1 / self.p0)
        self._loss_term = math.log((1.0 - self.p1) / (1.0 - self.p0))
        self.llr = 0.0
        self.games = 0

    def add_score(self, score: float) -> str | None:
        if not 0.0 <= score <= 1.0:
            raise ValueError("game score must be between 0 and 1")
        self.llr += score * self._win_term + (1.0 - score) * self._loss_term
        self.games += 1
        return self.decision()

    def add_winner(self, winner: str | None) -> str | None:
        if winner == "A":
            score = 1.0
        elif winner == "B":
            score = 0.0
        else:
            score = 0.5
        return self.add_score(score)

    def decision(self) -> str | None:
        if self.llr >= self.upper:
            return "accept_h1"
        if self.llr <= self.lower:
            return "accept_h0"
        return None


def print_sprt_report(report: dict) -> None:
    decision = report["decision"]
    if decision == "accept_h1":
        label = "accept H1"
        relation = f"LLR {report['llr']:+.2f} >= upper {report['upper']:+.2f}"
    elif decision == "accept_h0":
        label = "accept H0"
        relation = f"LLR {report['llr']:+.2f} <= lower {report['lower']:+.2f}"
    else:
        label = "continue"
        relation = (
            f"LLR {report['llr']:+.2f} within "
            f"[{report['lower']:+.2f}, {report['upper']:+.2f}]"
        )
    print(
        f"SPRT: {label} after {report['games']} games "
        f"({relation}; elo0={report['elo0']:g}, elo1={report['elo1']:g}, "
        f"alpha={report['alpha']:g}, beta={report['beta']:g})"
    )


def make_sprt_report(
    sprt: Sprt,
    decision: str | None,
    games: int | None = None,
    llr: float | None = None,
) -> dict:
    if decision is None:
        decision = "continue"
        games = sprt.games
        llr = sprt.llr
    elif games is None or llr is None:
        games = sprt.games
        llr = sprt.llr
    return {
        "decision": decision,
        "games": games,
        "llr": llr,
        "lower": sprt.lower,
        "upper": sprt.upper,
        "elo0": sprt.elo0,
        "elo1": sprt.elo1,
        "alpha": sprt.alpha,
        "beta": sprt.beta,
    }


def pair_score_counts(results: list[dict]) -> list[int] | None:
    """Count pentanomial pair scores for A from consecutive game pairs."""
    ordered = sorted(results, key=lambda item: int(item.get("game", 0)))
    if len(ordered) < 2 or len(ordered) % 2 != 0:
        return None
    counts = [0, 0, 0, 0, 0]
    for index in range(0, len(ordered), 2):
        pair = ordered[index:index + 2]
        score = 0.0
        for game in pair:
            if game.get("winner") == "A":
                score += 1.0
            elif game.get("winner") is None:
                score += 0.5
        if score not in (0.0, 0.5, 1.0, 1.5, 2.0):
            return None
        counts[int(score * 2)] += 1
    return counts


def print_summary(
    spec_a: EngineSpec,
    spec_b: EngineSpec,
    results: list[dict],
    total_elapsed: float,
    control_a: Control,
    control_b: Control,
    confidence: float = 0.95,
    sprt_report: dict | None = None,
) -> None:
    games = len(results)
    a_wins = sum(1 for r in results if r["winner"] == "A")
    b_wins = sum(1 for r in results if r["winner"] == "B")
    draws = games - a_wins - b_wins
    score = a_wins + 0.5 * draws
    score_fraction = score / games if games else 0.0
    pct = score_fraction * 100.0
    elo, elo_text = estimated_elo(score_fraction)
    conf_pct = f"{confidence * 100:g}%"
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0)
    lo_p, hi_p = wilson_interval(score_fraction, games, z)
    lo_elo = None if lo_p <= 0.0 else elo_from_score(lo_p)
    hi_elo = None if hi_p >= 1.0 else elo_from_score(hi_p)

    print()
    print(f"Match: {spec_a.label} ({describe_control(control_a)}) vs {spec_b.label} ({describe_control(control_b)})")
    print(f"Games: {games} (A white on odd games)")
    print(f"{spec_a.label} wins: {a_wins}, draws: {draws}, {spec_b.label} wins: {b_wins}")
    print(f"Score ({spec_a.label}): {score:g}/{games} ({pct:.1f}%)")
    print(
        f"Score {conf_pct} CI ({spec_a.label}): {lo_p * 100:.1f}% to {hi_p * 100:.1f}% "
        f"(margin +/- {(hi_p - lo_p) * 50:.1f} pp)"
    )
    print(f"Elo difference ({spec_a.label} - {spec_b.label}, 400 scale): {elo_text}")
    lo_text = "-inf" if lo_elo is None else f"{lo_elo:+.1f}"
    hi_text = "+inf" if hi_elo is None else f"{hi_elo:+.1f}"
    if lo_elo is None or hi_elo is None or elo is None:
        margin_text = "unbounded"
    else:
        margin_text = f"+/- {max(abs(elo - lo_elo), abs(hi_elo - elo)):.1f}"
    print(
        f"Elo difference {conf_pct} CI ({spec_a.label} - {spec_b.label}, 400 scale): "
        f"{lo_text} to {hi_text} (margin {margin_text})"
    )
    if sprt_report is not None:
        print_sprt_report(sprt_report)
    pair_counts = pair_score_counts(results)
    if pair_counts is not None:
        labels = ("0-2", "0.5-1.5", "1-1", "1.5-0.5", "2-0")
        parts = [
            f"{labels[index]}: {pair_counts[index]}" for index in range(5)
        ]
        print(f"Pair results: {', '.join(parts)}")
    print(f"Total time: {total_elapsed:.1f}s")
    failures = [r for r in results if "failed to start" in (r["reason"] or "")
                or "timeout" in (r["reason"] or "")
                or "lost on time" in (r["reason"] or "")
                or "crash" in (r["reason"] or "")
                or "illegal move" in (r["reason"] or "")
                or "protocol error" in (r["reason"] or "")]
    if failures:
        print("Engine failures:")
        for r in failures:
            print(f"  game {r['game']}: {r['reason']}")


def list_openings() -> None:
    print("Built-in openings:")
    for name, moves in BUILTIN_OPENINGS:
        print(f"  {name}: {moves}")
    print()
    print("Opening file format: one opening per line. Each line is either")
    print("a UCI move sequence (e.g. `e2e4 e7e5 g1f3`), optionally prefixed")
    print("with a name (`italian: e2e4 e7e5 ...`), or a FEN string.")
    print("Blank lines and lines starting with `#` are ignored.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="match.py",
        description=(
            "Run a UCI chess match between two engines with alternating colors, "
            "opening lines, draw adjudication, PGN output, and an Elo estimate."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Engine arguments: an executable path, `arsenic` or `ratsbane` "
            "(the release binary under build/), or `stockfish` (STOCKFISH env "
            "var, the org.encroissant.app engines directory, or PATH).\n\n"
            "Search controls: each engine takes one of --a-movetime/--b-movetime "
            "(milliseconds), --a-depth/--b-depth (plies), or --a-tc/--b-tc "
            "(SECONDS+INCREMENT, e.g. 10+0.1). Defaults: stockfish uses depth 2, "
            "other engines use movetime 200 ms.\n\n"
            "Examples:\n"
            "  tools/match.py --a arsenic --b stockfish --games 10 --a-movetime 150 --b-depth 2\n"
            "  tools/match.py --a arsenic --b stockfish --games 2 --a-tc 5+0.05 --b-tc 5+0.05\n"
            "  tools/match.py --a build/arsenic/arsenic --b build/ratsbane/ratsbane "
            "--games 2 --a-movetime 100 --b-movetime 100\n"
            "  tools/match.py --a arsenic --b stockfish --openings tools/openings.txt --seed 7\n"
            "  tools/match.py --a arsenic --b stockfish --games 400 --sprt 0 10 "
            "--alpha 0.05 --beta 0.05"
        ),
    )
    parser.add_argument("--a", metavar="ENGINE", help="engine A: path, arsenic, ratsbane, or stockfish")
    parser.add_argument("--b", metavar="ENGINE", help="engine B: path, arsenic, ratsbane, or stockfish")
    parser.add_argument("--games", type=int, default=10, help="number of games (default: 10)")
    parser.add_argument("--a-movetime", type=int, metavar="MS", help="engine A go movetime in ms")
    parser.add_argument("--a-depth", type=int, metavar="N", help="engine A go depth N")
    parser.add_argument(
        "--a-tc",
        metavar="SEC+INC",
        help="engine A clock time control in seconds plus increment (e.g. 10+0.1)",
    )
    parser.add_argument("--b-movetime", type=int, metavar="MS", help="engine B go movetime in ms")
    parser.add_argument("--b-depth", type=int, metavar="N", help="engine B go depth N (default: 2 for stockfish)")
    parser.add_argument(
        "--b-tc",
        metavar="SEC+INC",
        help="engine B clock time control in seconds plus increment (e.g. 10+0.1)",
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=200,
        metavar="N",
        help="adjudicate draw after N full moves (default: 200; 0 disables)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="shuffle opening order with this seed"
    )
    parser.add_argument(
        "--openings", metavar="FILE", help="opening file (UCI move lines or FEN lines)"
    )
    parser.add_argument(
        "--list-openings", action="store_true", help="print built-in openings and file format, then exit"
    )
    parser.add_argument("--pgn", metavar="FILE", help="write games in PGN format to FILE")
    parser.add_argument(
        "--move-timeout",
        type=float,
        default=None,
        metavar="SEC",
        help="per-move bestmove timeout in seconds (default: derived from control, max 30)",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        metavar="N",
        help="run up to N games concurrently (default: 1)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        metavar="LEVEL",
        help="confidence level for score and Elo intervals, 0 < LEVEL < 1 (default: 0.95)",
    )
    parser.add_argument(
        "--sprt",
        nargs=2,
        type=float,
        default=None,
        metavar=("ELO0", "ELO1"),
        help="stop early with a logistic GSPRT between ELO0 and ELO1",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        metavar="VALUE",
        help="SPRT false positive rate for accepting H1 (default: 0.05)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.05,
        metavar="VALUE",
        help="SPRT false negative rate for accepting H0 (default: 0.05)",
    )
    parser.add_argument(
        "--a-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="UCI option for engine A (repeatable)",
    )
    parser.add_argument(
        "--b-option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="UCI option for engine B (repeatable)",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress per-game lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_openings:
        list_openings()
        return 0
    if not args.a or not args.b:
        parser.error("--a and --b are required (unless --list-openings is used)")
    if args.games < 1:
        parser.error("--games must be at least 1")
    if args.max_moves < 0:
        parser.error("--max-moves must be non-negative")
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be between 0 and 1")

    sprt: Sprt | None = None
    if args.sprt is not None:
        try:
            sprt = Sprt(args.sprt[0], args.sprt[1], args.alpha, args.beta)
        except ValueError as exc:
            parser.error(str(exc))

    spec_a = resolve_engine(args.a)
    spec_b = resolve_engine(args.b)
    control_a = effective_control(
        args.a_depth, args.a_movetime, args.a_tc, spec_a.is_stockfish
    )
    control_b = effective_control(
        args.b_depth, args.b_movetime, args.b_tc, spec_b.is_stockfish
    )
    options_a = [parse_option(opt) for opt in args.a_option]
    options_b = [parse_option(opt) for opt in args.b_option]

    try:
        openings = load_openings(args.openings, args.seed)
    except OpeningError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if not openings:
        raise SystemExit("error: no openings loaded")
    # Validate all openings before starting any games.
    for entry in openings:
        try:
            entry["_prepared"] = prepare_opening(entry)
        except OpeningError as exc:
            raise SystemExit(f"error: {exc}") from exc

    if args.pgn:
        pgn_path = Path(args.pgn)
        if pgn_path.parent and not pgn_path.parent.exists():
            pgn_path.parent.mkdir(parents=True, exist_ok=True)
        # Start a fresh PGN file for this match.
        pgn_path.write_text("", encoding="utf-8")
    else:
        pgn_path = None

    max_plies = args.max_moves * 2 if args.max_moves > 0 else None
    results: list[dict] = []
    pending: dict[int, dict] = {}
    finished: set[int] = set()
    next_game = 1
    match_start = time.monotonic()

    def emit_game(result: dict) -> None:
        if pgn_path is not None:
            with open(pgn_path, "a", encoding="utf-8") as handle:
                handle.write(result["pgn"])
        if not args.quiet:
            print(result["line"], flush=True)
        results.append(result)

    def flush_games() -> None:
        nonlocal next_game
        while next_game in finished:
            result = pending.pop(next_game, None)
            if result is not None:
                emit_game(result)
            next_game += 1

    def submit_game(
        pool: concurrent.futures.ThreadPoolExecutor,
        game_no: int,
        abort_event: threading.Event | None = None,
    ) -> concurrent.futures.Future:
        a_is_white = game_no % 2 == 1
        entry = openings[((game_no - 1) // 2) % len(openings)]
        return pool.submit(
            play_game,
            game_no,
            spec_a,
            spec_b,
            a_is_white,
            control_a,
            control_b,
            options_a,
            options_b,
            entry,
            max_plies,
            args.move_timeout,
            abort_event=abort_event,
        )

    if sprt is not None:
        abort_event = threading.Event()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel)
        running: dict[concurrent.futures.Future, int] = {}
        submitted = 0
        sprt_decision: str | None = None
        sprt_eval_games: int | None = None
        sprt_eval_llr: float | None = None

        def record_result(game_no: int, result: dict) -> None:
            sprt.add_winner(result["winner"])
            pending[game_no] = result
            finished.add(game_no)
            flush_games()

        try:
            while (submitted < args.games or running) and sprt_decision is None:
                while len(running) < args.parallel and submitted < args.games:
                    submitted += 1
                    future = submit_game(pool, submitted, abort_event=abort_event)
                    running[future] = submitted
                if not running:
                    break
                done, _ = concurrent.futures.wait(
                    running, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    game_no = running.pop(future)
                    try:
                        result = future.result()
                    except GameAborted:
                        finished.add(game_no)
                        flush_games()
                        continue
                    record_result(game_no, result)
                if sprt_decision is None:
                    decision = sprt.decision()
                    if decision is not None:
                        sprt_decision = decision
                        sprt_eval_games = sprt.games
                        sprt_eval_llr = sprt.llr

            if running:
                abort_event.set()
                _cleanup_engines()
                for future in list(running):
                    future.cancel()
                for future, game_no in list(running.items()):
                    if future.cancelled():
                        finished.add(game_no)
                        continue
                    try:
                        future.result()
                    except (GameAborted, concurrent.futures.CancelledError):
                        pass
                    finished.add(game_no)
                running.clear()
                flush_games()
            pool.shutdown(wait=True, cancel_futures=True)
        except KeyboardInterrupt:
            print("\ninterrupted", file=sys.stderr)
            abort_event.set()
            for future in running:
                future.cancel()
            _cleanup_engines()
            pool.shutdown(wait=False, cancel_futures=True)
            if results:
                print_summary(
                    spec_a, spec_b, results, time.monotonic() - match_start,
                    control_a, control_b, args.confidence,
                    sprt_report=make_sprt_report(
                        sprt, sprt_decision, sprt_eval_games, sprt_eval_llr
                    ),
                )
            return 130
        except BaseException:
            abort_event.set()
            for future in running:
                future.cancel()
            _cleanup_engines()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            _cleanup_engines()

        flush_games()
        print_summary(
            spec_a, spec_b, results, time.monotonic() - match_start,
            control_a, control_b, args.confidence,
            sprt_report=make_sprt_report(
                sprt, sprt_decision, sprt_eval_games, sprt_eval_llr
            ),
        )
        return 0

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel)
    futures: dict[concurrent.futures.Future, int] = {}
    try:
        for game_no in range(1, args.games + 1):
            future = submit_game(pool, game_no)
            futures[future] = game_no
        for future in concurrent.futures.as_completed(futures):
            game_no = futures[future]
            pending[game_no] = future.result()
            while next_game in pending:
                emit_game(pending.pop(next_game))
                next_game += 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        for future in futures:
            future.cancel()
        _cleanup_engines()
        pool.shutdown(wait=False, cancel_futures=True)
        if results:
            print_summary(spec_a, spec_b, results, time.monotonic() - match_start,
                          control_a, control_b, args.confidence)
        return 130
    except BaseException:
        for future in futures:
            future.cancel()
        _cleanup_engines()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    finally:
        _cleanup_engines()

    print_summary(spec_a, spec_b, results, time.monotonic() - match_start,
                  control_a, control_b, args.confidence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
