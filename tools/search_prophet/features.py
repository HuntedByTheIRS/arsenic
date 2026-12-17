"""Cheap position features for the Search Prophet criticality prototype.

The feature vector is always written from the side-to-move perspective. The
C++ runtime extractor should mirror this list in the same order.
"""

from __future__ import annotations

import chess

FEATURE_NAMES = [
    "material_diff",
    "phase",
    "piece_count",
    "own_pawns",
    "enemy_pawns",
    "own_doubled",
    "enemy_doubled",
    "own_isolated",
    "enemy_isolated",
    "own_passed",
    "enemy_passed",
    "in_check",
    "legal_moves",
    "enemy_legal_moves",
    "own_checks",
    "captures",
    "promotions",
    "own_king_attackers",
    "enemy_king_attackers",
    "own_pawn_shield",
    "enemy_pawn_shield",
    "own_center_control",
    "enemy_center_control",
    "own_attacked_pieces",
    "enemy_attacked_pieces",
    "own_advanced_pieces",
    "enemy_advanced_pieces",
    "own_castling",
    "enemy_castling",
    "halfmove_clock",
]

PIECE_VALUE = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

CENTER = chess.Bitboard(0)
for _sq in (chess.D4, chess.E4, chess.D5, chess.E5):
    CENTER |= chess.BB_SQUARES[_sq]


def _king_ring(square: int) -> chess.Bitboard:
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    board = 0
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            f = file + df
            r = rank + dr
            if 0 <= f < 8 and 0 <= r < 8:
                board |= chess.BB_SQUARES[chess.square(f, r)]
    return board


def _pawns_ahead(color: bool, rank: int) -> range:
    if color == chess.WHITE:
        return range(rank + 1, 8)
    return range(0, rank)


def _pawn_structure(board: chess.Board, color: bool) -> tuple[int, int, int]:
    pawn_mask = board.pieces_mask(chess.PAWN, color)
    pawns = board.pieces(chess.PAWN, color)
    own_files = {chess.square_file(sq) for sq in pawns}
    doubled = len(pawns) - len(own_files)
    isolated = 0
    passed = 0
    enemy = not color
    enemy_pawns = board.pieces_mask(chess.PAWN, enemy)
    for sq in pawns:
        file = chess.square_file(sq)
        if file > 0 and (chess.BB_FILES[file - 1] & pawn_mask):
            continue
        if file < 7 and (chess.BB_FILES[file + 1] & pawn_mask):
            continue
        isolated += 1
    for sq in pawns:
        file = chess.square_file(sq)
        rank = chess.square_rank(sq)
        files = chess.BB_FILES[file]
        if file > 0:
            files |= chess.BB_FILES[file - 1]
        if file < 7:
            files |= chess.BB_FILES[file + 1]
        blockers = enemy_pawns & files
        if blockers == 0:
            passed += 1
            continue
        enemy_blocked = False
        for esq in chess.scan_forward(blockers):
            if chess.square_rank(esq) in _pawns_ahead(color, rank):
                enemy_blocked = True
                break
        if not enemy_blocked:
            passed += 1
    return doubled, isolated, passed


def _king_attackers(board: chess.Board, king_color: bool) -> int:
    king = board.king(king_color)
    if king is None:
        return 0
    zone = _king_ring(king) | chess.BB_SQUARES[king]
    attackers = 0
    enemy = not king_color
    mask = (
        board.pieces_mask(chess.QUEEN, enemy)
        | board.pieces_mask(chess.ROOK, enemy)
        | board.pieces_mask(chess.BISHOP, enemy)
        | board.pieces_mask(chess.KNIGHT, enemy)
    )
    for sq in chess.scan_forward(mask):
        if int(board.attacks(sq)) & zone:
            attackers += 1
    return attackers


def _pawn_shield(board: chess.Board, king_color: bool) -> int:
    king = board.king(king_color)
    if king is None:
        return 0
    file = chess.square_file(king)
    rank = chess.square_rank(king)
    step = 1 if king_color == chess.WHITE else -1
    shield = 0
    for df in (-1, 0, 1):
        f = file + df
        if not 0 <= f < 8:
            continue
        for dr in (1, 2):
            r = rank + step * dr
            if 0 <= r < 8:
                sq = chess.square(f, r)
                if board.piece_at(sq) == chess.Piece(chess.PAWN, king_color):
                    shield += 1
    return shield


def _center_control(board: chess.Board, color: bool) -> int:
    total = 0
    for sq in chess.scan_forward(board.occupied_co[chess.WHITE if color else chess.BLACK]):
        total += (int(board.attacks(sq)) & CENTER).bit_count()
    return total


def _attacked_pieces(board: chess.Board, color: bool) -> int:
    enemy = not color
    count = 0
    for sq in chess.scan_forward(board.occupied_co[chess.WHITE if color else chess.BLACK]):
        if board.piece_type_at(sq) == chess.KING:
            continue
        if board.attackers(enemy, sq):
            count += 1
    return count


def _advanced_pieces(board: chess.Board, color: bool) -> int:
    count = 0
    for sq in chess.scan_forward(board.occupied_co[chess.WHITE if color else chess.BLACK]):
        pt = board.piece_type_at(sq)
        if pt not in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        rank = chess.square_rank(sq)
        relative = rank if color == chess.WHITE else 7 - rank
        if relative >= 4:
            count += 1
    return count


def _castling_count(board: chess.Board, color: bool) -> int:
    count = 0
    if color == chess.WHITE:
        if board.has_kingside_castling_rights(chess.WHITE):
            count += 1
        if board.has_queenside_castling_rights(chess.WHITE):
            count += 1
    else:
        if board.has_kingside_castling_rights(chess.BLACK):
            count += 1
        if board.has_queenside_castling_rights(chess.BLACK):
            count += 1
    return count


def _material(board: chess.Board, color: bool) -> float:
    total = 0.0
    for sq in chess.scan_forward(board.occupied_co[chess.WHITE if color else chess.BLACK]):
        total += PIECE_VALUE[board.piece_type_at(sq)]
    return total


def extract_features(board: chess.Board) -> list[float]:
    own = board.turn
    enemy = not own
    legal = list(board.legal_moves)
    checks = 0
    captures = 0
    promotions = 0
    for move in legal:
        if board.is_capture(move):
            captures += 1
        if move.promotion is not None:
            promotions += 1
        board.push(move)
        if board.is_check():
            checks += 1
        board.pop()

    flipped = board.copy(stack=False)
    flipped.turn = enemy
    enemy_legal = sum(1 for _ in flipped.legal_moves)

    phase = 0
    for pt, weight in (
        (chess.KNIGHT, 1),
        (chess.BISHOP, 1),
        (chess.ROOK, 2),
        (chess.QUEEN, 4),
    ):
        phase += weight * (
            board.pieces_mask(pt, chess.WHITE) | board.pieces_mask(pt, chess.BLACK)
        ).bit_count()
    phase = min(phase, 24) / 24.0

    own_doubled, own_isolated, own_passed = _pawn_structure(board, own)
    enemy_doubled, enemy_isolated, enemy_passed = _pawn_structure(board, enemy)

    values = [
        (_material(board, own) - _material(board, enemy)) / 10.0,
        phase,
        board.occupied.bit_count() / 32.0,
        board.pieces_mask(chess.PAWN, own).bit_count() / 8.0,
        board.pieces_mask(chess.PAWN, enemy).bit_count() / 8.0,
        own_doubled / 4.0,
        enemy_doubled / 4.0,
        own_isolated / 4.0,
        enemy_isolated / 4.0,
        own_passed / 4.0,
        enemy_passed / 4.0,
        1.0 if board.is_check() else 0.0,
        min(len(legal), 60) / 40.0,
        min(enemy_legal, 60) / 40.0,
        min(checks, 10) / 5.0,
        min(captures, 20) / 10.0,
        1.0 if promotions else 0.0,
        _king_attackers(board, own) / 5.0,
        _king_attackers(board, enemy) / 5.0,
        _pawn_shield(board, own) / 3.0,
        _pawn_shield(board, enemy) / 3.0,
        min(_center_control(board, own), 30) / 15.0,
        min(_center_control(board, enemy), 30) / 15.0,
        _attacked_pieces(board, own) / 6.0,
        _attacked_pieces(board, enemy) / 6.0,
        _advanced_pieces(board, own) / 6.0,
        _advanced_pieces(board, enemy) / 6.0,
        _castling_count(board, own) / 2.0,
        _castling_count(board, enemy) / 2.0,
        min(board.halfmove_clock, 100) / 100.0,
    ]
    assert len(values) == len(FEATURE_NAMES)
    return values
