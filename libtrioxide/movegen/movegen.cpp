#include "trioxide/movegen.hpp"

#include <initializer_list>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/types.hpp"

namespace trioxide::movegen {

using types::Bitboard;
using types::CastlingRight;
using types::Color;
using types::Piece;
using types::PieceType;
using types::Square;
using types::color_of;
using types::file_of;
using types::has_castling;
using types::make_piece;
using types::make_square;
using types::opposite;
using types::rank_of;
using bitboard::pop_lsb;
using bitboard::square_bb;
using move::Move;
using move::MoveFlags;

namespace {

void add_promotions(std::vector<Move>& moves, Square from, Square to,
                    MoveFlags flags) {
  moves.emplace_back(from, to, PieceType::Queen, flags);
  moves.emplace_back(from, to, PieceType::Rook, flags);
  moves.emplace_back(from, to, PieceType::Bishop, flags);
  moves.emplace_back(from, to, PieceType::Knight, flags);
}

void add_targets(std::vector<Move>& moves, Square from, Bitboard targets,
                 Bitboard enemy) {
  while (targets != 0) {
    const Square to = pop_lsb(targets);
    const MoveFlags flags =
        (enemy & square_bb(to)) != 0 ? MoveFlags::Capture : MoveFlags::None;
    moves.emplace_back(from, to, PieceType::None, flags);
  }
}

void generate_pawn_moves(const position::Position& position, Color us,
                         std::vector<Move>& moves) {
  const Color them = opposite(us);
  const int rank_step = us == Color::White ? 1 : -1;
  const int start_rank = us == Color::White ? 1 : 6;
  const int promotion_rank = us == Color::White ? 7 : 0;

  Bitboard pawns = position.pieces(us, PieceType::Pawn);
  while (pawns != 0) {
    const Square from = pop_lsb(pawns);
    const int file = file_of(from);
    const int rank = rank_of(from);
    const int next_rank = rank + rank_step;
    if (next_rank < 0 || next_rank >= 8) {
      continue;
    }

    const Square one_step = make_square(file, next_rank);
    if (position.is_empty(one_step)) {
      if (next_rank == promotion_rank) {
        add_promotions(moves, from, one_step, MoveFlags::None);
      } else {
        moves.emplace_back(from, one_step);
        if (rank == start_rank) {
          const Square two_steps = make_square(file, rank + 2 * rank_step);
          if (position.is_empty(two_steps)) {
            moves.emplace_back(from, two_steps, PieceType::None,
                               MoveFlags::DoublePush);
          }
        }
      }
    }

    for (const int file_delta : {-1, 1}) {
      const int target_file = file + file_delta;
      if (target_file < 0 || target_file >= 8) {
        continue;
      }
      const Square target = make_square(target_file, next_rank);
      const Piece occupant = position.piece_on(target);
      if (occupant != Piece::None) {
        if (color_of(occupant) != them) {
          continue;
        }
        if (next_rank == promotion_rank) {
          add_promotions(moves, from, target, MoveFlags::Capture);
        } else {
          moves.emplace_back(from, target, PieceType::None, MoveFlags::Capture);
        }
      } else if (target == position.ep_square()) {
        const Square captured = make_square(target_file, rank);
        if (position.piece_on(captured) == make_piece(them, PieceType::Pawn)) {
          moves.emplace_back(from, target, PieceType::None,
                             MoveFlags::Capture | MoveFlags::EnPassant);
        }
      }
    }
  }
}

void generate_castling_moves(const position::Position& position, Color us,
                             Bitboard occupied, std::vector<Move>& moves) {
  const Color them = opposite(us);
  const CastlingRight rights = position.castling_rights();
  const Square king = position.king_square(us);
  const int back_rank = us == Color::White ? 0 : 7;
  const Square king_from = make_square(4, back_rank);
  if (king != king_from) {
    return;
  }
  const Piece rook_piece = make_piece(us, PieceType::Rook);

  const auto can_castle = [&](CastlingRight right, Square rook_from,
                              Bitboard empty_mask, Bitboard safe_mask) noexcept {
    if (!has_castling(rights, right)) {
      return false;
    }
    if (position.piece_on(rook_from) != rook_piece) {
      return false;
    }
    if ((occupied & empty_mask) != 0) {
      return false;
    }
    Bitboard check = safe_mask;
    while (check != 0) {
      const Square square = pop_lsb(check);
      if (attack::is_attacked(position, square, them)) {
        return false;
      }
    }
    return true;
  };

  const auto make_mask = [](std::initializer_list<Square> squares) noexcept {
    Bitboard mask = 0;
    for (const Square square : squares) {
      mask |= square_bb(square);
    }
    return mask;
  };

  const CastlingRight king_side =
      us == Color::White ? CastlingRight::WhiteKingSide
                         : CastlingRight::BlackKingSide;
  const CastlingRight queen_side =
      us == Color::White ? CastlingRight::WhiteQueenSide
                         : CastlingRight::BlackQueenSide;
  const Square rook_king = make_square(7, back_rank);
  const Square rook_queen = make_square(0, back_rank);
  const Square king_to_king = make_square(6, back_rank);
  const Square king_to_queen = make_square(2, back_rank);

  if (can_castle(king_side, rook_king,
                 make_mask({make_square(5, back_rank), king_to_king}),
                 make_mask({king_from, make_square(5, back_rank),
                            king_to_king}))) {
    moves.emplace_back(king_from, king_to_king, PieceType::None,
                       MoveFlags::Castle);
  }
  if (can_castle(queen_side, rook_queen,
                 make_mask({make_square(1, back_rank), king_to_queen,
                            make_square(3, back_rank)}),
                 make_mask({king_from, make_square(3, back_rank),
                            king_to_queen}))) {
    moves.emplace_back(king_from, king_to_queen, PieceType::None,
                       MoveFlags::Castle);
  }
}

bool is_king_in_check_after(const position::Position& position, Color us,
                            const Move& move) noexcept {
  const Color them = opposite(us);
  const Square from = move.from();
  const Square to = move.to();
  const Square king_before = position.king_square(us);
  if (king_before == Square::None) {
    return false;
  }

  const Bitboard from_bb = square_bb(from);
  const Bitboard to_bb = square_bb(to);
  Bitboard occupied = position.occupancy() ^ from_bb;
  Bitboard captured_enemy = 0;
  Square king_sq = king_before;

  if (move.is_castle()) {
    const bool king_side = file_of(to) == 6;
    const int rank = rank_of(from);
    const Square rook_from = make_square(king_side ? 7 : 0, rank);
    const Square rook_to = make_square(king_side ? 5 : 3, rank);
    occupied &= ~square_bb(rook_from);
    occupied |= to_bb;
    occupied |= square_bb(rook_to);
    king_sq = to;
  } else {
    occupied |= to_bb;
    if (move.is_en_passant()) {
      captured_enemy =
          square_bb(make_square(file_of(to), rank_of(from)));
      occupied &= ~captured_enemy;
    } else {
      captured_enemy = position.occupancy(them) & to_bb;
    }
    if (from == king_before) {
      king_sq = to;
    }
  }

  const Bitboard surviving_enemy = ~captured_enemy;
  if ((attack::pawn_attacks(us, king_sq) &
       (position.pieces(them, PieceType::Pawn) & surviving_enemy)) != 0) {
    return true;
  }
  if ((attack::knight_attacks(king_sq) &
       (position.pieces(them, PieceType::Knight) & surviving_enemy)) != 0) {
    return true;
  }
  if ((attack::king_attacks(king_sq) &
       (position.pieces(them, PieceType::King) & surviving_enemy)) != 0) {
    return true;
  }
  const Bitboard diagonal =
      (position.pieces(them, PieceType::Bishop) |
       position.pieces(them, PieceType::Queen)) &
      surviving_enemy;
  if ((attack::bishop_attacks(king_sq, occupied) & diagonal) != 0) {
    return true;
  }
  const Bitboard straight =
      (position.pieces(them, PieceType::Rook) |
       position.pieces(them, PieceType::Queen)) &
      surviving_enemy;
  return (attack::rook_attacks(king_sq, occupied) & straight) != 0;
}

}  // namespace

void generate_pseudo_legal(const position::Position& position,
                           std::vector<Move>& moves) {
  moves.clear();
  if (moves.capacity() < 256) {
    moves.reserve(256);
  }

  const Color us = position.side_to_move();
  const Color them = opposite(us);
  const Bitboard own = position.occupancy(us);
  const Bitboard enemy = position.occupancy(them);
  const Bitboard occupied = own | enemy;

  generate_pawn_moves(position, us, moves);

  for (const PieceType type :
       {PieceType::Knight, PieceType::Bishop, PieceType::Rook,
        PieceType::Queen}) {
    Bitboard pieces = position.pieces(us, type);
    while (pieces != 0) {
      const Square from = pop_lsb(pieces);
      Bitboard targets;
      switch (type) {
        case PieceType::Knight:
          targets = attack::knight_attacks(from);
          break;
        case PieceType::Bishop:
          targets = attack::bishop_attacks(from, occupied);
          break;
        case PieceType::Rook:
          targets = attack::rook_attacks(from, occupied);
          break;
        case PieceType::Queen:
          targets = attack::queen_attacks(from, occupied);
          break;
        default:
          targets = 0;
          break;
      }
      add_targets(moves, from, targets & ~own, enemy);
    }
  }

  const Square king = position.king_square(us);
  if (king != Square::None) {
    add_targets(moves, king, attack::king_attacks(king) & ~own, enemy);
  }

  generate_castling_moves(position, us, occupied, moves);
}

void generate_legal(const position::Position& position,
                    std::vector<Move>& moves) {
  generate_pseudo_legal(position, moves);

  const Color us = position.side_to_move();
  std::size_t legal_count = 0;
  for (std::size_t i = 0; i < moves.size(); ++i) {
    const Move move = moves[i];
    if (!is_king_in_check_after(position, us, move)) {
      moves[legal_count++] = move;
    }
  }
  moves.resize(legal_count);
}

std::vector<Move> generate_legal(const position::Position& position) {
  std::vector<Move> moves;
  generate_legal(position, moves);
  return moves;
}

}  // namespace trioxide::movegen
