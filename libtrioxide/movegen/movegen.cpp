#include "trioxide/movegen.hpp"

#include <array>
#include <cstddef>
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
using types::type_of;
using bitboard::kFileA;
using bitboard::kFileH;
using bitboard::lsb;
using bitboard::msb;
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

constexpr int kRayDeltas[8][2] = {
    {0, 1},  {0, -1}, {1, 0},  {-1, 0},
    {1, 1},  {-1, 1}, {1, -1}, {-1, -1},
};

constexpr bool is_positive_ray(int dir) noexcept {
  return kRayDeltas[dir][1] > 0 ||
         (kRayDeltas[dir][1] == 0 && kRayDeltas[dir][0] > 0);
}

constexpr bool is_diagonal_ray(int dir) noexcept {
  return kRayDeltas[dir][0] != 0 && kRayDeltas[dir][1] != 0;
}

constexpr std::array<Bitboard, 64 * 8> make_rays() noexcept {
  std::array<Bitboard, 64 * 8> rays{};
  for (int square = 0; square < 64; ++square) {
    const int start_file = square & 7;
    const int start_rank = square >> 3;
    for (int dir = 0; dir < 8; ++dir) {
      Bitboard ray = 0;
      int file = start_file + kRayDeltas[dir][0];
      int rank = start_rank + kRayDeltas[dir][1];
      while (file >= 0 && file < 8 && rank >= 0 && rank < 8) {
        ray |= square_bb(make_square(file, rank));
        file += kRayDeltas[dir][0];
        rank += kRayDeltas[dir][1];
      }
      rays[static_cast<std::size_t>(square) * 8 +
           static_cast<std::size_t>(dir)] = ray;
    }
  }
  return rays;
}

constexpr std::array<Bitboard, 64 * 8> kRays = make_rays();

constexpr Bitboard ray_from(Square square, int dir) noexcept {
  return kRays[static_cast<std::size_t>(square) * 8 +
               static_cast<std::size_t>(dir)];
}

constexpr int direction_from_delta(int file_delta, int rank_delta) noexcept {
  if (rank_delta > 0) {
    if (file_delta == 0) {
      return 0;
    }
    return file_delta > 0 ? 4 : 5;
  }
  if (rank_delta < 0) {
    if (file_delta == 0) {
      return 1;
    }
    return file_delta > 0 ? 6 : 7;
  }
  if (file_delta > 0) {
    return 2;
  }
  if (file_delta < 0) {
    return 3;
  }
  return -1;
}

// Squares strictly between two aligned squares. Returns 0 when they are not
// aligned or are adjacent.
constexpr Bitboard squares_between(Square from, Square to) noexcept {
  const int file_delta = file_of(to) - file_of(from);
  const int rank_delta = rank_of(to) - rank_of(from);
  if (file_delta == 0 && rank_delta == 0) {
    return 0;
  }
  if (file_delta != 0 && rank_delta != 0 &&
      (file_delta > 0 ? file_delta : -file_delta) !=
          (rank_delta > 0 ? rank_delta : -rank_delta)) {
    return 0;
  }
  const int dir =
      direction_from_delta(file_delta > 0 ? 1 : (file_delta < 0 ? -1 : 0),
                           rank_delta > 0 ? 1 : (rank_delta < 0 ? -1 : 0));
  if (dir < 0) {
    return 0;
  }
  const Bitboard ray = ray_from(from, dir);
  const Bitboard target = square_bb(to);
  if ((ray & target) == 0) {
    return 0;
  }
  if (is_positive_ray(dir)) {
    return ray & (target - 1);
  }
  return ray & ~(target | (target - 1));
}

struct PinInfo {
  Bitboard pinned = 0;
  int count = 0;
  Square squares[8] = {};
  // Each mask holds the squares the pinned piece may still target: the pin
  // ray between king and attacker plus the attacker's own square.
  Bitboard masks[8] = {};
};

Bitboard pin_mask_of(const PinInfo& pins, Square square) noexcept {
  for (int i = 0; i < pins.count; ++i) {
    if (pins.squares[i] == square) {
      return pins.masks[i];
    }
  }
  return ~Bitboard{0};
}

PinInfo compute_pins(Square king, Color them, const position::Position& pos,
                     Bitboard own, Bitboard occupied) {
  PinInfo pins;
  for (int dir = 0; dir < 8; ++dir) {
    const Bitboard ray = ray_from(king, dir);
    const Bitboard blockers = ray & occupied;
    if (blockers == 0) {
      continue;
    }
    const bool positive = is_positive_ray(dir);
    Square first;
    Bitboard rest;
    if (positive) {
      first = lsb(blockers);
      rest = blockers & (blockers - 1);
    } else {
      first = msb(blockers);
      rest = blockers ^ square_bb(first);
    }
    const Bitboard first_bb = square_bb(first);
    if ((first_bb & own) == 0 || rest == 0) {
      continue;
    }
    const Square second = positive ? lsb(rest) : msb(rest);
    const Piece piece = pos.piece_on(second);
    if (piece == Piece::None || color_of(piece) != them) {
      continue;
    }
    const PieceType type = type_of(piece);
    const bool slider =
        is_diagonal_ray(dir)
            ? (type == PieceType::Bishop || type == PieceType::Queen)
            : (type == PieceType::Rook || type == PieceType::Queen);
    if (!slider) {
      continue;
    }
    pins.pinned |= first_bb;
    pins.squares[pins.count] = first;
    const Bitboard second_bb = square_bb(second);
    const Bitboard between =
        positive ? (ray & (second_bb - 1))
                 : (ray & ~(second_bb | (second_bb - 1)));
    pins.masks[pins.count] = between | second_bb;
    ++pins.count;
  }
  return pins;
}

Bitboard compute_checkers(Square king, Color us, Color them,
                          const position::Position& pos, Bitboard occupied) {
  Bitboard checkers = 0;
  checkers |= attack::pawn_attacks(us, king) &
              pos.pieces(them, PieceType::Pawn);
  checkers |= attack::knight_attacks(king) &
              pos.pieces(them, PieceType::Knight);
  checkers |= attack::king_attacks(king) &
              pos.pieces(them, PieceType::King);
  const Bitboard diagonal = pos.pieces(them, PieceType::Bishop) |
                            pos.pieces(them, PieceType::Queen);
  checkers |= attack::bishop_attacks(king, occupied) & diagonal;
  const Bitboard straight = pos.pieces(them, PieceType::Rook) |
                            pos.pieces(them, PieceType::Queen);
  checkers |= attack::rook_attacks(king, occupied) & straight;
  return checkers;
}

// Attack map for king moves. The king is removed from occupied_without_king so
// moving off a square can expose a slider attack on the destination.
Bitboard compute_enemy_attacks(const position::Position& pos, Color them,
                               Bitboard occupied_without_king) {
  Bitboard attacks = 0;
  const Bitboard pawns = pos.pieces(them, PieceType::Pawn);
  if (them == Color::White) {
    attacks |= ((pawns & ~kFileA) << 7) | ((pawns & ~kFileH) << 9);
  } else {
    attacks |= ((pawns & ~kFileA) >> 9) | ((pawns & ~kFileH) >> 7);
  }
  Bitboard knights = pos.pieces(them, PieceType::Knight);
  while (knights != 0) {
    attacks |= attack::knight_attacks(pop_lsb(knights));
  }
  const Square enemy_king = pos.king_square(them);
  if (enemy_king != Square::None) {
    attacks |= attack::king_attacks(enemy_king);
  }
  Bitboard diagonal = pos.pieces(them, PieceType::Bishop) |
                      pos.pieces(them, PieceType::Queen);
  while (diagonal != 0) {
    attacks |=
        attack::bishop_attacks(pop_lsb(diagonal), occupied_without_king);
  }
  Bitboard straight = pos.pieces(them, PieceType::Rook) |
                      pos.pieces(them, PieceType::Queen);
  while (straight != 0) {
    attacks |=
        attack::rook_attacks(pop_lsb(straight), occupied_without_king);
  }
  return attacks;
}

bool ep_leaves_king_safe(Square king, Color us, Color them, Square from,
                         Square to, Square captured, Bitboard occupied,
                         const position::Position& pos) noexcept {
  const Bitboard from_bb = square_bb(from);
  const Bitboard to_bb = square_bb(to);
  const Bitboard captured_bb = square_bb(captured);
  const Bitboard occupied_after = (occupied ^ from_bb ^ captured_bb) | to_bb;

  if ((attack::pawn_attacks(us, king) &
       (pos.pieces(them, PieceType::Pawn) & ~captured_bb)) != 0) {
    return false;
  }
  if ((attack::knight_attacks(king) &
       pos.pieces(them, PieceType::Knight)) != 0) {
    return false;
  }
  if ((attack::king_attacks(king) &
       pos.pieces(them, PieceType::King)) != 0) {
    return false;
  }
  const Bitboard diagonal = pos.pieces(them, PieceType::Bishop) |
                            pos.pieces(them, PieceType::Queen);
  if ((attack::bishop_attacks(king, occupied_after) & diagonal) != 0) {
    return false;
  }
  const Bitboard straight = pos.pieces(them, PieceType::Rook) |
                            pos.pieces(them, PieceType::Queen);
  return (attack::rook_attacks(king, occupied_after) & straight) == 0;
}

void generate_legal_pawn_moves(const position::Position& position, Color us,
                               Bitboard allowed_mask, const PinInfo& pins,
                               std::vector<Move>& moves) {
  const Color them = opposite(us);
  const Square king = position.king_square(us);
  const Bitboard occupied = position.occupancy();
  const Bitboard enemy = position.occupancy(them);
  const int rank_step = us == Color::White ? 1 : -1;
  const int start_rank = us == Color::White ? 1 : 6;
  const int promotion_rank = us == Color::White ? 7 : 0;
  const Square ep_square = position.ep_square();
  const Piece enemy_pawn = make_piece(them, PieceType::Pawn);

  Bitboard pawns = position.pieces(us, PieceType::Pawn);
  while (pawns != 0) {
    const Square from = pop_lsb(pawns);
    const Bitboard from_bb = square_bb(from);
    Bitboard allowed = allowed_mask;
    if ((pins.pinned & from_bb) != 0) {
      allowed &= pin_mask_of(pins, from);
    }
    const int file = file_of(from);
    const int rank = rank_of(from);
    const int next_rank = rank + rank_step;
    if (next_rank < 0 || next_rank >= 8) {
      continue;
    }

    const Square one = make_square(file, next_rank);
    if (position.is_empty(one)) {
      const Bitboard one_bb = square_bb(one);
      if ((allowed & one_bb) != 0) {
        if (next_rank == promotion_rank) {
          add_promotions(moves, from, one, MoveFlags::None);
        } else {
          moves.emplace_back(from, one);
        }
      }
      if (rank == start_rank) {
        const Square two = make_square(file, rank + 2 * rank_step);
        if (position.is_empty(two) && (allowed & square_bb(two)) != 0) {
          moves.emplace_back(from, two, PieceType::None,
                             MoveFlags::DoublePush);
        }
      }
    }

    Bitboard targets = attack::pawn_attacks(us, from);
    while (targets != 0) {
      const Square to = pop_lsb(targets);
      const Bitboard to_bb = square_bb(to);
      if ((enemy & to_bb) != 0) {
        if ((allowed & to_bb) == 0) {
          continue;
        }
        if (rank_of(to) == promotion_rank) {
          add_promotions(moves, from, to, MoveFlags::Capture);
        } else {
          moves.emplace_back(from, to, PieceType::None, MoveFlags::Capture);
        }
      } else if (to == ep_square && position.is_empty(to)) {
        const Square captured = make_square(file_of(to), rank);
        if (position.piece_on(captured) == enemy_pawn &&
            ep_leaves_king_safe(king, us, them, from, to, captured, occupied,
                                position)) {
          moves.emplace_back(from, to, PieceType::None,
                             MoveFlags::Capture | MoveFlags::EnPassant);
        }
      }
    }
  }
}

void generate_legal_piece_moves(const position::Position& position, Color us,
                                Bitboard allowed_mask, const PinInfo& pins,
                                std::vector<Move>& moves) {
  const Color them = opposite(us);
  const Bitboard own = position.occupancy(us);
  const Bitboard enemy = position.occupancy(them);
  const Bitboard occupied = own | enemy;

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
      Bitboard allowed = allowed_mask;
      const Bitboard from_bb = square_bb(from);
      if ((pins.pinned & from_bb) != 0) {
        allowed &= pin_mask_of(pins, from);
      }
      add_targets(moves, from, targets & ~own & allowed, enemy);
    }
  }
}

void generate_legal_king_moves(const position::Position& position, Color us,
                               Bitboard occupied, std::vector<Move>& moves) {
  const Square king = position.king_square(us);
  if (king == Square::None) {
    return;
  }
  const Color them = opposite(us);
  const Bitboard own = position.occupancy(us);
  const Bitboard enemy = position.occupancy(them);
  const Bitboard occupied_without_king = occupied ^ square_bb(king);
  const Bitboard danger =
      compute_enemy_attacks(position, them, occupied_without_king);
  Bitboard targets =
      attack::king_attacks(king) & ~own & ~danger;
  while (targets != 0) {
    const Square to = pop_lsb(targets);
    const MoveFlags flags =
        (enemy & square_bb(to)) != 0 ? MoveFlags::Capture : MoveFlags::None;
    moves.emplace_back(king, to, PieceType::None, flags);
  }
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
  const Color us = position.side_to_move();
  const Color them = opposite(us);
  const Square king = position.king_square(us);
  if (king == Square::None) {
    generate_pseudo_legal(position, moves);
    return;
  }

  moves.clear();
  if (moves.capacity() < 256) {
    moves.reserve(256);
  }

  const Bitboard own = position.occupancy(us);
  const Bitboard enemy = position.occupancy(them);
  const Bitboard occupied = own | enemy;
  const Bitboard checkers = compute_checkers(king, us, them, position, occupied);
  const bool in_check = checkers != 0;

  Bitboard allowed = ~Bitboard{0};
  if (in_check) {
    if (bitboard::more_than_one(checkers)) {
      allowed = 0;
    } else {
      allowed = checkers | squares_between(king, lsb(checkers));
    }
  }

  const PinInfo pins = compute_pins(king, them, position, own, occupied);
  // En passant stays outside allowed_mask: the pawn generator verifies its
  // resulting king safety directly because it can capture a checking pawn or
  // expose a discovered attack.
  generate_legal_pawn_moves(position, us, allowed, pins, moves);
  if (allowed != 0) {
    generate_legal_piece_moves(position, us, allowed, pins, moves);
  }
  generate_legal_king_moves(position, us, occupied, moves);
  if (!in_check) {
    generate_castling_moves(position, us, occupied, moves);
  }
}

std::vector<Move> generate_legal(const position::Position& position) {
  std::vector<Move> moves;
  generate_legal(position, moves);
  return moves;
}

}  // namespace trioxide::movegen
