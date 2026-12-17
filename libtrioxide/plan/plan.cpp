#include "trioxide/plan.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/movegen.hpp"

namespace trioxide::plan {

namespace {

using types::Bitboard;
using types::Color;
using types::PieceType;
using types::Square;

struct Walk {
  std::array<int, 64> distance{};
  std::array<int, 64> parent{};

  Walk() {
    distance.fill(-1);
    parent.fill(-1);
  }
};

bool on_board(int file, int rank) noexcept {
  return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

int relative_rank(Color color, int rank) noexcept {
  return color == Color::White ? rank : 7 - rank;
}

Bitboard between(Square from, Square to) noexcept {
  Bitboard squares = 0;
  const int from_file = types::file_of(from);
  const int from_rank = types::rank_of(from);
  const int to_file = types::file_of(to);
  const int to_rank = types::rank_of(to);

  int file_step = 0;
  int rank_step = 0;
  if (from_file == to_file) {
    rank_step = to_rank > from_rank ? 1 : -1;
  } else if (from_rank == to_rank) {
    file_step = to_file > from_file ? 1 : -1;
  } else if (std::abs(to_file - from_file) == std::abs(to_rank - from_rank)) {
    file_step = to_file > from_file ? 1 : -1;
    rank_step = to_rank > from_rank ? 1 : -1;
  } else {
    return 0;
  }

  int file = from_file + file_step;
  int rank = from_rank + rank_step;
  while (file != to_file || rank != to_rank) {
    squares |= bitboard::square_bb(types::make_square(file, rank));
    file += file_step;
    rank += rank_step;
  }
  return squares;
}

Walk walk_from(const position::Position& position, Color color, PieceType type,
               Square from) noexcept {
  Walk walk;
  if (from == Square::None) {
    return walk;
  }

  const Color enemy = types::opposite(color);
  const Bitboard occupied = position.occupancy();
  const Bitboard own = position.occupancy(color);
  const Bitboard enemy_pieces = position.occupancy(enemy);
  const Bitboard occupied_without_from = occupied & ~bitboard::square_bb(from);

  std::array<Square, 64> queue{};
  int head = 0;
  int tail = 0;
  queue[tail++] = from;
  walk.distance[static_cast<unsigned>(from)] = 0;

  while (head < tail) {
    const Square square = queue[head++];
    const int distance = walk.distance[static_cast<unsigned>(square)];
    Bitboard targets = 0;

    if (type == PieceType::Pawn) {
      const int rank = types::rank_of(square);
      const int file = types::file_of(square);
      const int step = color == Color::White ? 1 : -1;
      const int start_rank = color == Color::White ? 1 : 6;
      const int next_rank = rank + step;
      if (on_board(file, next_rank)) {
        const Square one = types::make_square(file, next_rank);
        if (bitboard::test(~occupied, one)) {
          targets |= bitboard::square_bb(one);
          const int two_rank = rank + 2 * step;
          if (rank == start_rank && on_board(file, two_rank)) {
            const Square two = types::make_square(file, two_rank);
            if (bitboard::test(~occupied, two)) {
              targets |= bitboard::square_bb(two);
            }
          }
        }
        for (const int file_step : {-1, 1}) {
          if (on_board(file + file_step, next_rank)) {
            const Square capture = types::make_square(file + file_step, next_rank);
            if (bitboard::test(enemy_pieces, capture)) {
              targets |= bitboard::square_bb(capture);
            }
          }
        }
      }
    } else {
      targets = attack::attacks_from(type, color, square, occupied_without_from);
    }

    targets &= ~own;
    while (targets != 0) {
      const Square next = bitboard::pop_lsb(targets);
      const auto index = static_cast<unsigned>(next);
      if (walk.distance[index] < 0) {
        walk.distance[index] = distance + 1;
        walk.parent[index] = static_cast<int>(square);
        queue[tail++] = next;
      }
    }
  }
  return walk;
}

Bitboard route_from(const Walk& walk, Square from, Square target) noexcept {
  Bitboard route = 0;
  int current = static_cast<int>(target);
  const int start = static_cast<int>(from);
  int guard = 0;
  while (current >= 0 && current != start && guard < 64) {
    route |= bitboard::square_bb(static_cast<Square>(current));
    current = walk.parent[static_cast<unsigned>(current)];
    ++guard;
  }
  return route;
}

struct Candidate {
  Square target = Square::None;
  int distance = 0;
  int value = 0;
  Bitboard route = 0;
  Bitboard blockers = 0;
};

void consider(Candidate& best, const position::Position& position, Color color,
              Square from, Square target, int distance, int value,
              const Walk& walk) noexcept {
  if (distance <= 0 || best.value >= value) {
    return;
  }
  best.target = target;
  best.distance = distance;
  best.value = value;
  best.route = route_from(walk, from, target);
  best.blockers = between(from, target) & position.occupancy();
  if (bitboard::test(position.occupancy(types::opposite(color)), target)) {
    best.blockers |= bitboard::square_bb(target);
  }
}

}  // namespace

std::string_view name(GoalKind kind) noexcept {
  switch (kind) {
    case GoalKind::Outpost:
      return "outpost";
    case GoalKind::OpenFile:
      return "open-file";
    case GoalKind::PassedPawn:
      return "passed-pawn";
    case GoalKind::KingAttack:
      return "king-attack";
  }
  return "unknown";
}

std::vector<PlanOption> options(const position::Position& position, Color color,
                                std::size_t limit) {
  std::vector<PlanOption> result;
  const Color enemy = types::opposite(color);
  const Bitboard occupied = position.occupancy();
  const Bitboard own_pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns = position.pieces(enemy, PieceType::Pawn);

  // Knight and bishop outposts: squares in the opponent half that enemy pawns
  // cannot chase away.
  Bitboard outpost_squares = 0;
  for (int rank = 0; rank < 8; ++rank) {
    if (relative_rank(color, rank) < 3 || relative_rank(color, rank) > 5) {
      continue;
    }
    for (int file = 1; file <= 6; ++file) {
      const Square square = types::make_square(file, rank);
      if (bitboard::test(occupied, square)) {
        continue;
      }
      if ((attack::pawn_attacks(color, square) & enemy_pawns) != 0) {
        continue;
      }
      outpost_squares |= bitboard::square_bb(square);
    }
  }

  for (const PieceType type : {PieceType::Knight, PieceType::Bishop}) {
    Bitboard pieces = position.pieces(color, type);
    while (pieces != 0) {
      const Square from = bitboard::pop_lsb(pieces);
      const Walk walk = walk_from(position, color, type, from);
      Candidate best;
      Bitboard targets = outpost_squares;
      while (targets != 0) {
        const Square target = bitboard::pop_lsb(targets);
        const int distance = walk.distance[static_cast<unsigned>(target)];
        if (distance < 1 || distance > 3) {
          continue;
        }
        const int file = types::file_of(target);
        int value = (type == PieceType::Knight ? 120 : 85) +
                    18 * relative_rank(color, types::rank_of(target));
        if (file >= 2 && file <= 5) {
          value += 24;
        }
        if ((attack::pawn_attacks(enemy, target) & own_pawns) != 0) {
          value += 20;
        }
        value -= 18 * distance;
        consider(best, position, color, from, target, distance, value, walk);
      }
      if (best.value > 0) {
        result.push_back(PlanOption{
            GoalKind::Outpost, color, type, from, best.target, best.distance,
            best.value, best.route, best.blockers});
      }
    }
  }

  // Rooks want open or semi-open files, preferably with a route toward the
  // opponent camp.
  Bitboard rooks = position.pieces(color, PieceType::Rook);
  while (rooks != 0) {
    const Square from = bitboard::pop_lsb(rooks);
    const Walk walk = walk_from(position, color, PieceType::Rook, from);
    Candidate best;
    for (int file = 0; file < 8; ++file) {
      if ((own_pawns & bitboard::file_bb(file)) != 0) {
        continue;
      }
      const bool open = (enemy_pawns & bitboard::file_bb(file)) == 0;
      for (int rank = 0; rank < 8; ++rank) {
        const int rel = relative_rank(color, rank);
        if (rel < 2 || rel > 6) {
          continue;
        }
        const Square target = types::make_square(file, rank);
        if (bitboard::test(occupied, target)) {
          continue;
        }
        const int distance = walk.distance[static_cast<unsigned>(target)];
        if (distance < 1 || distance > 3) {
          continue;
        }
        int value = (open ? 95 : 55) + 20;
        if (file >= 2 && file <= 5) {
          value += 10;
        }
        if (rel >= 5) {
          value += 18;
        }
        value -= 14 * distance;
        consider(best, position, color, from, target, distance, value, walk);
      }
    }
    if (best.value > 0) {
      result.push_back(PlanOption{
          GoalKind::OpenFile, color, PieceType::Rook, from, best.target,
          best.distance, best.value, best.route, best.blockers});
    }
  }

  // Passed pawns are plans to promote. The target is the promotion square and
  // blockers on the file become future subgoals.
  Bitboard pawns = own_pawns;
  while (pawns != 0) {
    const Square from = bitboard::pop_lsb(pawns);
    const int file = types::file_of(from);
    const int rank = types::rank_of(from);
    bool passed = true;
    Bitboard other = enemy_pawns;
    while (other != 0) {
      const Square enemy_pawn = bitboard::pop_lsb(other);
      const int enemy_file = types::file_of(enemy_pawn);
      const int enemy_rank = types::rank_of(enemy_pawn);
      if (std::abs(enemy_file - file) > 1) {
        continue;
      }
      if (relative_rank(color, enemy_rank) > relative_rank(color, rank)) {
        passed = false;
        break;
      }
    }
    if (!passed) {
      continue;
    }
    const Square promotion = types::make_square(file, color == Color::White ? 7 : 0);
    if (bitboard::test(position.occupancy(color), promotion)) {
      continue;
    }
    const Walk walk = walk_from(position, color, PieceType::Pawn, from);
    const int distance = walk.distance[static_cast<unsigned>(promotion)];
    if (distance < 1 || distance > 6) {
      continue;
    }
    int value = 70 + 16 * relative_rank(color, rank) - 7 * distance;
    Candidate best{promotion, distance, value, route_from(walk, from, promotion),
                   between(from, promotion) & occupied};
    if (bitboard::test(position.occupancy(enemy), promotion)) {
      best.blockers |= bitboard::square_bb(promotion);
    }
    result.push_back(PlanOption{GoalKind::PassedPawn, color, PieceType::Pawn,
                                from, best.target, best.distance, best.value,
                                best.route, best.blockers});
  }

  // King attack: bring a heavy piece or minor piece into the ring around the
  // opposing king.
  const Square enemy_king = position.king_square(enemy);
  if (enemy_king != Square::None) {
    Bitboard ring = attack::king_attacks(enemy_king) & ~occupied;
    for (const PieceType type : {PieceType::Queen, PieceType::Rook,
                                 PieceType::Bishop, PieceType::Knight}) {
      Bitboard pieces = position.pieces(color, type);
      while (pieces != 0) {
        const Square from = bitboard::pop_lsb(pieces);
        const Walk walk = walk_from(position, color, type, from);
        Candidate best;
        Bitboard targets = ring;
        while (targets != 0) {
          const Square target = bitboard::pop_lsb(targets);
          const int distance = walk.distance[static_cast<unsigned>(target)];
          if (distance < 1 || distance > 3) {
            continue;
          }
          int value = 70 + 15 - 16 * distance;
          if (type == PieceType::Queen) {
            value += 45;
          } else if (type == PieceType::Rook) {
            value += 28;
          }
          if ((attack::attacks_from(type, color, target, occupied) &
               bitboard::square_bb(enemy_king)) != 0) {
            value += 35;
          }
          consider(best, position, color, from, target, distance, value, walk);
        }
        if (best.value > 0) {
          result.push_back(PlanOption{
              GoalKind::KingAttack, color, type, from, best.target,
              best.distance, best.value, best.route, best.blockers});
        }
      }
    }
  }

  std::sort(result.begin(), result.end(),
            [](const PlanOption& a, const PlanOption& b) {
              if (a.value != b.value) {
                return a.value > b.value;
              }
              if (a.kind != b.kind) {
                return static_cast<std::uint8_t>(a.kind) <
                       static_cast<std::uint8_t>(b.kind);
              }
              if (a.piece_square != b.piece_square) {
                return static_cast<unsigned>(a.piece_square) <
                       static_cast<unsigned>(b.piece_square);
              }
              return static_cast<unsigned>(a.target) <
                     static_cast<unsigned>(b.target);
            });
  if (limit != 0 && result.size() > limit) {
    result.resize(limit);
  }
  return result;
}

std::vector<PlanOption> options(const position::Position& position,
                                std::size_t limit) {
  return options(position, position.side_to_move(), limit);
}

int remaining_distance(const position::Position& position,
                       const PlanOption& option) noexcept {
  Bitboard pieces = position.pieces(option.color, option.piece);
  if (pieces == 0 || option.target == Square::None) {
    return -1;
  }
  if ((pieces & bitboard::square_bb(option.target)) != 0) {
    return 0;
  }
  int best = -1;
  while (pieces != 0) {
    const Square from = bitboard::pop_lsb(pieces);
    const Walk walk = walk_from(position, option.color, option.piece, from);
    const int distance = walk.distance[static_cast<unsigned>(option.target)];
    if (distance >= 0 && (best < 0 || distance < best)) {
      best = distance;
    }
  }
  return best;
}

std::vector<PlanMove> advancing_moves(const position::Position& position,
                                      const PlanOption& option) {
  std::vector<PlanMove> result;
  if (option.target == Square::None || option.piece == PieceType::None) {
    return result;
  }
  const int before = remaining_distance(position, option);
  if (before <= 0) {
    return result;
  }
  std::vector<move::Move> legal;
  movegen::generate_legal(position, legal);
  for (const move::Move& move : legal) {
    position::Position next = position;
    next.apply_move_no_key(move);
    const int after = remaining_distance(next, option);
    const int gain = after >= 0 ? before - after : 0;
    const bool clears =
        bitboard::test(option.blockers, move.to()) ||
        bitboard::test(option.blockers, move.from());
    if (gain > 0 || clears) {
      result.push_back(PlanMove{move, gain, clears});
    }
  }
  std::sort(result.begin(), result.end(),
            [](const PlanMove& a, const PlanMove& b) {
              if (a.progress_gain != b.progress_gain) {
                return a.progress_gain > b.progress_gain;
              }
              if (a.clears_blocker != b.clears_blocker) {
                return a.clears_blocker;
              }
              return a.move.raw() < b.move.raw();
            });
  return result;
}

}  // namespace trioxide::plan
