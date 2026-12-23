#include "trioxide/movegen.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/types.hpp"

namespace trioxide::movegen {

using types::Bitboard;
using types::CastlingRight;
using types::Color;
using types::PieceType;
using types::Square;
using types::file_of;
using types::has_castling;
using types::make_square;
using types::opposite;
using types::rank_of;
using bitboard::kFileA;
using bitboard::kFileH;
using bitboard::kRank1;
using bitboard::lsb;
using bitboard::msb;
using bitboard::pop_lsb;
using bitboard::popcount;
using bitboard::square_bb;
using move::Move;
using move::MoveFlags;

namespace {

struct VectorMoveList {
  static constexpr bool kCountOnly = false;
  std::vector<Move>& moves;

  void emplace_back(Square from, Square to,
                    PieceType promotion = PieceType::None,
                    MoveFlags flags = MoveFlags::None) {
    moves.emplace_back(from, to, promotion, flags);
  }

  void add_promotions(Square from, Square to, MoveFlags flags) {
    moves.emplace_back(from, to, PieceType::Queen, flags);
    moves.emplace_back(from, to, PieceType::Rook, flags);
    moves.emplace_back(from, to, PieceType::Bishop, flags);
    moves.emplace_back(from, to, PieceType::Knight, flags);
  }

  void add_promotion_captures(Square from, Bitboard targets) {
    while (targets != 0) {
      add_promotions(from, pop_lsb(targets), MoveFlags::Capture);
    }
  }

  void add_targets(Square from, Bitboard targets, Bitboard enemy) {
    while (targets != 0) {
      const Square to = pop_lsb(targets);
      const MoveFlags flags =
          (enemy & square_bb(to)) != 0 ? MoveFlags::Capture : MoveFlags::None;
      moves.emplace_back(from, to, PieceType::None, flags);
    }
  }
};

struct CountingMoveList {
  static constexpr bool kCountOnly = true;
  std::size_t count = 0;

  void add_count(std::size_t amount) noexcept { count += amount; }

  void emplace_back(Square, Square, PieceType = PieceType::None,
                    MoveFlags = MoveFlags::None) noexcept {
    ++count;
  }

  void add_promotions(Square, Square, MoveFlags) noexcept {
    count += 4;
  }

  void add_promotion_captures(Square, Bitboard targets) noexcept {
    count += static_cast<std::size_t>(popcount(targets)) * 4;
  }

  void add_targets(Square, Bitboard targets, Bitboard) noexcept {
    count += static_cast<std::size_t>(popcount(targets));
  }
};

struct BufferMoveList {
  static constexpr bool kCountOnly = false;
  Move* out = nullptr;
  std::size_t capacity = 0;
  std::size_t count = 0;

  void emplace_back(Square from, Square to,
                    PieceType promotion = PieceType::None,
                    MoveFlags flags = MoveFlags::None) noexcept {
    if (count < capacity) {
      out[count] = Move(from, to, promotion, flags);
    }
    ++count;
  }

  void add_promotions(Square from, Square to, MoveFlags flags) noexcept {
    emplace_back(from, to, PieceType::Queen, flags);
    emplace_back(from, to, PieceType::Rook, flags);
    emplace_back(from, to, PieceType::Bishop, flags);
    emplace_back(from, to, PieceType::Knight, flags);
  }

  void add_promotion_captures(Square from, Bitboard targets) noexcept {
    while (targets != 0) {
      add_promotions(from, pop_lsb(targets), MoveFlags::Capture);
    }
  }

  void add_targets(Square from, Bitboard targets, Bitboard enemy) noexcept {
    while (targets != 0) {
      const Square to = pop_lsb(targets);
      const MoveFlags flags = (enemy & square_bb(to)) != 0
                                  ? MoveFlags::Capture
                                  : MoveFlags::None;
      emplace_back(from, to, PieceType::None, flags);
    }
  }
};

constexpr Bitboard kRank2 = kRank1 << 8;
constexpr Bitboard kRank7 = kRank1 << 48;

struct BoardState {
  Color us;
  Color them;
  Bitboard own;
  Bitboard enemy;
  Bitboard occupied;
  Square king;
  Bitboard own_pawns;
  Bitboard own_knights;
  Bitboard own_bishops;
  Bitboard own_rooks;
  Bitboard own_queens;
  Bitboard enemy_pawns;
  Bitboard enemy_knights;
  Bitboard enemy_diagonal;
  Bitboard enemy_straight;
  Bitboard enemy_king;
};

[[gnu::always_inline]] inline BoardState make_board_state(
    const position::Position& pos, Color us, Square king) {
  const Color them = opposite(us);
  BoardState state;
  state.us = us;
  state.them = them;
  state.own = pos.occupancy(us);
  state.enemy = pos.occupancy(them);
  state.occupied = state.own | state.enemy;
  state.king = king;
  state.own_pawns = pos.pieces(us, PieceType::Pawn);
  state.own_knights = pos.pieces(us, PieceType::Knight);
  state.own_bishops = pos.pieces(us, PieceType::Bishop);
  state.own_rooks = pos.pieces(us, PieceType::Rook);
  state.own_queens = pos.pieces(us, PieceType::Queen);
  state.enemy_pawns = pos.pieces(them, PieceType::Pawn);
  state.enemy_knights = pos.pieces(them, PieceType::Knight);
  const Bitboard enemy_queen = pos.pieces(them, PieceType::Queen);
  state.enemy_diagonal =
      pos.pieces(them, PieceType::Bishop) | enemy_queen;
  state.enemy_straight = pos.pieces(them, PieceType::Rook) | enemy_queen;
  state.enemy_king = pos.pieces(them, PieceType::King);
  return state;
}

struct EpInfo {
  Bitboard sources = 0;
  Square square = Square::None;
  Square captured = Square::None;
};

template <Color Us>
[[gnu::always_inline]] inline EpInfo make_ep_info(
    const position::Position& position, const BoardState& state) {
  EpInfo ep;
  ep.square = position.ep_square();
  if (ep.square == Square::None) {
    return ep;
  }
  if ((state.occupied & square_bb(ep.square)) != 0) {
    return ep;
  }
  constexpr int kRankStep = Us == Color::White ? 1 : -1;
  const int captured_rank = rank_of(ep.square) - kRankStep;
  if (captured_rank < 0 || captured_rank >= 8) {
    return ep;
  }
  const Square captured = make_square(file_of(ep.square), captured_rank);
  if ((square_bb(captured) & state.enemy_pawns) == 0) {
    return ep;
  }
  ep.captured = captured;
  ep.sources = state.own_pawns & attack::pawn_attacks(state.them, ep.square);
  return ep;
}

template <Color Us, typename MoveList>
void generate_pawn_moves(const position::Position& position,
                         const BoardState& state, MoveList& moves) {
  if (state.own_pawns == 0) {
    return;
  }
  constexpr bool kWhite = Us == Color::White;
  constexpr Bitboard kStartRank = kWhite ? kRank2 : kRank7;
  constexpr Bitboard kPromotionSource = kWhite ? kRank7 : kRank2;
  const EpInfo ep = make_ep_info<Us>(position, state);

  Bitboard pawns = state.own_pawns;
  while (pawns != 0) {
    const Square from = pop_lsb(pawns);
    const Bitboard from_bb = square_bb(from);
    const bool promotes = (from_bb & kPromotionSource) != 0;

    const Bitboard one = kWhite ? (from_bb << 8) : (from_bb >> 8);
    if (one != 0 && (one & state.occupied) == 0) {
      if (promotes) {
        moves.add_promotions(from, lsb(one), MoveFlags::None);
      } else {
        moves.emplace_back(from, lsb(one));
        if ((from_bb & kStartRank) != 0) {
          const Bitboard two = kWhite ? (from_bb << 16) : (from_bb >> 16);
          if ((two & state.occupied) == 0) {
            moves.emplace_back(from, lsb(two), PieceType::None,
                               MoveFlags::DoublePush);
          }
        }
      }
    }

    Bitboard targets;
    if constexpr (kWhite) {
      targets =
          (((from_bb & ~kFileA) << 7) | ((from_bb & ~kFileH) << 9)) &
          state.enemy;
    } else {
      targets =
          (((from_bb & ~kFileA) >> 9) | ((from_bb & ~kFileH) >> 7)) &
          state.enemy;
    }
    if (promotes) {
      moves.add_promotion_captures(from, targets);
    } else {
      moves.add_targets(from, targets, state.enemy);
    }

    if ((from_bb & ep.sources) != 0) {
      moves.emplace_back(from, ep.square, PieceType::None,
                         MoveFlags::Capture | MoveFlags::EnPassant);
    }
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
  Bitboard pinned;
  int count;
  Square squares[8];
  // Each mask holds the squares the pinned piece may still target: the pin
  // ray between king and attacker plus the attacker's own square.
  Bitboard masks[8];

  PinInfo() noexcept : pinned(0), count(0) {}
};

Bitboard pin_mask_of(const PinInfo& pins, Square square) noexcept {
  for (int i = 0; i < pins.count; ++i) {
    if (pins.squares[i] == square) {
      return pins.masks[i];
    }
  }
  return ~Bitboard{0};
}

struct KingSafety {
  Bitboard checkers = 0;
  PinInfo pins;
};

KingSafety compute_king_safety(const BoardState& state) {
  KingSafety safety;
  const Bitboard king_bb = square_bb(state.king);
  Bitboard pawn_attackers;
  if (state.us == Color::White) {
    pawn_attackers =
        (((king_bb & ~kFileA) << 7) | ((king_bb & ~kFileH) << 9)) &
        state.enemy_pawns;
  } else {
    pawn_attackers =
        (((king_bb & ~kFileA) >> 9) | ((king_bb & ~kFileH) >> 7)) &
        state.enemy_pawns;
  }
  safety.checkers |= pawn_attackers;
  safety.checkers |= attack::knight_attacks(state.king) & state.enemy_knights;
  safety.checkers |= attack::king_attacks(state.king) & state.enemy_king;

  if ((state.enemy_diagonal | state.enemy_straight) == 0) {
    return safety;
  }
  safety.checkers |=
      attack::bishop_attacks(state.king, state.occupied) & state.enemy_diagonal;
  safety.checkers |=
      attack::rook_attacks(state.king, state.occupied) & state.enemy_straight;

  Bitboard snipers =
      (attack::bishop_attacks(state.king, 0) & state.enemy_diagonal) |
      (attack::rook_attacks(state.king, 0) & state.enemy_straight);
  while (snipers != 0) {
    const Square sniper = pop_lsb(snipers);
    const Bitboard between = squares_between(state.king, sniper);
    const Bitboard blockers = between & state.occupied;
    if (!bitboard::is_single(blockers) || (blockers & state.own) == 0) {
      continue;
    }
    safety.pins.pinned |= blockers;
    safety.pins.squares[safety.pins.count] = lsb(blockers);
    safety.pins.masks[safety.pins.count] = between | square_bb(sniper);
    ++safety.pins.count;
  }
  return safety;
}

[[gnu::always_inline]] inline Bitboard enemy_leaper_attacks(
    const BoardState& state) noexcept {
  Bitboard attacks = 0;
  if (state.us == Color::White) {
    attacks |=
        ((state.enemy_pawns & ~kFileA) >> 9) |
        ((state.enemy_pawns & ~kFileH) >> 7);
  } else {
    attacks |= ((state.enemy_pawns & ~kFileA) << 7) |
               ((state.enemy_pawns & ~kFileH) << 9);
  }
  Bitboard knights = state.enemy_knights;
  while (knights != 0) {
    attacks |= attack::knight_attacks(pop_lsb(knights));
  }
  if (state.enemy_king != 0) {
    attacks |= attack::king_attacks(lsb(state.enemy_king));
  }
  return attacks;
}

[[gnu::always_inline]] inline Bitboard enemy_attacks(
    const BoardState& state, Bitboard occupied) noexcept {
  Bitboard attacks = enemy_leaper_attacks(state);
  Bitboard diagonal = state.enemy_diagonal;
  while (diagonal != 0) {
    attacks |= attack::bishop_attacks(pop_lsb(diagonal), occupied);
  }
  Bitboard straight = state.enemy_straight;
  while (straight != 0) {
    attacks |= attack::rook_attacks(pop_lsb(straight), occupied);
  }
  return attacks;
}

bool ep_leaves_king_safe(const BoardState& state, Square from, Square to,
                         Square captured) noexcept {
  const Bitboard from_bb = square_bb(from);
  const Bitboard to_bb = square_bb(to);
  const Bitboard captured_bb = square_bb(captured);
  const Bitboard occupied_after =
      (state.occupied ^ from_bb ^ captured_bb) | to_bb;

  if ((attack::pawn_attacks(state.us, state.king) &
       (state.enemy_pawns & ~captured_bb)) != 0) {
    return false;
  }
  if ((attack::knight_attacks(state.king) & state.enemy_knights) != 0) {
    return false;
  }
  if ((attack::king_attacks(state.king) & state.enemy_king) != 0) {
    return false;
  }
  if ((attack::bishop_attacks(state.king, occupied_after) &
       state.enemy_diagonal) != 0) {
    return false;
  }
  return (attack::rook_attacks(state.king, occupied_after) &
          state.enemy_straight) == 0;
}

template <Color Us, bool Restricted, bool HasEp, typename MoveList>
void generate_legal_pawn_moves_impl(const BoardState& state,
                                    Bitboard allowed_mask,
                                    const PinInfo& pins, const EpInfo& ep,
                                    MoveList& moves) {
  constexpr bool kWhite = Us == Color::White;
  constexpr Bitboard kStartRank = kWhite ? kRank2 : kRank7;
  constexpr Bitboard kPromotionSource = kWhite ? kRank7 : kRank2;

  Bitboard pawns = state.own_pawns;
  while (pawns != 0) {
    const Square from = pop_lsb(pawns);
    const Bitboard from_bb = square_bb(from);
    Bitboard allowed = allowed_mask;
    if constexpr (Restricted) {
      if ((pins.pinned & from_bb) != 0) {
        allowed &= pin_mask_of(pins, from);
      }
    }
    const bool promotes = (from_bb & kPromotionSource) != 0;

    const Bitboard one = kWhite ? (from_bb << 8) : (from_bb >> 8);
    if (one != 0 && (one & state.occupied) == 0) {
      if (!Restricted || (one & allowed) != 0) {
        if (promotes) {
          moves.add_promotions(from, lsb(one), MoveFlags::None);
        } else {
          moves.emplace_back(from, lsb(one));
        }
      }
      if ((from_bb & kStartRank) != 0) {
        const Bitboard two = kWhite ? (from_bb << 16) : (from_bb >> 16);
        if ((two & state.occupied) == 0 &&
            (!Restricted || (two & allowed) != 0)) {
          moves.emplace_back(from, lsb(two), PieceType::None,
                             MoveFlags::DoublePush);
        }
      }
    }

    Bitboard targets;
    if constexpr (kWhite) {
      targets =
          (((from_bb & ~kFileA) << 7) | ((from_bb & ~kFileH) << 9)) &
          state.enemy;
    } else {
      targets =
          (((from_bb & ~kFileA) >> 9) | ((from_bb & ~kFileH) >> 7)) &
          state.enemy;
    }
    if constexpr (Restricted) {
      targets &= allowed;
    }
    if (promotes) {
      moves.add_promotion_captures(from, targets);
    } else {
      moves.add_targets(from, targets, state.enemy);
    }

    if constexpr (HasEp) {
      if ((from_bb & ep.sources) != 0 &&
          ep_leaves_king_safe(state, from, ep.square, ep.captured)) {
        moves.emplace_back(from, ep.square, PieceType::None,
                           MoveFlags::Capture | MoveFlags::EnPassant);
      }
    }
  }
}

template <Color Us, bool Restricted, typename MoveList>
void count_pawn_moves(const BoardState& state, Bitboard allowed_mask,
                      const PinInfo& pins, const EpInfo& ep,
                      MoveList& moves) {
  constexpr bool kWhite = Us == Color::White;
  constexpr Bitboard kStartRank = kWhite ? kRank2 : kRank7;
  constexpr Bitboard kPromotionSource = kWhite ? kRank7 : kRank2;
  constexpr Bitboard kPromotionTarget = kWhite ? (kRank1 << 56) : kRank1;

  const Bitboard pawns = state.own_pawns;
  const Bitboard pinned_pawns =
      Restricted ? (pawns & pins.pinned) : Bitboard{0};
  const Bitboard free_pawns = pawns & ~pinned_pawns;

  Bitboard single;
  Bitboard doubles;
  Bitboard left_captures;
  Bitboard right_captures;
  if constexpr (kWhite) {
    single = (free_pawns << 8) & ~state.occupied;
    doubles = ((((free_pawns & kRank2) << 8) & ~state.occupied) << 8) &
              ~state.occupied;
    left_captures = ((free_pawns & ~kFileA) << 7) & state.enemy;
    right_captures = ((free_pawns & ~kFileH) << 9) & state.enemy;
  } else {
    single = (free_pawns >> 8) & ~state.occupied;
    doubles = ((((free_pawns & kRank7) >> 8) & ~state.occupied) >> 8) &
              ~state.occupied;
    left_captures = ((free_pawns & ~kFileA) >> 9) & state.enemy;
    right_captures = ((free_pawns & ~kFileH) >> 7) & state.enemy;
  }
  if constexpr (Restricted) {
    single &= allowed_mask;
    doubles &= allowed_mask;
    left_captures &= allowed_mask;
    right_captures &= allowed_mask;
  }

  std::size_t total = 0;
  const Bitboard promo_single = single & kPromotionTarget;
  total += static_cast<std::size_t>(popcount(single & ~kPromotionTarget));
  total += static_cast<std::size_t>(popcount(promo_single)) * 4;
  total += static_cast<std::size_t>(popcount(doubles));
  const Bitboard promo_left = left_captures & kPromotionTarget;
  const Bitboard promo_right = right_captures & kPromotionTarget;
  total += static_cast<std::size_t>(popcount(left_captures & ~kPromotionTarget));
  total += static_cast<std::size_t>(popcount(right_captures & ~kPromotionTarget));
  total += static_cast<std::size_t>(popcount(promo_left)) * 4;
  total += static_cast<std::size_t>(popcount(promo_right)) * 4;
  moves.add_count(total);

  Bitboard pinned = pinned_pawns;
  while (pinned != 0) {
    const Square from = pop_lsb(pinned);
    const Bitboard from_bb = square_bb(from);
    const Bitboard allowed = allowed_mask & pin_mask_of(pins, from);
    const bool promotes = (from_bb & kPromotionSource) != 0;
    std::size_t count = 0;

    const Bitboard one = kWhite ? (from_bb << 8) : (from_bb >> 8);
    if (one != 0 && (one & state.occupied) == 0) {
      if ((one & allowed) != 0) {
        count += promotes ? 4U : 1U;
      }
      if ((from_bb & kStartRank) != 0) {
        const Bitboard two = kWhite ? (from_bb << 16) : (from_bb >> 16);
        if ((two & state.occupied) == 0 && (two & allowed) != 0) {
          ++count;
        }
      }
    }

    Bitboard targets;
    if constexpr (kWhite) {
      targets = (((from_bb & ~kFileA) << 7) | ((from_bb & ~kFileH) << 9)) &
                state.enemy & allowed;
    } else {
      targets = (((from_bb & ~kFileA) >> 9) | ((from_bb & ~kFileH) >> 7)) &
                state.enemy & allowed;
    }
    count += static_cast<std::size_t>(popcount(targets)) * (promotes ? 4U : 1U);
    moves.add_count(count);
  }

  Bitboard ep_sources = ep.sources;
  while (ep_sources != 0) {
    const Square from = pop_lsb(ep_sources);
    if (ep_leaves_king_safe(state, from, ep.square, ep.captured)) {
      moves.add_count(1);
    }
  }
}

template <Color Us, bool Restricted, typename MoveList>
void generate_legal_pawn_moves(const position::Position& position,
                               const BoardState& state, Bitboard allowed_mask,
                               const PinInfo& pins, MoveList& moves) {
  if (state.own_pawns == 0) {
    return;
  }
  const EpInfo ep = make_ep_info<Us>(position, state);
  if constexpr (MoveList::kCountOnly) {
    count_pawn_moves<Us, Restricted>(state, allowed_mask, pins, ep, moves);
    return;
  }
  if (ep.sources != 0) {
    generate_legal_pawn_moves_impl<Us, Restricted, true>(
        state, allowed_mask, pins, ep, moves);
  } else {
    generate_legal_pawn_moves_impl<Us, Restricted, false>(
        state, allowed_mask, pins, ep, moves);
  }
}

template <bool Restricted, typename AttackFunction, typename MoveList>
void generate_piece_type_moves(const BoardState& state, Bitboard pieces,
                               Bitboard allowed_mask, const PinInfo& pins,
                               MoveList& moves, AttackFunction&& attacks) {
  while (pieces != 0) {
    const Square from = pop_lsb(pieces);
    const Bitboard from_bb = square_bb(from);
    const Bitboard targets = attacks(from, state.occupied) & ~state.own;
    if constexpr (Restricted) {
      Bitboard allowed = allowed_mask;
      if ((pins.pinned & from_bb) != 0) {
        allowed &= pin_mask_of(pins, from);
      }
      moves.add_targets(from, targets & allowed, state.enemy);
    } else {
      moves.add_targets(from, targets, state.enemy);
    }
  }
}

template <bool Restricted, typename MoveList>
void generate_legal_piece_moves(const BoardState& state, Bitboard allowed_mask,
                                const PinInfo& pins, MoveList& moves) {
  generate_piece_type_moves<Restricted>(
      state, state.own_knights, allowed_mask, pins, moves,
      [](Square square, Bitboard) { return attack::knight_attacks(square); });
  generate_piece_type_moves<Restricted>(
      state, state.own_bishops, allowed_mask, pins, moves,
      [](Square square, Bitboard occupied) {
        return attack::bishop_attacks(square, occupied);
      });
  generate_piece_type_moves<Restricted>(
      state, state.own_rooks, allowed_mask, pins, moves,
      [](Square square, Bitboard occupied) {
        return attack::rook_attacks(square, occupied);
      });
  generate_piece_type_moves<Restricted>(
      state, state.own_queens, allowed_mask, pins, moves,
      [](Square square, Bitboard occupied) {
        return attack::queen_attacks(square, occupied);
      });
}

template <typename MoveList>
void generate_legal_king_moves(const BoardState& state, MoveList& moves) {
  if (state.king == Square::None) {
    return;
  }
  Bitboard targets = attack::king_attacks(state.king) & ~state.own;
  if (targets == 0) {
    return;
  }
  const Bitboard occupied_without_king =
      state.occupied ^ square_bb(state.king);
  const Bitboard danger = enemy_attacks(state, occupied_without_king);
  targets &= ~danger;
  moves.add_targets(state.king, targets, state.enemy);
}

template <typename MoveList>
void generate_castling_moves(const BoardState& state, CastlingRight rights,
                             MoveList& moves) {
  const int back_rank = state.us == Color::White ? 0 : 7;
  const Square king_from = make_square(4, back_rank);
  const CastlingRight king_side =
      state.us == Color::White ? CastlingRight::WhiteKingSide
                               : CastlingRight::BlackKingSide;
  const CastlingRight queen_side =
      state.us == Color::White ? CastlingRight::WhiteQueenSide
                               : CastlingRight::BlackQueenSide;
  if (!has_castling(rights, king_side) &&
      !has_castling(rights, queen_side)) {
    return;
  }
  const Square rook_king = make_square(7, back_rank);
  const Square rook_queen = make_square(0, back_rank);
  const Square king_to_king = make_square(6, back_rank);
  const Square king_to_queen = make_square(2, back_rank);
  const Square king_through = make_square(5, back_rank);
  const Square queen_through = make_square(3, back_rank);
  const Square queen_extra = make_square(1, back_rank);

  const bool king_side_candidate =
      has_castling(rights, king_side) &&
      (state.own_rooks & square_bb(rook_king)) != 0 &&
      (state.occupied &
       (square_bb(king_through) | square_bb(king_to_king))) == 0;
  const bool queen_side_candidate =
      has_castling(rights, queen_side) &&
      (state.own_rooks & square_bb(rook_queen)) != 0 &&
      (state.occupied & (square_bb(queen_extra) | square_bb(king_to_queen) |
                         square_bb(queen_through))) == 0;
  if (!king_side_candidate && !queen_side_candidate) {
    return;
  }
  const Bitboard danger = enemy_attacks(state, state.occupied);
  if (king_side_candidate &&
      (danger & (square_bb(king_from) | square_bb(king_through) |
                 square_bb(king_to_king))) == 0) {
    moves.emplace_back(king_from, king_to_king, PieceType::None,
                       MoveFlags::Castle);
  }
  if (queen_side_candidate &&
      (danger & (square_bb(king_from) | square_bb(queen_through) |
                 square_bb(king_to_queen))) == 0) {
    moves.emplace_back(king_from, king_to_queen, PieceType::None,
                       MoveFlags::Castle);
  }
}

}  // namespace

namespace {

template <typename MoveList>
void generate_pseudo_legal_into(const position::Position& position,
                                MoveList& moves) {
  const Color us = position.side_to_move();
  const BoardState state = make_board_state(position, us,
                                            position.king_square(us));
  const PinInfo no_pins;
  constexpr Bitboard kAll = ~Bitboard{0};

  if (us == Color::White) {
    generate_pawn_moves<Color::White>(position, state, moves);
  } else {
    generate_pawn_moves<Color::Black>(position, state, moves);
  }

  generate_piece_type_moves<false>(
      state, state.own_knights, kAll, no_pins, moves,
      [](Square square, Bitboard) { return attack::knight_attacks(square); });
  generate_piece_type_moves<false>(
      state, state.own_bishops, kAll, no_pins, moves,
      [](Square square, Bitboard occupied) {
        return attack::bishop_attacks(square, occupied);
      });
  generate_piece_type_moves<false>(
      state, state.own_rooks, kAll, no_pins, moves,
      [](Square square, Bitboard occupied) {
        return attack::rook_attacks(square, occupied);
      });
  generate_piece_type_moves<false>(
      state, state.own_queens, kAll, no_pins, moves,
      [](Square square, Bitboard occupied) {
        return attack::queen_attacks(square, occupied);
      });

  if (state.king != Square::None) {
    moves.add_targets(state.king,
                      attack::king_attacks(state.king) & ~state.own,
                      state.enemy);
  }

  const int back_rank = state.us == Color::White ? 0 : 7;
  if (state.king == make_square(4, back_rank)) {
    const CastlingRight rights = position.castling_rights();
    if (rights != CastlingRight::None) {
      generate_castling_moves(state, rights, moves);
    }
  }
}

template <typename MoveList>
void generate_legal_into(const position::Position& position, MoveList& moves) {
  const Color us = position.side_to_move();
  const Square king = position.king_square(us);
  if (king == Square::None) {
    generate_pseudo_legal_into(position, moves);
    return;
  }

  const BoardState state = make_board_state(position, us, king);
  const KingSafety safety = compute_king_safety(state);
  const bool in_check = safety.checkers != 0;

  Bitboard allowed = ~Bitboard{0};
  if (in_check) {
    if (bitboard::more_than_one(safety.checkers)) {
      allowed = 0;
    } else {
      allowed = safety.checkers | squares_between(king, lsb(safety.checkers));
    }
  }

  if (allowed != 0) {
    const bool unrestricted =
        allowed == ~Bitboard{0} && safety.pins.count == 0;
    if (us == Color::White) {
      if (unrestricted) {
        generate_legal_pawn_moves<Color::White, false>(
            position, state, allowed, safety.pins, moves);
      } else {
        generate_legal_pawn_moves<Color::White, true>(
            position, state, allowed, safety.pins, moves);
      }
    } else {
      if (unrestricted) {
        generate_legal_pawn_moves<Color::Black, false>(
            position, state, allowed, safety.pins, moves);
      } else {
        generate_legal_pawn_moves<Color::Black, true>(
            position, state, allowed, safety.pins, moves);
      }
    }
    if (unrestricted) {
      generate_legal_piece_moves<false>(state, allowed, safety.pins, moves);
    } else {
      generate_legal_piece_moves<true>(state, allowed, safety.pins, moves);
    }
  }
  generate_legal_king_moves(state, moves);
  if (!in_check) {
    const int back_rank = us == Color::White ? 0 : 7;
    if (king == make_square(4, back_rank)) {
      const CastlingRight rights = position.castling_rights();
      if (rights != CastlingRight::None) {
        generate_castling_moves(state, rights, moves);
      }
    }
  }
}

}  // namespace

std::size_t generate_legal_into_buffer(const position::Position& position,
                                       move::Move* out,
                                       std::size_t capacity) noexcept {
  BufferMoveList list;
  list.out = out;
  list.capacity = capacity;
  generate_legal_into(position, list);
  return list.count;
}

void generate_pseudo_legal(const position::Position& position,
                           std::vector<Move>& moves) {
  moves.clear();
  if (moves.capacity() < 256) {
    moves.reserve(256);
  }
  VectorMoveList list{moves};
  generate_pseudo_legal_into(position, list);
}

void generate_legal(const position::Position& position,
                    std::vector<Move>& moves) {
  moves.clear();
  if (moves.capacity() < 256) {
    moves.reserve(256);
  }
  VectorMoveList list{moves};
  generate_legal_into(position, list);
}

std::vector<Move> generate_legal(const position::Position& position) {
  std::vector<Move> moves;
  generate_legal(position, moves);
  return moves;
}

std::size_t count_legal(const position::Position& position) {
  CountingMoveList list;
  generate_legal_into(position, list);
  return list.count;
}

}  // namespace trioxide::movegen
