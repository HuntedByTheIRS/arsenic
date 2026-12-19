#include "trioxide/evaluation.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>

#include "trioxide/bitboard.hpp"
#include "trioxide/types.hpp"

namespace trioxide::evaluation {

namespace {

using types::Bitboard;
using types::Color;
using types::PieceType;
using types::Score;
using types::Square;

constexpr int kStates = 64 * 64 * 64 * 2;

int state_index(int white_king, int black_king, int pawn, int side) noexcept {
  return (((white_king * 64) + black_king) * 64 + pawn) * 2 + side;
}

bool kings_adjacent(int a, int b) noexcept {
  return std::abs((a & 7) - (b & 7)) <= 1 &&
         std::abs((a >> 3) - (b >> 3)) <= 1;
}

bool pawn_attacks(int pawn, int square) noexcept {
  return (square >> 3) - (pawn >> 3) == 1 &&
         std::abs((square & 7) - (pawn & 7)) == 1;
}

bool legal_state(int white_king, int black_king, int pawn, int side) noexcept {
  if (white_king == black_king || white_king == pawn || black_king == pawn) {
    return false;
  }
  if (kings_adjacent(white_king, black_king)) {
    return false;
  }
  const int rank = pawn >> 3;
  if (rank < 1 || rank > 6) {
    return false;
  }
  if (side == 0 && pawn_attacks(pawn, black_king)) {
    return false;
  }
  return true;
}

struct KpkTable {
  std::array<std::uint8_t, kStates> win{};
  std::array<std::uint8_t, kStates> remaining{};

  KpkTable() {
    std::array<int, kStates> queue{};
    int head = 0;
    int tail = 0;
    const auto push_win = [&](int index) {
      if (win[index] == 0) {
        win[index] = 2;
        queue[static_cast<std::size_t>(tail++)] = index;
      }
    };
    for (int white_king = 0; white_king < 64; ++white_king) {
      for (int black_king = 0; black_king < 64; ++black_king) {
        for (int pawn = 0; pawn < 64; ++pawn) {
          for (int side = 0; side < 2; ++side) {
            if (!legal_state(white_king, black_king, pawn, side)) {
              continue;
            }
            const int index =
                state_index(white_king, black_king, pawn, side);
            if (side == 0) {
              const int pawn_rank = pawn >> 3;
              if (pawn_rank == 6) {
                const int target = pawn + 8;
                if (target != white_king && target != black_king) {
                  const bool black_cannot_capture =
                      !kings_adjacent(black_king, target) ||
                      kings_adjacent(white_king, target);
                  if (black_cannot_capture) {
                    win[index] = 2;
                    queue[static_cast<std::size_t>(tail++)] = index;
                  }
                }
              }
              continue;
            }
            int legal_moves = 0;
            bool draw_exit = false;
            for (int df = -1; df <= 1; ++df) {
              for (int dr = -1; dr <= 1; dr += 1) {
                if (df == 0 && dr == 0) {
                  continue;
                }
                const int file = (black_king & 7) + df;
                const int rank = (black_king >> 3) + dr;
                if (file < 0 || file > 7 || rank < 0 || rank > 7) {
                  continue;
                }
                const int target = rank * 8 + file;
                if (target == white_king) {
                  continue;
                }
                if (target == pawn) {
                  if (kings_adjacent(white_king, target)) {
                    continue;
                  }
                  ++legal_moves;
                  draw_exit = true;
                  continue;
                }
                if (kings_adjacent(white_king, target) ||
                    pawn_attacks(pawn, target)) {
                  continue;
                }
                ++legal_moves;
              }
            }
            if (legal_moves == 0) {
              if (pawn_attacks(pawn, black_king)) {
                win[index] = 2;
                queue[static_cast<std::size_t>(tail++)] = index;
              } else {
                win[index] = 1;
              }
              continue;
            }
            if (draw_exit) {
              win[index] = 1;
              continue;
            }
            remaining[index] = static_cast<std::uint8_t>(legal_moves);
          }
        }
      }
    }

    const auto relax = [&](int index) {
      if (win[index] != 0) {
        return;
      }
      if ((index & 1) == 0) {
        push_win(index);
        return;
      }
      if (remaining[index] > 0) {
        --remaining[index];
        if (remaining[index] == 0) {
          push_win(index);
        }
      }
    };

    while (head < tail) {
      const int index = queue[static_cast<std::size_t>(head++)];
      const int side = index & 1;
      int rest = index >> 1;
      const int pawn = rest & 63;
      rest >>= 6;
      const int black_king = rest & 63;
      const int white_king = rest >> 6;
      if (side == 1) {
        for (int df = -1; df <= 1; ++df) {
          for (int dr = -1; dr <= 1; ++dr) {
            if (df == 0 && dr == 0) {
              continue;
            }
            const int file = (white_king & 7) + df;
            const int rank = (white_king >> 3) + dr;
            if (file < 0 || file > 7 || rank < 0 || rank > 7) {
              continue;
            }
            const int previous_king = rank * 8 + file;
            if (!legal_state(previous_king, black_king, pawn, 0)) {
              continue;
            }
            relax(state_index(previous_king, black_king, pawn, 0));
          }
        }
        if ((pawn >> 3) >= 2) {
          const int previous_pawn = pawn - 8;
          if (previous_pawn != white_king && previous_pawn != black_king &&
              legal_state(white_king, black_king, previous_pawn, 0)) {
            relax(state_index(white_king, black_king, previous_pawn, 0));
          }
        }
        if ((pawn >> 3) == 3) {
          const int intermediate = pawn - 8;
          const int double_pawn = pawn - 16;
          if (intermediate != white_king && intermediate != black_king &&
              double_pawn != white_king && double_pawn != black_king &&
              legal_state(white_king, black_king, double_pawn, 0)) {
            relax(state_index(white_king, black_king, double_pawn, 0));
          }
        }
      } else {
        for (int df = -1; df <= 1; ++df) {
          for (int dr = -1; dr <= 1; ++dr) {
            if (df == 0 && dr == 0) {
              continue;
            }
            const int file = (black_king & 7) + df;
            const int rank = (black_king >> 3) + dr;
            if (file < 0 || file > 7 || rank < 0 || rank > 7) {
              continue;
            }
            const int previous_king = rank * 8 + file;
            if (!legal_state(white_king, previous_king, pawn, 1)) {
              continue;
            }
            relax(state_index(white_king, previous_king, pawn, 1));
          }
        }
      }
    }
  }

  bool is_win(int white_king, int black_king, int pawn,
              int side) const noexcept {
    return win[static_cast<std::size_t>(
                   state_index(white_king, black_king, pawn, side))] == 2;
  }
};

const KpkTable& kpk_table() noexcept {
  static const KpkTable table;
  return table;
}

int mirror_square(int square) noexcept { return square ^ 56; }

int square_distance(int a, int b) noexcept {
  const int file_distance = std::abs((a & 7) - (b & 7));
  const int rank_distance = std::abs((a >> 3) - (b >> 3));
  return file_distance > rank_distance ? file_distance : rank_distance;
}

}  // namespace

bool probe_kpk(const position::Position& position, Score& score) noexcept {
  if (bitboard::popcount(position.occupancy()) != 3) {
    return false;
  }
  const Bitboard white_pawns = position.pieces(Color::White, PieceType::Pawn);
  const Bitboard black_pawns = position.pieces(Color::Black, PieceType::Pawn);
  if (bitboard::popcount(white_pawns) + bitboard::popcount(black_pawns) != 1) {
    return false;
  }
  Color strong_color = Color::White;
  int white_king = static_cast<int>(position.king_square(Color::White));
  int black_king = static_cast<int>(position.king_square(Color::Black));
  int pawn = 0;
  if (white_pawns != 0) {
    pawn = static_cast<int>(bitboard::lsb(white_pawns));
  } else {
    strong_color = Color::Black;
    pawn = mirror_square(static_cast<int>(bitboard::lsb(black_pawns)));
    const int mirrored_white_king = mirror_square(black_king);
    const int mirrored_black_king = mirror_square(white_king);
    white_king = mirrored_white_king;
    black_king = mirrored_black_king;
  }
  const int pawn_rank = pawn >> 3;
  if (pawn_rank < 1 || pawn_rank > 6) {
    return false;
  }
  const bool strong_to_move = position.side_to_move() == strong_color;
  const int side = strong_to_move ? 0 : 1;
  const bool win =
      kpk_table().is_win(white_king, black_king, pawn, side);
  Score value = 0;
  if (win) {
    value = 900 + 12 * pawn_rank +
            6 * (7 - square_distance(white_king, pawn));
  }
  score = strong_to_move ? value : -value;
  return true;
}

}  // namespace trioxide::evaluation
