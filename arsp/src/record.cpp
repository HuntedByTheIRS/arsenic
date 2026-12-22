#include "arsp/record.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

namespace arsp {

namespace {

constexpr std::uint8_t kWhitePawn = 1;
constexpr std::uint8_t kWhiteKing = 6;
constexpr std::uint8_t kWhiteRook = 4;
constexpr std::uint8_t kBlackPawn = 7;
constexpr std::uint8_t kBlackRook = 10;
constexpr std::uint8_t kBlackKing = 12;

constexpr int kSquareA1 = 0;
constexpr int kSquareE1 = 4;
constexpr int kSquareH1 = 7;
constexpr int kSquareA8 = 56;
constexpr int kSquareE8 = 60;
constexpr int kSquareH8 = 63;

}  // namespace

std::uint8_t feasible_castling_mask(const Board& board) {
  std::uint8_t mask = 0;
  if (board[kSquareE1] == kWhiteKing && board[kSquareH1] == kWhiteRook) {
    mask |= 1;
  }
  if (board[kSquareE1] == kWhiteKing && board[kSquareA1] == kWhiteRook) {
    mask |= 2;
  }
  if (board[kSquareE8] == kBlackKing && board[kSquareH8] == kBlackRook) {
    mask |= 4;
  }
  if (board[kSquareE8] == kBlackKing && board[kSquareA8] == kBlackRook) {
    mask |= 8;
  }
  return mask;
}

std::uint8_t ep_candidate_mask(const Board& board) {
  std::uint8_t mask = 0;
  for (int file = 0; file < 8; ++file) {
    if (board[4 * 8 + file] != kBlackPawn) {
      continue;
    }
    if (board[5 * 8 + file] != 0) {
      continue;
    }
    const bool left = file > 0 && board[4 * 8 + file - 1] == kWhitePawn;
    const bool right = file < 7 && board[4 * 8 + file + 1] == kWhitePawn;
    if (left || right) {
      mask |= static_cast<std::uint8_t>(1u << file);
    }
  }
  return mask;
}

std::int64_t material_balance(
    const Board& board, const std::array<std::uint16_t, 6>& material) {
  std::int64_t total = 0;
  for (const std::uint8_t code : board) {
    if (code == 0) {
      continue;
    }
    const std::uint8_t symbol = piece_symbol_of(code);
    const std::uint8_t type = static_cast<std::uint8_t>(symbol % 6);
    const std::int64_t value = material[type];
    if (symbol < 6) {
      total += value;
    } else {
      total -= value;
    }
  }
  return total;
}

std::uint8_t score_bucket(std::int32_t score) {
  const std::int64_t extended = score;
  std::int64_t quotient = 0;
  if (extended >= 0) {
    quotient = extended / 128;
  } else {
    quotient = -((-extended + 127) / 128);
  }
  quotient = std::clamp<std::int64_t>(quotient, -8, 7);
  return static_cast<std::uint8_t>(quotient + 8);
}

std::uint8_t compress_castling_symbol(std::uint8_t actual,
                                      std::uint8_t feasible) {
  std::uint8_t symbol = 0;
  int index = 0;
  for (int bit = 0; bit < 4; ++bit) {
    if ((feasible & (1u << bit)) == 0) {
      continue;
    }
    if ((actual & (1u << bit)) != 0) {
      symbol |= static_cast<std::uint8_t>(1u << index);
    }
    ++index;
  }
  return symbol;
}

std::uint8_t expand_castling_symbol(std::uint8_t symbol,
                                    std::uint8_t feasible) {
  std::uint8_t actual = 0;
  int index = 0;
  for (int bit = 0; bit < 4; ++bit) {
    if ((feasible & (1u << bit)) == 0) {
      continue;
    }
    if ((symbol & (1u << index)) != 0) {
      actual |= static_cast<std::uint8_t>(1u << bit);
    }
    ++index;
  }
  return actual;
}

bool validate_record(const Record& record, std::string& error) {
  std::array<std::uint32_t, 12> counts{};
  std::uint32_t total = 0;
  for (std::size_t square = 0; square < record.board.size(); ++square) {
    const std::uint8_t code = record.board[square];
    if (code == 0) {
      continue;
    }
    if (code > 12) {
      error = "board code out of range at square " + std::to_string(square);
      return false;
    }
    const std::uint8_t symbol = piece_symbol_of(code);
    ++counts[symbol];
    ++total;
  }
  if (total > kMaxPieces) {
    error = "position has more than 32 pieces";
    return false;
  }
  for (std::size_t type = 0; type < kPieceCaps.size(); ++type) {
    if (counts[type] > kPieceCaps[type] ||
        counts[type + 6] > kPieceCaps[type]) {
      error = "piece count exceeds schema limit for type " +
              std::to_string(type);
      return false;
    }
  }
  const std::uint8_t feasible = feasible_castling_mask(record.board);
  if ((record.castling & static_cast<std::uint8_t>(~feasible)) != 0) {
    error = "castling rights are not feasible for the board";
    return false;
  }
  if (record.ep_file >= 0) {
    if (record.ep_file >= 8) {
      error = "en passant file out of range";
      return false;
    }
    const std::uint8_t mask = ep_candidate_mask(record.board);
    if ((mask & (1u << record.ep_file)) == 0) {
      error = "en passant file has no candidate capturer";
      return false;
    }
  } else if (record.ep_file < -1) {
    error = "en passant file below -1";
    return false;
  }
  if (record.result_basis > 10000) {
    error = "result basis points above 10000";
    return false;
  }
  if (record.has_original_fen) {
    if (record.original_castling > 15) {
      error = "original castling rights out of range";
      return false;
    }
    if (record.original_ep > 64) {
      error = "original en passant square out of range";
      return false;
    }
    if (record.fullmove_number == 0) {
      error = "original fullmove number is zero";
      return false;
    }
  }
  return true;
}

}  // namespace arsp
