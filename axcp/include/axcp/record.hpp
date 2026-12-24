#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <string>

namespace axcp {

inline constexpr std::size_t kBoardSquares = 64;
inline constexpr std::uint32_t kMaxPieces = 32;
inline constexpr std::size_t kPieceSymbols = 12;
inline constexpr std::array<std::uint8_t, 6> kPieceCaps = {8, 10, 10,
                                                            10, 9, 1};

using Board = std::array<std::uint8_t, kBoardSquares>;

// A canonical evaluation key. Board codes are 0 for empty and 1..12 for
// P N B R Q K p n b r q k. Score and result are side-to-move relative with
// side to move white. Castling uses bits K=1, Q=2, k=4, q=8. ep_file is -1 or
// a file 0..7 with a candidate capture.
struct Record {
  Board board{};
  bool has_score = true;
  std::int32_t score = 0;
  std::uint16_t result_basis = 5000;
  std::uint8_t castling = 0;
  std::int8_t ep_file = -1;
  // Optional schema 3 original-FEN metadata.
  bool has_original_fen = false;
  bool original_black_to_move = false;
  std::uint8_t original_castling = 0;
  std::uint8_t original_ep = 0;  // 0 none, otherwise square index + 1
  std::uint32_t halfmove_clock = 0;
  std::uint32_t fullmove_number = 1;
};

inline std::uint8_t popcount8(std::uint8_t value) {
  return static_cast<std::uint8_t>(
      std::popcount(static_cast<unsigned>(value)));
}

inline std::uint32_t popcount64(std::uint64_t value) {
  return static_cast<std::uint32_t>(std::popcount(value));
}

std::uint8_t feasible_castling_mask(const Board& board);
std::uint8_t ep_candidate_mask(const Board& board);
std::int64_t material_balance(
    const Board& board, const std::array<std::uint16_t, 6>& material);
std::uint8_t score_bucket(std::int32_t score);
std::uint8_t compress_castling_symbol(std::uint8_t actual,
                                      std::uint8_t feasible);
std::uint8_t expand_castling_symbol(std::uint8_t symbol,
                                    std::uint8_t feasible);
bool validate_record(const Record& record, std::string& error);

inline std::uint8_t piece_symbol_of(std::uint8_t board_code) {
  return static_cast<std::uint8_t>(board_code - 1);
}

inline std::uint8_t board_code_of(std::uint8_t piece_symbol) {
  return static_cast<std::uint8_t>(piece_symbol + 1);
}

}  // namespace axcp
