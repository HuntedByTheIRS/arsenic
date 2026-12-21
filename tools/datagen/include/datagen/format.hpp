#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace datagen {

// One labeled training position. The score is white-relative centipawns from
// the search that selected the move.
struct Sample {
  std::string fen;
  trioxide::types::Score score = 0;
};

// Deduplication key is the first four FEN fields (placement, side, castling,
// en passant). Halfmove and fullmove counters differ across repeats of the
// same position and are not part of the key.
struct AggregateEntry {
  std::string fen;
  double result_sum = 0.0;
  std::uint64_t result_count = 0;
  std::int64_t score_sum = 0;
  std::uint64_t score_count = 0;
};

using OutcomeMap = std::map<std::string, AggregateEntry>;

// Returns the first four whitespace-separated FEN fields joined by single
// spaces. Returns an empty string when the FEN has fewer than four fields.
std::string fen_key(std::string_view fen);

// Quiet positions are those where the side to move is not in check and the
// best move is neither a capture nor a promotion.
bool is_quiet_position(const trioxide::position::Position& position,
                       const trioxide::move::Move& best_move) noexcept;

// Adds one observation of a position, merging by fen_key(). When two full FENs
// share a key, the lexicographically smaller FEN becomes the stored FEN so the
// result does not depend on worker completion order.
void merge_sample(OutcomeMap& outcomes, std::string_view fen,
                  trioxide::types::Score score, double result);

// Parses one text line: FEN | score | result or FEN | result. Score is empty
// for the two-column form. Returns false on malformed input.
bool parse_text_line(std::string_view line, std::string& fen,
                     std::optional<trioxide::types::Score>& score,
                     double& result);

// Parses a full text file, skipping blank lines and lines starting with '#'.
bool parse_text(std::string_view text, OutcomeMap& outcomes,
                std::string& error);

std::string format_text_line(const AggregateEntry& entry);
std::string format_text(const OutcomeMap& outcomes);

// Binary format: magic "ARSD", uint16 version 1, uint16 reserved, uint32
// record count, then records of uint16 FEN length, FEN bytes, int32 score,
// uint16 result in basis points (0 to 10000). All fields are little-endian.
std::vector<std::uint8_t> encode_binary(const OutcomeMap& outcomes);
bool decode_binary(std::span<const std::uint8_t> bytes, OutcomeMap& outcomes,
                   std::string& error);

bool read_outcomes_file(const std::string& path, bool binary,
                        OutcomeMap& outcomes, std::string& error);
bool write_outcomes_file(const std::string& path, bool binary,
                         const OutcomeMap& outcomes, std::string& error);

}  // namespace datagen
