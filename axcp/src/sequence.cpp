#include "axcp/sequence.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "axcp/arithmetic.hpp"
#include "axcp/binary.hpp"
#include "axcp/coding.hpp"
#include "axcp/format.hpp"
#include "axcp/model.hpp"
#include "axcp/record.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace axcp {

namespace {

using trioxide::move::Move;
using trioxide::position::Position;
using trioxide::types::Square;

bool always_allowed(std::uint32_t) { return true; }

constexpr std::uint32_t kAdaptiveModeLimit = 8192;

std::uint32_t adaptive_total(const std::uint32_t* counts,
                             std::uint32_t alphabet) {
  std::uint32_t total = 0;
  for (std::uint32_t index = 0; index < alphabet; ++index) {
    total += counts[index];
  }
  return total;
}

void adaptive_rescale(std::uint32_t* counts, std::uint32_t alphabet) {
  for (std::uint32_t index = 0; index < alphabet; ++index) {
    counts[index] = std::max<std::uint32_t>(1, counts[index] / 2);
  }
}

void adaptive_update(std::uint32_t* counts, std::uint32_t alphabet,
                     std::uint32_t symbol) {
  ++counts[symbol];
  if (adaptive_total(counts, alphabet) > kAdaptiveModeLimit) {
    adaptive_rescale(counts, alphabet);
  }
}

void encode_adaptive_symbol(ArithmeticEncoder& encoder, std::uint32_t* counts,
                            std::uint32_t alphabet, std::uint32_t symbol) {
  const std::uint32_t total = adaptive_total(counts, alphabet);
  std::uint32_t cumulative = 0;
  for (std::uint32_t index = 0; index < symbol; ++index) {
    cumulative += counts[index];
  }
  encoder.encode(cumulative, cumulative + counts[symbol], total);
  adaptive_update(counts, alphabet, symbol);
}

std::uint32_t decode_adaptive_symbol(ArithmeticDecoder& decoder,
                                     std::uint32_t* counts,
                                     std::uint32_t alphabet) {
  const std::uint32_t total = adaptive_total(counts, alphabet);
  const std::uint32_t target = decoder.decode_target(total);
  std::uint32_t cumulative = 0;
  for (std::uint32_t index = 0; index < alphabet; ++index) {
    const std::uint32_t next = cumulative + counts[index];
    if (target < next) {
      decoder.consume(cumulative, next, total);
      adaptive_update(counts, alphabet, index);
      return index;
    }
    cumulative = next;
  }
  return 0;
}

std::uint8_t swap_color_code(std::uint8_t code) {
  if (code == 0) {
    return 0;
  }
  return code <= 6 ? static_cast<std::uint8_t>(code + 6)
                   : static_cast<std::uint8_t>(code - 6);
}

std::uint64_t occupancy_of(const Board& board) {
  std::uint64_t occupancy = 0;
  for (std::size_t square = 0; square < board.size(); ++square) {
    if (board[square] != 0) {
      occupancy |= std::uint64_t{1} << square;
    }
  }
  return occupancy;
}

std::uint64_t zigzag_value(std::int64_t residual) {
  if (residual >= 0) {
    return static_cast<std::uint64_t>(residual) * 2u;
  }
  return static_cast<std::uint64_t>(-(residual * 2) - 1);
}

std::int64_t unzigzag_value(std::uint64_t value) {
  if ((value & 1u) == 0) {
    return static_cast<std::int64_t>(value >> 1);
  }
  return -static_cast<std::int64_t>((value + 1u) >> 1);
}

bool positions_have_kings(const Board& board) {
  int white_kings = 0;
  int black_kings = 0;
  for (const std::uint8_t code : board) {
    if (code == 6) {
      ++white_kings;
    } else if (code == 12) {
      ++black_kings;
    }
  }
  return white_kings == 1 && black_kings == 1;
}

bool build_position(const Record& record, Position& position) {
  if (!positions_have_kings(record.board)) {
    return false;
  }
  position = Position{};
  for (std::size_t square = 0; square < record.board.size(); ++square) {
    const std::uint8_t code = record.board[square];
    if (code != 0) {
      position.put_piece(static_cast<Square>(square),
                         static_cast<trioxide::types::Piece>(code));
    }
  }
  position.set_side_to_move(trioxide::types::Color::White);
  position.set_castling_rights(
      static_cast<trioxide::types::CastlingRight>(record.castling));
  if (record.ep_file >= 0) {
    position.set_ep_square(trioxide::types::make_square(record.ep_file, 5));
  } else {
    position.set_ep_square(Square::None);
  }
  position.set_halfmove_clock(0);
  position.set_fullmove_number(1);
  return true;
}

void generate_sorted_moves(const Position& position, std::vector<Move>& moves) {
  moves.clear();
  trioxide::movegen::generate_legal(position, moves);
  std::sort(moves.begin(), moves.end(),
            [](const Move& a, const Move& b) { return a.raw() < b.raw(); });
}

bool canonical_after_move(const Record& from, const Move& move, Record& out) {
  Position position;
  if (!build_position(from, position)) {
    return false;
  }
  const bool double_push =
      from.board[static_cast<std::size_t>(move.from())] == 1 &&
      std::abs(trioxide::types::rank_of(move.to()) -
               trioxide::types::rank_of(move.from())) == 2;
  position.apply_move_no_key(move);
  out = Record{};
  for (std::size_t square = 0; square < out.board.size(); ++square) {
    const std::uint8_t code = static_cast<std::uint8_t>(
        position.piece_on(static_cast<Square>(square ^ 56u)));
    out.board[square] = swap_color_code(code);
  }
  std::uint8_t castling =
      static_cast<std::uint8_t>(position.castling_rights());
  castling = static_cast<std::uint8_t>(((castling & 0x3u) << 2) |
                                       ((castling & 0xCu) >> 2));
  out.castling =
      static_cast<std::uint8_t>(castling & feasible_castling_mask(out.board));
  out.ep_file = -1;
  if (double_push) {
    const int file = static_cast<int>(move.to()) & 7;
    const std::uint8_t mask = ep_candidate_mask(out.board);
    if ((mask & static_cast<std::uint8_t>(1u << file)) != 0) {
      out.ep_file = static_cast<std::int8_t>(file);
    }
  }
  out.has_score = false;
  out.result_basis = 5000;
  return true;
}

bool same_position_state(const Record& a, const Record& b) {
  return a.board == b.board && a.castling == b.castling &&
         a.ep_file == b.ep_file;
}

void transform_board(const Board& in, Board& out) {
  for (std::size_t square = 0; square < in.size(); ++square) {
    out[square] = swap_color_code(in[square ^ 56u]);
  }
}

struct LinkStep {
  Move move;
  std::uint16_t index = 0;
  std::uint16_t count = 0;
};

struct Transition {
  std::uint8_t mode = 0;
  std::vector<LinkStep> steps;
};

bool search_link(const Record& current, const Record& target, int remaining,
                 bool relaxed, std::vector<LinkStep>& path) {
  Board aligned{};
  if ((remaining & 1) != 0) {
    transform_board(target.board, aligned);
  } else {
    aligned = target.board;
  }
  std::uint64_t diff = 0;
  for (std::size_t square = 0; square < current.board.size(); ++square) {
    if (current.board[square] != aligned[square]) {
      diff |= std::uint64_t{1} << square;
    }
  }
  const std::uint32_t diff_count = popcount64(diff);
  if (diff_count == 0 ||
      diff_count > static_cast<std::uint32_t>(2 * remaining + 2)) {
    return false;
  }
  Position position;
  if (!build_position(current, position)) {
    return false;
  }
  std::vector<Move> moves;
  generate_sorted_moves(position, moves);
  // Defensive cap: legal move lists are far below this for chess positions.
  if (moves.empty() || moves.size() > std::numeric_limits<std::uint16_t>::max()) {
    return false;
  }
  for (std::size_t index = 0; index < moves.size(); ++index) {
    const Move move = moves[index];
    const std::size_t from = static_cast<std::size_t>(move.from());
    const std::size_t to = static_cast<std::size_t>(move.to());
    if (((diff >> from) & 1u) == 0) {
      continue;
    }
    if (!(relaxed && remaining > 1) && ((diff >> to) & 1u) == 0) {
      continue;
    }
    Record next;
    if (!canonical_after_move(current, move, next)) {
      continue;
    }
    if (remaining == 1) {
      if (same_position_state(next, target)) {
        path.push_back(LinkStep{
            move, static_cast<std::uint16_t>(index),
            static_cast<std::uint16_t>(moves.size())});
        return true;
      }
    } else {
      path.push_back(LinkStep{
          move, static_cast<std::uint16_t>(index),
          static_cast<std::uint16_t>(moves.size())});
      if (search_link(next, target, remaining - 1, relaxed, path)) {
        return true;
      }
      path.pop_back();
    }
  }
  return false;
}

Transition find_transition(const Record& previous, const Record& target) {
  Transition best;
  for (std::uint32_t gap = 1; gap <= kSequenceMaxLink; ++gap) {
    for (int attempt = 0; attempt < 2; ++attempt) {
      best.steps.clear();
      if (search_link(previous, target, static_cast<int>(gap), attempt != 0,
                      best.steps)) {
        best.mode = static_cast<std::uint8_t>(gap);
        return best;
      }
    }
  }
  best.steps.clear();
  best.mode = 0;
  return best;
}

class SequenceEncoder {
 public:
  explicit SequenceEncoder(const Model& model) : model_(model) {
    for (std::uint32_t row = 0; row < kSequenceModeRows; ++row) {
      const std::uint16_t* frequencies = model_.mode_row(row);
      for (std::uint32_t symbol = 0; symbol < kSequenceModeSymbols; ++symbol) {
        mode_counts_[row][symbol] =
            std::max<std::uint32_t>(1, frequencies[symbol] / 256u);
      }
    }
  }

  void encode(const Record& record) { encode_record(record); }

  std::vector<std::uint8_t> finish() { return encoder_.finish(); }

 private:
  void encode_uniform(std::uint32_t symbol, std::uint32_t alphabet) {
    if (alphabet <= 1) {
      return;
    }
    encoder_.encode(symbol, symbol + 1, alphabet);
  }

  void encode_anchor_position(const Record& record) {
    const std::uint64_t occupancy = occupancy_of(record.board);
    const std::uint32_t pieces = popcount64(occupancy);
    encode_symbol(encoder_, model_.n_row(), kNModelSymbols, pieces,
                  always_allowed);
    std::uint32_t remaining = pieces;
    for (std::uint32_t square = 0; square < 64 && remaining > 0; ++square) {
      const std::uint32_t squares_left = 64u - square;
      if (remaining == squares_left) {
        break;
      }
      const bool left =
          square % 8u != 0 && ((occupancy >> (square - 1u)) & 1u) != 0;
      const bool down =
          square >= 8u && ((occupancy >> (square - 8u)) & 1u) != 0;
      const std::uint32_t bit = static_cast<std::uint32_t>(
          (occupancy >> square) & 1u);
      encode_symbol(encoder_,
                    model_.occ_context_row(square, remaining, left, down),
                    kSequenceOccSymbols, bit, always_allowed);
      remaining -= bit;
    }
    std::array<std::uint32_t, kPieceSymbols> used{};
    for (std::uint32_t square = 0; square < 64; ++square) {
      if (((occupancy >> square) & 1u) == 0) {
        continue;
      }
      const std::uint8_t symbol = piece_symbol_of(record.board[square]);
      encode_symbol(encoder_, model_.piece_row(square, pieces),
                    kPieceModelSymbols, symbol, [&](std::uint32_t candidate) {
                      return used[candidate] <
                             kPieceCaps[candidate % kPieceCaps.size()];
                    });
      ++used[symbol];
    }
    const std::uint8_t feasible = feasible_castling_mask(record.board);
    if (feasible != 0) {
      const std::uint32_t bits = popcount8(feasible);
      const std::uint32_t allowed_count = 1u << bits;
      const std::uint8_t symbol =
          compress_castling_symbol(record.castling, feasible);
      encode_symbol(encoder_, model_.castling_row(feasible), kCastlingSymbols,
                    symbol, [allowed_count](std::uint32_t candidate) {
                      return candidate < allowed_count;
                    });
    }
    const std::uint8_t ep_mask = ep_candidate_mask(record.board);
    if (ep_mask != 0) {
      const std::uint8_t symbol =
          record.ep_file < 0 ? 0
                             : static_cast<std::uint8_t>(record.ep_file + 1);
      encode_symbol(encoder_, model_.ep_row(ep_mask), kEpSymbols, symbol,
                    [ep_mask](std::uint32_t candidate) {
                      return candidate == 0 ||
                             (candidate >= 1 && candidate <= 8 &&
                              (ep_mask & (1u << (candidate - 1))) != 0);
                    });
    }
  }

  static std::uint32_t score_row_index(std::uint8_t mode,
                                       const Record& previous) {
    if (mode == 0 || !previous.has_score) {
      return 0;
    }
    const std::uint64_t magnitude =
        static_cast<std::uint64_t>(
            std::int64_t{previous.score} < 0
                ? -std::int64_t{previous.score}
                : std::int64_t{previous.score});
    const std::uint32_t bucket =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(magnitude / 256u, 7));
    return 1u + (static_cast<std::uint32_t>(mode) - 1u) * 8u + bucket;
  }

  void encode_score(std::uint8_t mode, const Record& previous,
                    const Record& record) {
    const std::uint32_t row_index = score_row_index(mode, previous);
    const std::uint16_t* row = model_.score_row(row_index);
    if (!record.has_score) {
      encode_symbol(encoder_, row, kSequenceScoreSymbols, kMissingScoreSymbol,
                    always_allowed);
      return;
    }
    std::int64_t prediction = 0;
    if (mode == 0 || !previous.has_score) {
      prediction = material_balance(record.board, model_.material);
    } else {
      prediction = (mode & 1u) != 0 ? -std::int64_t{previous.score}
                                    : std::int64_t{previous.score};
    }
    const std::int64_t residual =
        static_cast<std::int64_t>(record.score) - prediction;
    const std::uint64_t value = zigzag_value(residual);
    const std::uint32_t bit_length =
        value == 0 ? 0u : static_cast<std::uint32_t>(std::bit_width(value));
    encode_symbol(encoder_, row, kSequenceScoreSymbols, bit_length,
                  always_allowed);
    if (bit_length > 1) {
      const std::uint64_t low =
          value & ((std::uint64_t{1} << (bit_length - 1u)) - 1u);
      encoder_.encode_bits(low, static_cast<int>(bit_length - 1u));
    }
  }

  void encode_full_result(const Record& record) {
    const std::uint32_t pieces =
        popcount64(occupancy_of(record.board));
    const std::uint32_t buckets =
        result_buckets_for_schema(model_.schema_id);
    const std::uint8_t bucket =
        record.has_score ? score_bucket(record.score)
                         : static_cast<std::uint8_t>(kResultBuckets);
    const std::uint32_t context = pieces * buckets + bucket;
    std::uint32_t symbol = 3;
    if (record.result_basis == 0) {
      symbol = 0;
    } else if (record.result_basis == 5000) {
      symbol = 1;
    } else if (record.result_basis == 10000) {
      symbol = 2;
    }
    encode_symbol(encoder_, model_.result_row(context), kResultSymbols,
                  symbol, always_allowed);
    if (symbol == 3) {
      encoder_.encode_bits(record.result_basis, 16);
    }
  }

  void encode_result(std::uint8_t mode, const Record& previous,
                     const Record& record) {
    if (mode == 0) {
      encode_full_result(record);
      return;
    }
    const std::uint16_t predicted =
        (mode & 1u) != 0
            ? static_cast<std::uint16_t>(10000u - previous.result_basis)
            : previous.result_basis;
    const std::uint32_t symbol =
        record.result_basis == predicted ? 0u : 1u;
    encode_symbol(encoder_, model_.result_flag_row(mode),
                  kSequenceResultFlagSymbols, symbol, always_allowed);
    if (symbol != 0) {
      encode_full_result(record);
    }
  }

  void encode_record(const Record& record) {
    std::uint8_t mode = 0;
    Transition transition;
    if (has_previous_) {
      transition = find_transition(previous_, record);
      mode = transition.mode;
      encode_adaptive_symbol(encoder_, mode_counts_[previous_mode_].data(),
                             kSequenceModeSymbols, mode);
    }
    if (mode == 0) {
      encode_anchor_position(record);
    } else {
      for (const LinkStep& step : transition.steps) {
        encode_uniform(step.index, step.count);
      }
    }
    encode_score(mode, previous_, record);
    encode_result(mode, previous_, record);
    previous_ = record;
    previous_mode_ = mode;
    has_previous_ = true;
  }

  const Model& model_;
  ArithmeticEncoder encoder_;
  bool has_previous_ = false;
  Record previous_{};
  std::uint8_t previous_mode_ = 0;
  std::array<std::array<std::uint32_t, kSequenceModeSymbols>,
             kSequenceModeRows>
      mode_counts_{};
};

class SequenceDecoder {
 public:
  SequenceDecoder(std::span<const std::uint8_t> payload, const Model& model)
      : decoder_(payload), model_(model) {
    for (std::uint32_t row = 0; row < kSequenceModeRows; ++row) {
      const std::uint16_t* frequencies = model_.mode_row(row);
      for (std::uint32_t symbol = 0; symbol < kSequenceModeSymbols; ++symbol) {
        mode_counts_[row][symbol] =
            std::max<std::uint32_t>(1, frequencies[symbol] / 256u);
      }
    }
  }

  bool decode(std::size_t count, std::vector<Record>& records,
              std::string& error) {
    records.assign(count, Record{});
    for (std::size_t index = 0; index < count; ++index) {
      if (!decode_record(index, records[index], error)) {
        return false;
      }
    }
    for (std::size_t index = 0; index < count; ++index) {
      std::string record_error;
      if (!validate_record(records[index], record_error)) {
        error = "decoded record " + std::to_string(index) + ": " + record_error;
        return false;
      }
    }
    return true;
  }

 private:
  std::uint32_t decode_uniform(std::uint32_t alphabet) {
    if (alphabet <= 1) {
      return 0;
    }
    const std::uint32_t symbol = decoder_.decode_target(alphabet);
    decoder_.consume(symbol, symbol + 1, alphabet);
    return symbol;
  }

  bool decode_anchor_position(Record& record, std::string& error) {
    const std::uint32_t pieces = decode_symbol(
        decoder_, model_.n_row(), kNModelSymbols, always_allowed);
    if (pieces > kMaxPieces) {
      error = "decoded piece count is too large";
      return false;
    }
    std::uint64_t occupancy = 0;
    std::uint32_t remaining = pieces;
    for (std::uint32_t square = 0; square < 64 && remaining > 0; ++square) {
      const std::uint32_t squares_left = 64u - square;
      if (remaining > squares_left) {
        error = "decoded occupancy exceeds board size";
        return false;
      }
      if (remaining == squares_left) {
        occupancy |= (~std::uint64_t{0}) << square;
        remaining = 0;
        break;
      }
      const bool left =
          square % 8u != 0 && ((occupancy >> (square - 1u)) & 1u) != 0;
      const bool down =
          square >= 8u && ((occupancy >> (square - 8u)) & 1u) != 0;
      const std::uint32_t bit = decode_symbol(
          decoder_, model_.occ_context_row(square, remaining, left, down),
          kSequenceOccSymbols, always_allowed);
      if (bit > 1) {
        error = "decoded occupancy bit is out of range";
        return false;
      }
      if (bit != 0) {
        occupancy |= std::uint64_t{1} << square;
        --remaining;
      }
    }
    if (remaining != 0 || popcount64(occupancy) != pieces) {
      error = "decoded occupancy does not match the piece count";
      return false;
    }
    record.board.fill(0);
    std::array<std::uint32_t, kPieceSymbols> used{};
    for (std::uint32_t square = 0; square < 64; ++square) {
      if (((occupancy >> square) & 1u) == 0) {
        continue;
      }
      const std::uint32_t symbol = decode_symbol(
          decoder_, model_.piece_row(square, pieces), kPieceModelSymbols,
          [&](std::uint32_t candidate) {
            return used[candidate] <
                   kPieceCaps[candidate % kPieceCaps.size()];
          });
      ++used[symbol];
      record.board[square] = board_code_of(static_cast<std::uint8_t>(symbol));
    }
    record.castling = 0;
    const std::uint8_t feasible = feasible_castling_mask(record.board);
    if (feasible != 0) {
      const std::uint32_t bits = popcount8(feasible);
      const std::uint32_t allowed_count = 1u << bits;
      const std::uint32_t symbol = decode_symbol(
          decoder_, model_.castling_row(feasible), kCastlingSymbols,
          [allowed_count](std::uint32_t candidate) {
            return candidate < allowed_count;
          });
      record.castling = expand_castling_symbol(
          static_cast<std::uint8_t>(symbol), feasible);
    }
    record.ep_file = -1;
    const std::uint8_t ep_mask = ep_candidate_mask(record.board);
    if (ep_mask != 0) {
      const std::uint32_t symbol = decode_symbol(
          decoder_, model_.ep_row(ep_mask), kEpSymbols,
          [ep_mask](std::uint32_t candidate) {
            return candidate == 0 ||
                   (candidate >= 1 && candidate <= 8 &&
                    (ep_mask & (1u << (candidate - 1))) != 0);
          });
      if (symbol != 0) {
        record.ep_file = static_cast<std::int8_t>(symbol - 1);
      }
    }
    return true;
  }

  static std::uint32_t score_row_index(std::uint8_t mode,
                                       const Record& previous) {
    if (mode == 0 || !previous.has_score) {
      return 0;
    }
    const std::uint64_t magnitude =
        static_cast<std::uint64_t>(
            std::int64_t{previous.score} < 0
                ? -std::int64_t{previous.score}
                : std::int64_t{previous.score});
    const std::uint32_t bucket =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(magnitude / 256u, 7));
    return 1u + (static_cast<std::uint32_t>(mode) - 1u) * 8u + bucket;
  }

  bool decode_score(std::uint8_t mode, const Record& previous, Record& record,
                    std::string& error) {
    const std::uint32_t row_index = score_row_index(mode, previous);
    const std::uint32_t symbol = decode_symbol(
        decoder_, model_.score_row(row_index), kSequenceScoreSymbols,
        always_allowed);
    if (symbol == kMissingScoreSymbol) {
      record.has_score = false;
      record.score = 0;
      return true;
    }
    if (symbol > 33) {
      error = "decoded score bit length is out of range";
      return false;
    }
    std::uint64_t value = 0;
    if (symbol > 0) {
      const std::uint64_t low = decoder_.decode_bits(static_cast<int>(symbol - 1));
      value = (std::uint64_t{1} << (symbol - 1)) | low;
    }
    const std::int64_t residual = unzigzag_value(value);
    std::int64_t prediction = 0;
    if (mode == 0 || !previous.has_score) {
      prediction = material_balance(record.board, model_.material);
    } else {
      prediction = (mode & 1u) != 0 ? -std::int64_t{previous.score}
                                    : std::int64_t{previous.score};
    }
    const std::int64_t score = residual + prediction;
    if (score < std::numeric_limits<std::int32_t>::min() ||
        score > std::numeric_limits<std::int32_t>::max()) {
      error = "decoded score is outside int32";
      return false;
    }
    record.has_score = true;
    record.score = static_cast<std::int32_t>(score);
    return true;
  }

  bool decode_full_result(const Record& record, Record& output,
                          std::string& error) {
    const std::uint32_t pieces = popcount64(occupancy_of(record.board));
    const std::uint32_t buckets =
        result_buckets_for_schema(model_.schema_id);
    const std::uint8_t bucket =
        output.has_score ? score_bucket(output.score)
                         : static_cast<std::uint8_t>(kResultBuckets);
    const std::uint32_t context = pieces * buckets + bucket;
    const std::uint32_t symbol = decode_symbol(
        decoder_, model_.result_row(context), kResultSymbols, always_allowed);
    if (symbol == 0) {
      output.result_basis = 0;
    } else if (symbol == 1) {
      output.result_basis = 5000;
    } else if (symbol == 2) {
      output.result_basis = 10000;
    } else {
      const std::uint64_t basis = decoder_.decode_bits(16);
      if (basis == 0 || basis == 5000 || basis == 10000 || basis > 10000) {
        error = "decoded probability result is out of range";
        return false;
      }
      output.result_basis = static_cast<std::uint16_t>(basis);
    }
    return true;
  }

  bool decode_result(std::uint8_t mode, const Record& previous, Record& record,
                     std::string& error) {
    if (mode == 0) {
      return decode_full_result(record, record, error);
    }
    const std::uint32_t symbol = decode_symbol(
        decoder_, model_.result_flag_row(mode), kSequenceResultFlagSymbols,
        always_allowed);
    if (symbol == 0) {
      record.result_basis =
          (mode & 1u) != 0
              ? static_cast<std::uint16_t>(10000u - previous.result_basis)
              : previous.result_basis;
      return true;
    }
    return decode_full_result(record, record, error);
  }

  bool decode_record(std::size_t, Record& record, std::string& error) {
    std::uint8_t mode = 0;
    if (has_previous_) {
      const std::uint32_t symbol = decode_adaptive_symbol(
          decoder_, mode_counts_[previous_mode_].data(),
          kSequenceModeSymbols);
      if (symbol > kSequenceMaxLink) {
        error = "decoded sequence mode is out of range";
        return false;
      }
      mode = static_cast<std::uint8_t>(symbol);
    }
    if (mode == 0) {
      if (!decode_anchor_position(record, error)) {
        return false;
      }
    } else {
      Record walk = previous_;
      for (std::uint8_t step = 0; step < mode; ++step) {
        Position position;
        if (!build_position(walk, position)) {
          error = "decoded link cannot build a position";
          return false;
        }
        std::vector<Move> moves;
        generate_sorted_moves(position, moves);
        if (moves.empty() ||
            moves.size() > std::numeric_limits<std::uint16_t>::max()) {
          error = "decoded link has no legal moves";
          return false;
        }
        const std::uint32_t choice =
            decode_uniform(static_cast<std::uint32_t>(moves.size()));
        if (choice >= moves.size()) {
          error = "decoded move index is out of range";
          return false;
        }
        Record next;
        if (!canonical_after_move(walk, moves[choice], next)) {
          error = "decoded link move is invalid";
          return false;
        }
        walk = next;
      }
      record = walk;
      record.has_score = false;
      record.score = 0;
      record.result_basis = 5000;
    }
    if (!decode_score(mode, previous_, record, error)) {
      return false;
    }
    if (!decode_result(mode, previous_, record, error)) {
      return false;
    }
    previous_ = record;
    previous_mode_ = mode;
    has_previous_ = true;
    return true;
  }

  ArithmeticDecoder decoder_;
  const Model& model_;
  bool has_previous_ = false;
  Record previous_{};
  std::uint8_t previous_mode_ = 0;
  std::array<std::array<std::uint32_t, kSequenceModeSymbols>,
             kSequenceModeRows>
      mode_counts_{};
};

}  // namespace

std::uint8_t find_sequence_mode(const Record& prev, const Record& target) {
  return find_transition(prev, target).mode;
}

bool encode_sequence_frame(std::span<const Record> records, const Model& model,
                           EncodedFrame& output, std::string& error) {
  if (records.empty()) {
    error = "frame must contain at least one record";
    return false;
  }
  if (!is_supported_schema(model.schema_id) ||
      model.schema_id != kSchemaIdV4) {
    error = "sequence codec requires schema 4";
    return false;
  }
  if (records.size() > std::numeric_limits<std::uint32_t>::max()) {
    error = "frame record count is too large";
    return false;
  }
  SequenceEncoder encoder(model);
  for (const Record& record : records) {
    encoder.encode(record);
  }
  const std::vector<std::uint8_t> payload = encoder.finish();
  const std::size_t header_bytes = frame_header_bytes(kFrameColumnCountV4);
  const std::uint64_t total_bytes = header_bytes + payload.size();
  if (total_bytes > std::numeric_limits<std::uint32_t>::max()) {
    error = "frame is too large";
    return false;
  }
  Bytes bytes;
  bytes.reserve(static_cast<std::size_t>(total_bytes));
  append_u32(bytes, static_cast<std::uint32_t>(total_bytes));
  append_u32(bytes, static_cast<std::uint32_t>(records.size()));
  append_u16(bytes, static_cast<std::uint16_t>(kFrameColumnCountV4));
  append_u16(bytes, 0);
  bytes.push_back(1);
  bytes.push_back(kCodecSequenceArithmetic);
  append_u16(bytes, 0);
  append_u32(bytes, static_cast<std::uint32_t>(payload.size()));
  append_bytes(bytes, payload);
  output.bytes = std::move(bytes);
  output.record_count = static_cast<std::uint32_t>(records.size());
  return true;
}

bool decode_sequence_frame(std::span<const std::uint8_t> bytes,
                           const Model& model, std::vector<Record>& records,
                           std::string& error) {
  if (model.schema_id != kSchemaIdV4) {
    error = "sequence codec requires schema 4";
    return false;
  }
  if (bytes.size() < frame_header_bytes(kFrameColumnCountV4)) {
    error = "frame header is truncated";
    return false;
  }
  std::size_t offset = 0;
  std::uint32_t frame_bytes = 0;
  std::uint32_t record_count = 0;
  std::uint16_t column_count = 0;
  std::uint16_t flags = 0;
  if (!read_u32(bytes, offset, frame_bytes) ||
      !read_u32(bytes, offset, record_count) ||
      !read_u16(bytes, offset, column_count) || !read_u16(bytes, offset, flags) ||
      frame_bytes != bytes.size() ||
      column_count != kFrameColumnCountV4 || flags != 0 ||
      record_count == 0) {
    error = "invalid sequence frame header";
    return false;
  }
  const std::uint8_t column_id = bytes[offset++];
  const std::uint8_t codec = bytes[offset++];
  std::uint16_t reserved = 0;
  std::uint32_t stored_bytes = 0;
  if (!read_u16(bytes, offset, reserved) ||
      !read_u32(bytes, offset, stored_bytes) || column_id != 1 ||
      codec != kCodecSequenceArithmetic || reserved != 0 ||
      offset + stored_bytes != bytes.size()) {
    error = "invalid sequence frame column descriptor";
    return false;
  }
  const auto payload = bytes.subspan(offset, stored_bytes);
  SequenceDecoder decoder(payload, model);
  return decoder.decode(record_count, records, error);
}

}  // namespace axcp
