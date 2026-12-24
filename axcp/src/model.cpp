#include "axcp/model.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "axcp/binary.hpp"
#include "axcp/format.hpp"
#include "axcp/record.hpp"
#include "axcp/sequence.hpp"
#include "axcp/sha256.hpp"

namespace axcp {

namespace {

void normalize_row(const std::uint64_t* counts, std::size_t alphabet,
                   std::uint16_t* out) {
  std::uint64_t raw_total = 0;
  for (std::size_t index = 0; index < alphabet; ++index) {
    raw_total += counts[index] + 1;
  }

  std::uint64_t sum = 0;
  for (std::size_t index = 0; index < alphabet; ++index) {
    const std::uint64_t raw = counts[index] + 1;
    std::uint64_t scaled = raw * kModelNormalizeTotal / raw_total;
    if (scaled < 1) {
      scaled = 1;
    }
    out[index] = static_cast<std::uint16_t>(scaled);
    sum += scaled;
  }

  if (sum < kModelNormalizeTotal) {
    std::vector<std::size_t> order(alphabet);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) {
                       const std::uint64_t remainder_a =
                           (counts[a] + 1) * kModelNormalizeTotal % raw_total;
                       const std::uint64_t remainder_b =
                           (counts[b] + 1) * kModelNormalizeTotal % raw_total;
                       if (remainder_a != remainder_b) {
                         return remainder_a > remainder_b;
                       }
                       return a < b;
                     });
    std::uint64_t extra = kModelNormalizeTotal - sum;
    std::size_t index = 0;
    while (extra > 0) {
      const std::size_t symbol = order[index % alphabet];
      if (out[symbol] < 0xFFFFu) {
        ++out[symbol];
        --extra;
      }
      ++index;
    }
  } else if (sum > kModelNormalizeTotal) {
    std::uint64_t excess = sum - kModelNormalizeTotal;
    while (excess > 0) {
      std::size_t best = alphabet;
      for (std::size_t index = 0; index < alphabet; ++index) {
        if (out[index] > 1 && (best == alphabet || out[index] > out[best])) {
          best = index;
        }
      }
      if (best == alphabet) {
        break;
      }
      --out[best];
      --excess;
    }
  }
}

bool valid_row(const std::uint16_t* row, std::size_t alphabet) {
  std::uint64_t sum = 0;
  for (std::size_t index = 0; index < alphabet; ++index) {
    if (row[index] == 0) {
      return false;
    }
    sum += row[index];
  }
  return sum == kModelNormalizeTotal;
}

std::uint64_t zigzag_value(std::int64_t residual) {
  if (residual >= 0) {
    return static_cast<std::uint64_t>(residual) * 2u;
  }
  return static_cast<std::uint64_t>(-(residual * 2) - 1);
}

}  // namespace

Model::Model(std::uint16_t schema) : schema_id(schema) {
  if (!is_supported_schema(schema_id)) {
    schema_id = kCurrentSchemaId;
  }
  n_freq.assign(kNEntries, 0);
  occ_freq.assign(schema_id == kSchemaIdV4 ? kSequenceOccEntries
                                           : kOccupancyEntries,
                  0);
  piece_freq.assign(kPieceEntries, 0);
  castling_freq.assign(kCastlingEntries, 0);
  ep_freq.assign(kEpEntries, 0);
  const std::size_t score_contexts =
      schema_id == kSchemaIdV4 ? kSequenceScoreContexts : 1;
  score_freq.assign(score_contexts * score_symbols_for_schema(schema_id), 0);
  result_freq.assign(
      static_cast<std::size_t>(result_contexts_for_schema(schema_id)) *
          kResultSymbols,
      0);
  if (schema_id == kSchemaIdV4) {
    mode_freq.assign(kSequenceModeEntries, 0);
    result_flag_freq.assign(kSequenceResultFlagEntries, 0);
  }
}

ModelTrainer::ModelTrainer(std::uint16_t schema_id) : schema_id_(schema_id) {
  if (!is_supported_schema(schema_id_)) {
    schema_id_ = kCurrentSchemaId;
  }
  n_counts_.assign(kNEntries, 0);
  occ_counts_.assign(schema_id_ == kSchemaIdV4 ? kSequenceOccEntries
                                               : kOccupancyEntries,
                     0);
  piece_counts_.assign(kPieceEntries, 0);
  castling_counts_.assign(kCastlingEntries, 0);
  ep_counts_.assign(kEpEntries, 0);
  const std::size_t score_contexts =
      schema_id_ == kSchemaIdV4 ? kSequenceScoreContexts : 1;
  score_counts_.assign(score_contexts * score_symbols_for_schema(schema_id_),
                       0);
  result_counts_.assign(
      static_cast<std::size_t>(result_contexts_for_schema(schema_id_)) *
          kResultSymbols,
      0);
  if (schema_id_ == kSchemaIdV4) {
    mode_counts_.assign(kSequenceModeEntries, 0);
    result_flag_counts_.assign(kSequenceResultFlagEntries, 0);
  }
}

void ModelTrainer::add(const Record& record) {
  if (schema_id_ == kSchemaIdV4) {
    std::uint64_t occupancy = 0;
    for (std::size_t square = 0; square < record.board.size(); ++square) {
      if (record.board[square] != 0) {
        occupancy |= std::uint64_t{1} << square;
      }
    }
    const std::uint32_t piece_count = popcount64(occupancy);
    ++n_counts_[piece_count];
    std::uint32_t remaining = piece_count;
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
      const std::size_t context =
          (static_cast<std::size_t>(square) * kNModelSymbols + remaining) * 4u +
          (left ? 2u : 0u) + (down ? 1u : 0u);
      ++occ_counts_[context * kSequenceOccSymbols + bit];
      remaining -= bit;
    }
    for (std::size_t square = 0; square < record.board.size(); ++square) {
      const std::uint8_t code = record.board[square];
      if (code == 0) {
        continue;
      }
      const std::uint8_t symbol = piece_symbol_of(code);
      const std::size_t context =
          static_cast<std::size_t>(square) * kNModelSymbols + piece_count;
      ++piece_counts_[context * kPieceModelSymbols + symbol];
    }
    const std::uint8_t feasible = feasible_castling_mask(record.board);
    if (feasible != 0) {
      const std::uint8_t symbol =
          compress_castling_symbol(record.castling, feasible);
      ++castling_counts_[static_cast<std::size_t>(feasible) * kCastlingSymbols +
                         symbol];
    }
    const std::uint8_t ep_mask = ep_candidate_mask(record.board);
    if (ep_mask != 0) {
      const std::uint8_t symbol =
          record.ep_file < 0 ? 0
                             : static_cast<std::uint8_t>(record.ep_file + 1);
      ++ep_counts_[static_cast<std::size_t>(ep_mask) * kEpSymbols + symbol];
    }

    std::uint8_t mode = 0;
    if (has_previous_) {
      mode = find_sequence_mode(previous_record_, record);
      ++mode_counts_[static_cast<std::size_t>(previous_mode_) *
                         kSequenceModeSymbols +
                     mode];
      if (mode > 0) {
        const std::uint16_t predicted =
            (mode & 1u) != 0
                ? static_cast<std::uint16_t>(10000u -
                                             previous_record_.result_basis)
                : previous_record_.result_basis;
        const std::uint32_t flag =
            record.result_basis == predicted ? 0u : 1u;
        ++result_flag_counts_[static_cast<std::size_t>(mode) *
                                  kSequenceResultFlagSymbols +
                              flag];
      }
      previous_mode_ = mode;
    } else {
      previous_mode_ = 0;
    }

    const std::uint32_t score_symbols = kSequenceScoreSymbols;
    const bool have_prediction_score =
        has_previous_ && previous_record_.has_score && mode != 0;
    std::uint32_t score_row = 0;
    if (have_prediction_score) {
      const std::uint64_t magnitude = static_cast<std::uint64_t>(
          std::int64_t{previous_record_.score} < 0
              ? -std::int64_t{previous_record_.score}
              : std::int64_t{previous_record_.score});
      const std::uint32_t bucket = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(magnitude / 256u, 7));
      score_row = 1u + (static_cast<std::uint32_t>(mode) - 1u) * 8u + bucket;
    }
    if (record.has_score) {
      const std::int64_t prediction =
          have_prediction_score
              ? ((mode & 1u) != 0 ? -std::int64_t{previous_record_.score}
                                  : std::int64_t{previous_record_.score})
              : material_balance(record.board, material_);
      const std::uint64_t value = zigzag_value(
          static_cast<std::int64_t>(record.score) - prediction);
      const std::uint32_t bit_length =
          value == 0 ? 0u : static_cast<std::uint32_t>(std::bit_width(value));
      ++score_counts_[static_cast<std::size_t>(score_row) * score_symbols +
                      bit_length];
    } else {
      ++score_counts_[static_cast<std::size_t>(score_row) * score_symbols +
                      kMissingScoreSymbol];
    }

    const std::uint32_t buckets = result_buckets_for_schema(schema_id_);
    const std::uint8_t bucket =
        record.has_score ? score_bucket(record.score)
                         : static_cast<std::uint8_t>(kResultBuckets);
    const std::uint32_t result_context = piece_count * buckets + bucket;
    std::size_t result_symbol = 3;
    if (record.result_basis == 0) {
      result_symbol = 0;
    } else if (record.result_basis == 5000) {
      result_symbol = 1;
    } else if (record.result_basis == 10000) {
      result_symbol = 2;
    }
    ++result_counts_[static_cast<std::size_t>(result_context) * kResultSymbols +
                     result_symbol];
    previous_record_ = record;
    has_previous_ = true;
    return;
  }

  std::uint64_t occupancy = 0;
  std::array<std::uint32_t, kPieceSymbols> used{};
  for (std::size_t square = 0; square < record.board.size(); ++square) {
    const std::uint8_t code = record.board[square];
    if (code == 0) {
      continue;
    }
    occupancy |= std::uint64_t{1} << square;
  }
  const std::uint32_t piece_count = popcount64(occupancy);
  ++n_counts_[piece_count];

  std::uint32_t remaining = piece_count;
  for (std::uint32_t rank = 0; rank < 8; ++rank) {
    const std::uint8_t byte =
        static_cast<std::uint8_t>((occupancy >> (rank * 8)) & 0xFFu);
    const std::uint32_t context = rank * kNModelSymbols + remaining;
    ++occ_counts_[static_cast<std::size_t>(context) * kOccupancySymbols +
                  byte];
    remaining -= popcount8(byte);
  }

  for (std::size_t square = 0; square < record.board.size(); ++square) {
    const std::uint8_t code = record.board[square];
    if (code == 0) {
      continue;
    }
    const std::uint8_t symbol = piece_symbol_of(code);
    const std::uint32_t context =
        static_cast<std::uint32_t>(square) * kNModelSymbols + piece_count;
    ++piece_counts_[static_cast<std::size_t>(context) * kPieceModelSymbols +
                    symbol];
    ++used[symbol];
  }
  (void)used;

  const std::uint8_t feasible = feasible_castling_mask(record.board);
  if (feasible != 0) {
    const std::uint8_t symbol =
        compress_castling_symbol(record.castling, feasible);
    ++castling_counts_[static_cast<std::size_t>(feasible) * kCastlingSymbols +
                       symbol];
  }

  const std::uint8_t ep_mask = ep_candidate_mask(record.board);
  if (ep_mask != 0) {
    const std::uint8_t symbol =
        record.ep_file < 0 ? 0
                           : static_cast<std::uint8_t>(record.ep_file + 1);
    ++ep_counts_[static_cast<std::size_t>(ep_mask) * kEpSymbols + symbol];
  }

  if (record.has_score) {
    const std::int64_t material =
        material_balance(record.board, material_);
    const std::uint64_t z = zigzag_value(
        static_cast<std::int64_t>(record.score) - material);
    const std::uint32_t bit_length =
        z == 0 ? 0 : static_cast<std::uint32_t>(std::bit_width(z));
    ++score_counts_[bit_length];
  } else {
    ++score_counts_[kMissingScoreSymbol];
  }

  const std::uint32_t buckets = result_buckets_for_schema(schema_id_);
  const std::uint8_t bucket =
      record.has_score ? score_bucket(record.score)
                       : static_cast<std::uint8_t>(kResultBuckets);
  const std::uint32_t result_context = piece_count * buckets + bucket;
  std::size_t result_symbol = 3;
  if (record.result_basis == 0) {
    result_symbol = 0;
  } else if (record.result_basis == 5000) {
    result_symbol = 1;
  } else if (record.result_basis == 10000) {
    result_symbol = 2;
  }
  ++result_counts_[static_cast<std::size_t>(result_context) * kResultSymbols +
                   result_symbol];
}

Model ModelTrainer::finish() const {
  Model model(schema_id_);
  model.material = material_;
  if (schema_id_ == kSchemaIdV4) {
    normalize_row(n_counts_.data(), kNModelSymbols, model.n_freq.data());
    for (std::size_t context = 0; context < kSequenceOccContexts; ++context) {
      normalize_row(occ_counts_.data() + context * kSequenceOccSymbols,
                    kSequenceOccSymbols,
                    model.occ_freq.data() + context * kSequenceOccSymbols);
    }
    for (std::size_t context = 0; context < kPieceRows; ++context) {
      normalize_row(piece_counts_.data() + context * kPieceModelSymbols,
                    kPieceModelSymbols,
                    model.piece_freq.data() + context * kPieceModelSymbols);
    }
    for (std::size_t context = 0; context < kCastlingContexts; ++context) {
      normalize_row(castling_counts_.data() + context * kCastlingSymbols,
                    kCastlingSymbols,
                    model.castling_freq.data() + context * kCastlingSymbols);
    }
    for (std::size_t context = 0; context < kEpContexts; ++context) {
      normalize_row(ep_counts_.data() + context * kEpSymbols, kEpSymbols,
                    model.ep_freq.data() + context * kEpSymbols);
    }
    for (std::size_t context = 0; context < kSequenceScoreContexts;
         ++context) {
      normalize_row(score_counts_.data() + context * kSequenceScoreSymbols,
                    kSequenceScoreSymbols,
                    model.score_freq.data() + context * kSequenceScoreSymbols);
    }
    const std::size_t result_contexts = result_contexts_for_schema(schema_id_);
    for (std::size_t context = 0; context < result_contexts; ++context) {
      normalize_row(result_counts_.data() + context * kResultSymbols,
                    kResultSymbols,
                    model.result_freq.data() + context * kResultSymbols);
    }
    for (std::size_t row = 0; row < kSequenceModeRows; ++row) {
      normalize_row(mode_counts_.data() + row * kSequenceModeSymbols,
                    kSequenceModeSymbols,
                    model.mode_freq.data() + row * kSequenceModeSymbols);
    }
    for (std::size_t row = 0; row < kSequenceResultFlagRows; ++row) {
      normalize_row(
          result_flag_counts_.data() + row * kSequenceResultFlagSymbols,
          kSequenceResultFlagSymbols,
          model.result_flag_freq.data() + row * kSequenceResultFlagSymbols);
    }
    return model;
  }
  for (std::size_t context = 0; context < kOccupancyRows; ++context) {
    normalize_row(occ_counts_.data() + context * kOccupancySymbols,
                  kOccupancySymbols,
                  model.occ_freq.data() + context * kOccupancySymbols);
  }
  for (std::size_t context = 0; context < kPieceRows; ++context) {
    normalize_row(piece_counts_.data() + context * kPieceModelSymbols,
                  kPieceModelSymbols,
                  model.piece_freq.data() + context * kPieceModelSymbols);
  }
  for (std::size_t context = 0; context < kCastlingContexts; ++context) {
    normalize_row(castling_counts_.data() + context * kCastlingSymbols,
                  kCastlingSymbols,
                  model.castling_freq.data() + context * kCastlingSymbols);
  }
  for (std::size_t context = 0; context < kEpContexts; ++context) {
    normalize_row(ep_counts_.data() + context * kEpSymbols, kEpSymbols,
                  model.ep_freq.data() + context * kEpSymbols);
  }
  normalize_row(score_counts_.data(), score_symbols_for_schema(schema_id_),
                model.score_freq.data());
  const std::size_t result_contexts = result_contexts_for_schema(schema_id_);
  for (std::size_t context = 0; context < result_contexts; ++context) {
    normalize_row(result_counts_.data() + context * kResultSymbols,
                  kResultSymbols,
                  model.result_freq.data() + context * kResultSymbols);
  }
  normalize_row(n_counts_.data(), kNModelSymbols, model.n_freq.data());
  return model;
}

std::vector<std::uint8_t> serialize_model(const Model& model) {
  const std::uint16_t schema = model.schema_id;
  Bytes out;
  out.reserve(model_file_bytes(schema));
  append_bytes(out, kModelMagic);
  append_u16(out, model_version_for_schema(schema));
  append_u16(out, schema);
  append_u16(out, kModelNormalizeTotal);
  append_u16(out, 0);
  for (const std::uint16_t value : model.material) {
    append_u16(out, value);
  }
  append_u32(out, static_cast<std::uint32_t>(model_table_entries(schema)));
  append_u32(out, 0);
  while (out.size() < kModelHeaderBytes) {
    out.push_back(0);
  }
  for (const std::uint16_t value : model.n_freq) {
    append_u16(out, value);
  }
  for (const std::uint16_t value : model.occ_freq) {
    append_u16(out, value);
  }
  for (const std::uint16_t value : model.piece_freq) {
    append_u16(out, value);
  }
  for (const std::uint16_t value : model.castling_freq) {
    append_u16(out, value);
  }
  for (const std::uint16_t value : model.ep_freq) {
    append_u16(out, value);
  }
  for (const std::uint16_t value : model.score_freq) {
    append_u16(out, value);
  }
  for (const std::uint16_t value : model.result_freq) {
    append_u16(out, value);
  }
  if (schema == kSchemaIdV4) {
    for (const std::uint16_t value : model.mode_freq) {
      append_u16(out, value);
    }
    for (const std::uint16_t value : model.result_flag_freq) {
      append_u16(out, value);
    }
  }
  return out;
}

bool parse_model(std::span<const std::uint8_t> bytes, Model& model,
                 std::string& error) {
  if (bytes.size() < kModelHeaderBytes) {
    error = "model file is too short";
    return false;
  }
  for (std::size_t index = 0; index < kModelMagic.size(); ++index) {
    if (bytes[index] != kModelMagic[index]) {
      error = "model file has invalid magic";
      return false;
    }
  }
  std::size_t offset = kModelMagic.size();
  std::uint16_t version = 0;
  std::uint16_t schema = 0;
  std::uint16_t normalize = 0;
  std::uint16_t flags = 0;
  if (!read_u16(bytes, offset, version) || !read_u16(bytes, offset, schema) ||
      !read_u16(bytes, offset, normalize) ||
      !read_u16(bytes, offset, flags)) {
    error = "model header is truncated";
    return false;
  }
  if (!is_supported_schema(schema)) {
    error = "unsupported model schema " + std::to_string(schema);
    return false;
  }
  if (version != model_version_for_schema(schema)) {
    error = "model version does not match schema " + std::to_string(schema);
    return false;
  }
  if (bytes.size() != model_file_bytes(schema)) {
    error = "model file size is " + std::to_string(bytes.size()) +
            ", expected " + std::to_string(model_file_bytes(schema));
    return false;
  }
  if (normalize != kModelNormalizeTotal || flags != 0) {
    error = "invalid model header fields";
    return false;
  }

  Model parsed(schema);
  std::uint32_t material_sum = 0;
  for (std::size_t index = 0; index < parsed.material.size(); ++index) {
    std::uint16_t value = 0;
    if (!read_u16(bytes, offset, value)) {
      error = "model material table is truncated";
      return false;
    }
    parsed.material[index] = value;
    material_sum += value;
  }
  if (material_sum > 65535u) {
    error = "model material values exceed 65535";
    return false;
  }
  std::uint32_t table_entries = 0;
  std::uint32_t reserved = 0;
  if (!read_u32(bytes, offset, table_entries) ||
      !read_u32(bytes, offset, reserved)) {
    error = "model table count is truncated";
    return false;
  }
  if (table_entries != model_table_entries(schema) || reserved != 0) {
    error = "invalid model table metadata";
    return false;
  }
  while (offset < kModelHeaderBytes) {
    if (bytes[offset] != 0) {
      error = "model reserved header bytes are nonzero";
      return false;
    }
    ++offset;
  }

  const auto read_table = [&](std::vector<std::uint16_t>& table,
                              std::size_t rows, std::size_t alphabet,
                              const char* name) -> bool {
    for (std::size_t context = 0; context < rows; ++context) {
      for (std::size_t symbol = 0; symbol < alphabet; ++symbol) {
        std::uint16_t value = 0;
        if (!read_u16(bytes, offset, value)) {
          error = std::string("model ") + name + " table is truncated";
          return false;
        }
        table[context * alphabet + symbol] = value;
      }
      if (!valid_row(table.data() + context * alphabet, alphabet)) {
        error = std::string("model ") + name + " row does not sum to 32768";
        return false;
      }
    }
    return true;
  };

  const bool sequence_schema = schema == kSchemaIdV4;
  const std::size_t score_symbols = score_symbols_for_schema(schema);
  const std::size_t result_contexts = result_contexts_for_schema(schema);
  const std::size_t occ_rows =
      sequence_schema ? kSequenceOccContexts : kOccupancyRows;
  const std::size_t occ_symbols =
      sequence_schema ? kSequenceOccSymbols : kOccupancySymbols;
  const std::size_t score_rows = sequence_schema ? kSequenceScoreContexts : 1;
  if (!read_table(parsed.n_freq, 1, kNModelSymbols, "N") ||
      !read_table(parsed.occ_freq, occ_rows, occ_symbols, "occupancy") ||
      !read_table(parsed.piece_freq, kPieceRows, kPieceModelSymbols,
                  "pieces") ||
      !read_table(parsed.castling_freq, kCastlingContexts, kCastlingSymbols,
                  "castling") ||
      !read_table(parsed.ep_freq, kEpContexts, kEpSymbols, "en passant") ||
      !read_table(parsed.score_freq, score_rows, score_symbols, "score") ||
      !read_table(parsed.result_freq, result_contexts, kResultSymbols,
                  "result") ||
      (sequence_schema &&
       (!read_table(parsed.mode_freq, kSequenceModeRows,
                    kSequenceModeSymbols, "mode") ||
        !read_table(parsed.result_flag_freq, kSequenceResultFlagRows,
                    kSequenceResultFlagSymbols, "result flag")))) {
    return false;
  }
  if (offset != bytes.size()) {
    error = "trailing bytes in model file";
    return false;
  }
  model = std::move(parsed);
  return true;
}

bool load_model_file(const std::string& path, Model& model,
                     std::string& error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    error = "cannot read " + path;
    return false;
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size < 0) {
    error = "cannot size " + path;
    return false;
  }
  input.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (!bytes.empty()) {
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input) {
      error = "failed while reading " + path;
      return false;
    }
  }
  return parse_model(bytes, model, error);
}

bool save_model_file(const std::string& path, const Model& model,
                     std::string& error) {
  const std::vector<std::uint8_t> bytes = serialize_model(model);
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) {
    error = "cannot write " + path;
    return false;
  }
  output.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  output.flush();
  if (!output) {
    error = "failed while writing " + path;
    return false;
  }
  return true;
}

Sha256Digest model_sha256(const Model& model) {
  const std::vector<std::uint8_t> bytes = serialize_model(model);
  return sha256(bytes);
}

std::string default_model_path(const char* argv0, std::uint16_t schema_id) {
  if (const char* env = std::getenv("AXCP_MODEL"); env != nullptr && *env != 0) {
    return env;
  }
  namespace fs = std::filesystem;
  const char* name = "default-v2.axcpm";
  if (schema_id == kSchemaIdV1) {
    name = "default-v1.axcpm";
  } else if (schema_id == kSchemaIdV3) {
    name = "default-v3.axcpm";
  } else if (schema_id == kSchemaIdV4) {
    name = "default-v4.axcpm";
  }
  std::vector<fs::path> candidates;
  candidates.push_back(fs::path("axcp") / "models" / name);
  std::error_code error;
  const fs::path exe = fs::weakly_canonical(fs::path(argv0), error);
  if (!error) {
    candidates.push_back(exe.parent_path().parent_path().parent_path() /
                         "axcp" / "models" / name);
    candidates.push_back(exe.parent_path() / ".." / ".." / "axcp" / "models" /
                         name);
  }
  for (const fs::path& candidate : candidates) {
    if (fs::is_regular_file(candidate, error)) {
      return candidate.string();
    }
  }
  return candidates.front().string();
}

}  // namespace axcp
