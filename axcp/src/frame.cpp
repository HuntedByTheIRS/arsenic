#include "axcp/frame.hpp"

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
#include "axcp/sequence.hpp"
#include "axcp/text.hpp"

namespace axcp {

namespace {

constexpr std::uint32_t kAllSymbols = 0xFFFFFFFFu;

bool always_allowed(std::uint32_t) { return true; }

class BitWriter {
 public:
  void write_bits(std::uint32_t value, int count) {
    for (int bit = count - 1; bit >= 0; --bit) {
      current_ = static_cast<std::uint8_t>(
          (current_ << 1) | ((value >> bit) & 1u));
      ++used_;
      if (used_ == 8) {
        bytes_.push_back(current_);
        current_ = 0;
        used_ = 0;
      }
    }
  }

  void write_varint(std::uint32_t value) {
    while (value >= 0x80u) {
      write_bits((value & 0x7Fu) | 0x80u, 8);
      value >>= 7;
    }
    write_bits(value, 8);
  }

  std::vector<std::uint8_t> finish() {
    if (used_ != 0) {
      current_ = static_cast<std::uint8_t>(current_ << (8 - used_));
      bytes_.push_back(current_);
      current_ = 0;
      used_ = 0;
    }
    return std::move(bytes_);
  }

 private:
  std::vector<std::uint8_t> bytes_;
  std::uint8_t current_ = 0;
  int used_ = 0;
};

class BitReader {
 public:
  explicit BitReader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  bool read_bits(int count, std::uint32_t& value) {
    if (count < 0 || bit_ + static_cast<std::size_t>(count) >
                         bytes_.size() * 8u) {
      return false;
    }
    std::uint32_t result = 0;
    for (int index = 0; index < count; ++index) {
      const std::uint8_t byte = bytes_[bit_ / 8];
      const std::uint32_t bit =
          (byte >> (7 - static_cast<int>(bit_ % 8))) & 1u;
      result = (result << 1) | bit;
      ++bit_;
    }
    value = result;
    return true;
  }

  bool read_varint(std::uint32_t& value) {
    std::uint64_t result = 0;
    for (int index = 0; index < 5; ++index) {
      std::uint32_t byte = 0;
      if (!read_bits(8, byte)) {
        return false;
      }
      if (index == 4 && (byte & 0xF0u) != 0) {
        return false;
      }
      result |= static_cast<std::uint64_t>(byte & 0x7Fu) << (7 * index);
      if ((byte & 0x80u) == 0) {
        value = static_cast<std::uint32_t>(result);
        return true;
      }
    }
    return false;
  }

  bool trailing_bits_zero() {
    while (bit_ < bytes_.size() * 8u) {
      std::uint32_t bit = 0;
      if (!read_bits(1, bit) || bit != 0) {
        return false;
      }
    }
    return true;
  }

 private:
  std::span<const std::uint8_t> bytes_;
  std::size_t bit_ = 0;
};

std::vector<std::uint8_t> encode_original_fen_column(
    std::span<const Record> records) {
  BitWriter writer;
  for (const Record& record : records) {
    writer.write_bits(record.has_original_fen ? 1u : 0u, 1);
    if (!record.has_original_fen) {
      continue;
    }
    writer.write_bits(record.original_black_to_move ? 1u : 0u, 1);
    writer.write_bits(record.original_castling & 0x0Fu, 4);
    writer.write_bits(record.original_ep & 0x7Fu, 7);
    writer.write_varint(record.halfmove_clock);
    writer.write_varint(record.fullmove_number);
  }
  return writer.finish();
}

bool decode_original_fen_column(std::span<const std::uint8_t> payload,
                                std::size_t count,
                                std::vector<Record>& records,
                                std::string& error) {
  BitReader reader(payload);
  for (std::size_t index = 0; index < count; ++index) {
    std::uint32_t present = 0;
    if (!reader.read_bits(1, present)) {
      error = "original FEN column is truncated";
      return false;
    }
    Record& record = records[index];
    record.has_original_fen = present != 0;
    if (!record.has_original_fen) {
      continue;
    }
    std::uint32_t side = 0;
    std::uint32_t castling = 0;
    std::uint32_t ep = 0;
    std::uint32_t halfmove = 0;
    std::uint32_t fullmove = 0;
    if (!reader.read_bits(1, side) || !reader.read_bits(4, castling) ||
        !reader.read_bits(7, ep) || !reader.read_varint(halfmove) ||
        !reader.read_varint(fullmove)) {
      error = "original FEN column is truncated";
      return false;
    }
    if (ep > 64 || fullmove == 0) {
      error = "original FEN metadata is out of range";
      return false;
    }
    record.original_black_to_move = side != 0;
    record.original_castling = static_cast<std::uint8_t>(castling);
    record.original_ep = static_cast<std::uint8_t>(ep);
    record.halfmove_clock = halfmove;
    record.fullmove_number = fullmove;
  }
  if (!reader.trailing_bits_zero()) {
    error = "original FEN column has nonzero padding";
    return false;
  }
  return true;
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

struct ColumnDescriptor {
  std::uint8_t id = 0;
  std::uint8_t codec = 0;
  std::uint16_t reserved = 0;
  std::uint32_t stored_bytes = 0;
};

std::vector<std::uint8_t> encode_occupancy_column(
    std::span<const Record> records, const Model& model) {
  ArithmeticEncoder encoder;
  for (const Record& record : records) {
    const std::uint64_t occupancy = occupancy_of(record.board);
    const std::uint32_t pieces = popcount64(occupancy);
    encode_symbol(encoder, model.n_row(), kNModelSymbols, pieces,
                  always_allowed);
    std::uint32_t remaining = pieces;
    for (std::uint32_t rank = 0; rank < 8; ++rank) {
      const std::uint8_t byte =
          static_cast<std::uint8_t>((occupancy >> (rank * 8)) & 0xFFu);
      encode_symbol(encoder, model.occ_row(rank, remaining),
                    kOccupancySymbols, byte, [remaining](std::uint32_t value) {
                      return popcount8(static_cast<std::uint8_t>(value)) <=
                             remaining;
                    });
      remaining -= popcount8(byte);
    }
  }
  return encoder.finish();
}

std::vector<std::uint8_t> encode_pieces_column(
    std::span<const Record> records, const Model& model) {
  ArithmeticEncoder encoder;
  for (const Record& record : records) {
    const std::uint64_t occupancy = occupancy_of(record.board);
    const std::uint32_t pieces = popcount64(occupancy);
    std::array<std::uint32_t, kPieceSymbols> used{};
    for (std::size_t square = 0; square < record.board.size(); ++square) {
      if ((occupancy & (std::uint64_t{1} << square)) == 0) {
        continue;
      }
      const std::uint8_t symbol = piece_symbol_of(record.board[square]);
      encode_symbol(encoder, model.piece_row(static_cast<std::uint32_t>(square),
                                             pieces),
                    kPieceModelSymbols, symbol, [&](std::uint32_t candidate) {
                      return used[candidate] <
                             kPieceCaps[candidate % kPieceCaps.size()];
                    });
      ++used[symbol];
    }
  }
  return encoder.finish();
}

std::vector<std::uint8_t> encode_meta_column(
    std::span<const Record> records, const Model& model) {
  ArithmeticEncoder encoder;
  for (const Record& record : records) {
    const std::uint8_t feasible = feasible_castling_mask(record.board);
    if (feasible != 0) {
      const std::uint32_t bits = popcount8(feasible);
      const std::uint32_t allowed_count = 1u << bits;
      const std::uint8_t symbol =
          compress_castling_symbol(record.castling, feasible);
      encode_symbol(encoder, model.castling_row(feasible), kCastlingSymbols,
                    symbol, [allowed_count](std::uint32_t candidate) {
                      return candidate < allowed_count;
                    });
    }
    const std::uint8_t ep_mask = ep_candidate_mask(record.board);
    if (ep_mask != 0) {
      const std::uint8_t symbol =
          record.ep_file < 0 ? 0
                             : static_cast<std::uint8_t>(record.ep_file + 1);
      encode_symbol(encoder, model.ep_row(ep_mask), kEpSymbols, symbol,
                    [ep_mask](std::uint32_t candidate) {
                      return candidate == 0 ||
                             (candidate >= 1 && candidate <= 8 &&
                              (ep_mask & (1u << (candidate - 1))) != 0);
                    });
    }
  }
  return encoder.finish();
}

std::vector<std::uint8_t> encode_score_column(
    std::span<const Record> records, const Model& model) {
  ArithmeticEncoder encoder;
  const std::uint32_t symbols = score_symbols_for_schema(model.schema_id);
  for (const Record& record : records) {
    if (!record.has_score) {
      encode_symbol(encoder, model.score_row(), symbols, kMissingScoreSymbol,
                    always_allowed);
      continue;
    }
    const std::int64_t material =
        material_balance(record.board, model.material);
    const std::uint64_t value = zigzag_value(
        static_cast<std::int64_t>(record.score) - material);
    const std::uint32_t bit_length =
        value == 0 ? 0 : static_cast<std::uint32_t>(std::bit_width(value));
    encode_symbol(encoder, model.score_row(), symbols, bit_length,
                  always_allowed);
    if (bit_length > 1) {
      const std::uint64_t low =
          value & ((std::uint64_t{1} << (bit_length - 1)) - 1u);
      encoder.encode_bits(low, static_cast<int>(bit_length - 1));
    }
  }
  return encoder.finish();
}

std::vector<std::uint8_t> encode_result_column(
    std::span<const Record> records, const Model& model) {
  ArithmeticEncoder encoder;
  const std::uint32_t buckets = result_buckets_for_schema(model.schema_id);
  for (const Record& record : records) {
    const std::uint64_t occupancy = occupancy_of(record.board);
    const std::uint32_t pieces = popcount64(occupancy);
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
    encode_symbol(encoder, model.result_row(context), kResultSymbols, symbol,
                  always_allowed);
    if (symbol == 3) {
      encoder.encode_bits(record.result_basis, 16);
    }
  }
  return encoder.finish();
}

struct FrameHeader {
  std::uint32_t frame_bytes = 0;
  std::uint32_t record_count = 0;
  std::uint16_t column_count = 0;
  std::uint16_t flags = 0;
  std::array<ColumnDescriptor, kFrameMaxColumns> columns{};
};

bool parse_frame_descriptors(std::span<const std::uint8_t> bytes,
                             FrameHeader& header, std::string& error) {
  if (bytes.size() < 12) {
    error = "frame header is truncated";
    return false;
  }
  std::size_t offset = 0;
  if (!read_u32(bytes, offset, header.frame_bytes) ||
      !read_u32(bytes, offset, header.record_count) ||
      !read_u16(bytes, offset, header.column_count) ||
      !read_u16(bytes, offset, header.flags)) {
    error = "frame header fields are truncated";
    return false;
  }
  if (header.flags != 0 ||
      (header.column_count != kFrameColumnCount &&
       header.column_count != kFrameColumnCountV3) ||
      header.record_count == 0) {
    error = "invalid frame header fields";
    return false;
  }
  const std::size_t header_bytes = frame_header_bytes(header.column_count);
  if (header.frame_bytes != bytes.size() ||
      header.frame_bytes < header_bytes) {
    error = "frame byte count does not match the encoded frame";
    return false;
  }
  std::uint64_t total_payload = 0;
  for (std::size_t index = 0; index < header.column_count; ++index) {
    ColumnDescriptor& column = header.columns[index];
    if (offset + kColumnDescriptorBytes > bytes.size()) {
      error = "column descriptor is truncated";
      return false;
    }
    column.id = bytes[offset++];
    column.codec = bytes[offset++];
    std::uint16_t reserved = 0;
    if (!read_u16(bytes, offset, reserved) ||
        !read_u32(bytes, offset, column.stored_bytes)) {
      error = "column descriptor is truncated";
      return false;
    }
    column.reserved = reserved;
    const std::uint8_t expected_codec =
        index < kFrameColumnCount ? kCodecStaticArithmetic
                                  : kCodecRawMetadata;
    if (column.id != index + 1 || column.codec != expected_codec ||
        column.reserved != 0) {
      error = "unsupported or invalid column descriptor";
      return false;
    }
    total_payload += column.stored_bytes;
  }
  if (header_bytes + total_payload != header.frame_bytes) {
    error = "frame payload sizes do not add up";
    return false;
  }
  return true;
}

std::array<std::span<const std::uint8_t>, kFrameMaxColumns> column_payloads(
    std::span<const std::uint8_t> bytes, const FrameHeader& header) {
  std::array<std::span<const std::uint8_t>, kFrameMaxColumns> spans;
  std::size_t offset = frame_header_bytes(header.column_count);
  for (std::size_t index = 0; index < header.column_count; ++index) {
    const std::size_t length = header.columns[index].stored_bytes;
    spans[index] = bytes.subspan(offset, length);
    offset += length;
  }
  return spans;
}

}  // namespace

bool encode_frame(std::span<const Record> records, const Model& model,
                  EncodedFrame& output, std::string& error) {
  if (records.empty()) {
    error = "frame must contain at least one record";
    return false;
  }
  if (!is_supported_schema(model.schema_id)) {
    error = "unsupported model schema";
    return false;
  }
  if (records.size() > std::numeric_limits<std::uint32_t>::max()) {
    error = "frame record count is too large";
    return false;
  }
  for (std::size_t index = 0; index < records.size(); ++index) {
    std::string record_error;
    if (!validate_record(records[index], record_error)) {
      error = "record " + std::to_string(index) + ": " + record_error;
      return false;
    }
    if (!record_supported_by_schema(records[index], model.schema_id)) {
      error = "record " + std::to_string(index) + ": ";
      if (records[index].has_original_fen &&
          model.schema_id != kSchemaIdV3) {
        error += "original FEN metadata is not supported by schema " +
                 std::to_string(model.schema_id);
      } else {
        error += "missing score is not supported by schema " +
                 std::to_string(model.schema_id);
      }
      return false;
    }
  }

  const bool metadata_column = model.schema_id == kSchemaIdV3;
  if (model.schema_id == kSchemaIdV4) {
    return encode_sequence_frame(records, model, output, error);
  }
  const std::size_t column_count =
      metadata_column ? kFrameColumnCountV3 : kFrameColumnCount;
  std::array<std::vector<std::uint8_t>, kFrameMaxColumns> payloads;
  payloads[0] = encode_occupancy_column(records, model);
  payloads[1] = encode_pieces_column(records, model);
  payloads[2] = encode_meta_column(records, model);
  payloads[3] = encode_score_column(records, model);
  payloads[4] = encode_result_column(records, model);
  if (metadata_column) {
    payloads[5] = encode_original_fen_column(records);
  }

  std::uint64_t total_bytes = frame_header_bytes(column_count);
  for (std::size_t index = 0; index < column_count; ++index) {
    total_bytes += payloads[index].size();
    if (payloads[index].size() > std::numeric_limits<std::uint32_t>::max()) {
      error = "column payload is too large";
      return false;
    }
  }
  if (total_bytes > std::numeric_limits<std::uint32_t>::max()) {
    error = "frame is too large";
    return false;
  }

  Bytes bytes;
  bytes.reserve(static_cast<std::size_t>(total_bytes));
  append_u32(bytes, static_cast<std::uint32_t>(total_bytes));
  append_u32(bytes, static_cast<std::uint32_t>(records.size()));
  append_u16(bytes, static_cast<std::uint16_t>(column_count));
  append_u16(bytes, 0);
  for (std::size_t index = 0; index < column_count; ++index) {
    bytes.push_back(static_cast<std::uint8_t>(index + 1));
    bytes.push_back(index < kFrameColumnCount ? kCodecStaticArithmetic
                                              : kCodecRawMetadata);
    append_u16(bytes, 0);
    append_u32(bytes, static_cast<std::uint32_t>(payloads[index].size()));
  }
  for (std::size_t index = 0; index < column_count; ++index) {
    append_bytes(bytes, payloads[index]);
  }
  output.bytes = std::move(bytes);
  output.record_count = static_cast<std::uint32_t>(records.size());
  return true;
}

bool decode_frame(std::span<const std::uint8_t> bytes, const Model& model,
                  std::vector<Record>& records, std::string& error) {
  if (model.schema_id == kSchemaIdV4) {
    return decode_sequence_frame(bytes, model, records, error);
  }
  FrameHeader header;
  if (!parse_frame_descriptors(bytes, header, error)) {
    return false;
  }
  const std::size_t expected_columns =
      model.schema_id == kSchemaIdV3 ? kFrameColumnCountV3 : kFrameColumnCount;
  if (header.column_count != expected_columns) {
    error = "frame column count does not match schema";
    return false;
  }
  const auto payloads = column_payloads(bytes, header);
  const std::size_t count = header.record_count;
  records.assign(count, Record{});
  std::vector<std::uint64_t> occupancies(count, 0);
  std::vector<std::uint32_t> piece_counts(count, 0);

  {
    ArithmeticDecoder decoder(payloads[0]);
    for (std::size_t index = 0; index < count; ++index) {
      const std::uint32_t pieces = decode_symbol(
          decoder, model.n_row(), kNModelSymbols, always_allowed);
      if (pieces > kMaxPieces) {
        error = "decoded piece count is too large";
        return false;
      }
      std::uint32_t remaining = pieces;
      std::uint64_t occupancy = 0;
      for (std::uint32_t rank = 0; rank < 8; ++rank) {
        const std::uint32_t byte = decode_symbol(
            decoder, model.occ_row(rank, remaining), kOccupancySymbols,
            [remaining](std::uint32_t candidate) {
              return popcount8(static_cast<std::uint8_t>(candidate)) <=
                     remaining;
            });
        occupancy |= static_cast<std::uint64_t>(
                         static_cast<std::uint8_t>(byte))
                     << (rank * 8);
        remaining -= popcount8(static_cast<std::uint8_t>(byte));
      }
      if (remaining != 0 || popcount64(occupancy) != pieces) {
        error = "decoded occupancy does not match the piece count";
        return false;
      }
      occupancies[index] = occupancy;
      piece_counts[index] = pieces;
    }
  }

  {
    ArithmeticDecoder decoder(payloads[1]);
    for (std::size_t index = 0; index < count; ++index) {
      Record& record = records[index];
      record.board.fill(0);
      std::array<std::uint32_t, kPieceSymbols> used{};
      const std::uint64_t occupancy = occupancies[index];
      for (std::size_t square = 0; square < record.board.size(); ++square) {
        if ((occupancy & (std::uint64_t{1} << square)) == 0) {
          continue;
        }
        const std::uint32_t symbol = decode_symbol(
            decoder,
            model.piece_row(static_cast<std::uint32_t>(square),
                            piece_counts[index]),
            kPieceModelSymbols, [&](std::uint32_t candidate) {
              return used[candidate] <
                     kPieceCaps[candidate % kPieceCaps.size()];
            });
        ++used[symbol];
        record.board[square] = board_code_of(static_cast<std::uint8_t>(symbol));
      }
    }
  }

  {
    ArithmeticDecoder decoder(payloads[2]);
    for (std::size_t index = 0; index < count; ++index) {
      Record& record = records[index];
      const std::uint8_t feasible = feasible_castling_mask(record.board);
      record.castling = 0;
      if (feasible != 0) {
        const std::uint32_t bits = popcount8(feasible);
        const std::uint32_t allowed_count = 1u << bits;
        const std::uint32_t symbol = decode_symbol(
            decoder, model.castling_row(feasible), kCastlingSymbols,
            [allowed_count](std::uint32_t candidate) {
              return candidate < allowed_count;
            });
        record.castling = expand_castling_symbol(
            static_cast<std::uint8_t>(symbol), feasible);
      }
      const std::uint8_t ep_mask = ep_candidate_mask(record.board);
      record.ep_file = -1;
      if (ep_mask != 0) {
        const std::uint32_t symbol = decode_symbol(
            decoder, model.ep_row(ep_mask), kEpSymbols,
            [ep_mask](std::uint32_t candidate) {
              return candidate == 0 ||
                     (candidate >= 1 && candidate <= 8 &&
                      (ep_mask & (1u << (candidate - 1))) != 0);
            });
        if (symbol != 0) {
          record.ep_file = static_cast<std::int8_t>(symbol - 1);
        }
      }
    }
  }

  {
    ArithmeticDecoder decoder(payloads[3]);
    const std::uint32_t symbols = score_symbols_for_schema(model.schema_id);
    for (std::size_t index = 0; index < count; ++index) {
      Record& record = records[index];
      const std::uint32_t bit_length = decode_symbol(
          decoder, model.score_row(), symbols, always_allowed);
      if (bit_length == kMissingScoreSymbol) {
        if (model.schema_id == kSchemaIdV1) {
          error = "missing score symbol in schema 1 frame";
          return false;
        }
        record.has_score = false;
        record.score = 0;
        continue;
      }
      if (bit_length > 33) {
        error = "decoded score bit length is out of range";
        return false;
      }
      std::uint64_t value = 0;
      if (bit_length > 0) {
        const std::uint64_t low =
            decoder.decode_bits(static_cast<int>(bit_length - 1));
        value = (std::uint64_t{1} << (bit_length - 1)) | low;
      }
      const std::int64_t residual = unzigzag_value(value);
      const std::int64_t material =
          material_balance(record.board, model.material);
      const std::int64_t score = residual + material;
      if (score < std::numeric_limits<std::int32_t>::min() ||
          score > std::numeric_limits<std::int32_t>::max()) {
        error = "decoded score is outside int32";
        return false;
      }
      record.has_score = true;
      record.score = static_cast<std::int32_t>(score);
    }
  }

  {
    ArithmeticDecoder decoder(payloads[4]);
    const std::uint32_t buckets = result_buckets_for_schema(model.schema_id);
    for (std::size_t index = 0; index < count; ++index) {
      Record& record = records[index];
      const std::uint32_t pieces = piece_counts[index];
      const std::uint8_t bucket =
          record.has_score ? score_bucket(record.score)
                           : static_cast<std::uint8_t>(kResultBuckets);
      const std::uint32_t context = pieces * buckets + bucket;
      const std::uint32_t symbol =
          decode_symbol(decoder, model.result_row(context), kResultSymbols,
                        always_allowed);
      if (symbol == 0) {
        record.result_basis = 0;
      } else if (symbol == 1) {
        record.result_basis = 5000;
      } else if (symbol == 2) {
        record.result_basis = 10000;
      } else {
        const std::uint64_t basis = decoder.decode_bits(16);
        if (basis == 0 || basis == 5000 || basis == 10000 || basis > 10000) {
          error = "decoded probability result is out of range";
          return false;
        }
        record.result_basis = static_cast<std::uint16_t>(basis);
      }
    }
  }

  if (model.schema_id == kSchemaIdV3) {
    if (!decode_original_fen_column(payloads[5], count, records, error)) {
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

}  // namespace axcp
