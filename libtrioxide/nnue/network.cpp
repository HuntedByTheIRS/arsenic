#include "trioxide/nnue.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "trioxide/types.hpp"

namespace trioxide::nnue {

namespace {

using types::Color;
using types::Piece;
using types::Score;
using types::Square;

constexpr std::size_t kHeaderSize = kMagicSize + 3 * sizeof(std::uint32_t);
// A 512-wide network is about 0.8 MB; the cap leaves room for future versions
// while keeping a hostile length field from forcing a huge allocation.
constexpr std::size_t kMaxFileSize = 16 * 1024 * 1024;

void append_u16(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
  bytes.push_back(static_cast<std::uint8_t>(value & 0xFFU));
  bytes.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFU));
}

void append_u32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFU));
  }
}

std::uint16_t read_u16(std::span<const std::uint8_t> bytes) noexcept {
  return static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(bytes[0]) |
      (static_cast<std::uint16_t>(bytes[1]) << 8));
}

std::uint32_t read_u32(std::span<const std::uint8_t> bytes) noexcept {
  std::uint32_t value = 0;
  for (int index = 0; index < 4; ++index) {
    value |= static_cast<std::uint32_t>(bytes[static_cast<std::size_t>(index)])
             << (8 * index);
  }
  return value;
}

std::uint32_t fnv1a(std::span<const std::uint8_t> bytes) noexcept {
  std::uint32_t hash = 2166136261U;
  for (const std::uint8_t byte : bytes) {
    hash ^= byte;
    hash *= 16777619U;
  }
  return hash;
}

void append_i16(std::vector<std::uint8_t>& bytes, std::int16_t value) {
  append_u16(bytes, static_cast<std::uint16_t>(value));
}

void append_i32(std::vector<std::uint8_t>& bytes, std::int32_t value) {
  append_u32(bytes, static_cast<std::uint32_t>(value));
}

}  // namespace

int feature_index(Piece piece, Square square, Color perspective,
                  bool color_relative) noexcept {
  if (piece == Piece::None) {
    return -1;
  }
  const auto square_value = static_cast<int>(square);
  if (square_value < 0 || square_value >= 64) {
    return -1;
  }
  int piece_index = static_cast<int>(piece) - 1;
  if (piece_index < 0 || piece_index >= 12) {
    return -1;
  }
  if (color_relative && perspective == Color::Black) {
    piece_index = piece_index < 6 ? piece_index + 6 : piece_index - 6;
  }
  const int relative_square =
      perspective == Color::White ? square_value : square_value ^ 56;
  return piece_index * 64 + relative_square;
}

void reset_accumulator(Accumulator& accumulator,
                       const Network& network) noexcept {
  const int hidden = network.hidden;
  for (int index = 0; index < hidden; ++index) {
    accumulator.values[static_cast<std::size_t>(index)] =
        network.feature_bias[static_cast<std::size_t>(index)];
  }
  for (int index = hidden; index < kMaxHidden; ++index) {
    accumulator.values[static_cast<std::size_t>(index)] = 0;
  }
}

void add_piece(Accumulator& accumulator, const Network& network, Piece piece,
               Square square, Color perspective) noexcept {
  const int feature = feature_index(piece, square, perspective,
                                    network.format_version >= 2);
  if (feature < 0) {
    return;
  }
  const std::int16_t* weights =
      network.feature_weights.data() +
      static_cast<std::size_t>(feature) *
          static_cast<std::size_t>(network.hidden);
  for (int index = 0; index < network.hidden; ++index) {
    accumulator.values[static_cast<std::size_t>(index)] +=
        weights[static_cast<std::size_t>(index)];
  }
}

void remove_piece(Accumulator& accumulator, const Network& network, Piece piece,
                  Square square, Color perspective) noexcept {
  const int feature = feature_index(piece, square, perspective,
                                    network.format_version >= 2);
  if (feature < 0) {
    return;
  }
  const std::int16_t* weights =
      network.feature_weights.data() +
      static_cast<std::size_t>(feature) *
          static_cast<std::size_t>(network.hidden);
  for (int index = 0; index < network.hidden; ++index) {
    accumulator.values[static_cast<std::size_t>(index)] -=
        weights[static_cast<std::size_t>(index)];
  }
}

Score evaluate(const Network& network, const Accumulator& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  for (int index = 0; index < network.hidden; ++index) {
    const std::int32_t shifted =
        accumulator.values[static_cast<std::size_t>(index)] >> kActivationShift;
    const std::int32_t activation =
        std::clamp(shifted, 0, kActivationLimit);
    total += static_cast<std::int64_t>(activation) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

Score evaluate(const Network& network,
               const position::Position& position) noexcept {
  Accumulator accumulator;
  reset_accumulator(accumulator, network);
  const Color perspective = position.side_to_move();
  for (int index = 0; index < 64; ++index) {
    const Square square = static_cast<Square>(index);
    const Piece piece = position.piece_on(square);
    if (piece != Piece::None) {
      add_piece(accumulator, network, piece, square, perspective);
    }
  }
  return evaluate(network, accumulator);
}

std::vector<std::uint8_t> serialize(const Network& network) {
  std::vector<std::uint8_t> bytes;
  if (!network.is_loaded()) {
    return bytes;
  }
  bytes.reserve(kHeaderSize + network.feature_weights.size() * 2 +
                network.feature_bias.size() * 2 +
                network.output_weights.size() * 2 + 4 + 4);
  bytes.insert(bytes.end(), kMagic, kMagic + kMagicSize);
  append_u32(bytes, static_cast<std::uint32_t>(network.format_version));
  append_u32(bytes, static_cast<std::uint32_t>(kInputs));
  append_u32(bytes, static_cast<std::uint32_t>(network.hidden));
  for (const std::int16_t value : network.feature_weights) {
    append_i16(bytes, value);
  }
  for (const std::int16_t value : network.feature_bias) {
    append_i16(bytes, value);
  }
  for (const std::int16_t value : network.output_weights) {
    append_i16(bytes, value);
  }
  append_i32(bytes, network.output_bias);
  const std::uint32_t checksum = fnv1a(bytes);
  append_u32(bytes, checksum);
  return bytes;
}

std::optional<Network> deserialize(std::span<const std::uint8_t> bytes) {
  if (bytes.size() < kHeaderSize + 4) {
    return std::nullopt;
  }
  if (std::memcmp(bytes.data(), kMagic, kMagicSize) != 0) {
    return std::nullopt;
  }
  const std::uint32_t version = read_u32(bytes.subspan(kMagicSize));
  if (version != kFormatVersionV1 && version != kFormatVersionV2) {
    return std::nullopt;
  }
  const std::uint32_t inputs =
      read_u32(bytes.subspan(kMagicSize + 4));
  const std::uint32_t hidden =
      read_u32(bytes.subspan(kMagicSize + 8));
  if (inputs != static_cast<std::uint32_t>(kInputs) || hidden == 0 ||
      hidden > static_cast<std::uint32_t>(kMaxHidden)) {
    return std::nullopt;
  }
  const std::size_t weight_count =
      static_cast<std::size_t>(kInputs) * static_cast<std::size_t>(hidden);
  const std::size_t expected_size = kHeaderSize + weight_count * 2 +
                                    static_cast<std::size_t>(hidden) * 2 +
                                    static_cast<std::size_t>(hidden) * 2 + 4 + 4;
  if (bytes.size() != expected_size) {
    return std::nullopt;
  }
  const std::size_t checksum_offset = expected_size - 4;
  const std::uint32_t expected_checksum =
      read_u32(bytes.subspan(checksum_offset));
  if (fnv1a(bytes.first(checksum_offset)) != expected_checksum) {
    return std::nullopt;
  }

  Network network;
  network.hidden = static_cast<int>(hidden);
  network.format_version = static_cast<int>(version);
  network.feature_weights.resize(weight_count);
  network.feature_bias.resize(hidden);
  network.output_weights.resize(hidden);
  std::size_t offset = kHeaderSize;
  for (std::int16_t& value : network.feature_weights) {
    value = static_cast<std::int16_t>(read_u16(bytes.subspan(offset)));
    offset += 2;
  }
  for (std::int16_t& value : network.feature_bias) {
    value = static_cast<std::int16_t>(read_u16(bytes.subspan(offset)));
    offset += 2;
  }
  for (std::int16_t& value : network.output_weights) {
    value = static_cast<std::int16_t>(read_u16(bytes.subspan(offset)));
    offset += 2;
  }
  network.output_bias = static_cast<std::int32_t>(read_u32(bytes.subspan(offset)));
  return network;
}

bool save(const Network& network, std::string_view path) {
  const std::vector<std::uint8_t> bytes = serialize(network);
  if (bytes.empty()) {
    return false;
  }
  std::ofstream out{std::string(path), std::ios::binary | std::ios::trunc};
  if (!out) {
    return false;
  }
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  return static_cast<bool>(out);
}

std::optional<Network> load(std::string_view path) {
  std::ifstream in{std::string(path), std::ios::binary | std::ios::ate};
  if (!in) {
    return std::nullopt;
  }
  const std::streampos end = in.tellg();
  if (end < 0 || static_cast<std::size_t>(end) > kMaxFileSize) {
    return std::nullopt;
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
  in.seekg(0);
  if (!bytes.empty()) {
    in.read(reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    if (!in) {
      return std::nullopt;
    }
  }
  return deserialize(bytes);
}

std::optional<Network> load_embedded() {
  return deserialize(embedded_bytes());
}

}  // namespace trioxide::nnue
