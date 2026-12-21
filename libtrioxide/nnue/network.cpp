#include "trioxide/nnue.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "trioxide/bitboard.hpp"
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

constexpr int kMaxPositionPieces = 32;

// Conservative bound over any position with at most 32 pieces: each hidden
// unit can select up to 32 distinct feature rows. The largest possible sum is
// the bias plus the 32 largest positive weights; the smallest is the bias plus
// the 32 most negative weights.
bool compute_accumulator_fits_int16(const Network& network) noexcept {
  if (network.hidden <= 0) {
    return false;
  }
  constexpr int kTerms = kInputs < kMaxPositionPieces ? kInputs
                                                       : kMaxPositionPieces;
  std::array<std::int32_t, kInputs> weights{};
  const auto hidden = static_cast<std::size_t>(network.hidden);
  for (int unit = 0; unit < network.hidden; ++unit) {
    for (int feature = 0; feature < kInputs; ++feature) {
      weights[static_cast<std::size_t>(feature)] =
          network.feature_weights[static_cast<std::size_t>(feature) * hidden +
                                  static_cast<std::size_t>(unit)];
    }
    const std::int64_t bias =
        network.feature_bias[static_cast<std::size_t>(unit)];
    std::nth_element(weights.begin(), weights.begin() + kTerms,
                     weights.end(), std::greater<std::int32_t>{});
    std::int64_t maximum = bias;
    for (int index = 0; index < kTerms; ++index) {
      const std::int32_t weight = weights[static_cast<std::size_t>(index)];
      if (weight <= 0) {
        break;
      }
      maximum += weight;
    }
    for (int feature = 0; feature < kInputs; ++feature) {
      weights[static_cast<std::size_t>(feature)] =
          network.feature_weights[static_cast<std::size_t>(feature) * hidden +
                                  static_cast<std::size_t>(unit)];
    }
    std::nth_element(weights.begin(), weights.begin() + kTerms,
                     weights.end());
    std::int64_t minimum = bias;
    for (int index = 0; index < kTerms; ++index) {
      const std::int32_t weight = weights[static_cast<std::size_t>(index)];
      if (weight >= 0) {
        break;
      }
      minimum += weight;
    }
    if (maximum > 32767 || minimum < -32768) {
      return false;
    }
  }
  return true;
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

namespace {

std::array<std::uint64_t, 8> board_words_of(
    const position::Position& position) noexcept {
  std::array<std::uint64_t, 8> words{};
  std::memcpy(words.data(), position.board().data(), sizeof(words));
  return words;
}

int diff_board_words(const std::array<std::uint64_t, 8>& old_words,
                     const std::array<std::uint64_t, 8>& new_words,
                     FeatureChange* changes) noexcept {
  int count = 0;
  for (int word = 0; word < 8; ++word) {
    std::uint64_t diff = new_words[static_cast<std::size_t>(word)] ^
                         old_words[static_cast<std::size_t>(word)];
    while (diff != 0) {
      const int offset = std::countr_zero(diff);
      const int byte = offset >> 3;
      const int shift = byte * 8;
      const auto old_piece = static_cast<Piece>(
          (old_words[static_cast<std::size_t>(word)] >> shift) & 0xFFU);
      const auto new_piece = static_cast<Piece>(
          (new_words[static_cast<std::size_t>(word)] >> shift) & 0xFFU);
      const int square = word * 8 + byte;
      if (old_piece != Piece::None) {
        changes[count++] = FeatureChange{old_piece,
                                        static_cast<Square>(square), false};
      }
      if (new_piece != Piece::None) {
        changes[count++] = FeatureChange{new_piece,
                                        static_cast<Square>(square), true};
      }
      diff &= ~(std::uint64_t{0xFF} << shift);
    }
  }
  return count;
}

}  // namespace

int output_bucket_for(const Network& network,
                      const position::Position& position) noexcept {
  const int buckets =
      network.output_buckets > 0 ? network.output_buckets : 1;
  if (buckets <= 1) {
    return 0;
  }
  const int divisor = (32 + buckets - 1) / buckets;
  const int pieces = bitboard::popcount(position.occupancy());
  const int bucket = (pieces - 2) / divisor;
  return std::clamp(bucket, 0, buckets - 1);
}

Score evaluate(const Network& network,
               const position::Position& position) noexcept {
  if (network.format_version ==
      static_cast<int>(kFormatVersionV4)) {
    Accumulator white;
    Accumulator black;
    reset_accumulator(white, network);
    reset_accumulator(black, network);
    for (int index = 0; index < 64; ++index) {
      const Square square = static_cast<Square>(index);
      const Piece piece = position.piece_on(square);
      if (piece != Piece::None) {
        add_piece(white, network, piece, square, Color::White);
        add_piece(black, network, piece, square, Color::Black);
      }
    }
    const bool white_to_move = position.side_to_move() == Color::White;
    const Accumulator& stm = white_to_move ? white : black;
    const Accumulator& ntm = white_to_move ? black : white;
    return evaluate_dual(network, stm, ntm,
                         output_bucket_for(network, position));
  }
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

void IncrementalEvaluator::bind(const Network& network) noexcept {
  network_ = &network;
  initialized_ = false;
  depth_ = 0;
  stack16_active_ = false;
}

void IncrementalEvaluator::reset() noexcept {
  network_ = nullptr;
  initialized_ = false;
  depth_ = 0;
  stack16_active_ = false;
}

void IncrementalEvaluator::push_root(
    const Network& network, const position::Position& position) noexcept {
  network_ = &network;
  depth_ = 0;
  stack16_active_ = network.accumulator_fits_int16;
  if (!network.is_loaded()) {
    return;
  }
  const std::array<std::uint64_t, 8> words = board_words_of(position);
  FeatureChange changes[64];
  int count = 0;
  const auto& current_board = position.board();
  for (int index = 0; index < 64; ++index) {
    const Piece piece = current_board[static_cast<std::size_t>(index)];
    if (piece != Piece::None) {
      changes[count++] = FeatureChange{piece, static_cast<Square>(index), true};
    }
  }
  if (stack16_active_) {
    if (stack16_.empty()) {
      stack16_.resize(1);
    }
    NodeState16& root = stack16_.front();
    reset_accumulator(root.white, network);
    reset_accumulator(root.black, network);
    root.board = words;
    update_accumulators(root.white, root.black, network, changes, count);
  } else {
    if (stack_.empty()) {
      stack_.resize(1);
    }
    NodeState& root = stack_.front();
    reset_accumulator(root.white, network);
    reset_accumulator(root.black, network);
    root.board = words;
    update_accumulators(root.white, root.black, network, changes, count);
  }
  depth_ = 1;
}

void IncrementalEvaluator::push_child(
    const Network& network, const position::Position& position) noexcept {
  if (depth_ == 0) {
    push_root(network, position);
    return;
  }
  if (!network.is_loaded() || network_ != &network) {
    return;
  }
  const std::array<std::uint64_t, 8> words = board_words_of(position);
  FeatureChange changes[128];
  if (stack16_active_) {
    if (stack16_.size() <= depth_) {
      stack16_.resize(depth_ + 1);
    }
    const NodeState16& parent = stack16_[depth_ - 1];
    NodeState16& child = stack16_[depth_];
    const int count = diff_board_words(parent.board, words, changes);
    update_accumulators(child.white, child.black, parent.white, parent.black,
                        network, changes, count);
    child.board = words;
  } else {
    if (stack_.size() <= depth_) {
      stack_.resize(depth_ + 1);
    }
    const NodeState& parent = stack_[depth_ - 1];
    NodeState& child = stack_[depth_];
    const int count = diff_board_words(parent.board, words, changes);
    update_accumulators(child.white, child.black, parent.white, parent.black,
                        network, changes, count);
    child.board = words;
  }
  ++depth_;
}

void IncrementalEvaluator::pop() noexcept {
  if (depth_ > 0) {
    --depth_;
  }
}

Score IncrementalEvaluator::evaluate(
    const Network& network, const position::Position& position) noexcept {
  if (depth_ > 0 && network_ == &network) {
    if (!network.is_loaded()) {
      return 0;
    }
    const bool white_to_move = position.side_to_move() == Color::White;
    if (stack16_active_) {
      const NodeState16& node = stack16_[depth_ - 1];
      const Accumulator16& active = white_to_move ? node.white : node.black;
      if (network.format_version == static_cast<int>(kFormatVersionV4)) {
        const Accumulator16& other = white_to_move ? node.black : node.white;
        return evaluate_dual(network, active, other,
                             output_bucket_for(network, position));
      }
      return trioxide::nnue::evaluate(network, active);
    }
    const NodeState& node = stack_[depth_ - 1];
    const Accumulator& active = white_to_move ? node.white : node.black;
    if (network.format_version == static_cast<int>(kFormatVersionV4)) {
      const Accumulator& other = white_to_move ? node.black : node.white;
      return evaluate_dual(network, active, other,
                           output_bucket_for(network, position));
    }
    return trioxide::nnue::evaluate(network, active);
  }
  const auto& current_board = position.board();
  const std::array<std::uint64_t, 8> words = board_words_of(position);
  if (!initialized_ || network_ != &network) {
    if (!network.is_loaded()) {
      return 0;
    }
    network_ = &network;
    reset_accumulator(white_, network);
    reset_accumulator(black_, network);
    FeatureChange changes[64];
    int count = 0;
    for (int index = 0; index < 64; ++index) {
      const Piece piece = current_board[static_cast<std::size_t>(index)];
      if (piece != Piece::None) {
        changes[count++] = FeatureChange{piece, static_cast<Square>(index),
                                         true};
      }
    }
    board_ = words;
    update_accumulators(white_, black_, network, changes, count);
    initialized_ = true;
  } else if (words != board_) {
    FeatureChange changes[128];
    const int count = diff_board_words(board_, words, changes);
    board_ = words;
    if (count > 0) {
      update_accumulators(white_, black_, network, changes, count);
    }
  }
  const Accumulator& active =
      position.side_to_move() == Color::White ? white_ : black_;
  if (network.format_version ==
      static_cast<int>(kFormatVersionV4)) {
    const Accumulator& other =
        position.side_to_move() == Color::White ? black_ : white_;
    return evaluate_dual(network, active, other,
                         output_bucket_for(network, position));
  }
  return trioxide::nnue::evaluate(network, active);
}

std::vector<std::uint8_t> serialize(const Network& network) {
  std::vector<std::uint8_t> bytes;
  if (!network.is_loaded()) {
    return bytes;
  }
  const bool dual =
      network.format_version == static_cast<int>(kFormatVersionV4);
  const std::size_t header_size = kHeaderSize + (dual ? 8 : 0);
  bytes.reserve(header_size + network.feature_weights.size() * 2 +
                network.feature_bias.size() * 2 +
                network.output_weights.size() * 2 +
                (dual ? network.output_biases.size() * 4 : 4) + 4);
  bytes.insert(bytes.end(), kMagic, kMagic + kMagicSize);
  append_u32(bytes, static_cast<std::uint32_t>(network.format_version));
  append_u32(bytes, static_cast<std::uint32_t>(kInputs));
  append_u32(bytes, static_cast<std::uint32_t>(network.hidden));
  if (dual) {
    append_u32(bytes, static_cast<std::uint32_t>(network.output_buckets));
    append_u32(bytes, static_cast<std::uint32_t>(network.eval_scale));
  }
  for (const std::int16_t value : network.feature_weights) {
    append_i16(bytes, value);
  }
  for (const std::int16_t value : network.feature_bias) {
    append_i16(bytes, value);
  }
  for (const std::int16_t value : network.output_weights) {
    append_i16(bytes, value);
  }
  if (dual) {
    for (const std::int32_t bias : network.output_biases) {
      append_i32(bytes, bias);
    }
  } else {
    append_i32(bytes, network.output_bias);
  }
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
  const bool dual = version == kFormatVersionV4;
  if (version != kFormatVersionV1 && version != kFormatVersionV2 &&
      !dual) {
    return std::nullopt;
  }
  const std::size_t header_size = kHeaderSize + (dual ? 8 : 0);
  if (bytes.size() < header_size + 4) {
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
  std::uint32_t buckets = 1;
  std::uint32_t eval_scale = kDualEvalScaleQ8;
  if (dual) {
    buckets = read_u32(bytes.subspan(kHeaderSize));
    eval_scale = read_u32(bytes.subspan(kHeaderSize + 4));
    if (buckets == 0 ||
        buckets > static_cast<std::uint32_t>(kMaxOutputBuckets) ||
        eval_scale == 0) {
      return std::nullopt;
    }
  }
  const std::size_t weight_count =
      static_cast<std::size_t>(kInputs) * static_cast<std::size_t>(hidden);
  const std::size_t output_count =
      static_cast<std::size_t>(hidden) *
      (dual ? 2 * static_cast<std::size_t>(buckets) : 1);
  const std::size_t bias_bytes =
      dual ? static_cast<std::size_t>(buckets) * 4 : 4;
  const std::size_t expected_size =
      header_size + weight_count * 2 +
      static_cast<std::size_t>(hidden) * 2 + output_count * 2 +
      bias_bytes + 4;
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
  network.output_buckets = static_cast<int>(buckets);
  network.eval_scale = static_cast<int>(eval_scale);
  network.feature_weights.resize(weight_count);
  network.feature_bias.resize(hidden);
  network.output_weights.resize(output_count);
  std::size_t offset = header_size;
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
  bool fits_int8 = true;
  for (const std::int16_t value : network.output_weights) {
    if (value < -127 || value > 127) {
      fits_int8 = false;
      break;
    }
  }
  network.output_weights_fit_int8 = fits_int8;
  network.accumulator_fits_int16 = compute_accumulator_fits_int16(network);
  if (dual) {
    network.output_biases.resize(buckets);
    for (std::int32_t& bias : network.output_biases) {
      bias = static_cast<std::int32_t>(read_u32(bytes.subspan(offset)));
      offset += 4;
    }
  } else {
    network.output_bias =
        static_cast<std::int32_t>(read_u32(bytes.subspan(offset)));
  }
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
