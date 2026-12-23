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
constexpr std::size_t kDualHeaderSize = kHeaderSize + 2 * sizeof(std::uint32_t);
constexpr std::size_t kV5HeaderSize =
    kDualHeaderSize + sizeof(std::uint32_t) +
    static_cast<std::size_t>(kKingBucketLayoutSize);
// A 16-bucket 1024-wide network is about 25 MB; the cap leaves room for
// future versions while keeping a hostile length field from forcing a huge
// allocation.
constexpr std::size_t kMaxFileSize = 64 * 1024 * 1024;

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
  const int buckets =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? network.king_buckets
          : 1;
  std::array<std::int32_t, kInputs> weights{};
  const auto hidden = static_cast<std::size_t>(network.hidden);
  for (int unit = 0; unit < network.hidden; ++unit) {
    const std::int64_t bias =
        network.feature_bias[static_cast<std::size_t>(unit)];
    for (int bucket = 0; bucket < buckets; ++bucket) {
      for (int feature = 0; feature < kInputs; ++feature) {
        const std::size_t row =
            static_cast<std::size_t>(bucket) * static_cast<std::size_t>(kInputs) +
            static_cast<std::size_t>(feature);
        weights[static_cast<std::size_t>(feature)] =
            network.feature_weights[row * hidden +
                                    static_cast<std::size_t>(unit)];
      }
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
        const std::size_t row =
            static_cast<std::size_t>(bucket) * static_cast<std::size_t>(kInputs) +
            static_cast<std::size_t>(feature);
        weights[static_cast<std::size_t>(feature)] =
            network.feature_weights[row * hidden +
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

int mirrored_king_index(Square relative_king_square) noexcept {
  const int square_value = static_cast<int>(relative_king_square);
  if (square_value < 0 || square_value >= 64) {
    return -1;
  }
  const int file = square_value & 7;
  const int rank = square_value >> 3;
  return rank * 4 + std::min(file, 7 - file);
}

std::array<std::uint8_t, kKingBucketLayoutSize>
make_uniform_king_bucket_layout(int king_buckets) noexcept {
  std::array<std::uint8_t, kKingBucketLayoutSize> layout{};
  if (king_buckets <= 0) {
    return layout;
  }
  for (int index = 0; index < kKingBucketLayoutSize; ++index) {
    layout[static_cast<std::size_t>(index)] = static_cast<std::uint8_t>(
        index * king_buckets / kKingBucketLayoutSize);
  }
  return layout;
}

BucketContext king_bucket_context(const Network& network, Color perspective,
                                  Square king_square) noexcept {
  BucketContext context;
  if (network.format_version != static_cast<int>(kFormatVersionV5)) {
    return context;
  }
  const int square_value = static_cast<int>(king_square);
  if (square_value < 0 || square_value >= 64) {
    return context;
  }
  const int relative_square =
      perspective == Color::White ? square_value : (square_value ^ 56);
  const int file = relative_square & 7;
  context.flip = file > 3 ? 7 : 0;
  const int index =
      mirrored_king_index(static_cast<Square>(relative_square));
  if (index < 0) {
    return context;
  }
  const int bucket =
      network.king_bucket_layout[static_cast<std::size_t>(index)];
  if (bucket < 0 || bucket >= network.king_buckets) {
    return context;
  }
  context.bucket = bucket;
  return context;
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
  // Piece values fit in the low nibble of each byte, so a byte is nonzero
  // when its low nibble has any bit set. Fold each word into one bit per
  // changed square, then walk only the set bits.
  constexpr std::uint64_t kByteLowBits = 0x0F0F0F0F0F0F0F0FULL;
  constexpr std::uint64_t kSquareBits = 0x0101010101010101ULL;
  constexpr std::uint64_t kGatherMagic = 0x0102040810204080ULL;
  std::uint64_t square_mask = 0;
  for (int word = 0; word < 8; ++word) {
    const std::uint64_t diff =
        old_words[static_cast<std::size_t>(word)] ^
        new_words[static_cast<std::size_t>(word)];
    const std::uint64_t low = diff & kByteLowBits;
    const std::uint64_t nonzero =
        (low | (low >> 1) | (low >> 2) | (low >> 3)) & kSquareBits;
    const std::uint64_t bits =
        (nonzero * kGatherMagic) >> 56;
    square_mask |= bits << (word * 8);
  }
  int count = 0;
  while (square_mask != 0) {
    const int square = std::countr_zero(square_mask);
    square_mask &= square_mask - 1;
    const std::size_t word = static_cast<std::size_t>(square >> 3);
    const int shift = (square & 7) * 8;
    const auto old_piece = static_cast<Piece>(
        (old_words[word] >> shift) & 0xFFU);
    const auto new_piece = static_cast<Piece>(
        (new_words[word] >> shift) & 0xFFU);
    changes[count] = FeatureChange{old_piece,
                                   static_cast<Square>(square), false};
    count += old_piece != Piece::None ? 1 : 0;
    changes[count] = FeatureChange{new_piece,
                                   static_cast<Square>(square), true};
    count += new_piece != Piece::None ? 1 : 0;
  }
  return count;
}

}  // namespace

inline int output_bucket_for(const Network& network,
                             const position::Position& position) noexcept {
  const int buckets =
      network.output_buckets > 0 ? network.output_buckets : 1;
  if (buckets <= 1) {
    return 0;
  }
  const int pieces = bitboard::popcount(position.occupancy());
  int bucket = 0;
  switch (buckets) {
    case 2:
      bucket = (pieces - 2) / 16;
      break;
    case 3:
      bucket = (pieces - 2) / 11;
      break;
    case 4:
      bucket = (pieces - 2) / 8;
      break;
    case 5:
      bucket = (pieces - 2) / 7;
      break;
    case 6:
      bucket = (pieces - 2) / 6;
      break;
    case 7:
      bucket = (pieces - 2) / 6;
      break;
    case 8:
      bucket = (pieces - 2) / 4;
      break;
    default: {
      const int divisor = (32 + buckets - 1) / buckets;
      bucket = (pieces - 2) / divisor;
      break;
    }
  }
  return std::clamp(bucket, 0, buckets - 1);
}

namespace {

bool is_dual_version(int version) noexcept {
  return version == static_cast<int>(kFormatVersionV4) ||
         version == static_cast<int>(kFormatVersionV5);
}

int finny_slot(const BucketContext& context) noexcept {
  const int slot = context.bucket * 2 + (context.flip != 0 ? 1 : 0);
  if (slot < 0 || slot >= static_cast<int>(kMaxKingBuckets) * 2) {
    return 0;
  }
  return slot;
}

}  // namespace

Score evaluate(const Network& network,
               const position::Position& position) noexcept {
  if (is_dual_version(network.format_version)) {
    Accumulator white;
    Accumulator black;
    reset_accumulator(white, network);
    reset_accumulator(black, network);
    const bool v5 =
        network.format_version == static_cast<int>(kFormatVersionV5);
    const Square white_king = position.king_square(Color::White);
    const Square black_king = position.king_square(Color::Black);
    for (int index = 0; index < 64; ++index) {
      const Square square = static_cast<Square>(index);
      const Piece piece = position.piece_on(square);
      if (piece != Piece::None) {
        if (v5) {
          add_piece(white, network, piece, square, Color::White, white_king);
          add_piece(black, network, piece, square, Color::Black, black_king);
        } else {
          add_piece(white, network, piece, square, Color::White);
          add_piece(black, network, piece, square, Color::Black);
        }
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

namespace {

int board_change_list(const std::array<std::uint64_t, 8>& words,
                      FeatureChange* changes) noexcept {
  const std::array<std::uint64_t, 8> empty{};
  return diff_board_words(empty, words, changes);
}

}  // namespace

void IncrementalEvaluator::bind(const Network& network) noexcept {
  network_ = &network;
  initialized_ = false;
  finny_ready_ = false;
  depth_ = 0;
  stack16_active_ = false;
}

void IncrementalEvaluator::reset() noexcept {
  network_ = nullptr;
  initialized_ = false;
  finny_ready_ = false;
  depth_ = 0;
  stack16_active_ = false;
}

void IncrementalEvaluator::ensure_finny_ready() noexcept {
  if (finny_ready_) {
    return;
  }
  for (auto& perspective : finny32_) {
    for (auto& entry : perspective) {
      entry.ready = false;
    }
  }
  for (auto& perspective : finny16_) {
    for (auto& entry : perspective) {
      entry.ready = false;
    }
  }
  finny_ready_ = true;
}

void IncrementalEvaluator::refresh_finny32(
    Accumulator& target, const Network& network, Color perspective,
    Square king_square, const std::array<std::uint64_t, 8>& words) noexcept {
  ensure_finny_ready();
  const int perspective_index = perspective == Color::White ? 0 : 1;
  const BucketContext context =
      king_bucket_context(network, perspective, king_square);
  FinnyEntry32& entry =
      finny32_[static_cast<std::size_t>(perspective_index)]
              [static_cast<std::size_t>(finny_slot(context))];
  if (!entry.ready) {
    reset_accumulator(entry.accumulator, network);
    entry.board.fill(0);
    entry.ready = true;
  }
  FeatureChange changes[128];
  const int count = diff_board_words(entry.board, words, changes);
  if (count > 0) {
    update_accumulator(entry.accumulator, network, perspective, king_square,
                       changes, count);
  }
  entry.board = words;
  target = entry.accumulator;
}

void IncrementalEvaluator::refresh_finny16(
    Accumulator16& target, const Network& network, Color perspective,
    Square king_square, const std::array<std::uint64_t, 8>& words) noexcept {
  ensure_finny_ready();
  const int perspective_index = perspective == Color::White ? 0 : 1;
  const BucketContext context =
      king_bucket_context(network, perspective, king_square);
  FinnyEntry16& entry =
      finny16_[static_cast<std::size_t>(perspective_index)]
              [static_cast<std::size_t>(finny_slot(context))];
  if (!entry.ready) {
    reset_accumulator(entry.accumulator, network);
    entry.board.fill(0);
    entry.ready = true;
  }
  FeatureChange changes[128];
  const int count = diff_board_words(entry.board, words, changes);
  if (count > 0) {
    update_accumulator(entry.accumulator, network, perspective, king_square,
                       changes, count);
  }
  entry.board = words;
  target = entry.accumulator;
}

void IncrementalEvaluator::push_root(
    const Network& network, const position::Position& position) noexcept {
  if (network_ != &network) {
    initialized_ = false;
    finny_ready_ = false;
  }
  network_ = &network;
  depth_ = 0;
  stack16_active_ = network.accumulator_fits_int16;
  if (!network.is_loaded()) {
    return;
  }
  const std::array<std::uint64_t, 8> words = board_words_of(position);
  const bool v5 =
      network.format_version == static_cast<int>(kFormatVersionV5);
  Square white_king = Square::None;
  Square black_king = Square::None;
  BucketContext white_bucket{};
  BucketContext black_bucket{};
  if (v5) {
    white_king = position.king_square(Color::White);
    black_king = position.king_square(Color::Black);
    white_bucket = king_bucket_context(network, Color::White, white_king);
    black_bucket = king_bucket_context(network, Color::Black, black_king);
  }
  if (stack16_active_) {
    if (stack16_.empty()) {
      stack16_.resize(1);
    }
    NodeState16& root = stack16_.front();
    root.board = words;
    root.white_bucket = white_bucket;
    root.black_bucket = black_bucket;
    root.pending = false;
    if (v5) {
      refresh_finny16(root.white, network, Color::White, white_king, words);
      refresh_finny16(root.black, network, Color::Black, black_king, words);
    } else {
      reset_accumulator(root.white, network);
      reset_accumulator(root.black, network);
      FeatureChange changes[64];
      const int count = board_change_list(words, changes);
      update_accumulators(root.white, root.black, network, changes, count);
    }
  } else {
    if (stack_.empty()) {
      stack_.resize(1);
    }
    NodeState& root = stack_.front();
    root.board = words;
    root.white_bucket = white_bucket;
    root.black_bucket = black_bucket;
    if (v5) {
      refresh_finny32(root.white, network, Color::White, white_king, words);
      refresh_finny32(root.black, network, Color::Black, black_king, words);
    } else {
      reset_accumulator(root.white, network);
      reset_accumulator(root.black, network);
      FeatureChange changes[64];
      const int count = board_change_list(words, changes);
      update_accumulators(root.white, root.black, network, changes, count);
    }
  }
  depth_ = 1;
}

void IncrementalEvaluator::materialize16(std::size_t index,
                                         const Network& network) noexcept {
  if (!stack16_[index].pending) {
    return;
  }
  if (index > 0) {
    materialize16(index - 1, network);
  }
  const NodeState16& parent = stack16_[index - 1];
  NodeState16& node = stack16_[index];
  FeatureChange changes[128];
  const int count = diff_board_words(parent.board, node.board, changes);
  update_accumulators(node.white, node.black, parent.white, parent.black,
                      network, changes, count);
  node.pending = false;
}

void IncrementalEvaluator::push_child(
    const Network& network, const position::Position& position) noexcept {
  if (depth_ == 0) {
    push_root(network, position);
    return;
  }
  if (network_ != &network) {
    return;
  }
  const bool v5 =
      network.format_version == static_cast<int>(kFormatVersionV5);
  if (stack16_active_ && !v5) {
    if (stack16_.size() <= depth_) {
      stack16_.resize(depth_ + 1);
    }
    NodeState16& child = stack16_[depth_];
    std::memcpy(child.board.data(), position.board().data(),
                sizeof(child.board));
    child.white_bucket = BucketContext{};
    child.black_bucket = BucketContext{};
    child.pending = true;
    ++depth_;
    return;
  }
  const std::array<std::uint64_t, 8> words = board_words_of(position);
  Square white_king = Square::None;
  Square black_king = Square::None;
  BucketContext white_bucket{};
  BucketContext black_bucket{};
  if (v5) {
    white_king = position.king_square(Color::White);
    black_king = position.king_square(Color::Black);
    white_bucket = king_bucket_context(network, Color::White, white_king);
    black_bucket = king_bucket_context(network, Color::Black, black_king);
  }
  FeatureChange changes[128];
  if (stack16_active_) {
    if (stack16_.size() <= depth_) {
      stack16_.resize(depth_ + 1);
    }
    NodeState16& child = stack16_[depth_];
    child.board = words;
    child.white_bucket = white_bucket;
    child.black_bucket = black_bucket;
    if (!v5) {
      child.pending = true;
      ++depth_;
      return;
    }
    child.pending = false;
    const NodeState16& parent = stack16_[depth_ - 1];
    const int count = diff_board_words(parent.board, words, changes);
    if (v5) {
      const bool white_same = white_bucket == parent.white_bucket;
      const bool black_same = black_bucket == parent.black_bucket;
      if (white_same && black_same) {
        update_accumulators(child.white, child.black, parent.white,
                            parent.black, network, changes, count,
                            white_king, black_king);
      } else {
        if (white_same) {
          child.white = parent.white;
          if (count > 0) {
            update_accumulator(child.white, network, Color::White, white_king,
                               changes, count);
          }
        } else {
          refresh_finny16(child.white, network, Color::White, white_king,
                          words);
        }
        if (black_same) {
          child.black = parent.black;
          if (count > 0) {
            update_accumulator(child.black, network, Color::Black, black_king,
                               changes, count);
          }
        } else {
          refresh_finny16(child.black, network, Color::Black, black_king,
                          words);
        }
      }
    } else {
      update_accumulators(child.white, child.black, parent.white, parent.black,
                          network, changes, count);
    }
    child.board = words;
    child.white_bucket = white_bucket;
    child.black_bucket = black_bucket;
  } else {
    if (stack_.size() <= depth_) {
      stack_.resize(depth_ + 1);
    }
    const NodeState& parent = stack_[depth_ - 1];
    NodeState& child = stack_[depth_];
    const int count = diff_board_words(parent.board, words, changes);
    if (v5) {
      const bool white_same = white_bucket == parent.white_bucket;
      const bool black_same = black_bucket == parent.black_bucket;
      if (white_same && black_same) {
        update_accumulators(child.white, child.black, parent.white,
                            parent.black, network, changes, count,
                            white_king, black_king);
      } else {
        if (white_same) {
          child.white = parent.white;
          if (count > 0) {
            update_accumulator(child.white, network, Color::White, white_king,
                               changes, count);
          }
        } else {
          refresh_finny32(child.white, network, Color::White, white_king,
                          words);
        }
        if (black_same) {
          child.black = parent.black;
          if (count > 0) {
            update_accumulator(child.black, network, Color::Black, black_king,
                               changes, count);
          }
        } else {
          refresh_finny32(child.black, network, Color::Black, black_king,
                          words);
        }
      }
    } else {
      update_accumulators(child.white, child.black, parent.white, parent.black,
                          network, changes, count);
    }
    child.board = words;
    child.white_bucket = white_bucket;
    child.black_bucket = black_bucket;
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
    const bool white_to_move = position.side_to_move() == Color::White;
    if (stack16_active_) {
      if (stack16_[depth_ - 1].pending) {
        materialize16(depth_ - 1, network);
      }
      const NodeState16& node = stack16_[depth_ - 1];
      const Accumulator16& active = white_to_move ? node.white : node.black;
      if (is_dual_version(network.format_version)) {
        const Accumulator16& other = white_to_move ? node.black : node.white;
        return evaluate_dual(network, active, other,
                             output_bucket_for(network, position));
      }
      return trioxide::nnue::evaluate(network, active);
    }
    const NodeState& node = stack_[depth_ - 1];
    const Accumulator& active = white_to_move ? node.white : node.black;
    if (is_dual_version(network.format_version)) {
      const Accumulator& other = white_to_move ? node.black : node.white;
      return evaluate_dual(network, active, other,
                           output_bucket_for(network, position));
    }
    return trioxide::nnue::evaluate(network, active);
  }
  const std::array<std::uint64_t, 8> words = board_words_of(position);
  const bool v5 =
      network.format_version == static_cast<int>(kFormatVersionV5);
  Square white_king = Square::None;
  Square black_king = Square::None;
  BucketContext white_bucket{};
  BucketContext black_bucket{};
  if (v5) {
    white_king = position.king_square(Color::White);
    black_king = position.king_square(Color::Black);
    white_bucket = king_bucket_context(network, Color::White, white_king);
    black_bucket = king_bucket_context(network, Color::Black, black_king);
  }
  if (!initialized_ || network_ != &network) {
    if (!network.is_loaded()) {
      return 0;
    }
    if (network_ != &network) {
      finny_ready_ = false;
    }
    network_ = &network;
    if (v5) {
      refresh_finny32(white_, network, Color::White, white_king, words);
      refresh_finny32(black_, network, Color::Black, black_king, words);
    } else {
      reset_accumulator(white_, network);
      reset_accumulator(black_, network);
      FeatureChange changes[64];
      const int count = board_change_list(words, changes);
      update_accumulators(white_, black_, network, changes, count);
    }
    board_ = words;
    contexts_[0] = white_bucket;
    contexts_[1] = black_bucket;
    initialized_ = true;
  } else if (words != board_) {
    FeatureChange changes[128];
    const int count = diff_board_words(board_, words, changes);
    if (v5) {
      const bool white_same = white_bucket == contexts_[0];
      const bool black_same = black_bucket == contexts_[1];
      if (white_same && black_same) {
        if (count > 0) {
          update_accumulators(white_, black_, network, changes, count,
                              white_king, black_king);
        }
      } else {
        if (white_same) {
          if (count > 0) {
            update_accumulator(white_, network, Color::White, white_king,
                               changes, count);
          }
        } else {
          refresh_finny32(white_, network, Color::White, white_king, words);
        }
        if (black_same) {
          if (count > 0) {
            update_accumulator(black_, network, Color::Black, black_king,
                               changes, count);
          }
        } else {
          refresh_finny32(black_, network, Color::Black, black_king, words);
        }
      }
    } else if (count > 0) {
      update_accumulators(white_, black_, network, changes, count);
    }
    board_ = words;
    contexts_[0] = white_bucket;
    contexts_[1] = black_bucket;
  }
  const Accumulator& active =
      position.side_to_move() == Color::White ? white_ : black_;
  if (is_dual_version(network.format_version)) {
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
  const bool dual = network.format_version == static_cast<int>(kFormatVersionV4) ||
                    network.format_version == static_cast<int>(kFormatVersionV5);
  const bool v5 =
      network.format_version == static_cast<int>(kFormatVersionV5);
  const std::size_t header_size =
      kHeaderSize + (dual ? 8 : 0) +
      (v5 ? sizeof(std::uint32_t) + kKingBucketLayoutSize : 0);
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
  if (v5) {
    append_u32(bytes, static_cast<std::uint32_t>(network.king_buckets));
    for (const std::uint8_t bucket : network.king_bucket_layout) {
      bytes.push_back(bucket);
    }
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
  const bool dual = version == kFormatVersionV4 || version == kFormatVersionV5;
  const bool v5 = version == kFormatVersionV5;
  if (version != kFormatVersionV1 && version != kFormatVersionV2 &&
      !dual) {
    return std::nullopt;
  }
  const std::size_t header_size =
      kHeaderSize + (dual ? 8 : 0) +
      (v5 ? sizeof(std::uint32_t) + kKingBucketLayoutSize : 0);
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
  std::uint32_t king_buckets = 1;
  std::array<std::uint8_t, kKingBucketLayoutSize> king_bucket_layout{};
  if (v5) {
    king_buckets = read_u32(bytes.subspan(kDualHeaderSize));
    if (king_buckets == 0 ||
        king_buckets > static_cast<std::uint32_t>(kMaxKingBuckets)) {
      return std::nullopt;
    }
    const std::size_t layout_offset = kDualHeaderSize + 4;
    for (std::size_t index = 0; index < kKingBucketLayoutSize; ++index) {
      king_bucket_layout[index] = bytes[layout_offset + index];
    }
    if (!is_valid_king_bucket_layout(king_bucket_layout,
                                     static_cast<int>(king_buckets))) {
      return std::nullopt;
    }
  }
  const std::size_t feature_buckets = v5 ? king_buckets : 1;
  const std::size_t weight_count =
      static_cast<std::size_t>(kInputs) * feature_buckets *
      static_cast<std::size_t>(hidden);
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
  network.king_buckets = static_cast<int>(king_buckets);
  network.king_bucket_layout = king_bucket_layout;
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
