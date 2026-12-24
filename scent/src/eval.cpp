#include "kernels.hpp"

#include "scent/eval.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "trioxide/bitboard.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/types.hpp"
#include "scent/schema.hpp"

namespace scent {

namespace {

using trioxide::types::Color;
using trioxide::types::Piece;
using trioxide::types::PieceType;

constexpr int kMaterialOffset = schema::kMaterialOffset;
constexpr int kTempoRow = schema::kTempoRow;
// The v1 manifest is fixed by validate(); the maximum is 32 piece rows plus
// 12 count rows plus the tempo row. A v2 manifest needs a dynamic buffer.
constexpr int kMaxActiveRows = schema::kMaxActiveRows;

struct ActiveRows {
  std::array<int, kMaxActiveRows> rows{};
  int count = 0;

  void push(int row) {
    if (count < kMaxActiveRows) {
      rows[static_cast<std::size_t>(count++)] = row;
    }
  }
};

int piece_square_row(Piece piece, int square, bool white_perspective) {
  const Color piece_color = trioxide::types::color_of(piece);
  const PieceType type = trioxide::types::type_of(piece);
  const bool own = (piece_color == Color::White) == white_perspective;
  const int relative_square = white_perspective ? square : (square ^ 56);
  switch (type) {
    case PieceType::Pawn:
      return 0 + (own ? 0 : 64) + relative_square;
    case PieceType::Knight:
      return 128 + (own ? 0 : 64) + relative_square;
    case PieceType::Bishop:
      return 128 + (own ? 128 : 192) + relative_square;
    case PieceType::Rook:
      return 384 + (own ? 0 : 64) + relative_square;
    case PieceType::Queen:
      return 384 + (own ? 128 : 192) + relative_square;
    case PieceType::King:
      return 640 + (own ? 0 : 64) + relative_square;
    default:
      return -1;
  }
}

void extract_active_rows(const trioxide::position::Position& position,
                         bool white_perspective, bool with_activity,
                         ActiveRows& active) {
  active.count = 0;
  std::array<int, 12> counts{};
  std::array<std::array<bool, 8>, 2> pawn_files{};
  std::array<std::array<bool, 8>, 2> rook_files{};
  for (int index = 0; index < 64; ++index) {
    const auto square = static_cast<trioxide::types::Square>(index);
    const Piece piece = position.piece_on(square);
    if (piece == Piece::None) {
      continue;
    }
    active.push(piece_square_row(piece, index, white_perspective));
    const bool own = (trioxide::types::color_of(piece) == Color::White) ==
                     white_perspective;
    const int relative_type =
        static_cast<int>(trioxide::types::type_of(piece)) + (own ? 0 : 6);
    ++counts[static_cast<std::size_t>(relative_type)];
    const int color_index =
        trioxide::types::color_of(piece) == Color::White ? 0 : 1;
    const int file = index & 7;
    if (trioxide::types::type_of(piece) == trioxide::types::PieceType::Pawn) {
      pawn_files[static_cast<std::size_t>(color_index)]
                [static_cast<std::size_t>(file)] = true;
    } else if (trioxide::types::type_of(piece) ==
               trioxide::types::PieceType::Rook) {
      rook_files[static_cast<std::size_t>(color_index)]
                [static_cast<std::size_t>(file)] = true;
    }
  }
  for (int type = 0; type < 12; ++type) {
    const int count = std::min(counts[static_cast<std::size_t>(type)], 10);
    active.push(kMaterialOffset + type * 11 + count);
  }
  active.push(kTempoRow);
  if (with_activity) {
    const int own_color = white_perspective ? 0 : 1;
    const int enemy_color = 1 - own_color;
    for (int side = 0; side < 2; ++side) {
      const int color_index = side == 0 ? own_color : enemy_color;
      int semi_open = 0;
      bool rook_semi_open = false;
      for (int file = 0; file < 8; ++file) {
        const bool blocked =
            pawn_files[static_cast<std::size_t>(color_index)]
                      [static_cast<std::size_t>(file)];
        if (!blocked) {
          ++semi_open;
          if (rook_files[static_cast<std::size_t>(color_index)]
                        [static_cast<std::size_t>(file)]) {
            rook_semi_open = true;
          }
        }
      }
      const int bucket = std::min(semi_open, 2);
      active.push(schema::kActivityRowOffset + side * 3 + bucket);
      if (rook_semi_open) {
        active.push(schema::kActivityRowOffset + 6 + side);
      }
    }
  }
}

}  // namespace

int output_bucket(const Network& network,
                  const trioxide::position::Position& position) noexcept {
  const int buckets = static_cast<int>(network.output_buckets);
  if (buckets <= 1) {
    return 0;
  }
  const int pieces = trioxide::bitboard::popcount(position.occupancy());
  int bucket = 0;
  switch (buckets) {
    case 2: bucket = (pieces - 2) / 16; break;
    case 3: bucket = (pieces - 2) / 11; break;
    case 4: bucket = (pieces - 2) / 8; break;
    case 5: bucket = (pieces - 2) / 7; break;
    case 6: bucket = (pieces - 2) / 6; break;
    case 7: bucket = (pieces - 2) / 6; break;
    case 8: bucket = (pieces - 2) / 4; break;
    default: {
      const int divisor = (32 + buckets - 1) / buckets;
      bucket = (pieces - 2) / divisor;
      break;
    }
  }
  return std::clamp(bucket, 0, buckets - 1);
}

struct IncrementalEvaluator::Impl {
  const Network* network = nullptr;
  std::vector<int> row_owner;
  std::vector<int> row_local;
  std::vector<int> concept_offset;
  std::vector<int> concept_hidden;
  std::vector<int> anchor_slot;
  std::vector<std::uint8_t> output_fits_int8;
  int total_hidden = 0;
  int material_owner = -1;
  bool fits_int16 = false;
  bool has_activity_features = false;
  bool has_motif_features = false;
  kernels::DualOutput16Fn dual_output16_fn = nullptr;
  kernels::Row16Fn add_row16_fn = nullptr;
  kernels::Row16Fn subtract_row16_fn = nullptr;

  int depth = 0;
  int capacity = 0;
  std::vector<std::int32_t> stack_acc;
  std::vector<std::array<std::uint8_t, 64>> stack_board;
  std::vector<std::int32_t> scratch_acc;

  struct Change {
    std::uint8_t square = 0;
    std::uint8_t old_piece = 0;
    std::uint8_t new_piece = 0;
  };
  struct Node16 {
    std::array<std::uint64_t, 8> board{};
    std::array<std::uint8_t, 24> counts{};
    std::array<Change, 8> changes{};
    std::uint8_t change_count = 0;
    bool pending = false;
    bool valid = true;
  };
  std::vector<Node16> stack16;
  std::vector<std::int16_t> stack16_acc;
  int capacity16 = 0;

  static constexpr std::size_t kAnchorCacheSize = 1024;
  struct AnchorCacheEntry {
    std::uint64_t signature_a = 0;
    std::uint64_t signature_b = 0;
    std::array<std::int32_t, trioxide::evaluation::kConceptCount> values{};
    bool endgame_override = false;
    bool valid = false;
  };
  using AnchorCache = std::array<AnchorCacheEntry, kAnchorCacheSize>;
  mutable std::unique_ptr<AnchorCache> anchor_cache;

  static std::array<std::uint64_t, 8> board_words(
      const trioxide::position::Position& position) noexcept {
    std::array<std::uint64_t, 8> words{};
    static_assert(sizeof(Piece) == 1);
    std::memcpy(words.data(), position.board().data(), sizeof(words));
    return words;
  }

  static int diff_words(const std::array<std::uint64_t, 8>& old_words,
                        const std::array<std::uint64_t, 8>& new_words,
                        std::array<Change, 8>& changes) noexcept {
    int count = 0;
    for (int word = 0; word < 8; ++word) {
      const std::uint64_t diff = old_words[static_cast<std::size_t>(word)] ^
                                 new_words[static_cast<std::size_t>(word)];
      if (diff == 0) {
        continue;
      }
      for (int byte = 0; byte < 8; ++byte) {
        const int shift = byte * 8;
        if (((diff >> shift) & 0xFFU) == 0) {
          continue;
        }
        const int square = word * 8 + byte;
        const auto old_piece = static_cast<Piece>(
            (old_words[static_cast<std::size_t>(word)] >> shift) & 0xFFU);
        const auto new_piece = static_cast<Piece>(
            (new_words[static_cast<std::size_t>(word)] >> shift) & 0xFFU);
        if (old_piece == new_piece) {
          continue;
        }
        if (count >= 8) {
          return -1;
        }
        changes[static_cast<std::size_t>(count++)] = Change{
            static_cast<std::uint8_t>(square),
            static_cast<std::uint8_t>(old_piece),
            static_cast<std::uint8_t>(new_piece)};
      }
    }
    return count;
  }

  struct StateSignature {
    std::uint64_t a = 0;
    std::uint64_t b = 0;
  };

  static StateSignature state_signature(
      const trioxide::position::Position& position) noexcept {
    const auto words = board_words(position);
    std::uint64_t a = 1469598103934665603ULL;
    std::uint64_t b = 0x9E3779B97F4A7C15ULL;
    for (const std::uint64_t word : words) {
      a = (a ^ word) * 1099511628211ULL;
      b ^= word + 0x9E3779B97F4A7C15ULL + (b << 6) + (b >> 2);
    }
    const std::uint64_t extra =
        static_cast<std::uint64_t>(
            static_cast<unsigned>(position.side_to_move())) |
        (static_cast<std::uint64_t>(
             static_cast<unsigned>(position.castling_rights()))
         << 8) |
        (static_cast<std::uint64_t>(
             static_cast<unsigned>(position.ep_square()))
         << 20);
    a = (a ^ extra) * 1099511628211ULL;
    b ^= extra + 0x9E3779B97F4A7C15ULL + (b << 6) + (b >> 2);
    return {a, b};
  }

  bool stack_top_matches(
      const trioxide::position::Position& position) const noexcept {
    if (depth <= 0) {
      return false;
    }
    const auto words = board_words(position);
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(words.data());
    if (fits_int16) {
      const Node16& node = stack16[static_cast<std::size_t>(depth - 1)];
      return node.valid &&
             std::memcmp(bytes, node.board.data(), sizeof(node.board)) == 0;
    }
    return std::memcmp(
               bytes,
               stack_board[static_cast<std::size_t>(depth - 1)].data(),
               sizeof(std::array<std::uint8_t, 64>)) == 0;
  }

  void bind(const Network& net) {
    network = &net;
    anchor_cache.reset();
    row_owner.assign(net.input_count, -1);
    row_local.assign(net.input_count, 0);
    concept_offset.clear();
    concept_hidden.clear();
    anchor_slot.clear();
    output_fits_int8.clear();
    total_hidden = 0;
    material_owner = -1;
    fits_int16 = true;
    has_activity_features = false;
    has_motif_features = false;
    for (const FeatureGroup& group : net.feature_groups) {
      if (group.extractor_id == kExtractorActivityMotifs) {
        has_activity_features = true;
      }
      if (group.extractor_id >= kExtractorActivityMotifs) {
        has_motif_features = true;
      }
    }
    const kernels::KernelSet& kernel_set = kernels::current_kernels();
    dual_output16_fn = kernel_set.dual_output16;
    add_row16_fn = kernel_set.add_row16;
    subtract_row16_fn = kernel_set.subtract_row16;
    for (std::size_t index = 0; index < net.concepts.size(); ++index) {
      const Concept& block = net.concepts[index];
      concept_offset.push_back(total_hidden);
      concept_hidden.push_back(static_cast<int>(block.hidden));
      int slot = -1;
      for (int bit = 0; bit < trioxide::evaluation::kConceptCount; ++bit) {
        if ((block.anchor_mask & (1u << bit)) != 0) {
          slot = bit;
          break;
        }
      }
      anchor_slot.push_back(slot);
      if (block.hidden > 0 && fits_int16) {
        for (std::size_t unit = 0; unit < block.hidden; ++unit) {
          std::int64_t worst =
              std::abs(static_cast<std::int64_t>(block.feature_bias[unit]));
          for (std::size_t row = 0; row < block.feature_row_count; ++row) {
            worst += std::abs(static_cast<std::int64_t>(
                block.feature_weights[row * block.hidden + unit]));
          }
          if (worst > 32767) {
            fits_int16 = false;
            break;
          }
        }
      }
      for (std::uint32_t row = block.feature_row_offset;
           row < block.feature_row_offset + block.feature_row_count; ++row) {
        if (row < net.input_count) {
          row_owner[static_cast<std::size_t>(row)] =
              static_cast<int>(index);
          row_local[static_cast<std::size_t>(row)] =
              static_cast<int>(row - block.feature_row_offset);
          if (row == static_cast<std::uint32_t>(kMaterialOffset)) {
            material_owner = static_cast<int>(index);
          }
        }
      }
      for (std::uint32_t bucket = 0; bucket < net.output_buckets; ++bucket) {
        bool fits = true;
        const std::int16_t* weights =
            block.output_weights.data() +
            static_cast<std::size_t>(bucket) * 2 * block.hidden;
        const std::size_t count = static_cast<std::size_t>(2) * block.hidden;
        for (std::size_t offset = 0; offset < count; ++offset) {
          if (weights[offset] < -127 || weights[offset] > 127) {
            fits = false;
            break;
          }
        }
        output_fits_int8.push_back(fits ? 1 : 0);
      }
      total_hidden += static_cast<int>(block.hidden);
    }
    depth = 0;
    capacity = 0;
    stack_acc.clear();
    stack_board.clear();
    scratch_acc.assign(static_cast<std::size_t>(2) * total_hidden, 0);
    capacity16 = 0;
    stack16.clear();
    stack16_acc.clear();
  }

  const std::int32_t* slice(const std::int32_t* base, int index) const {
    return base + static_cast<std::size_t>(index) * 2 * total_hidden;
  }

  std::int32_t* slice_mut(std::int32_t* base, int index) const {
    return base + static_cast<std::size_t>(index) * 2 * total_hidden;
  }

  void add_row(const Network& net, std::int32_t* acc, int perspective,
               int row, int sign) {
    if (row < 0 || row >= static_cast<int>(row_owner.size())) {
      return;
    }
    const int owner = row_owner[static_cast<std::size_t>(row)];
    if (owner < 0) {
      return;
    }
    const int hidden = concept_hidden[static_cast<std::size_t>(owner)];
    if (hidden == 0) {
      return;
    }
    const Concept& block = net.concepts[static_cast<std::size_t>(owner)];
    const int local = row_local[static_cast<std::size_t>(row)];
    const std::int16_t* weights =
        block.feature_weights.data() +
        static_cast<std::size_t>(local) * static_cast<std::size_t>(hidden);
    std::int32_t* dst =
        acc + static_cast<std::size_t>(perspective) * total_hidden +
        concept_offset[static_cast<std::size_t>(owner)];
    if (sign >= 0) {
      kernels::add_row(dst, weights, hidden);
    } else {
      kernels::subtract_row(dst, weights, hidden);
    }
  }

  void init_from_position(const Network& net,
                          const trioxide::position::Position& position,
                          std::int32_t* acc) {
    std::fill(acc, acc + static_cast<std::size_t>(2) * total_hidden, 0);
    for (std::size_t index = 0; index < net.concepts.size(); ++index) {
      const Concept& block = net.concepts[index];
      const int hidden = concept_hidden[index];
      if (hidden == 0) {
        continue;
      }
      for (int perspective = 0; perspective < 2; ++perspective) {
        std::int32_t* dst =
            acc + static_cast<std::size_t>(perspective) * total_hidden +
            concept_offset[index];
        for (int unit = 0; unit < hidden; ++unit) {
          dst[unit] = block.feature_bias[static_cast<std::size_t>(unit)];
        }
      }
    }
    for (int perspective = 0; perspective < 2; ++perspective) {
      ActiveRows active;
      extract_active_rows(position, perspective == 0, has_activity_features,
                          active);
      for (int index = 0; index < active.count; ++index) {
        add_row(net, acc, perspective,
                active.rows[static_cast<std::size_t>(index)], 1);
      }
    }
  }

  void recompute_material(const Network& net,
                          const trioxide::position::Position& position,
                          std::int32_t* acc) {
    if (material_owner < 0) {
      return;
    }
    const int hidden =
        concept_hidden[static_cast<std::size_t>(material_owner)];
    if (hidden == 0) {
      return;
    }
    const Concept& block =
        net.concepts[static_cast<std::size_t>(material_owner)];
    for (int perspective = 0; perspective < 2; ++perspective) {
      std::int32_t* dst =
          acc + static_cast<std::size_t>(perspective) * total_hidden +
          concept_offset[static_cast<std::size_t>(material_owner)];
      for (int unit = 0; unit < hidden; ++unit) {
        dst[unit] = block.feature_bias[static_cast<std::size_t>(unit)];
      }
      std::array<int, 12> counts{};
      for (int index = 0; index < 64; ++index) {
        const Piece piece =
            position.piece_on(static_cast<trioxide::types::Square>(index));
        if (piece == Piece::None) {
          continue;
        }
        const bool own = (trioxide::types::color_of(piece) == Color::White) ==
                         (perspective == 0);
        const int relative_type =
            static_cast<int>(trioxide::types::type_of(piece)) + (own ? 0 : 6);
        ++counts[static_cast<std::size_t>(relative_type)];
      }
      for (int type = 0; type < 12; ++type) {
        const int count = std::min(counts[static_cast<std::size_t>(type)], 10);
        add_row(net, acc, perspective,
                kMaterialOffset + type * 11 + count, 1);
      }
    }
  }

  void ensure_capacity(int needed) {
    if (needed <= capacity) {
      return;
    }
    const int new_capacity =
        std::max(needed, capacity == 0 ? 16 : capacity * 2);
    stack_acc.resize(static_cast<std::size_t>(new_capacity) * 2 * total_hidden);
    stack_board.resize(static_cast<std::size_t>(new_capacity));
    capacity = new_capacity;
  }

  void ensure_capacity16(int needed) {
    if (needed <= capacity16) {
      return;
    }
    const int new_capacity =
        std::max(needed, capacity16 == 0 ? 16 : capacity16 * 2);
    stack16_acc.resize(static_cast<std::size_t>(new_capacity) * 2 *
                       total_hidden);
    capacity16 = new_capacity;
  }

  void init_int16_from_position(const Network& net,
                                const trioxide::position::Position& position,
                                std::int16_t* dst) {
    init_from_position(net, position, scratch_acc.data());
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(2) * total_hidden; ++index) {
      dst[index] = static_cast<std::int16_t>(scratch_acc[index]);
    }
  }

  void init_counts16(Node16& node,
                     const trioxide::position::Position& position) {
    node.counts.fill(0);
    for (int index = 0; index < 64; ++index) {
      const Piece piece =
          position.piece_on(static_cast<trioxide::types::Square>(index));
      if (piece == Piece::None) {
        continue;
      }
      const std::size_t type =
          static_cast<std::size_t>(trioxide::types::type_of(piece));
      if (trioxide::types::color_of(piece) == Color::White) {
        node.counts[type] = static_cast<std::uint8_t>(node.counts[type] + 1);
        node.counts[12 + type + 6] =
            static_cast<std::uint8_t>(node.counts[12 + type + 6] + 1);
      } else {
        node.counts[12 + type] =
            static_cast<std::uint8_t>(node.counts[12 + type] + 1);
        node.counts[type + 6] =
            static_cast<std::uint8_t>(node.counts[type + 6] + 1);
      }
    }
  }

  static void apply_count16(Node16& node, Piece piece, int sign) {
    if (piece == Piece::None) {
      return;
    }
    const std::size_t type =
        static_cast<std::size_t>(trioxide::types::type_of(piece));
    if (trioxide::types::color_of(piece) == Color::White) {
      node.counts[type] = static_cast<std::uint8_t>(
          static_cast<int>(node.counts[type]) + sign);
      node.counts[12 + type + 6] = static_cast<std::uint8_t>(
          static_cast<int>(node.counts[12 + type + 6]) + sign);
    } else {
      node.counts[12 + type] = static_cast<std::uint8_t>(
          static_cast<int>(node.counts[12 + type]) + sign);
      node.counts[type + 6] = static_cast<std::uint8_t>(
          static_cast<int>(node.counts[type + 6]) + sign);
    }
  }

  bool materialize16(const Network& net, int index) {
    Node16& node = stack16[static_cast<std::size_t>(index)];
    if (!node.pending) {
      return node.valid;
    }
    if (index <= 0) {
      node.pending = false;
      return node.valid;
    }
    if (!materialize16(net, index - 1)) {
      node.pending = false;
      node.valid = false;
      return false;
    }
    const Node16& parent = stack16[static_cast<std::size_t>(index - 1)];
    const int change_count = diff_words(parent.board, node.board, node.changes);
    if (change_count < 0) {
      node.pending = false;
      node.valid = false;
      return false;
    }
    node.change_count = static_cast<std::uint8_t>(change_count);
    node.counts = parent.counts;
    for (int change_index = 0; change_index < node.change_count;
         ++change_index) {
      const Change& change =
          node.changes[static_cast<std::size_t>(change_index)];
      if (change.old_piece != static_cast<std::uint8_t>(Piece::None)) {
        apply_count16(node, static_cast<Piece>(change.old_piece), -1);
      }
      if (change.new_piece != static_cast<std::uint8_t>(Piece::None)) {
        apply_count16(node, static_cast<Piece>(change.new_piece), 1);
      }
    }
    const bool counts_changed =
        std::memcmp(parent.counts.data(), node.counts.data(),
                    node.counts.size()) != 0;
    const std::size_t stride =
        static_cast<std::size_t>(2) * static_cast<std::size_t>(total_hidden);
    std::int16_t* dst_base =
        stack16_acc.data() + static_cast<std::size_t>(index) * stride;
    const std::int16_t* src_base =
        stack16_acc.data() + static_cast<std::size_t>(index - 1) * stride;
    std::memcpy(dst_base, src_base,
                stride * sizeof(std::int16_t));
    for (int perspective = 0; perspective < 2; ++perspective) {
      const auto apply_row = [&](int row, int sign) {
        if (row < 0 || row >= static_cast<int>(row_owner.size())) {
          return;
        }
        const int owner = row_owner[static_cast<std::size_t>(row)];
        if (owner < 0) {
          return;
        }
        const int hidden = concept_hidden[static_cast<std::size_t>(owner)];
        if (hidden == 0) {
          return;
        }
        const Concept& block = net.concepts[static_cast<std::size_t>(owner)];
        const int local = row_local[static_cast<std::size_t>(row)];
        const std::int16_t* weights =
            block.feature_weights.data() +
            static_cast<std::size_t>(local) *
                static_cast<std::size_t>(hidden);
        std::int16_t* dst =
            dst_base + static_cast<std::size_t>(perspective) * total_hidden +
            concept_offset[static_cast<std::size_t>(owner)];
        if (sign >= 0) {
          add_row16_fn(dst, weights, hidden);
        } else {
          subtract_row16_fn(dst, weights, hidden);
        }
      };
      for (int change_index = 0; change_index < node.change_count;
           ++change_index) {
        const Change& change =
            node.changes[static_cast<std::size_t>(change_index)];
        const Piece old_piece = static_cast<Piece>(change.old_piece);
        const Piece new_piece = static_cast<Piece>(change.new_piece);
        if (old_piece != Piece::None) {
          apply_row(piece_square_row(old_piece, change.square,
                                     perspective == 0),
                    -1);
        }
        if (new_piece != Piece::None) {
          apply_row(piece_square_row(new_piece, change.square,
                                     perspective == 0),
                    1);
        }
      }
      const int count_base = perspective * 12;
      if (counts_changed) {
        for (int relative_type = 0; relative_type < 12; ++relative_type) {
          const int old_bucket = std::min<int>(
              parent.counts[static_cast<std::size_t>(count_base +
                                                     relative_type)],
              10);
          const int new_bucket = std::min<int>(
              node.counts[static_cast<std::size_t>(count_base +
                                                   relative_type)],
              10);
          if (old_bucket != new_bucket) {
            apply_row(kMaterialOffset + relative_type * 11 + old_bucket, -1);
            apply_row(kMaterialOffset + relative_type * 11 + new_bucket, 1);
          }
        }
      }
    }
    node.valid = true;
    node.pending = false;
    return true;
  }

  std::int32_t residual_from_acc16(const Network& net,
                                   std::size_t concept_index, int bucket,
                                   const std::int16_t* stm,
                                   const std::int16_t* ntm) const {
    const Concept& block = net.concepts[concept_index];
    if (block.hidden == 0 ||
        (block.active_buckets & (1u << bucket)) == 0) {
      return 0;
    }
    const int hidden = concept_hidden[concept_index];
    const int offset = concept_offset[concept_index];
    const std::int16_t* outputs =
        block.output_weights.data() +
        static_cast<std::size_t>(bucket) * 2 * static_cast<std::size_t>(hidden);
    const std::size_t fit_index =
        concept_index * static_cast<std::size_t>(net.output_buckets) +
        static_cast<std::size_t>(bucket);
    const bool fits_int8 =
        fit_index < output_fits_int8.size() && output_fits_int8[fit_index] != 0;
    return dual_output16_fn(
        stm + offset, ntm + offset, outputs, hidden,
        block.output_bias[static_cast<std::size_t>(bucket)], net.eval_scale_q8,
        block.residual_bound_cp[static_cast<std::size_t>(bucket)], fits_int8);
  }

  std::int32_t score_from_acc16(
      const Network& net, const trioxide::position::Position& position,
      const std::int16_t* acc, std::uint32_t disabled_mask,
      const trioxide::evaluation::ConceptBreakdown& breakdown,
      bool anchors_enabled, bool kpk_override_enabled, int bucket) const {
    if (breakdown.endgame_override && kpk_override_enabled) {
      return kpk_endgame_score(net, breakdown, disabled_mask);
    }
    const int perspective_index =
        position.side_to_move() == Color::White ? 0 : 1;
    const std::int16_t* stm =
        acc + static_cast<std::size_t>(perspective_index) * total_hidden;
    const std::int16_t* ntm =
        acc + static_cast<std::size_t>(1 - perspective_index) * total_hidden;
    std::int64_t pre_scale = 0;
    for (std::size_t index = 0; index < net.concepts.size(); ++index) {
      if ((disabled_mask & (1u << index)) != 0) {
        continue;
      }
      std::int32_t anchor = 0;
      if (anchors_enabled && anchor_slot[index] >= 0) {
        anchor = breakdown.values[static_cast<std::size_t>(anchor_slot[index])];
      }
      pre_scale += static_cast<std::int64_t>(anchor) +
                   residual_from_acc16(net, index, bucket, stm, ntm);
    }
    if (anchors_enabled && net.anchor_parameters.eval_scale_permille != 0) {
      pre_scale = pre_scale * net.anchor_parameters.eval_scale_permille / 1000;
    }
    return static_cast<std::int32_t>(pre_scale);
  }

  std::int32_t residual_from_acc(const Network& net, std::size_t concept_index,
                                 int bucket, const std::int32_t* stm,
                                 const std::int32_t* ntm) const {
    const Concept& block = net.concepts[concept_index];
    if (block.hidden == 0 ||
        (block.active_buckets & (1u << bucket)) == 0) {
      return 0;
    }
    const int hidden = concept_hidden[concept_index];
    const int offset = concept_offset[concept_index];
    const std::int16_t* outputs =
        block.output_weights.data() +
        static_cast<std::size_t>(bucket) * 2 * static_cast<std::size_t>(hidden);
    const std::size_t fit_index =
        concept_index * static_cast<std::size_t>(net.output_buckets) +
        static_cast<std::size_t>(bucket);
    const bool fits_int8 =
        fit_index < output_fits_int8.size() && output_fits_int8[fit_index] != 0;
    return kernels::dual_output(
        stm + offset, ntm + offset, outputs, hidden,
        block.output_bias[static_cast<std::size_t>(bucket)], net.eval_scale_q8,
        block.residual_bound_cp[static_cast<std::size_t>(bucket)], fits_int8);
  }

  trioxide::evaluation::ConceptBreakdown compute_breakdown(
      const Network& net, const trioxide::position::Position& position,
      bool anchors_enabled) const {
    if (!anchors_enabled) {
      return {};
    }
    if (!anchor_cache) {
      anchor_cache = std::make_unique<AnchorCache>();
    }
    const StateSignature signature = state_signature(position);
    const std::size_t slot =
        static_cast<std::size_t>(signature.a ^ signature.b) &
        (kAnchorCacheSize - 1);
    AnchorCacheEntry& entry = (*anchor_cache)[slot];
    if (entry.valid && entry.signature_a == signature.a &&
        entry.signature_b == signature.b) {
      trioxide::evaluation::ConceptBreakdown cached;
      cached.values = entry.values;
      cached.endgame_override = entry.endgame_override;
      return cached;
    }
    const trioxide::evaluation::ConceptBreakdown breakdown =
        trioxide::evaluation::evaluate_breakdown(position,
                                                 net.anchor_parameters);
    entry.signature_a = signature.a;
    entry.signature_b = signature.b;
    entry.values = breakdown.values;
    entry.endgame_override = breakdown.endgame_override;
    entry.valid = true;
    return breakdown;
  }

  EvaluationTrace build_trace(const Network& net,
                              const trioxide::position::Position& position,
                              const std::int32_t* acc,
                              std::uint32_t disabled_mask) const {
    EvaluationTrace trace;
    trace.disabled_mask = disabled_mask;
    trace.bucket = output_bucket(net, position);
    const bool anchors_enabled = (net.flags & kFlagAnchorsEnabled) != 0;
    const bool kpk_override_enabled = (net.flags & kFlagKpkOverride) != 0;
    const trioxide::evaluation::ConceptBreakdown breakdown =
        compute_breakdown(net, position, anchors_enabled);
    trace.kpk_override = breakdown.endgame_override && kpk_override_enabled;
    trace.concepts.reserve(net.concepts.size());
    const int perspective_index =
        position.side_to_move() == Color::White ? 0 : 1;
    const std::int32_t* stm =
        acc + static_cast<std::size_t>(perspective_index) * total_hidden;
    const std::int32_t* ntm =
        acc + static_cast<std::size_t>(1 - perspective_index) * total_hidden;
    std::int64_t pre_scale = 0;
    for (std::size_t index = 0; index < net.concepts.size(); ++index) {
      const Concept& block = net.concepts[index];
      ConceptTrace entry;
      entry.name = std::string(block.name_view());
      if (anchors_enabled && anchor_slot[index] >= 0) {
        entry.anchor =
            breakdown.values[static_cast<std::size_t>(anchor_slot[index])];
      }
      entry.bound =
          block.residual_bound_cp[static_cast<std::size_t>(trace.bucket)];
      entry.disabled = (disabled_mask & (1u << index)) != 0;
      if (trace.kpk_override) {
        entry.residual = 0;
        entry.term = entry.disabled ? 0 : entry.anchor;
      } else if (entry.disabled) {
        entry.residual = 0;
        entry.term = 0;
      } else {
        entry.residual =
            residual_from_acc(net, index, trace.bucket, stm, ntm);
        entry.term = entry.anchor + entry.residual;
      }
      pre_scale += entry.term;
      trace.concepts.push_back(std::move(entry));
    }
    trace.pre_scale_total = static_cast<std::int32_t>(pre_scale);
    if (trace.kpk_override) {
      trace.score = trace.pre_scale_total;
    } else if (anchors_enabled &&
               net.anchor_parameters.eval_scale_permille != 0) {
      trace.score = static_cast<std::int32_t>(
          pre_scale * net.anchor_parameters.eval_scale_permille / 1000);
    } else {
      trace.score = trace.pre_scale_total;
    }
    return trace;
  }

  std::int32_t kpk_endgame_score(
      const Network& net,
      const trioxide::evaluation::ConceptBreakdown& breakdown,
      std::uint32_t disabled_mask) const {
    const int slot = static_cast<int>(trioxide::evaluation::Concept::Endgame);
    for (std::size_t index = 0; index < net.concepts.size(); ++index) {
      if (anchor_slot[index] == slot) {
        if ((disabled_mask & (1u << index)) != 0) {
          return 0;
        }
        return breakdown.values[static_cast<std::size_t>(slot)];
      }
    }
    return breakdown.values[static_cast<std::size_t>(slot)];
  }

  std::int32_t score_from_acc(
      const Network& net, const trioxide::position::Position& position,
      const std::int32_t* acc, std::uint32_t disabled_mask,
      const trioxide::evaluation::ConceptBreakdown& breakdown,
      bool anchors_enabled, bool kpk_override_enabled, int bucket) const {
    if (breakdown.endgame_override && kpk_override_enabled) {
      return kpk_endgame_score(net, breakdown, disabled_mask);
    }
    const int perspective_index =
        position.side_to_move() == Color::White ? 0 : 1;
    const std::int32_t* stm =
        acc + static_cast<std::size_t>(perspective_index) * total_hidden;
    const std::int32_t* ntm =
        acc + static_cast<std::size_t>(1 - perspective_index) * total_hidden;
    std::int64_t pre_scale = 0;
    for (std::size_t index = 0; index < net.concepts.size(); ++index) {
      if ((disabled_mask & (1u << index)) != 0) {
        continue;
      }
      std::int32_t anchor = 0;
      if (anchors_enabled && anchor_slot[index] >= 0) {
        anchor = breakdown.values[static_cast<std::size_t>(anchor_slot[index])];
      }
      pre_scale += static_cast<std::int64_t>(anchor) +
                   residual_from_acc(net, index, bucket, stm, ntm);
    }
    if (anchors_enabled && net.anchor_parameters.eval_scale_permille != 0) {
      pre_scale = pre_scale * net.anchor_parameters.eval_scale_permille / 1000;
    }
    return static_cast<std::int32_t>(pre_scale);
  }
};

IncrementalEvaluator::IncrementalEvaluator()
    : impl_(std::make_unique<Impl>()) {}
IncrementalEvaluator::~IncrementalEvaluator() = default;

void IncrementalEvaluator::bind(const Network& network) {
  impl_->bind(network);
}

void IncrementalEvaluator::reset() { impl_ = std::make_unique<Impl>(); }

bool IncrementalEvaluator::stack_active() const noexcept {
  return impl_->depth > 0;
}

int IncrementalEvaluator::depth() const noexcept { return impl_->depth; }

void IncrementalEvaluator::push_root(
    const Network& network, const trioxide::position::Position& position) {
  if (impl_->network != &network) {
    impl_->bind(network);
  }
  if (impl_->fits_int16) {
    if (impl_->stack16.empty()) {
      impl_->stack16.resize(1);
    }
    impl_->ensure_capacity16(1);
    Impl::Node16& root = impl_->stack16[0];
    root = Impl::Node16{};
    root.board = Impl::board_words(position);
    impl_->init_int16_from_position(network, position,
                                    impl_->stack16_acc.data());
    impl_->init_counts16(root, position);
    root.pending = false;
    impl_->depth = 1;
    return;
  }
  impl_->ensure_capacity(1);
  impl_->depth = 1;
  std::int32_t* acc = impl_->slice_mut(impl_->stack_acc.data(), 0);
  impl_->init_from_position(network, position, acc);
  for (int index = 0; index < 64; ++index) {
    const Piece piece =
        position.piece_on(static_cast<trioxide::types::Square>(index));
    impl_->stack_board[0][static_cast<std::size_t>(index)] =
        static_cast<std::uint8_t>(piece);
  }
}

void IncrementalEvaluator::push_child(
    const Network& network, const trioxide::position::Position& position) {
  if (impl_->depth == 0) {
    push_root(network, position);
    return;
  }
  if (impl_->network != &network) {
    impl_->bind(network);
    push_root(network, position);
    return;
  }
  if (impl_->fits_int16) {
    if (static_cast<int>(impl_->stack16.size()) <= impl_->depth) {
      impl_->stack16.resize(static_cast<std::size_t>(impl_->depth) + 1);
    }
    impl_->ensure_capacity16(impl_->depth + 1);
    Impl::Node16& child =
        impl_->stack16[static_cast<std::size_t>(impl_->depth)];
    child.board = Impl::board_words(position);
    child.change_count = 0;
    child.pending = true;
    child.valid = true;
    ++impl_->depth;
    return;
  }
  const int parent_index = impl_->depth - 1;
  impl_->ensure_capacity(impl_->depth + 1);
  const std::int32_t* parent =
      impl_->slice(impl_->stack_acc.data(), parent_index);
  std::int32_t* child =
      impl_->slice_mut(impl_->stack_acc.data(), impl_->depth);
  std::memcpy(child, parent,
              static_cast<std::size_t>(2) * impl_->total_hidden *
                  sizeof(std::int32_t));
  const auto& parent_board =
      impl_->stack_board[static_cast<std::size_t>(parent_index)];
  auto& child_board =
      impl_->stack_board[static_cast<std::size_t>(impl_->depth)];
  std::array<int, 13> piece_delta{};
  for (int index = 0; index < 64; ++index) {
    const Piece old_piece = static_cast<Piece>(
        parent_board[static_cast<std::size_t>(index)]);
    const Piece new_piece =
        position.piece_on(static_cast<trioxide::types::Square>(index));
    if (old_piece == new_piece) {
      continue;
    }
    if (old_piece != Piece::None) {
      --piece_delta[static_cast<std::size_t>(old_piece)];
      for (int perspective = 0; perspective < 2; ++perspective) {
        const int row =
            piece_square_row(old_piece, index, perspective == 0);
        impl_->add_row(network, child, perspective, row, -1);
      }
    }
    if (new_piece != Piece::None) {
      ++piece_delta[static_cast<std::size_t>(new_piece)];
      for (int perspective = 0; perspective < 2; ++perspective) {
        const int row =
            piece_square_row(new_piece, index, perspective == 0);
        impl_->add_row(network, child, perspective, row, 1);
      }
    }
  }
  bool counts_changed = false;
  for (const int delta : piece_delta) {
    if (delta != 0) {
      counts_changed = true;
      break;
    }
  }
  if (counts_changed) {
    impl_->recompute_material(network, position, child);
  }
  for (int index = 0; index < 64; ++index) {
    const Piece piece =
        position.piece_on(static_cast<trioxide::types::Square>(index));
    child_board[static_cast<std::size_t>(index)] =
        static_cast<std::uint8_t>(piece);
  }
  ++impl_->depth;
}

void IncrementalEvaluator::pop() {
  if (impl_->depth > 0) {
    --impl_->depth;
  }
}

std::int32_t IncrementalEvaluator::evaluate(
    const Network& network, const trioxide::position::Position& position,
    std::uint32_t disabled_mask) {
  if (impl_->network != &network) {
    impl_->bind(network);
  }
  const bool anchors_enabled = (network.flags & kFlagAnchorsEnabled) != 0;
  const bool kpk_override_enabled = (network.flags & kFlagKpkOverride) != 0;
  const trioxide::evaluation::ConceptBreakdown breakdown =
      impl_->compute_breakdown(network, position, anchors_enabled);
  const int bucket = output_bucket(network, position);
  if (breakdown.endgame_override && kpk_override_enabled) {
    return impl_->kpk_endgame_score(network, breakdown, disabled_mask);
  }
  if (impl_->depth > 0 && impl_->network == &network &&
      !impl_->has_motif_features) {
    if (impl_->fits_int16) {
      if (impl_->materialize16(network, impl_->depth - 1) &&
          impl_->stack_top_matches(position)) {
        const std::int16_t* acc =
            impl_->stack16_acc.data() +
            static_cast<std::size_t>(impl_->depth - 1) * 2 *
                impl_->total_hidden;
        return impl_->score_from_acc16(network, position, acc, disabled_mask,
                                       breakdown, anchors_enabled,
                                       kpk_override_enabled, bucket);
      }
    } else if (impl_->stack_top_matches(position)) {
      const std::int32_t* acc = impl_->slice(
          impl_->stack_acc.data(), impl_->depth - 1);
      return impl_->score_from_acc(network, position, acc, disabled_mask,
                                   breakdown, anchors_enabled,
                                   kpk_override_enabled, bucket);
    }
  }
  impl_->init_from_position(network, position, impl_->scratch_acc.data());
  return impl_->score_from_acc(network, position, impl_->scratch_acc.data(),
                               disabled_mask, breakdown, anchors_enabled,
                               kpk_override_enabled, bucket);
}
EvaluationTrace IncrementalEvaluator::trace(
    const Network& network, const trioxide::position::Position& position,
    std::uint32_t disabled_mask) {
  if (impl_->network != &network) {
    impl_->bind(network);
  }
  const std::int32_t* acc = nullptr;
  if (impl_->depth > 0 && impl_->network == &network &&
      !impl_->has_motif_features) {
    if (impl_->fits_int16) {
      if (impl_->materialize16(network, impl_->depth - 1) &&
          impl_->stack_top_matches(position)) {
        const std::int16_t* source =
            impl_->stack16_acc.data() +
            static_cast<std::size_t>(impl_->depth - 1) * 2 *
                impl_->total_hidden;
        for (std::size_t index = 0;
             index < static_cast<std::size_t>(2) * impl_->total_hidden;
             ++index) {
          impl_->scratch_acc[index] = source[index];
        }
        acc = impl_->scratch_acc.data();
      }
    } else if (impl_->stack_top_matches(position)) {
      acc = impl_->slice(impl_->stack_acc.data(), impl_->depth - 1);
    }
  }
  if (acc == nullptr) {
    impl_->init_from_position(network, position, impl_->scratch_acc.data());
    acc = impl_->scratch_acc.data();
  }
  return impl_->build_trace(network, position, acc, disabled_mask);
}

EvaluationTrace evaluate_trace(const Network& network,
                               const trioxide::position::Position& position,
                               std::uint32_t disabled_mask) {
  thread_local IncrementalEvaluator evaluator;
  return evaluator.trace(network, position, disabled_mask);
}

std::int32_t evaluate(const Network& network,
                      const trioxide::position::Position& position,
                      std::uint32_t disabled_mask) {
  thread_local IncrementalEvaluator evaluator;
  return evaluator.evaluate(network, position, disabled_mask);
}

std::string format_trace(const Network& network,
                         const EvaluationTrace& trace) {
  std::ostringstream out;
  out << "SCENT trace: bucket=" << trace.bucket << "/"
      << network.output_buckets;
  if (trace.kpk_override) {
    out << " kpk_override";
  }
  if (trace.disabled_mask != 0) {
    out << " disabled_mask=0x" << std::hex << trace.disabled_mask << std::dec;
  }
  out << "\n";
  out << "concept      anchor  residual  bound   term\n";
  for (const ConceptTrace& block : trace.concepts) {
    char line[128];
    std::snprintf(line, sizeof(line), "%-12s %7d %9d %6d %6d%s\n",
                  block.name.c_str(), block.anchor, block.residual,
                  block.bound, block.term,
                  block.disabled ? "  (disabled)" : "");
    out << line;
  }
  out << "pre_scale_total " << trace.pre_scale_total << "\n";
  out << "score " << trace.score << "\n";
  return out.str();
}

}  // namespace scent
