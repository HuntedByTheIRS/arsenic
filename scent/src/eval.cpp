#include "kernels.hpp"

#include "scent/eval.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "trioxide/bitboard.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/types.hpp"

namespace scent {

namespace {

using trioxide::types::Color;
using trioxide::types::Piece;
using trioxide::types::PieceType;

constexpr int kMaterialOffset = 768;
constexpr int kTempoRow = 900;
// The v1 manifest is fixed by validate(); the maximum is 32 piece rows plus
// 12 count rows plus the tempo row. A v2 manifest needs a dynamic buffer.
constexpr int kMaxActiveRows = 64;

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
                         bool white_perspective, ActiveRows& active) {
  active.count = 0;
  std::array<int, 12> counts{};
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
  }
  for (int type = 0; type < 12; ++type) {
    const int count = std::min(counts[static_cast<std::size_t>(type)], 10);
    active.push(kMaterialOffset + type * 11 + count);
  }
  active.push(kTempoRow);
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

  int depth = 0;
  int capacity = 0;
  std::vector<std::int32_t> stack_acc;
  std::vector<std::array<std::uint8_t, 64>> stack_board;
  std::vector<std::int32_t> scratch_acc;

  void bind(const Network& net) {
    network = &net;
    row_owner.assign(net.input_count, -1);
    row_local.assign(net.input_count, 0);
    concept_offset.clear();
    concept_hidden.clear();
    anchor_slot.clear();
    output_fits_int8.clear();
    total_hidden = 0;
    material_owner = -1;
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
      extract_active_rows(position, perspective == 0, active);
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
    return trioxide::evaluation::evaluate_breakdown(
        position, net.anchor_parameters);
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
  const bool anchors_enabled = (network.flags & kFlagAnchorsEnabled) != 0;
  const bool kpk_override_enabled = (network.flags & kFlagKpkOverride) != 0;
  const trioxide::evaluation::ConceptBreakdown breakdown =
      impl_->compute_breakdown(network, position, anchors_enabled);
  const int bucket = output_bucket(network, position);
  if (breakdown.endgame_override && kpk_override_enabled) {
    return impl_->kpk_endgame_score(network, breakdown, disabled_mask);
  }
  if (impl_->depth > 0 && impl_->network == &network) {
    const std::int32_t* acc = impl_->slice(
        impl_->stack_acc.data(), impl_->depth - 1);
    return impl_->score_from_acc(network, position, acc, disabled_mask,
                                 breakdown, anchors_enabled,
                                 kpk_override_enabled, bucket);
  }
  if (impl_->network != &network) {
    impl_->bind(network);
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
  if (impl_->depth > 0) {
    acc = impl_->slice(impl_->stack_acc.data(), impl_->depth - 1);
  } else {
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
