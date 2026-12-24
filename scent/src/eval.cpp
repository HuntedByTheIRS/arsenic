#include "scent/eval.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <sstream>

#include "trioxide/bitboard.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/types.hpp"

namespace scent {

namespace {

using trioxide::types::Color;
using trioxide::types::Piece;
using trioxide::types::PieceType;

constexpr int kPieceSquareRows = 768;
constexpr int kMaterialOffset = 768;
constexpr int kMaterialRows = 132;
constexpr int kTempoRow = 900;

bool concept_owns_row(const Concept& block, int row) noexcept {
  return row >= static_cast<int>(block.feature_row_offset) &&
         row < static_cast<int>(block.feature_row_offset +
                                block.feature_row_count);
}

std::vector<int> active_feature_rows(
    const trioxide::position::Position& position, Color perspective) {
  std::vector<int> rows;
  rows.reserve(48);
  std::array<int, 12> counts{};
  for (int index = 0; index < 64; ++index) {
    const auto square = static_cast<trioxide::types::Square>(index);
    const Piece piece = position.piece_on(square);
    if (piece == Piece::None) {
      continue;
    }
    const Color piece_color = trioxide::types::color_of(piece);
    const PieceType type = trioxide::types::type_of(piece);
    const bool own = piece_color == perspective;
    const int type_index = static_cast<int>(type);
    const int relative_square =
        perspective == Color::White ? index : (index ^ 56);
    int row = 0;
    switch (type) {
      case PieceType::Pawn:
        row = 0 + (own ? 0 : 64) + relative_square;
        break;
      case PieceType::Knight:
        row = 128 + (own ? 0 : 64) + relative_square;
        break;
      case PieceType::Bishop:
        row = 128 + (own ? 128 : 192) + relative_square;
        break;
      case PieceType::Rook:
        row = 384 + (own ? 0 : 64) + relative_square;
        break;
      case PieceType::Queen:
        row = 384 + (own ? 128 : 192) + relative_square;
        break;
      case PieceType::King:
        row = 640 + (own ? 0 : 64) + relative_square;
        break;
      default:
        break;
    }
    rows.push_back(row);
    const int relative_type = type_index + (own ? 0 : 6);
    ++counts[static_cast<std::size_t>(relative_type)];
  }
  for (int type = 0; type < 12; ++type) {
    const int count = std::min(counts[static_cast<std::size_t>(type)], 10);
    rows.push_back(kMaterialOffset + type * 11 + count);
  }
  rows.push_back(kTempoRow);
  return rows;
}

int clamp_bound(std::int64_t value, std::int32_t bound) {
  const std::int64_t clamped =
      std::clamp(value, -static_cast<std::int64_t>(bound),
                 static_cast<std::int64_t>(bound));
  return static_cast<int>(clamped);
}

std::int32_t concept_residual(const Concept& block, int bucket,
                              const std::vector<int>& stm_rows,
                              const std::vector<int>& ntm_rows,
                              std::uint32_t eval_scale_q8) {
  if (block.hidden == 0 ||
      (block.active_buckets & (1u << bucket)) == 0) {
    return 0;
  }
  const int hidden = static_cast<int>(block.hidden);
  std::vector<std::int32_t> stm(static_cast<std::size_t>(hidden));
  std::vector<std::int32_t> ntm(static_cast<std::size_t>(hidden));
  for (int index = 0; index < hidden; ++index) {
    stm[static_cast<std::size_t>(index)] =
        block.feature_bias[static_cast<std::size_t>(index)];
    ntm[static_cast<std::size_t>(index)] =
        block.feature_bias[static_cast<std::size_t>(index)];
  }
  const auto accumulate = [&](const std::vector<int>& rows,
                              std::vector<std::int32_t>& accumulator) {
    for (const int row : rows) {
      if (!concept_owns_row(block, row)) {
        continue;
      }
      const std::uint32_t local_row =
          static_cast<std::uint32_t>(row) - block.feature_row_offset;
      const std::int16_t* weights =
          block.feature_weights.data() +
          static_cast<std::size_t>(local_row) * block.hidden;
      for (int index = 0; index < hidden; ++index) {
        accumulator[static_cast<std::size_t>(index)] +=
            weights[static_cast<std::size_t>(index)];
      }
    }
  };
  accumulate(stm_rows, stm);
  accumulate(ntm_rows, ntm);

  const std::int16_t* outputs =
      block.output_weights.data() +
      static_cast<std::size_t>(bucket) * 2 * block.hidden;
  std::int64_t total = 0;
  for (int index = 0; index < hidden; ++index) {
    const auto activate = [](std::int32_t value) {
      const std::int32_t clamped = std::clamp(value, 0, 255);
      return static_cast<std::int64_t>(clamped) * clamped;
    };
    total += activate(stm[static_cast<std::size_t>(index)]) *
             outputs[static_cast<std::size_t>(index)];
    total += activate(ntm[static_cast<std::size_t>(index)]) *
             outputs[static_cast<std::size_t>(block.hidden) +
                     static_cast<std::size_t>(index)];
  }
  total /= 255;
  total += block.output_bias[static_cast<std::size_t>(bucket)];
  total *= static_cast<std::int64_t>(eval_scale_q8);
  total /= 255 * 64 * 256;
  return clamp_bound(total,
                     block.residual_bound_cp[static_cast<std::size_t>(bucket)]);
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

EvaluationTrace evaluate_trace(const Network& network,
                               const trioxide::position::Position& position,
                               std::uint32_t disabled_mask) {
  EvaluationTrace trace;
  trace.disabled_mask = disabled_mask;
  trace.bucket = output_bucket(network, position);
  const bool anchors_enabled =
      (network.flags & kFlagAnchorsEnabled) != 0;
  const bool kpk_override_enabled =
      (network.flags & kFlagKpkOverride) != 0;
  trioxide::evaluation::ConceptBreakdown breakdown;
  if (anchors_enabled) {
    breakdown = trioxide::evaluation::evaluate_breakdown(
        position, network.anchor_parameters);
  }
  if (breakdown.endgame_override && kpk_override_enabled) {
    trace.kpk_override = true;
  }
  const Color stm = position.side_to_move();
  std::vector<int> stm_rows;
  std::vector<int> ntm_rows;
  if (!trace.kpk_override) {
    stm_rows = active_feature_rows(position, stm);
    ntm_rows = active_feature_rows(position, trioxide::types::opposite(stm));
  }
  std::int64_t pre_scale = 0;
  trace.concepts.reserve(network.concepts.size());
  for (std::size_t index = 0; index < network.concepts.size(); ++index) {
    const Concept& block = network.concepts[index];
    ConceptTrace entry;
    entry.name = std::string(block.name_view());
    int anchor_slot = -1;
    for (int bit = 0; bit < trioxide::evaluation::kConceptCount; ++bit) {
      if ((block.anchor_mask & (1u << bit)) != 0) {
        anchor_slot = bit;
        break;
      }
    }
    if (anchors_enabled && anchor_slot >= 0) {
      entry.anchor =
          breakdown.values[static_cast<std::size_t>(anchor_slot)];
    }
    entry.bound = block.residual_bound_cp[
        static_cast<std::size_t>(trace.bucket)];
    entry.disabled = (disabled_mask & (1u << index)) != 0;
    if (trace.kpk_override) {
      entry.residual = 0;
      entry.term = entry.disabled ? 0 : entry.anchor;
    } else if (entry.disabled) {
      entry.residual = 0;
      entry.term = 0;
    } else {
      entry.residual = concept_residual(block, trace.bucket, stm_rows,
                                        ntm_rows, network.eval_scale_q8);
      entry.term = entry.anchor + entry.residual;
    }
    pre_scale += entry.term;
    trace.concepts.push_back(std::move(entry));
  }
  trace.pre_scale_total = static_cast<std::int32_t>(pre_scale);
  if (trace.kpk_override) {
    trace.score = trace.pre_scale_total;
  } else if (anchors_enabled &&
             network.anchor_parameters.eval_scale_permille != 0) {
    trace.score = static_cast<std::int32_t>(
        pre_scale * network.anchor_parameters.eval_scale_permille / 1000);
  } else {
    trace.score = trace.pre_scale_total;
  }
  return trace;
}

std::int32_t evaluate(const Network& network,
                      const trioxide::position::Position& position) {
  return evaluate_trace(network, position).score;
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
