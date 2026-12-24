#include "scent/format.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <utility>

#include "trioxide/evaluation.hpp"

namespace scent {

namespace {

class Writer {
 public:
  std::vector<std::uint8_t> bytes;

  void u8(std::uint8_t value) { bytes.push_back(value); }

  void u16(std::uint16_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value & 0xFF));
    bytes.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFF));
  }

  void u32(std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
      bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFF));
    }
  }

  void i32(std::int32_t value) {
    u32(static_cast<std::uint32_t>(value));
  }

  void i16(std::int16_t value) {
    u16(static_cast<std::uint16_t>(value));
  }

  void u64(std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
      bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFF));
    }
  }

  void raw(const void* data, std::size_t size) {
    const auto* begin = static_cast<const std::uint8_t*>(data);
    bytes.insert(bytes.end(), begin, begin + size);
  }
};

class Reader {
 public:
  explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  bool ok() const { return ok_; }
  std::size_t remaining() const { return bytes_.size() - offset_; }
  bool at_end() const { return offset_ == bytes_.size(); }

  std::uint8_t u8() {
    if (!require(1)) {
      return 0;
    }
    return bytes_[offset_++];
  }

  std::uint16_t u16() {
    if (!require(2)) {
      return 0;
    }
    std::uint16_t value = static_cast<std::uint16_t>(bytes_[offset_]) |
                          (static_cast<std::uint16_t>(bytes_[offset_ + 1]) << 8);
    offset_ += 2;
    return value;
  }

  std::uint32_t u32() {
    if (!require(4)) {
      return 0;
    }
    std::uint32_t value = 0;
    for (int index = 0; index < 4; ++index) {
      value |= static_cast<std::uint32_t>(bytes_[offset_ + index]) << (8 * index);
    }
    offset_ += 4;
    return value;
  }

  std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
  std::int16_t i16() { return static_cast<std::int16_t>(u16()); }

  std::uint64_t u64() {
    if (!require(8)) {
      return 0;
    }
    std::uint64_t value = 0;
    for (int index = 0; index < 8; ++index) {
      value |= static_cast<std::uint64_t>(bytes_[offset_ + index])
               << (8 * index);
    }
    offset_ += 8;
    return value;
  }

  void raw(void* destination, std::size_t size) {
    if (!require(size)) {
      return;
    }
    std::memcpy(destination, bytes_.data() + offset_, size);
    offset_ += size;
  }

  void fail() { ok_ = false; }
  std::size_t position() const noexcept { return offset_; }

 private:
  bool require(std::size_t size) {
    if (!ok_ || bytes_.size() - offset_ < size) {
      ok_ = false;
      return false;
    }
    return true;
  }

  std::span<const std::uint8_t> bytes_;
  std::size_t offset_ = 0;
  bool ok_ = true;
};

void write_tapered(Writer& writer,
                   const trioxide::evaluation::TaperedValue& value) {
  writer.i32(value.middlegame);
  writer.i32(value.endgame);
}

trioxide::evaluation::TaperedValue read_tapered(Reader& reader) {
  trioxide::evaluation::TaperedValue value;
  value.middlegame = reader.i32();
  value.endgame = reader.i32();
  return value;
}

void write_table(Writer& writer,
                 const trioxide::evaluation::PieceSquareTable& table) {
  for (const auto value : table) {
    writer.i32(value);
  }
}

trioxide::evaluation::PieceSquareTable read_table(Reader& reader) {
  trioxide::evaluation::PieceSquareTable table{};
  for (auto& value : table) {
    value = reader.i32();
  }
  return table;
}

template <std::size_t N>
void write_tapered_array(
    Writer& writer,
    const std::array<trioxide::evaluation::TaperedValue, N>& values) {
  for (const auto& value : values) {
    write_tapered(writer, value);
  }
}

template <std::size_t N>
std::array<trioxide::evaluation::TaperedValue, N> read_tapered_array(
    Reader& reader) {
  std::array<trioxide::evaluation::TaperedValue, N> values{};
  for (auto& value : values) {
    value = read_tapered(reader);
  }
  return values;
}

void write_parameters(Writer& writer,
                      const trioxide::evaluation::Parameters& parameters,
                      std::size_t* eval_scale_offset = nullptr) {
  for (const auto value : parameters.piece_values) {
    writer.i32(value);
  }
  for (const auto& table : parameters.piece_square) {
    write_table(writer, table);
  }
  writer.i32(parameters.king_endgame_weight);
  write_table(writer, parameters.king_endgame);
  writer.i32(parameters.piece_square_endgame_weight);
  for (const auto& table : parameters.piece_square_endgame) {
    write_table(writer, table);
  }
  writer.i32(parameters.tempo_bonus);
  write_tapered(writer, parameters.bishop_pair_bonus);
  write_tapered(writer, parameters.doubled_pawn_penalty);
  write_tapered(writer, parameters.isolated_pawn_penalty);
  write_tapered_array(writer, parameters.passed_pawn_bonus);
  write_tapered_array(writer, parameters.mobility);
  write_tapered_array(writer, parameters.safe_mobility);
  write_tapered(writer, parameters.pawn_shield_bonus);
  write_tapered_array(writer, parameters.king_attack_weight);
  write_tapered(writer, parameters.rook_open_file_bonus);
  write_tapered(writer, parameters.rook_semi_open_file_bonus);
  write_tapered(writer, parameters.rook_seventh_rank_bonus);
  write_tapered(writer, parameters.knight_outpost_bonus);
  write_tapered(writer, parameters.king_attack_stack_bonus);
  write_tapered_array(writer, parameters.king_attacker_count_penalty);
  write_tapered(writer, parameters.king_escape_bonus);
  write_tapered_array(writer, parameters.trapped_piece_penalty);
  writer.i32(parameters.trapped_mobility_threshold);
  writer.i32(parameters.king_attack_missing_shield_scale);
  writer.i32(parameters.king_attack_queen_scale);
  writer.i32(parameters.king_attack_off_back_rank_scale);
  writer.i32(parameters.king_attack_exposure_min_attackers);
  write_tapered(writer, parameters.passed_pawn_king_bonus);
  write_tapered_array(writer, parameters.pawn_threat_penalty);
  write_tapered(writer, parameters.connected_pawn_bonus);
  write_tapered(writer, parameters.rook_behind_passed_pawn_bonus);
  write_tapered(writer, parameters.king_open_file_penalty);
  write_tapered(writer, parameters.bishop_outpost_bonus);
  write_tapered(writer, parameters.backward_pawn_penalty);
  write_tapered(writer, parameters.passed_pawn_enemy_king_penalty);
  write_tapered(writer, parameters.central_pawn_bonus);
  write_tapered(writer, parameters.pawn_storm_bonus);
  write_tapered(writer, parameters.passed_pawn_blockade_penalty);
  write_tapered_array(writer, parameters.hanging_piece_penalty);
  write_tapered(writer, parameters.overloaded_defender_penalty);
  write_tapered(writer, parameters.pawn_island_penalty);
  write_tapered(writer, parameters.king_front_pawn_bonus);
  write_tapered(writer, parameters.tapered_tempo_bonus);
  if (eval_scale_offset != nullptr) {
    *eval_scale_offset = writer.bytes.size();
  }
  writer.i32(parameters.eval_scale_permille);
  writer.u8(parameters.enable_kpk_bitbase ? 1 : 0);
  writer.u64(parameters.pawn_cache_tag);
}

trioxide::evaluation::Parameters read_parameters(Reader& reader) {
  trioxide::evaluation::Parameters parameters;
  for (auto& value : parameters.piece_values) {
    value = reader.i32();
  }
  for (auto& table : parameters.piece_square) {
    table = read_table(reader);
  }
  parameters.king_endgame_weight = reader.i32();
  parameters.king_endgame = read_table(reader);
  parameters.piece_square_endgame_weight = reader.i32();
  for (auto& table : parameters.piece_square_endgame) {
    table = read_table(reader);
  }
  parameters.tempo_bonus = reader.i32();
  parameters.bishop_pair_bonus = read_tapered(reader);
  parameters.doubled_pawn_penalty = read_tapered(reader);
  parameters.isolated_pawn_penalty = read_tapered(reader);
  parameters.passed_pawn_bonus = read_tapered_array<8>(reader);
  parameters.mobility = read_tapered_array<6>(reader);
  parameters.safe_mobility = read_tapered_array<6>(reader);
  parameters.pawn_shield_bonus = read_tapered(reader);
  parameters.king_attack_weight = read_tapered_array<6>(reader);
  parameters.rook_open_file_bonus = read_tapered(reader);
  parameters.rook_semi_open_file_bonus = read_tapered(reader);
  parameters.rook_seventh_rank_bonus = read_tapered(reader);
  parameters.knight_outpost_bonus = read_tapered(reader);
  parameters.king_attack_stack_bonus = read_tapered(reader);
  parameters.king_attacker_count_penalty = read_tapered_array<9>(reader);
  parameters.king_escape_bonus = read_tapered(reader);
  parameters.trapped_piece_penalty = read_tapered_array<6>(reader);
  parameters.trapped_mobility_threshold = reader.i32();
  parameters.king_attack_missing_shield_scale = reader.i32();
  parameters.king_attack_queen_scale = reader.i32();
  parameters.king_attack_off_back_rank_scale = reader.i32();
  parameters.king_attack_exposure_min_attackers = reader.i32();
  parameters.passed_pawn_king_bonus = read_tapered(reader);
  parameters.pawn_threat_penalty = read_tapered_array<6>(reader);
  parameters.connected_pawn_bonus = read_tapered(reader);
  parameters.rook_behind_passed_pawn_bonus = read_tapered(reader);
  parameters.king_open_file_penalty = read_tapered(reader);
  parameters.bishop_outpost_bonus = read_tapered(reader);
  parameters.backward_pawn_penalty = read_tapered(reader);
  parameters.passed_pawn_enemy_king_penalty = read_tapered(reader);
  parameters.central_pawn_bonus = read_tapered(reader);
  parameters.pawn_storm_bonus = read_tapered(reader);
  parameters.passed_pawn_blockade_penalty = read_tapered(reader);
  parameters.hanging_piece_penalty = read_tapered_array<6>(reader);
  parameters.overloaded_defender_penalty = read_tapered(reader);
  parameters.pawn_island_penalty = read_tapered(reader);
  parameters.king_front_pawn_bonus = read_tapered(reader);
  parameters.tapered_tempo_bonus = read_tapered(reader);
  parameters.eval_scale_permille = reader.i32();
  parameters.enable_kpk_bitbase = reader.u8() != 0;
  parameters.pawn_cache_tag = reader.u64();
  return parameters;
}

bool ranges_cover(const std::vector<std::pair<std::uint32_t, std::uint32_t>>&
                      ranges,
                  std::uint32_t total) {
  if (total == 0) {
    return ranges.empty();
  }
  std::vector<std::pair<std::uint32_t, std::uint32_t>> sorted;
  for (const auto& [offset, count] : ranges) {
    if (count == 0) {
      continue;
    }
    if (offset > total || count > total - offset) {
      return false;
    }
    sorted.emplace_back(offset, count);
  }
  std::sort(sorted.begin(), sorted.end());
  std::uint32_t cursor = 0;
  for (const auto& [offset, count] : sorted) {
    if (offset != cursor) {
      return false;
    }
    cursor += count;
  }
  return cursor == total;
}

}  // namespace

std::uint32_t fnv1a(std::span<const std::uint8_t> bytes) noexcept {
  std::uint32_t hash = 2166136261U;
  for (const std::uint8_t byte : bytes) {
    hash ^= byte;
    hash *= 16777619U;
  }
  return hash;
}

ValidationReport validate(const Network& network) {
  ValidationReport report;
  auto fail = [&](std::string message) {
    report.valid = false;
    report.error = std::move(message);
    return report;
  };

  if (network.format_version != kFormatVersion) {
    return fail("unsupported format version");
  }
  if ((network.flags & ~(kFlagAnchorsEnabled | kFlagKpkOverride)) != 0) {
    return fail("unknown flags");
  }
  if (network.eval_scale_q8 == 0) {
    return fail("eval_scale_q8 is zero");
  }
  if (network.eval_scale_q8 > kMaxEvalScaleQ8) {
    return fail("eval_scale_q8 too large");
  }
  if (network.output_buckets == 0 ||
      network.output_buckets > kMaxOutputBuckets) {
    return fail("output_buckets out of range");
  }
  if (network.input_count == 0 || network.input_count > kMaxInputRows) {
    return fail("input_count out of range");
  }
  if (network.anchor_schema_version != kAnchorSchemaVersion) {
    return fail("unsupported anchor schema version");
  }
  if (!network.calibration.empty()) {
    return fail("calibration map is not supported in v1");
  }
  if (network.feature_groups.size() > kMaxFeatureGroups) {
    return fail("too many feature groups");
  }
  if (network.concepts.empty() || network.concepts.size() > kMaxConcepts) {
    return fail("concept count out of range");
  }
  if (!network.interactions.empty()) {
    return fail("interactions are not supported in the v1 prototype");
  }

  std::vector<std::pair<std::uint32_t, std::uint32_t>> group_ranges;
  const auto known_group = [](const FeatureGroup& group) {
    for (const schema::FeatureGroupLayout& layout : schema::kFeatureGroups) {
      if (group.extractor_id == layout.extractor_id &&
          group.extractor_version == layout.extractor_version &&
          group.row_offset == layout.row_offset &&
          group.row_count == layout.row_count) {
        return true;
      }
    }
    for (const schema::FeatureGroupLayout& layout : schema::kFeatureGroupsV2) {
      if (group.extractor_id == layout.extractor_id &&
          group.extractor_version == layout.extractor_version &&
          group.row_offset == layout.row_offset &&
          group.row_count == layout.row_count) {
        return true;
      }
    }
    return false;
  };
  for (const FeatureGroup& group : network.feature_groups) {
    if (!known_group(group)) {
      return fail("unknown feature group extractor or version");
    }
    group_ranges.emplace_back(group.row_offset, group.row_count);
  }
  if (!ranges_cover(group_ranges, network.input_count)) {
    return fail("feature groups do not form a complete disjoint cover");
  }

  const bool anchors_enabled =
      (network.flags & kFlagAnchorsEnabled) != 0;
  const bool kpk_override = (network.flags & kFlagKpkOverride) != 0;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> concept_ranges;
  std::set<std::string_view> names;
  std::uint32_t anchor_slots_seen = 0;
  const std::uint32_t bucket_limit = 1u << network.output_buckets;
  const std::uint32_t invariant_mask_limit =
      network.concepts.size() >= 32
          ? 0xFFFFFFFFu
          : ((1u << static_cast<unsigned>(network.concepts.size())) - 1u);
  std::uint64_t total_hidden = 0;
  const auto known_concept_range = [](std::uint32_t offset,
                                      std::uint32_t count) {
    for (const schema::ConceptLayout& layout : schema::kDefaultConcepts) {
      if (layout.row_offset == offset && layout.row_count == count) {
        return true;
      }
    }
    for (const schema::ConceptLayout& layout : schema::kDefaultConceptsV2) {
      if (layout.row_offset == offset && layout.row_count == count) {
        return true;
      }
    }
    if (offset == 0 && count == static_cast<std::uint32_t>(schema::kInputCount)) {
      return true;
    }
    return count == 0 && offset == 0;
  };
  for (const Concept& block : network.concepts) {
    const std::string_view name = block.name_view();
    if (name.empty()) {
      return fail("concept name is empty");
    }
    if (!names.insert(name).second) {
      return fail("duplicate concept name");
    }
    if (block.hidden > kMaxHidden) {
      return fail("concept hidden out of range");
    }
    if (block.hidden == 0 &&
        (block.feature_row_count != 0 || !block.feature_weights.empty() ||
         !block.feature_bias.empty() || !block.output_weights.empty())) {
      return fail("zero-hidden concept carries weights or features");
    }
    if (block.active_buckets == 0 ||
        (block.active_buckets & ~(bucket_limit - 1)) != 0) {
      return fail("concept active_buckets out of range");
    }
    if (block.anchor_mask != 0) {
      int bits = 0;
      for (int slot = 0; slot < trioxide::evaluation::kConceptCount; ++slot) {
        if ((block.anchor_mask & (1u << slot)) != 0) {
          ++bits;
        }
      }
      if (bits != 1 ||
          (block.anchor_mask &
           ~((1u << trioxide::evaluation::kConceptCount) - 1)) != 0) {
        return fail("anchor_mask must name one concept anchor or be zero");
      }
      if ((anchor_slots_seen & block.anchor_mask) != 0) {
        return fail("anchor_mask slot is used more than once");
      }
      anchor_slots_seen |= block.anchor_mask;
    }
    if (block.hidden > 0 && block.feature_row_count == 0) {
      return fail("nonzero-hidden concept has no feature rows");
    }
    if ((block.invariant_mask & ~invariant_mask_limit) != 0) {
      return fail("invariant_mask names an unknown concept");
    }
    if (!known_concept_range(block.feature_row_offset,
                             block.feature_row_count)) {
      return fail("concept feature range is not part of a known layout");
    }
    if (block.residual_bound_cp.size() != network.output_buckets ||
        block.output_bias.size() != network.output_buckets) {
      return fail("concept bucket arrays have wrong size");
    }
    for (std::uint32_t bucket = 0; bucket < network.output_buckets; ++bucket) {
      const std::int32_t bound =
          block.residual_bound_cp[static_cast<std::size_t>(bucket)];
      if (bound < 0 || (block.hidden > 0 && bound == 0)) {
        return fail("concept residual bound is invalid");
      }
    }
    if (block.feature_bias.size() != block.hidden) {
      return fail("concept feature_bias has wrong size");
    }
    const std::size_t expected_features =
        static_cast<std::size_t>(block.feature_row_count) * block.hidden;
    if (block.feature_weights.size() != expected_features) {
      return fail("concept feature_weights has wrong size");
    }
    const std::size_t expected_output =
        static_cast<std::size_t>(network.output_buckets) * 2 * block.hidden;
    if (block.output_weights.size() != expected_output) {
      return fail("concept output_weights has wrong size");
    }
    concept_ranges.emplace_back(block.feature_row_offset,
                                block.feature_row_count);
    total_hidden += block.hidden;
  }
  if (total_hidden > kMaxTotalHidden) {
    return fail("total hidden exceeds cap");
  }
  if (!ranges_cover(concept_ranges, network.input_count)) {
    return fail("concept feature ranges do not form a complete disjoint cover");
  }
  if (anchors_enabled &&
      anchor_slots_seen !=
          ((1u << trioxide::evaluation::kConceptCount) - 1)) {
    return fail("anchor_mask does not cover every concept anchor");
  }

  if (!anchors_enabled && kpk_override) {
    return fail("kpk override requires anchors");
  }
  if (anchors_enabled &&
      kpk_override != network.anchor_parameters.enable_kpk_bitbase) {
    return fail("kpk override does not match the anchor snapshot");
  }

  report.valid = true;
  return report;
}

std::vector<std::uint8_t> serialize(const Network& network) {
  if (!validate(network).valid) {
    return {};
  }
  Writer writer;
  writer.raw(kMagic.data(), kMagic.size());
  writer.u32(network.format_version);
  writer.u32(network.flags);
  writer.u32(network.eval_scale_q8);
  writer.u32(network.output_buckets);
  writer.u32(network.input_count);
  writer.u32(network.anchor_schema_version);
  writer.u32(static_cast<std::uint32_t>(network.calibration.size()));
  writer.u32(static_cast<std::uint32_t>(network.feature_groups.size()));
  writer.u32(static_cast<std::uint32_t>(network.concepts.size()));
  writer.u32(static_cast<std::uint32_t>(network.interactions.size()));
  for (const FeatureGroup& group : network.feature_groups) {
    writer.u32(group.extractor_id);
    writer.u32(group.extractor_version);
    writer.u32(group.row_offset);
    writer.u32(group.row_count);
  }
  for (const Concept& block : network.concepts) {
    writer.raw(block.name.data(), block.name.size());
    writer.u32(block.hidden);
    writer.u32(block.feature_row_offset);
    writer.u32(block.feature_row_count);
    writer.u32(block.active_buckets);
    writer.u32(block.anchor_mask);
    writer.u32(block.invariant_mask);
    for (const auto bound : block.residual_bound_cp) {
      writer.i32(bound);
    }
    for (const auto bias : block.output_bias) {
      writer.i32(bias);
    }
    for (const auto bias : block.feature_bias) {
      writer.i16(bias);
    }
    for (const auto weight : block.feature_weights) {
      writer.i16(weight);
    }
    for (const auto weight : block.output_weights) {
      writer.i16(weight);
    }
  }
  const std::size_t parameters_start = writer.bytes.size();
  std::size_t eval_scale_offset = 0;
  write_parameters(writer, network.anchor_parameters, &eval_scale_offset);
  const std::size_t parameters_end = writer.bytes.size();
  writer.u32(static_cast<std::uint32_t>(eval_scale_offset - parameters_start));
  writer.u32(static_cast<std::uint32_t>(parameters_end - parameters_start));
  const std::uint32_t checksum = fnv1a(writer.bytes);
  writer.u32(checksum);
  return writer.bytes;
}

std::optional<Network> deserialize(std::span<const std::uint8_t> bytes,
                                   std::string* error) {
  auto fail = [&](std::string message) -> std::optional<Network> {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return std::nullopt;
  };
  if (bytes.size() < kMagicSize + 4 ||
      std::memcmp(bytes.data(), kMagic.data(), kMagicSize) != 0) {
    return fail("not a SCENT file");
  }
  const std::uint32_t expected_checksum = [&] {
    Reader checksum_reader(bytes.subspan(bytes.size() - 4));
    return checksum_reader.u32();
  }();
  const auto body = bytes.first(bytes.size() - 4);
  if (fnv1a(body) != expected_checksum) {
    return fail("checksum mismatch");
  }
  Reader reader(body);
  std::uint8_t magic[kMagicSize];
  reader.raw(magic, kMagicSize);
  Network network;
  network.format_version = reader.u32();
  network.flags = reader.u32();
  network.eval_scale_q8 = reader.u32();
  network.output_buckets = reader.u32();
  network.input_count = reader.u32();
  network.anchor_schema_version = reader.u32();
  const std::uint32_t calibration_count = reader.u32();
  const std::uint32_t feature_group_count = reader.u32();
  const std::uint32_t concept_count = reader.u32();
  const std::uint32_t interaction_count = reader.u32();
  if (!reader.ok()) {
    return fail("truncated header");
  }
  if (network.format_version != kFormatVersion ||
      feature_group_count > kMaxFeatureGroups || concept_count == 0 ||
      concept_count > kMaxConcepts || interaction_count != 0 ||
      calibration_count != 0) {
    return fail("header counts or version are invalid");
  }
  if (network.output_buckets == 0 ||
      network.output_buckets > kMaxOutputBuckets) {
    return fail("output_buckets out of range");
  }
  if (network.input_count == 0 || network.input_count > kMaxInputRows) {
    return fail("input_count out of range");
  }
  network.feature_groups.resize(feature_group_count);
  for (FeatureGroup& group : network.feature_groups) {
    group.extractor_id = reader.u32();
    group.extractor_version = reader.u32();
    group.row_offset = reader.u32();
    group.row_count = reader.u32();
  }
  network.concepts.resize(concept_count);
  for (Concept& block : network.concepts) {
    reader.raw(block.name.data(), block.name.size());
    block.hidden = reader.u32();
    block.feature_row_offset = reader.u32();
    block.feature_row_count = reader.u32();
    block.active_buckets = reader.u32();
    block.anchor_mask = reader.u32();
    block.invariant_mask = reader.u32();
    if (!reader.ok() || block.hidden > kMaxHidden ||
        block.feature_row_count > network.input_count) {
      return fail("invalid or truncated concept header");
    }
    block.residual_bound_cp.resize(network.output_buckets);
    block.output_bias.resize(network.output_buckets);
    block.feature_bias.resize(block.hidden);
    for (auto& bound : block.residual_bound_cp) {
      bound = reader.i32();
    }
    for (auto& bias : block.output_bias) {
      bias = reader.i32();
    }
    for (auto& bias : block.feature_bias) {
      bias = reader.i16();
    }
    const std::uint64_t feature_count =
        static_cast<std::uint64_t>(block.feature_row_count) * block.hidden;
    const std::uint64_t output_count =
        static_cast<std::uint64_t>(network.output_buckets) * 2 * block.hidden;
    const std::uint64_t remaining_i16 = reader.remaining() / sizeof(std::int16_t);
    if (!reader.ok() || feature_count > 1'000'000'000ULL ||
        output_count > 1'000'000'000ULL ||
        feature_count > remaining_i16 ||
        output_count > remaining_i16 - feature_count) {
      return fail("truncated or oversized concept");
    }
    block.feature_weights.resize(static_cast<std::size_t>(feature_count));
    block.output_weights.resize(static_cast<std::size_t>(output_count));
    for (auto& weight : block.feature_weights) {
      weight = reader.i16();
    }
    for (auto& weight : block.output_weights) {
      weight = reader.i16();
    }
    if (!reader.ok()) {
      return fail("truncated concept arrays");
    }
  }
  const std::size_t parameters_start = reader.position();
  network.anchor_parameters = read_parameters(reader);
  const std::size_t parameters_end = reader.position();
  const std::uint32_t eval_scale_offset = reader.u32();
  const std::uint32_t snapshot_size = reader.u32();
  if (!reader.ok()) {
    return fail("truncated anchor parameters");
  }
  if (snapshot_size != parameters_end - parameters_start) {
    return fail("anchor snapshot size mismatch");
  }
  if (eval_scale_offset > snapshot_size ||
      snapshot_size - eval_scale_offset < 4) {
    return fail("anchor scale offset out of range");
  }
  const std::size_t scale_position = parameters_start + eval_scale_offset;
  const std::uint32_t raw_scale =
      static_cast<std::uint32_t>(body[scale_position]) |
      (static_cast<std::uint32_t>(body[scale_position + 1]) << 8) |
      (static_cast<std::uint32_t>(body[scale_position + 2]) << 16) |
      (static_cast<std::uint32_t>(body[scale_position + 3]) << 24);
  if (static_cast<std::int32_t>(raw_scale) !=
      network.anchor_parameters.eval_scale_permille) {
    return fail("anchor snapshot metadata does not match parameters");
  }
  if (!reader.at_end()) {
    return fail("trailing bytes");
  }
  const ValidationReport report = validate(network);
  if (!report.valid) {
    return fail("validation failed: " + report.error);
  }
  return network;
}

bool save(const Network& network, std::string_view path) {
  const std::vector<std::uint8_t> bytes = serialize(network);
  if (bytes.empty()) {
    return false;
  }
  std::ofstream output{std::string(path), std::ios::binary | std::ios::trunc};
  if (!output) {
    return false;
  }
  output.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  return static_cast<bool>(output);
}

std::optional<Network> load(std::string_view path, std::string* error) {
  std::ifstream input{std::string(path), std::ios::binary | std::ios::ate};
  if (!input) {
    if (error != nullptr) {
      *error = "cannot open file";
    }
    return std::nullopt;
  }
  const std::streampos end = input.tellg();
  if (end < 0) {
    if (error != nullptr) {
      *error = "cannot size file";
    }
    return std::nullopt;
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
  input.seekg(0);
  if (!bytes.empty()) {
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input) {
      if (error != nullptr) {
        *error = "cannot read file";
      }
      return std::nullopt;
    }
  }
  return deserialize(bytes, error);
}

namespace {

template <std::size_t GroupCount, std::size_t ConceptCount>
Network make_network_from_layout(
    const std::array<schema::FeatureGroupLayout, GroupCount>& groups,
    const std::array<schema::ConceptLayout, ConceptCount>& concepts,
    std::uint32_t input_count, int hidden_percent) {
  Network network;
  network.format_version = kFormatVersion;
  network.flags = kFlagAnchorsEnabled | kFlagKpkOverride;
  network.eval_scale_q8 = kDefaultEvalScaleQ8;
  network.output_buckets = kMaxOutputBuckets;
  network.input_count = input_count;
  network.anchor_schema_version = kAnchorSchemaVersion;
  network.anchor_parameters = trioxide::evaluation::default_parameters();

  for (const schema::FeatureGroupLayout& group : groups) {
    network.feature_groups.push_back(
        {group.extractor_id, group.extractor_version, group.row_offset,
         group.row_count});
  }
  const std::uint32_t active_buckets =
      (1u << network.output_buckets) - 1;
  for (std::size_t index = 0; index < concepts.size(); ++index) {
    const schema::ConceptLayout& layout = concepts[index];
    Concept block;
    const std::size_t name_length = std::strlen(layout.name);
    if (name_length >= block.name.size()) {
      return Network{};
    }
    std::memcpy(block.name.data(), layout.name, name_length);
    if (layout.hidden > 0 && hidden_percent > 0) {
      block.hidden =
          static_cast<std::uint32_t>((layout.hidden * hidden_percent + 50) /
                                     100);
      block.hidden = std::max<std::uint32_t>(block.hidden, 1);
    } else {
      block.hidden = layout.hidden;
    }
    block.feature_row_offset = layout.row_offset;
    block.feature_row_count = layout.row_count;
    block.active_buckets = active_buckets;
    block.anchor_mask = 1u << index;
    block.invariant_mask = 1u << index;
    block.residual_bound_cp.assign(network.output_buckets, layout.bound);
    block.output_bias.assign(network.output_buckets, 0);
    block.feature_bias.assign(block.hidden, 0);
    block.feature_weights.assign(
        static_cast<std::size_t>(block.feature_row_count) * block.hidden,
        0);
    block.output_weights.assign(
        static_cast<std::size_t>(network.output_buckets) * 2 * block.hidden,
        0);
    network.concepts.push_back(std::move(block));
  }
  return network;
}

}  // namespace

Network make_default_network(int hidden_percent) {
  return make_network_from_layout(
      schema::kFeatureGroups, schema::kDefaultConcepts,
      static_cast<std::uint32_t>(schema::kInputCount), hidden_percent);
}

Network make_v2_network(int hidden_percent) {
  return make_network_from_layout(
      schema::kFeatureGroupsV2, schema::kDefaultConceptsV2,
      static_cast<std::uint32_t>(schema::kInputCountV2), hidden_percent);
}

Network make_v3_global_network(int hidden_percent) {
  Network network;
  network.format_version = kFormatVersion;
  network.flags = kFlagAnchorsEnabled | kFlagKpkOverride;
  network.eval_scale_q8 = kDefaultEvalScaleQ8;
  network.output_buckets = kMaxOutputBuckets;
  network.input_count = static_cast<std::uint32_t>(schema::kInputCount);
  network.anchor_schema_version = kAnchorSchemaVersion;
  network.anchor_parameters = trioxide::evaluation::default_parameters();
  for (const schema::FeatureGroupLayout& group : schema::kFeatureGroups) {
    network.feature_groups.push_back(
        {group.extractor_id, group.extractor_version, group.row_offset,
         group.row_count});
  }
  const std::uint32_t active_buckets =
      (1u << network.output_buckets) - 1;
  for (std::size_t index = 0; index < schema::kDefaultConcepts.size();
       ++index) {
    const schema::ConceptLayout& layout = schema::kDefaultConcepts[index];
    Concept block;
    const std::size_t name_length = std::strlen(layout.name);
    if (name_length >= block.name.size()) {
      return Network{};
    }
    std::memcpy(block.name.data(), layout.name, name_length);
    block.hidden = 0;
    block.feature_row_offset = 0;
    block.feature_row_count = 0;
    block.active_buckets = active_buckets;
    block.anchor_mask = 1u << index;
    block.invariant_mask = 1u << index;
    block.residual_bound_cp.assign(network.output_buckets, 0);
    block.output_bias.assign(network.output_buckets, 0);
    network.concepts.push_back(std::move(block));
  }
  Concept global;
  const std::size_t global_name_length = std::strlen("global");
  std::memcpy(global.name.data(), "global", global_name_length);
  global.hidden = static_cast<std::uint32_t>(
      (512 * std::max(1, hidden_percent) + 50) / 100);
  global.hidden = std::max<std::uint32_t>(global.hidden, 1);
  global.feature_row_offset = 0;
  global.feature_row_count = static_cast<std::uint32_t>(schema::kInputCount);
  global.active_buckets = active_buckets;
  global.anchor_mask = 0;
  global.invariant_mask = 0;
  global.residual_bound_cp.assign(network.output_buckets, 4000);
  global.output_bias.assign(network.output_buckets, 0);
  global.feature_bias.assign(global.hidden, 0);
  global.feature_weights.assign(
      static_cast<std::size_t>(global.feature_row_count) * global.hidden, 0);
  global.output_weights.assign(
      static_cast<std::size_t>(network.output_buckets) * 2 * global.hidden,
      0);
  network.concepts.push_back(std::move(global));
  return network;
}

}  // namespace scent
