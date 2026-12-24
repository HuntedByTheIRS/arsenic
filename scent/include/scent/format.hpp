#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "trioxide/evaluation.hpp"
#include "scent/schema.hpp"

namespace scent {

inline constexpr std::size_t kMagicSize = 8;
inline constexpr std::array<std::uint8_t, kMagicSize> kMagic = {
    'S', 'C', 'E', 'N', 'T', 'N', 'N', '\0'};
inline constexpr std::uint32_t kFormatVersion = 2;
inline constexpr std::uint32_t kAnchorSchemaVersion = 1;
inline constexpr std::uint32_t kMaxHidden = 1024;
inline constexpr std::uint32_t kMaxOutputBuckets = 8;
inline constexpr std::uint32_t kMaxConcepts = 32;
inline constexpr std::uint32_t kMaxFeatureGroups = 64;
inline constexpr std::uint32_t kMaxInputRows = 4096;
inline constexpr std::uint32_t kMaxTotalHidden = 4096;
inline constexpr std::uint32_t kMaxEvalScaleQ8 = 1'000'000;
inline constexpr std::uint32_t kDefaultEvalScaleQ8 = 400u * 256u;

inline constexpr std::uint32_t kFlagAnchorsEnabled = 1u << 0;
inline constexpr std::uint32_t kFlagKpkOverride = 1u << 1;

inline constexpr std::uint32_t kExtractorPieceSquare =
    schema::kExtractorPieceSquare;
inline constexpr std::uint32_t kExtractorPieceCount =
    schema::kExtractorPieceCount;
inline constexpr std::uint32_t kExtractorSideToMove =
    schema::kExtractorSideToMove;
inline constexpr std::uint32_t kExtractorActivityMotifs =
    schema::kExtractorActivityMotifs;

struct FeatureGroup {
  std::uint32_t extractor_id = 0;
  std::uint32_t extractor_version = 1;
  std::uint32_t row_offset = 0;
  std::uint32_t row_count = 0;
};

struct Concept {
  std::array<char, 16> name{};
  std::uint32_t hidden = 0;
  std::uint32_t feature_row_offset = 0;
  std::uint32_t feature_row_count = 0;
  std::uint32_t active_buckets = 0;
  std::uint32_t anchor_mask = 0;
  std::uint32_t invariant_mask = 0;
  std::vector<std::int32_t> residual_bound_cp;
  std::vector<std::int32_t> output_bias;
  std::vector<std::int16_t> feature_bias;
  std::vector<std::int16_t> feature_weights;
  std::vector<std::int16_t> output_weights;

  std::string_view name_view() const noexcept {
    std::size_t length = 0;
    while (length < name.size() && name[length] != '\0') {
      ++length;
    }
    return std::string_view(name.data(), length);
  }
};

struct Interaction {
  std::uint32_t concept_a = 0;
  std::uint32_t concept_b = 0;
  std::uint32_t rank = 0;
  std::int32_t bound_cp = 0;
  std::vector<std::int16_t> weights;
};

struct Network {
  std::uint32_t format_version = kFormatVersion;
  std::uint32_t flags = kFlagAnchorsEnabled | kFlagKpkOverride;
  std::uint32_t eval_scale_q8 = kDefaultEvalScaleQ8;
  std::uint32_t output_buckets = 1;
  std::uint32_t input_count = 0;
  std::uint32_t anchor_schema_version = kAnchorSchemaVersion;
  std::vector<FeatureGroup> feature_groups;
  std::vector<Concept> concepts;
  std::vector<Interaction> interactions;
  trioxide::evaluation::Parameters anchor_parameters;
  // v2 calibration map (reserved in v1: must be empty).
  std::vector<std::int32_t> calibration;
};

struct ValidationReport {
  bool valid = false;
  std::string error;
};

ValidationReport validate(const Network& network);
std::vector<std::uint8_t> serialize(const Network& network);
std::optional<Network> deserialize(std::span<const std::uint8_t> bytes,
                                   std::string* error = nullptr);
bool save(const Network& network, std::string_view path);
std::optional<Network> load(std::string_view path, std::string* error = nullptr);

// Builds the v1 default concept table from the handcrafted defaults with zero
// residual weights and biases. With anchors enabled this evaluates exactly as
// the handcrafted evaluator.
Network make_default_network(int hidden_percent = 100);
Network make_v2_network(int hidden_percent = 100);
Network make_v3_global_network(int hidden_percent = 100);

std::uint32_t fnv1a(std::span<const std::uint8_t> bytes) noexcept;

}  // namespace scent
