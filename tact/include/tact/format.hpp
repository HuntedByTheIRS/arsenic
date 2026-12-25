#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "tact/schema.hpp"

namespace tact {

struct FeatureGroup {
  std::uint32_t extractor_id = 0;
  std::uint32_t extractor_version = 0;
  std::uint32_t row_offset = 0;
  std::uint32_t row_count = 0;
};

struct Head {
  std::array<char, schema::kMaxHeadName> name{};
  std::uint32_t flags = 0;
  std::uint32_t reserved = 0;

  std::string_view name_view() const noexcept {
    std::size_t length = 0;
    while (length < name.size() && name[length] != '\0') {
      ++length;
    }
    return std::string_view(name.data(), length);
  }
};

struct CalibrationPoint {
  std::int32_t score_cp = 0;
  std::uint16_t win_permille = 0;
  std::uint16_t reserved = 0;
};

struct Network {
  std::uint32_t format_version = schema::kFormatVersion;
  std::uint32_t flags = 0;
  std::uint32_t bucket_rule = schema::kDefaultBucketRule;
  std::uint32_t eval_scale_q8 = schema::kDefaultEvalScaleQ8;
  std::uint32_t output_buckets = 8;
  std::uint32_t hidden = 512;
  std::uint32_t input_rows = schema::kBaseInputRows;
  std::vector<FeatureGroup> feature_groups;
  std::vector<Head> heads;
  std::vector<CalibrationPoint> calibration;
  // Row-major [input_row * hidden + unit].
  std::vector<std::int16_t> feature_weights;
  std::vector<std::int16_t> feature_bias;
  // Row-major [head][bucket][perspective][unit].
  std::vector<std::int16_t> output_weights;
  // Raw addends [head * output_buckets + bucket].
  std::vector<std::int32_t> output_bias;
};

struct ValidationReport {
  bool valid = false;
  std::string error;
};

ValidationReport validate(const Network& network);
std::size_t serialized_size(const Network& network) noexcept;
std::vector<std::uint8_t> serialize(const Network& network);
std::optional<Network> deserialize(std::span<const std::uint8_t> bytes,
                                   std::string* error = nullptr);
bool save(const Network& network, std::string_view path);
std::optional<Network> load(std::string_view path, std::string* error = nullptr);

Network make_default_network(std::uint32_t hidden = 512,
                             bool with_activity = false,
                             std::uint32_t head_count = 1);

std::uint32_t fnv1a(std::span<const std::uint8_t> bytes) noexcept;

}  // namespace tact
