#include "tact/format.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace tact {

namespace {

class Writer {
 public:
  void u8(std::uint8_t value) { bytes_.push_back(value); }

  void u16(std::uint16_t value) {
    u8(static_cast<std::uint8_t>(value));
    u8(static_cast<std::uint8_t>(value >> 8));
  }

  void u32(std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
      u8(static_cast<std::uint8_t>(value >> shift));
    }
  }

  void i16(std::int16_t value) { u16(static_cast<std::uint16_t>(value)); }

  void i32(std::int32_t value) { u32(static_cast<std::uint32_t>(value)); }

  void bytes(std::span<const std::uint8_t> source) {
    bytes_.insert(bytes_.end(), source.begin(), source.end());
  }

  std::vector<std::uint8_t>& data() noexcept { return bytes_; }

 private:
  std::vector<std::uint8_t> bytes_;
};

class Reader {
 public:
  Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  bool u8(std::uint8_t& value) {
    if (offset_ >= bytes_.size()) {
      return false;
    }
    value = bytes_[offset_++];
    return true;
  }

  bool u16(std::uint16_t& value) {
    std::uint16_t result = 0;
    for (int shift = 0; shift < 16; shift += 8) {
      std::uint8_t byte = 0;
      if (!u8(byte)) {
        return false;
      }
      result |= static_cast<std::uint16_t>(byte) << shift;
    }
    value = result;
    return true;
  }

  bool u32(std::uint32_t& value) {
    std::uint32_t result = 0;
    for (int shift = 0; shift < 32; shift += 8) {
      std::uint8_t byte = 0;
      if (!u8(byte)) {
        return false;
      }
      result |= static_cast<std::uint32_t>(byte) << shift;
    }
    value = result;
    return true;
  }

  bool i16(std::int16_t& value) {
    std::uint16_t raw = 0;
    if (!u16(raw)) {
      return false;
    }
    value = static_cast<std::int16_t>(raw);
    return true;
  }

  bool i32(std::int32_t& value) {
    std::uint32_t raw = 0;
    if (!u32(raw)) {
      return false;
    }
    value = static_cast<std::int32_t>(raw);
    return true;
  }

  bool read_bytes(void* destination, std::size_t count) {
    if (count > bytes_.size() - offset_) {
      return false;
    }
    if (count != 0) {
      std::memcpy(destination, bytes_.data() + offset_, count);
    }
    offset_ += count;
    return true;
  }

  bool at_end() const noexcept { return offset_ == bytes_.size(); }

 private:
  std::span<const std::uint8_t> bytes_;
  std::size_t offset_ = 0;
};

bool multiply_bytes(std::uint64_t count, std::uint64_t width,
                    std::uint64_t& out) {
  if (width != 0 && count > (SIZE_MAX / width)) {
    return false;
  }
  out = count * width;
  return true;
}

bool validate_head_name(const Head& head, std::string* reason) {
  bool saw_terminator = false;
  for (std::size_t index = 0; index < head.name.size(); ++index) {
    const char value = head.name[index];
    if (value == '\0') {
      saw_terminator = true;
      continue;
    }
    if (saw_terminator) {
      *reason = "head name has data after terminator";
      return false;
    }
    const auto byte = static_cast<unsigned char>(value);
    if (byte < 0x20 || byte > 0x7e) {
      *reason = "head name has a non-printable character";
      return false;
    }
  }
  if (!saw_terminator) {
    *reason = "head name is not terminated";
    return false;
  }
  if (head.name_view().empty()) {
    *reason = "head name is empty";
    return false;
  }
  return true;
}

bool fail(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

void write_head_name(Writer& writer, const Head& head) {
  for (const char value : head.name) {
    writer.u8(static_cast<std::uint8_t>(value));
  }
}

}  // namespace

std::uint32_t fnv1a(std::span<const std::uint8_t> bytes) noexcept {
  std::uint32_t value = 2166136261u;
  for (const std::uint8_t byte : bytes) {
    value ^= byte;
    value *= 16777619u;
  }
  return value;
}

std::size_t serialized_size(const Network& network) noexcept {
  std::uint64_t groups = 0;
  std::uint64_t heads = 0;
  std::uint64_t calibration = 0;
  std::uint64_t features = 0;
  std::uint64_t bias = 0;
  std::uint64_t output = 0;
  std::uint64_t output_bias = 0;
  std::uint64_t rows_hidden = 0;
  std::uint64_t heads_buckets = 0;
  std::uint64_t heads_buckets_perspectives = 0;
  if (!multiply_bytes(network.feature_groups.size(),
                      schema::kFeatureGroupBytes, groups) ||
      !multiply_bytes(network.heads.size(), schema::kHeadBytes, heads) ||
      !multiply_bytes(network.calibration.size(),
                      schema::kCalibrationPointBytes, calibration) ||
      !multiply_bytes(network.input_rows, network.hidden, rows_hidden) ||
      !multiply_bytes(rows_hidden, sizeof(std::int16_t), features) ||
      !multiply_bytes(network.hidden, sizeof(std::int16_t), bias) ||
      !multiply_bytes(network.heads.size(), network.output_buckets,
                      heads_buckets) ||
      !multiply_bytes(heads_buckets, 2u, heads_buckets_perspectives) ||
      !multiply_bytes(heads_buckets_perspectives, network.hidden, output) ||
      !multiply_bytes(output, sizeof(std::int16_t), output) ||
      !multiply_bytes(heads_buckets, sizeof(std::int32_t), output_bias)) {
    return 0;
  }
  std::uint64_t total = schema::kHeaderBytes;
  for (const std::uint64_t part : {groups, heads, calibration, features, bias,
                                   output, output_bias}) {
    if (total > SIZE_MAX - part) {
      return 0;
    }
    total += part;
  }
  if (total > SIZE_MAX - schema::kChecksumBytes) {
    return 0;
  }
  return static_cast<std::size_t>(total + schema::kChecksumBytes);
}

namespace {

ValidationReport check_metadata(const Network& network) {
  ValidationReport report;
  auto invalid = [&](std::string message) {
    report.valid = false;
    report.error = std::move(message);
    return report;
  };
  if (network.format_version != schema::kFormatVersion) {
    return invalid("unsupported format version");
  }
  if (network.flags != 0) {
    return invalid("header flags must be zero");
  }
  if (network.bucket_rule != schema::kBucketRulePieceCount) {
    return invalid("unsupported bucket rule");
  }
  if (network.eval_scale_q8 == 0 ||
      network.eval_scale_q8 > schema::kMaxEvalScaleQ8) {
    return invalid("eval scale out of range");
  }
  if (network.output_buckets == 0 ||
      network.output_buckets > schema::kMaxOutputBuckets) {
    return invalid("output bucket count out of range");
  }
  if (network.hidden == 0 || network.hidden > schema::kMaxHidden) {
    return invalid("hidden width out of range");
  }
  if (network.input_rows == 0 || network.input_rows > schema::kMaxInputRows) {
    return invalid("input row count out of range");
  }
  if (network.feature_groups.empty() ||
      network.feature_groups.size() > schema::kMaxFeatureGroups) {
    return invalid("feature group count out of range");
  }
  if (network.heads.empty() || network.heads.size() > schema::kMaxHeads) {
    return invalid("head count out of range");
  }
  if (network.calibration.size() > schema::kMaxCalibrationPoints) {
    return invalid("calibration point count out of range");
  }
  std::uint32_t expected_offset = 0;
  int piece_square_groups = 0;
  int piece_count_groups = 0;
  int side_to_move_groups = 0;
  int activity_groups = 0;
  for (const FeatureGroup& group : network.feature_groups) {
    if (!schema::is_supported_extractor(group.extractor_id,
                                        group.extractor_version)) {
      return invalid("unsupported feature extractor");
    }
    if (group.row_count == 0) {
      return invalid("feature group has zero rows");
    }
    if (group.row_count != schema::extractor_row_count(group.extractor_id)) {
      return invalid("feature group row count does not match extractor");
    }
    if (group.row_offset != expected_offset) {
      return invalid("feature groups are not contiguous");
    }
    if (group.row_count > network.input_rows - expected_offset) {
      return invalid("feature groups exceed input row count");
    }
    expected_offset += group.row_count;
    switch (group.extractor_id) {
      case schema::kExtractorPieceSquare:
        ++piece_square_groups;
        break;
      case schema::kExtractorPieceCount:
        ++piece_count_groups;
        break;
      case schema::kExtractorSideToMove:
        ++side_to_move_groups;
        break;
      case schema::kExtractorActivityMotifs:
        ++activity_groups;
        break;
      default:
        return invalid("unsupported feature extractor");
    }
  }
  if (expected_offset != network.input_rows) {
    return invalid("feature groups do not cover the input rows");
  }
  if (piece_square_groups != 1 || piece_count_groups != 1 ||
      side_to_move_groups != 1 || activity_groups > 1) {
    return invalid("feature group set does not match the v1 layout");
  }
  for (const Head& head : network.heads) {
    if (head.flags != 0 || head.reserved != 0) {
      return invalid("head flags or reserved field is nonzero");
    }
    std::string reason;
    if (!validate_head_name(head, &reason)) {
      return invalid(reason);
    }
    for (const Head& other : network.heads) {
      if (&other != &head && other.name_view() == head.name_view()) {
        return invalid("head names are not unique");
      }
    }
  }
  const bool has_calibration = !network.calibration.empty();
  if (has_calibration && network.calibration.size() < 2) {
    return invalid("calibration table needs at least two points");
  }
  for (std::size_t index = 0; index < network.calibration.size(); ++index) {
    const CalibrationPoint& point = network.calibration[index];
    if (point.reserved != 0) {
      return invalid("calibration point reserved field is nonzero");
    }
    if (point.win_permille > 1000) {
      return invalid("calibration probability exceeds 1000");
    }
    if (index > 0) {
      const CalibrationPoint& previous = network.calibration[index - 1];
      if (point.score_cp <= previous.score_cp) {
        return invalid("calibration scores are not strictly increasing");
      }
      if (point.win_permille < previous.win_permille) {
        return invalid("calibration probabilities decrease");
      }
    }
  }
  report.valid = true;
  return report;
}

}  // namespace

ValidationReport validate(const Network& network) {
  ValidationReport report = check_metadata(network);
  if (!report.valid) {
    return report;
  }
  auto invalid = [&](std::string message) {
    report.valid = false;
    report.error = std::move(message);
    return report;
  };
  const std::uint64_t feature_count =
      static_cast<std::uint64_t>(network.input_rows) * network.hidden;
  const std::uint64_t output_count =
      static_cast<std::uint64_t>(network.heads.size()) *
      network.output_buckets * 2u * network.hidden;
  const std::uint64_t bias_count =
      static_cast<std::uint64_t>(network.heads.size()) *
      network.output_buckets;
  if (network.feature_weights.size() != feature_count) {
    return invalid("feature weight count does not match header");
  }
  if (network.feature_bias.size() != network.hidden) {
    return invalid("feature bias count does not match header");
  }
  if (network.output_weights.size() != output_count) {
    return invalid("output weight count does not match header");
  }
  if (network.output_bias.size() != bias_count) {
    return invalid("output bias count does not match header");
  }
  if (serialized_size(network) == 0) {
    return invalid("serialized size overflow");
  }
  report.valid = true;
  return report;
}

std::vector<std::uint8_t> serialize(const Network& network) {
  if (!validate(network).valid) {
    return {};
  }
  Writer writer;
  writer.data().reserve(serialized_size(network));
  writer.bytes(schema::kMagic);
  writer.u32(network.format_version);
  writer.u32(network.flags);
  writer.u32(network.eval_scale_q8);
  writer.u32(network.output_buckets);
  writer.u32(network.hidden);
  writer.u32(network.input_rows);
  writer.u32(static_cast<std::uint32_t>(network.feature_groups.size()));
  writer.u32(static_cast<std::uint32_t>(network.heads.size()));
  writer.u32(static_cast<std::uint32_t>(network.calibration.size()));
  writer.u32(network.bucket_rule);
  for (int index = 0; index < 4; ++index) {
    writer.u32(0);  // reserved 48..63
  }
  for (const FeatureGroup& group : network.feature_groups) {
    writer.u32(group.extractor_id);
    writer.u32(group.extractor_version);
    writer.u32(group.row_offset);
    writer.u32(group.row_count);
  }
  for (const Head& head : network.heads) {
    write_head_name(writer, head);
    writer.u32(head.flags);
    writer.u32(head.reserved);
  }
  for (const CalibrationPoint& point : network.calibration) {
    writer.i32(point.score_cp);
    writer.u16(point.win_permille);
    writer.u16(point.reserved);
  }
  for (const std::int16_t weight : network.feature_weights) {
    writer.i16(weight);
  }
  for (const std::int16_t bias : network.feature_bias) {
    writer.i16(bias);
  }
  for (const std::int16_t weight : network.output_weights) {
    writer.i16(weight);
  }
  for (const std::int32_t bias : network.output_bias) {
    writer.i32(bias);
  }
  const std::uint32_t checksum = fnv1a(writer.data());
  writer.u32(checksum);
  return std::move(writer.data());
}

std::optional<Network> deserialize(std::span<const std::uint8_t> bytes,
                                   std::string* error) {
  if (bytes.size() < schema::kHeaderBytes + schema::kChecksumBytes) {
    fail(error, "file is too short for a TACT header");
    return std::nullopt;
  }
  if (bytes.size() > schema::kMaxFileBytes) {
    fail(error, "TACT file exceeds the v1 size limit");
    return std::nullopt;
  }
  if (!std::equal(schema::kMagic.begin(), schema::kMagic.end(),
                  bytes.begin())) {
    fail(error, "magic bytes do not match TACT");
    return std::nullopt;
  }
  Reader header(bytes.subspan(schema::kMagic.size()));
  Network network;
  std::uint32_t group_count = 0;
  std::uint32_t head_count = 0;
  std::uint32_t calibration_count = 0;
  bool ok = header.u32(network.format_version) && header.u32(network.flags) &&
            header.u32(network.eval_scale_q8) &&
            header.u32(network.output_buckets) && header.u32(network.hidden) &&
            header.u32(network.input_rows) && header.u32(group_count) &&
            header.u32(head_count) && header.u32(calibration_count) &&
            header.u32(network.bucket_rule);
  for (int index = 0; index < 4 && ok; ++index) {
    std::uint32_t padding = 0;
    ok = header.u32(padding) && padding == 0;
  }
  if (!ok) {
    fail(error, "malformed TACT header");
    return std::nullopt;
  }
  if (network.format_version != schema::kFormatVersion) {
    fail(error, "unsupported TACT format version");
    return std::nullopt;
  }
  if (network.flags != 0) {
    fail(error, "header flags must be zero");
    return std::nullopt;
  }
  if (network.bucket_rule != schema::kBucketRulePieceCount) {
    fail(error, "unsupported bucket rule");
    return std::nullopt;
  }
  if (network.eval_scale_q8 == 0 ||
      network.eval_scale_q8 > schema::kMaxEvalScaleQ8) {
    fail(error, "eval scale out of range");
    return std::nullopt;
  }
  if (group_count == 0 || group_count > schema::kMaxFeatureGroups) {
    fail(error, "feature group count out of range");
    return std::nullopt;
  }
  if (head_count == 0 || head_count > schema::kMaxHeads) {
    fail(error, "head count out of range");
    return std::nullopt;
  }
  if (calibration_count > schema::kMaxCalibrationPoints) {
    fail(error, "calibration point count out of range");
    return std::nullopt;
  }
  if (network.hidden == 0 || network.hidden > schema::kMaxHidden ||
      network.input_rows == 0 ||
      network.input_rows > schema::kMaxInputRows) {
    fail(error, "network dimensions out of range");
    return std::nullopt;
  }
  if (network.output_buckets == 0 ||
      network.output_buckets > schema::kMaxOutputBuckets) {
    fail(error, "output bucket count out of range");
    return std::nullopt;
  }
  const std::uint64_t expected =
      static_cast<std::uint64_t>(schema::kHeaderBytes) +
      static_cast<std::uint64_t>(group_count) * schema::kFeatureGroupBytes +
      static_cast<std::uint64_t>(head_count) * schema::kHeadBytes +
      static_cast<std::uint64_t>(calibration_count) *
          schema::kCalibrationPointBytes +
      static_cast<std::uint64_t>(network.input_rows) * network.hidden *
          sizeof(std::int16_t) +
      static_cast<std::uint64_t>(network.hidden) * sizeof(std::int16_t) +
      static_cast<std::uint64_t>(head_count) * network.output_buckets * 2u *
          network.hidden * sizeof(std::int16_t) +
      static_cast<std::uint64_t>(head_count) * network.output_buckets *
          sizeof(std::int32_t) +
      schema::kChecksumBytes;
  if (expected != bytes.size()) {
    fail(error, "TACT file size does not match the header");
    return std::nullopt;
  }
  const std::uint32_t stored_checksum = fnv1a(bytes.subspan(0, bytes.size() - 4));
  Reader checksum_reader(bytes.subspan(bytes.size() - 4));
  std::uint32_t declared_checksum = 0;
  if (!checksum_reader.u32(declared_checksum) ||
      declared_checksum != stored_checksum) {
    fail(error, "TACT checksum mismatch");
    return std::nullopt;
  }
  network.feature_groups.resize(group_count);
  network.heads.resize(head_count);
  network.calibration.resize(calibration_count);
  Reader reader(bytes.subspan(schema::kHeaderBytes,
                             bytes.size() - schema::kHeaderBytes - 4));
  bool parsed = true;
  for (FeatureGroup& group : network.feature_groups) {
    parsed = parsed && reader.u32(group.extractor_id) &&
             reader.u32(group.extractor_version) &&
             reader.u32(group.row_offset) && reader.u32(group.row_count);
  }
  for (Head& head : network.heads) {
    parsed = parsed &&
             reader.read_bytes(head.name.data(), head.name.size()) &&
             reader.u32(head.flags) && reader.u32(head.reserved);
  }
  for (CalibrationPoint& point : network.calibration) {
    parsed = parsed && reader.i32(point.score_cp) &&
             reader.u16(point.win_permille) && reader.u16(point.reserved);
  }
  if (!parsed) {
    fail(error, "truncated TACT metadata");
    return std::nullopt;
  }
  const ValidationReport metadata = check_metadata(network);
  if (!metadata.valid) {
    fail(error, metadata.error);
    return std::nullopt;
  }
  const std::size_t feature_count =
      static_cast<std::size_t>(network.input_rows) * network.hidden;
  const std::size_t output_count = static_cast<std::size_t>(head_count) *
                                   network.output_buckets * 2u * network.hidden;
  const std::size_t bias_count =
      static_cast<std::size_t>(head_count) * network.output_buckets;
  network.feature_weights.resize(feature_count);
  network.feature_bias.resize(network.hidden);
  network.output_weights.resize(output_count);
  network.output_bias.resize(bias_count);
  for (std::int16_t& weight : network.feature_weights) {
    parsed = parsed && reader.i16(weight);
  }
  for (std::int16_t& bias : network.feature_bias) {
    parsed = parsed && reader.i16(bias);
  }
  for (std::int16_t& weight : network.output_weights) {
    parsed = parsed && reader.i16(weight);
  }
  for (std::int32_t& bias : network.output_bias) {
    parsed = parsed && reader.i32(bias);
  }
  if (!parsed || !reader.at_end()) {
    fail(error, "malformed TACT weight payload");
    return std::nullopt;
  }
  const ValidationReport report = validate(network);
  if (!report.valid) {
    fail(error, report.error);
    return std::nullopt;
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
    fail(error, "cannot open network file");
    return std::nullopt;
  }
  const std::streampos end = input.tellg();
  if (end < 0) {
    fail(error, "failed to determine network file size");
    return std::nullopt;
  }
  if (static_cast<std::uint64_t>(end) > schema::kMaxFileBytes) {
    fail(error, "TACT file exceeds the v1 size limit");
    return std::nullopt;
  }
  input.seekg(0);
  const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(input)),
                                        std::istreambuf_iterator<char>());
  if (!input.good() && !input.eof()) {
    fail(error, "failed to read network file");
    return std::nullopt;
  }
  return deserialize(bytes, error);
}

Network make_default_network(std::uint32_t hidden, bool with_activity,
                             std::uint32_t head_count) {
  if (hidden == 0 || hidden > schema::kMaxHidden || head_count == 0 ||
      head_count > schema::kMaxHeads) {
    return Network{};
  }
  Network network;
  network.hidden = hidden;
  network.feature_groups = {
      {schema::kExtractorPieceSquare, schema::kExtractorVersionV1, 0,
       schema::kPieceSquareRows},
      {schema::kExtractorPieceCount, schema::kExtractorVersionV1,
       schema::kMaterialOffset, schema::kPieceCountRows},
      {schema::kExtractorSideToMove, schema::kExtractorVersionV1,
       schema::kTempoRow, schema::kSideToMoveRows},
  };
  if (with_activity) {
    network.feature_groups.push_back(
        {schema::kExtractorActivityMotifs, schema::kExtractorVersionV1,
         schema::kActivityOffset, schema::kActivityMotifRows});
    network.input_rows = schema::kActivityInputRows;
  } else {
    network.input_rows = schema::kBaseInputRows;
  }
  network.heads.resize(head_count);
  for (std::uint32_t index = 0; index < head_count; ++index) {
    const std::string name =
        head_count == 1 ? "score" : "head" + std::to_string(index);
    for (std::size_t slot = 0;
         slot < name.size() && slot < schema::kMaxHeadName - 1; ++slot) {
      network.heads[index].name[slot] = name[slot];
    }
  }
  network.feature_weights.assign(
      static_cast<std::size_t>(network.input_rows) * hidden, 0);
  network.feature_bias.assign(hidden, 0);
  network.output_weights.assign(
      static_cast<std::size_t>(head_count) * network.output_buckets * 2u *
          hidden,
      0);
  network.output_bias.assign(
      static_cast<std::size_t>(head_count) * network.output_buckets, 0);
  return network;
}

}  // namespace tact
