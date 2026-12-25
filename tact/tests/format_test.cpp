#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "tact/format.hpp"

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace tact;
  std::string error;

  const Network base = make_default_network();
  check(validate(base).valid, "default network validates");
  check(base.format_version == schema::kFormatVersion, "format version");
  check(base.input_rows == 901, "default input rows");
  check(base.output_buckets == 8 && base.hidden == 512,
        "default dimensions");
  check(base.feature_groups.size() == 3, "default feature groups");
  check(base.heads.size() == 1 && base.heads[0].name_view() == "score",
        "default head name");
  const std::vector<std::uint8_t> base_bytes = serialize(base);
  check(!base_bytes.empty(), "default network serializes");
  check(base_bytes.size() == serialized_size(base), "serialized size matches");
  const auto base_loaded =
      deserialize(std::span<const std::uint8_t>(base_bytes), &error);
  check(base_loaded.has_value(), "default network round trips: " + error);
  if (base_loaded.has_value()) {
    check(validate(*base_loaded).valid, "loaded default network validates");
    check(base_loaded->input_rows == base.input_rows, "loaded input rows");
    check(base_loaded->heads[0].name_view() == "score", "loaded head name");
    check(serialize(*base_loaded) == base_bytes, "round trip is stable");
  }

  const Network activity = make_default_network(64, true, 1);
  check(validate(activity).valid, "activity layout validates");
  check(activity.input_rows == 909, "activity input rows");
  check(activity.feature_groups.size() == 4 &&
            activity.feature_groups.back().extractor_id ==
                schema::kExtractorActivityMotifs,
        "activity feature group present");
  const auto activity_loaded =
      deserialize(serialize(activity), &error);
  check(activity_loaded.has_value() && validate(*activity_loaded).valid,
        "activity layout round trips");

  const Network multi = make_default_network(8, false, 3);
  check(validate(multi).valid, "multi-head network validates");
  check(multi.heads.size() == 3 && multi.heads[0].name_view() == "head0" &&
            multi.heads[2].name_view() == "head2",
        "multi-head names");
  const auto multi_loaded = deserialize(serialize(multi), &error);
  check(multi_loaded.has_value() && multi_loaded->heads.size() == 3,
        "multi-head network round trips");

  Network weighted = make_default_network(4, false, 2);
  for (std::size_t index = 0; index < weighted.feature_weights.size(); ++index) {
    weighted.feature_weights[index] =
        static_cast<std::int16_t>(static_cast<int>(index % 29) - 14);
  }
  for (std::size_t index = 0; index < weighted.feature_bias.size(); ++index) {
    weighted.feature_bias[index] = static_cast<std::int16_t>(index * 3 - 5);
  }
  for (std::size_t index = 0; index < weighted.output_weights.size(); ++index) {
    weighted.output_weights[index] =
        static_cast<std::int16_t>(static_cast<int>(index % 17) - 8);
  }
  for (std::size_t index = 0; index < weighted.output_bias.size(); ++index) {
    weighted.output_bias[index] = static_cast<std::int32_t>(index * 1000 - 7000);
  }
  check(validate(weighted).valid, "weighted network validates");
  const std::vector<std::uint8_t> weighted_bytes = serialize(weighted);
  const auto weighted_loaded = deserialize(weighted_bytes, &error);
  check(weighted_loaded.has_value(), "weighted network round trips: " + error);
  if (weighted_loaded.has_value()) {
    check(weighted_loaded->feature_weights == weighted.feature_weights,
          "feature weights preserved");
    check(weighted_loaded->feature_bias == weighted.feature_bias,
          "feature bias preserved");
    check(weighted_loaded->output_weights == weighted.output_weights,
          "output weights preserved");
    check(weighted_loaded->output_bias == weighted.output_bias,
          "output bias preserved");
  }

  Network calibrated = make_default_network(4);
  calibrated.flags = schema::kFlagCalibration;
  calibrated.calibration = {
      {-1000, 100, 0},
      {0, 500, 0},
      {1000, 900, 0},
  };
  check(validate(calibrated).valid, "calibrated network validates");
  const auto calibrated_loaded = deserialize(serialize(calibrated), &error);
  check(calibrated_loaded.has_value() &&
            calibrated_loaded->calibration.size() == 3 &&
            calibrated_loaded->calibration[1].win_permille == 500,
        "calibration table round trips");

  std::vector<std::uint8_t> corrupted = base_bytes;
  corrupted[corrupted.size() / 2] ^= 0x40;
  check(!deserialize(corrupted, &error).has_value(),
        "corrupted payload is rejected");
  std::vector<std::uint8_t> bad_magic = base_bytes;
  bad_magic[0] ^= 0x01;
  check(!deserialize(bad_magic, &error).has_value(),
        "bad magic is rejected");
  std::vector<std::uint8_t> truncated(base_bytes.begin(), base_bytes.end() - 1);
  check(!deserialize(truncated, &error).has_value(), "truncation is rejected");
  std::vector<std::uint8_t> trailing = base_bytes;
  trailing.push_back(0);
  check(!deserialize(trailing, &error).has_value(), "trailing bytes rejected");
  std::vector<std::uint8_t> future = base_bytes;
  future[8] = 2;
  check(!deserialize(future, &error).has_value(),
        "unsupported format version is rejected");

  Network hidden_zero = make_default_network();
  hidden_zero.hidden = 0;
  check(!validate(hidden_zero).valid, "zero hidden rejected");
  Network scale_zero = make_default_network();
  scale_zero.eval_scale_q8 = 0;
  check(!validate(scale_zero).valid, "zero eval scale rejected");
  Network unknown_flag = make_default_network();
  unknown_flag.flags = 2;
  check(!validate(unknown_flag).valid, "unknown flag rejected");
  Network bad_extractor = make_default_network();
  bad_extractor.feature_groups[0].extractor_id = 99;
  check(!validate(bad_extractor).valid, "unknown extractor rejected");
  Network bad_layout = make_default_network();
  bad_layout.feature_groups[1].row_offset = 769;
  check(!validate(bad_layout).valid, "non-contiguous groups rejected");
  Network bad_group_rows = make_default_network();
  bad_group_rows.feature_groups[0].row_count = 767;
  check(!validate(bad_group_rows).valid,
        "group row count mismatch rejected");
  Network short_rows = make_default_network();
  short_rows.feature_groups.pop_back();
  check(!validate(short_rows).valid, "uncovered rows rejected");
  Network short_weights = make_default_network();
  short_weights.feature_weights.pop_back();
  check(!validate(short_weights).valid, "short feature weights rejected");
  Network bad_name = make_default_network();
  bad_name.heads[0].name.fill('A');
  check(!validate(bad_name).valid, "unterminated head name rejected");
  Network duplicate_heads = make_default_network(8, false, 2);
  duplicate_heads.heads[1] = duplicate_heads.heads[0];
  check(!validate(duplicate_heads).valid, "duplicate head names rejected");
  Network no_calibration_flag = make_default_network();
  no_calibration_flag.calibration = {{0, 500, 0}, {100, 700, 0}};
  check(!validate(no_calibration_flag).valid,
        "calibration without flag rejected");
  Network one_point = make_default_network();
  one_point.flags = schema::kFlagCalibration;
  one_point.calibration = {{0, 500, 0}};
  check(!validate(one_point).valid, "single calibration point rejected");
  Network flat_scores = make_default_network();
  flat_scores.flags = schema::kFlagCalibration;
  flat_scores.calibration = {{0, 500, 0}, {0, 600, 0}};
  check(!validate(flat_scores).valid,
        "duplicate calibration scores rejected");
  Network falling_probability = make_default_network();
  falling_probability.flags = schema::kFlagCalibration;
  falling_probability.calibration = {{0, 600, 0}, {100, 500, 0}};
  check(!validate(falling_probability).valid,
        "falling calibration probability rejected");
  Network too_high_probability = make_default_network();
  too_high_probability.flags = schema::kFlagCalibration;
  too_high_probability.calibration = {{0, 500, 0}, {100, 1001, 0}};
  check(!validate(too_high_probability).valid,
        "calibration probability over 1000 rejected");
  check(serialize(hidden_zero).empty(), "invalid network does not serialize");
  check(!save(hidden_zero, "tact_invalid_file.tact"),
        "invalid network does not save");

  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "tact_format_test.tact";
  check(save(weighted, path.string()), "save weighted network");
  const auto file_loaded = load(path.string(), &error);
  check(file_loaded.has_value(), "load weighted network: " + error);
  if (file_loaded.has_value()) {
    check(file_loaded->feature_weights == weighted.feature_weights,
          "file round trip preserves weights");
  }
  std::filesystem::remove(path);

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "tact format_test passed\n";
  return 0;
}
