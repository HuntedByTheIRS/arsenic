#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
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

std::uint32_t read_u32(const std::vector<std::uint8_t>& bytes,
                       std::size_t offset) {
  std::uint32_t value = 0;
  for (int shift = 0; shift < 32; shift += 8) {
    value |= static_cast<std::uint32_t>(bytes[offset + shift / 8]) << shift;
  }
  return value;
}

void write_u32(std::vector<std::uint8_t>& bytes, std::size_t offset,
               std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    bytes[offset + shift / 8] = static_cast<std::uint8_t>(value >> shift);
  }
}

void fix_checksum(std::vector<std::uint8_t>& bytes) {
  const std::uint32_t checksum = tact::fnv1a(
      std::span<const std::uint8_t>(bytes.data(), bytes.size() - 4));
  write_u32(bytes, bytes.size() - 4, checksum);
}

}  // namespace

int main() {
  using namespace tact;
  std::string error;

  const auto fnv_of = [](std::string_view text) {
    return fnv1a(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
  };
  check(fnv_of("") == 0x811c9dc5u, "FNV-1a empty vector");
  check(fnv_of("a") == 0xe40c292cu, "FNV-1a single byte");
  check(fnv_of("foobar") == 0xbf9cf968u, "FNV-1a foobar vector");

  const Network base = make_default_network();
  check(validate(base).valid, "default network validates");
  check(base.format_version == schema::kFormatVersion, "format version");
  check(base.bucket_rule == schema::kBucketRulePieceCount, "bucket rule");
  check(base.input_rows == 901, "default input rows");
  check(base.output_buckets == 8 && base.hidden == 512,
        "default dimensions");
  check(base.feature_groups.size() == 3, "default feature groups");
  check(base.heads.size() == 1 && base.heads[0].name_view() == "score",
        "default head name");
  const std::vector<std::uint8_t> base_bytes = serialize(base);
  check(!base_bytes.empty(), "default network serializes");
  check(base_bytes.size() == serialized_size(base), "serialized size matches");
  check(read_u32(base_bytes, 8) == schema::kFormatVersion, "header version");
  check(read_u32(base_bytes, 12) == 0, "header flags zero");
  check(read_u32(base_bytes, 16) == schema::kDefaultEvalScaleQ8,
        "header eval scale");
  check(read_u32(base_bytes, 20) == 8, "header buckets");
  check(read_u32(base_bytes, 24) == 512, "header hidden");
  check(read_u32(base_bytes, 28) == 901, "header input rows");
  check(read_u32(base_bytes, 32) == 3, "header group count");
  check(read_u32(base_bytes, 36) == 1, "header head count");
  check(read_u32(base_bytes, 40) == 0, "header calibration count");
  check(read_u32(base_bytes, 44) == schema::kBucketRulePieceCount,
        "header bucket rule");
  for (std::size_t offset = 48; offset < 64; offset += 4) {
    check(read_u32(base_bytes, offset) == 0, "header reserved zero");
  }
  check(read_u32(base_bytes, 64) == 1 && read_u32(base_bytes, 68) == 1 &&
            read_u32(base_bytes, 72) == 0 &&
            read_u32(base_bytes, 76) == 768,
        "first feature group layout");
  check(std::string_view(
            reinterpret_cast<const char*>(base_bytes.data() + 112), 5) ==
            "score" &&
            base_bytes[117] == 0,
        "first head name offset");
  const std::uint32_t base_checksum =
      fnv1a(std::span<const std::uint8_t>(base_bytes.data(),
                                          base_bytes.size() - 4));
  check(read_u32(base_bytes, base_bytes.size() - 4) == base_checksum,
        "checksum footer value");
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
  const std::vector<std::uint8_t> activity_bytes = serialize(activity);
  const auto activity_loaded = deserialize(activity_bytes, &error);
  check(activity_loaded.has_value() && validate(*activity_loaded).valid,
        "activity layout round trips");

  Network reordered;
  reordered.input_rows = 909;
  reordered.feature_groups = {
      {schema::kExtractorPieceCount, 1, 0, schema::kPieceCountRows},
      {schema::kExtractorSideToMove, 1, 132, schema::kSideToMoveRows},
      {schema::kExtractorActivityMotifs, 1, 133, schema::kActivityMotifRows},
      {schema::kExtractorPieceSquare, 1, 141, schema::kPieceSquareRows},
  };
  reordered.hidden = 2;
  reordered.heads.resize(1);
  reordered.heads[0].name[0] = 's';
  reordered.heads[0].name[1] = 'c';
  reordered.heads[0].name[2] = 'o';
  reordered.heads[0].name[3] = 'r';
  reordered.heads[0].name[4] = 'e';
  reordered.feature_weights.assign(909 * 2, 0);
  reordered.feature_bias.assign(2, 0);
  reordered.output_weights.assign(8 * 2 * 2, 0);
  reordered.output_bias.assign(8, 0);
  check(validate(reordered).valid, "reordered contiguous layout validates");

  const Network multi = make_default_network(8, false, 3);
  check(validate(multi).valid, "multi-head network validates");
  check(multi.heads.size() == 3 && multi.heads[0].name_view() == "head0" &&
            multi.heads[2].name_view() == "head2",
        "multi-head names");
  const std::vector<std::uint8_t> multi_bytes = serialize(multi);
  const auto multi_loaded = deserialize(multi_bytes, &error);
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
  calibrated.calibration = {
      {-1000, 100, 0},
      {0, 500, 0},
      {1000, 900, 0},
  };
  check(validate(calibrated).valid, "calibrated network validates");
  const std::vector<std::uint8_t> calibrated_bytes = serialize(calibrated);
  const auto calibrated_loaded = deserialize(calibrated_bytes, &error);
  check(calibrated_loaded.has_value() &&
            calibrated_loaded->calibration.size() == 3 &&
            calibrated_loaded->calibration[1].win_permille == 500,
        "calibration table round trips");

  {
    Network maximum = make_default_network(schema::kMaxHidden, false,
                                           schema::kMaxHeads);
    maximum.eval_scale_q8 = schema::kMaxEvalScaleQ8;
    maximum.calibration.resize(schema::kMaxCalibrationPoints);
    for (std::size_t index = 0; index < maximum.calibration.size(); ++index) {
      maximum.calibration[index].score_cp =
          static_cast<std::int32_t>(index * 2) - 512;
      maximum.calibration[index].win_permille = static_cast<std::uint16_t>(
          index * 1000 / (schema::kMaxCalibrationPoints - 1));
    }
    check(validate(maximum).valid, "maximum dimensions validate");
    const std::vector<std::uint8_t> maximum_bytes = serialize(maximum);
    check(maximum_bytes.size() <= schema::kMaxFileBytes,
          "maximum network within file cap");
    const auto maximum_loaded = deserialize(maximum_bytes, &error);
    check(maximum_loaded.has_value() &&
              maximum_loaded->calibration.size() ==
                  schema::kMaxCalibrationPoints,
          "maximum network round trips: " + error);
  }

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
  std::vector<std::uint8_t> bad_footer = base_bytes;
  bad_footer.back() ^= 0x01;
  check(!deserialize(bad_footer, &error).has_value(),
        "checksum footer corruption rejected");
  std::vector<std::uint8_t> future = base_bytes;
  write_u32(future, 8, 2);
  fix_checksum(future);
  check(!deserialize(future, &error).has_value(),
        "unsupported format version is rejected");
  std::vector<std::uint8_t> bad_flags = base_bytes;
  write_u32(bad_flags, 12, 1);
  fix_checksum(bad_flags);
  check(!deserialize(bad_flags, &error).has_value(),
        "file header flags must be zero");
  std::vector<std::uint8_t> bad_rule = base_bytes;
  write_u32(bad_rule, 44, 2);
  fix_checksum(bad_rule);
  check(!deserialize(bad_rule, &error).has_value(),
        "unknown bucket rule in file rejected");
  std::vector<std::uint8_t> bad_reserved = base_bytes;
  write_u32(bad_reserved, 48, 1);
  fix_checksum(bad_reserved);
  check(!deserialize(bad_reserved, &error).has_value(),
        "nonzero header reserved field rejected");
  std::vector<std::uint8_t> bad_group_rows = base_bytes;
  write_u32(bad_group_rows, 64 + 12, 767);
  fix_checksum(bad_group_rows);
  check(!deserialize(bad_group_rows, &error).has_value(),
        "bad feature group row count in file rejected");

  const std::size_t head_start = 64 + 3 * 16;
  std::vector<std::uint8_t> bad_head_flags = multi_bytes;
  write_u32(bad_head_flags, head_start + 16, 1);
  fix_checksum(bad_head_flags);
  check(!deserialize(bad_head_flags, &error).has_value(),
        "nonzero head flags in file rejected");
  std::vector<std::uint8_t> duplicate_heads_bytes = multi_bytes;
  for (std::size_t index = 0; index < 5; ++index) {
    duplicate_heads_bytes[head_start + 24 + index] =
        duplicate_heads_bytes[head_start + index];
  }
  duplicate_heads_bytes[head_start + 24 + 5] = 0;
  fix_checksum(duplicate_heads_bytes);
  check(!deserialize(duplicate_heads_bytes, &error).has_value(),
        "duplicate head names in file rejected");
  std::vector<std::uint8_t> bad_head_name = base_bytes;
  bad_head_name[head_start] = 0x01;
  fix_checksum(bad_head_name);
  check(!deserialize(bad_head_name, &error).has_value(),
        "non-printable head name in file rejected");
  std::vector<std::uint8_t> unterminated = base_bytes;
  for (std::size_t index = 0; index < schema::kMaxHeadName; ++index) {
    unterminated[head_start + index] = 'A';
  }
  fix_checksum(unterminated);
  check(!deserialize(unterminated, &error).has_value(),
        "unterminated head name in file rejected");
  const std::size_t calibration_offset = head_start + 24;
  std::vector<std::uint8_t> bad_calibration_bytes = calibrated_bytes;
  bad_calibration_bytes[calibration_offset + 8 + 4] = 0;
  bad_calibration_bytes[calibration_offset + 8 + 5] = 0;
  fix_checksum(bad_calibration_bytes);
  check(!deserialize(bad_calibration_bytes, &error).has_value(),
        "decreasing calibration probability in file rejected");

  std::vector<std::uint8_t> too_large(schema::kMaxFileBytes + 1, 0);
  check(!deserialize(too_large, &error).has_value(),
        "oversized file rejected before parsing");
  const std::filesystem::path oversized_path =
      std::filesystem::temp_directory_path() /
      ("tact_oversized_test_" + std::to_string(std::rand()) + ".tact");
  {
    std::ofstream oversized(oversized_path, std::ios::binary | std::ios::trunc);
    oversized.write(reinterpret_cast<const char*>(too_large.data()),
                    static_cast<std::streamsize>(too_large.size()));
  }
  error.clear();
  check(!load(oversized_path.string(), &error).has_value() &&
            error.find("exceeds") != std::string::npos,
        "oversized file rejected by load before reading contents");
  std::filesystem::remove(oversized_path);

  Network hidden_zero = make_default_network();
  hidden_zero.hidden = 0;
  check(!validate(hidden_zero).valid, "zero hidden rejected");
  Network invalid_default = make_default_network(0);
  check(!validate(invalid_default).valid, "invalid default dims rejected");
  Network scale_zero = make_default_network();
  scale_zero.eval_scale_q8 = 0;
  check(!validate(scale_zero).valid, "zero eval scale rejected");
  Network unknown_flag = make_default_network();
  unknown_flag.flags = 1;
  check(!validate(unknown_flag).valid, "nonzero flag rejected");
  Network bad_bucket_rule = make_default_network();
  bad_bucket_rule.bucket_rule = 2;
  check(!validate(bad_bucket_rule).valid, "unknown bucket rule rejected");
  Network bad_extractor = make_default_network();
  bad_extractor.feature_groups[0].extractor_id = 99;
  check(!validate(bad_extractor).valid, "unknown extractor rejected");
  Network bad_layout = make_default_network();
  bad_layout.feature_groups[1].row_offset = 769;
  check(!validate(bad_layout).valid, "non-contiguous groups rejected");
  Network bad_group_rows_memory = make_default_network();
  bad_group_rows_memory.feature_groups[0].row_count = 767;
  check(!validate(bad_group_rows_memory).valid,
        "group row count mismatch rejected");
  Network short_rows = make_default_network();
  short_rows.feature_groups.pop_back();
  check(!validate(short_rows).valid, "uncovered rows rejected");
  Network duplicate_groups = make_default_network();
  duplicate_groups.feature_groups[1].extractor_id =
      schema::kExtractorPieceSquare;
  duplicate_groups.feature_groups[1].row_count = schema::kPieceSquareRows;
  check(!validate(duplicate_groups).valid, "duplicate extractor rejected");
  Network short_weights = make_default_network();
  short_weights.feature_weights.pop_back();
  check(!validate(short_weights).valid, "short feature weights rejected");
  Network bad_name = make_default_network();
  bad_name.heads[0].name.fill('A');
  check(!validate(bad_name).valid, "unterminated head name rejected");
  Network duplicate_heads = make_default_network(8, false, 2);
  duplicate_heads.heads[1] = duplicate_heads.heads[0];
  check(!validate(duplicate_heads).valid, "duplicate head names rejected");
  Network one_point = make_default_network();
  one_point.calibration = {{0, 500, 0}};
  check(!validate(one_point).valid, "single calibration point rejected");
  Network flat_scores = make_default_network();
  flat_scores.calibration = {{0, 500, 0}, {0, 600, 0}};
  check(!validate(flat_scores).valid,
        "duplicate calibration scores rejected");
  Network falling_probability = make_default_network();
  falling_probability.calibration = {{0, 600, 0}, {100, 500, 0}};
  check(!validate(falling_probability).valid,
        "falling calibration probability rejected");
  Network too_high_probability = make_default_network();
  too_high_probability.calibration = {{0, 500, 0}, {100, 1001, 0}};
  check(!validate(too_high_probability).valid,
        "calibration probability over 1000 rejected");
  check(serialize(hidden_zero).empty(), "invalid network does not serialize");
  check(!save(hidden_zero, "tact_invalid_file.tact"),
        "invalid network does not save");

  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("tact_format_test_" + std::to_string(std::rand()) + ".tact");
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
