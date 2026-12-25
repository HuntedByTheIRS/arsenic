#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "tact/eval.hpp"
#include "tact/format.hpp"
#include "tact/schema.hpp"
#include "trioxide/fen.hpp"

namespace {

void print_usage(std::ostream& out) {
  out << "usage: tact <command> [options]\n"
      << "\n"
      << "Commands:\n"
      << "  init       write a zero network with the default layout\n"
      << "  inspect    print network metadata, feature groups, and heads\n"
      << "  trace      print the additive head trace for a FEN\n"
      << "  eval       print the side-to-move score for a FEN\n"
      << "  calibrate  map a score through the stored calibration table\n"
      << "  schema     print the v1 layout and quantization schema as JSON\n"
      << "\n"
      << "Options:\n"
      << "  --net FILE       network file for inspect, trace, eval, calibrate\n"
      << "  --out FILE       output path for init\n"
      << "  --hidden N       hidden width for init (default 512)\n"
      << "  --layout v1|v2   base layout or base plus activity motifs (default v1)\n"
      << "  --score N        score in centipawns for calibrate\n";
}

std::string trim_text(std::string_view text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end &&
         (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\n' ||
          text[begin] == '\r')) {
    ++begin;
  }
  while (end > begin &&
         (text[end - 1] == ' ' || text[end - 1] == '\t' ||
          text[end - 1] == '\n' || text[end - 1] == '\r')) {
    --end;
  }
  return std::string(text.substr(begin, end - begin));
}

std::string join_fen(const std::vector<std::string>& args) {
  std::string result;
  for (const std::string& part : args) {
    if (!result.empty()) {
      result.push_back(' ');
    }
    result += part;
  }
  return trim_text(result);
}

int command_init(const std::vector<std::string>& args) {
  std::string output;
  std::uint32_t hidden = 512;
  std::string layout = "v1";
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--out" && index + 1 < args.size()) {
      output = args[++index];
    } else if (args[index] == "--hidden" && index + 1 < args.size()) {
      try {
        hidden = static_cast<std::uint32_t>(std::stoul(args[++index]));
      } catch (...) {
        std::cerr << "invalid hidden width\n";
        return 2;
      }
    } else if (args[index] == "--layout" && index + 1 < args.size()) {
      layout = args[++index];
    } else {
      std::cerr << "unknown init argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (output.empty()) {
    std::cerr << "init requires --out FILE\n";
    return 2;
  }
  if (layout != "v1" && layout != "v2") {
    std::cerr << "layout must be v1 or v2\n";
    return 2;
  }
  const tact::Network network =
      tact::make_default_network(hidden, layout == "v2", 1);
  const auto report = tact::validate(network);
  if (!report.valid) {
    std::cerr << "default network failed validation: " << report.error << '\n';
    return 1;
  }
  if (!tact::save(network, output)) {
    std::cerr << "failed to write " << output << '\n';
    return 1;
  }
  std::cout << "wrote " << output << " ("
            << tact::serialized_size(network) << " bytes, "
            << network.feature_groups.size() << " feature groups, "
            << network.input_rows << " rows, " << hidden << " hidden)\n";
  return 0;
}

int command_inspect(const std::vector<std::string>& args) {
  std::string net_path;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net" && index + 1 < args.size()) {
      net_path = args[++index];
    } else {
      std::cerr << "unknown inspect argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (net_path.empty()) {
    std::cerr << "inspect requires --net FILE\n";
    return 2;
  }
  std::string error;
  const auto network = tact::load(net_path, &error);
  if (!network.has_value()) {
    std::cerr << "failed to load " << net_path << ": " << error << '\n';
    return 1;
  }
  std::cout << "TACT network\n";
  std::cout << "format_version " << network->format_version << '\n';
  std::cout << "flags 0x" << std::hex << network->flags << std::dec << '\n';
  std::cout << "eval_scale_q8 " << network->eval_scale_q8 << '\n';
  std::cout << "output_buckets " << network->output_buckets << '\n';
  std::cout << "hidden " << network->hidden << '\n';
  std::cout << "input_rows " << network->input_rows << '\n';
  std::cout << "bytes " << tact::serialized_size(*network) << '\n';
  std::cout << "feature_groups " << network->feature_groups.size() << '\n';
  for (const tact::FeatureGroup& group : network->feature_groups) {
    std::cout << "  extractor " << group.extractor_id << " v"
              << group.extractor_version << " rows " << group.row_offset << ".."
              << (group.row_offset + group.row_count - 1) << " ("
              << group.row_count << ")\n";
  }
  std::cout << "heads " << network->heads.size() << '\n';
  for (const tact::Head& head : network->heads) {
    std::cout << "  " << head.name_view() << " flags=" << head.flags << '\n';
  }
  std::cout << "calibration " << network->calibration.size() << '\n';
  for (const tact::CalibrationPoint& point : network->calibration) {
    std::cout << "  " << point.score_cp << " " << point.win_permille << '\n';
  }
  std::cout << "weights feature=" << network->feature_weights.size()
            << " feature_bias=" << network->feature_bias.size()
            << " output=" << network->output_weights.size()
            << " output_bias=" << network->output_bias.size() << '\n';
  return 0;
}

int command_trace(const std::vector<std::string>& args) {
  std::string net_path;
  std::vector<std::string> fen_parts;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net" && index + 1 < args.size()) {
      net_path = args[++index];
    } else {
      fen_parts.push_back(args[index]);
    }
  }
  if (net_path.empty() || fen_parts.empty()) {
    std::cerr << "trace requires --net FILE and a FEN\n";
    return 2;
  }
  std::string error;
  const auto network = tact::load(net_path, &error);
  if (!network.has_value()) {
    std::cerr << "failed to load " << net_path << ": " << error << '\n';
    return 1;
  }
  const std::string fen = join_fen(fen_parts);
  const auto position = trioxide::fen::parse_fen(fen);
  if (!position.has_value()) {
    std::cerr << "invalid FEN: " << fen << '\n';
    return 2;
  }
  const tact::EvaluationTrace trace = tact::evaluate_trace(*network, *position);
  std::cout << tact::format_trace(*network, trace);
  const auto probability = tact::calibrate(*network, trace.score);
  if (probability.has_value()) {
    std::cout << "win_permille " << *probability << '\n';
  }
  return 0;
}

int command_eval(const std::vector<std::string>& args) {
  std::string net_path;
  std::vector<std::string> fen_parts;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net" && index + 1 < args.size()) {
      net_path = args[++index];
    } else {
      fen_parts.push_back(args[index]);
    }
  }
  if (net_path.empty() || fen_parts.empty()) {
    std::cerr << "eval requires --net FILE and a FEN\n";
    return 2;
  }
  std::string error;
  const auto network = tact::load(net_path, &error);
  if (!network.has_value()) {
    std::cerr << "failed to load " << net_path << ": " << error << '\n';
    return 1;
  }
  const std::string fen = join_fen(fen_parts);
  const auto position = trioxide::fen::parse_fen(fen);
  if (!position.has_value()) {
    std::cerr << "invalid FEN: " << fen << '\n';
    return 2;
  }
  std::cout << tact::evaluate(*network, *position) << '\n';
  return 0;
}

int command_calibrate(const std::vector<std::string>& args) {
  std::string net_path;
  bool have_score = false;
  std::int32_t score = 0;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net" && index + 1 < args.size()) {
      net_path = args[++index];
    } else if (args[index] == "--score" && index + 1 < args.size()) {
      try {
        score = static_cast<std::int32_t>(std::stol(args[++index]));
        have_score = true;
      } catch (...) {
        std::cerr << "invalid score\n";
        return 2;
      }
    } else {
      std::cerr << "unknown calibrate argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (net_path.empty() || !have_score) {
    std::cerr << "calibrate requires --net FILE and --score N\n";
    return 2;
  }
  std::string error;
  const auto network = tact::load(net_path, &error);
  if (!network.has_value()) {
    std::cerr << "failed to load " << net_path << ": " << error << '\n';
    return 1;
  }
  const auto probability = tact::calibrate(*network, score);
  if (!probability.has_value()) {
    std::cerr << "network has no calibration table\n";
    return 1;
  }
  std::cout << "win_permille " << *probability << '\n';
  return 0;
}

void print_schema_json(std::ostream& out) {
  out << "{\n";
  out << "  \"format_version\": " << tact::schema::kFormatVersion << ",\n";
  out << "  \"magic_hex\": \"544143544e455400\",\n";
  out << "  \"limits\": {\n";
  out << "    \"header_bytes\": " << tact::schema::kHeaderBytes << ",\n";
  out << "    \"feature_group_bytes\": " << tact::schema::kFeatureGroupBytes
      << ",\n";
  out << "    \"head_bytes\": " << tact::schema::kHeadBytes << ",\n";
  out << "    \"calibration_point_bytes\": "
      << tact::schema::kCalibrationPointBytes << ",\n";
  out << "    \"checksum_bytes\": " << tact::schema::kChecksumBytes << ",\n";
  out << "    \"max_head_name\": " << tact::schema::kMaxHeadName << ",\n";
  out << "    \"max_active_rows\": " << tact::schema::kMaxActiveRows << ",\n";
  out << "    \"max_hidden\": " << tact::schema::kMaxHidden << ",\n";
  out << "    \"max_output_buckets\": " << tact::schema::kMaxOutputBuckets
      << ",\n";
  out << "    \"max_input_rows\": " << tact::schema::kMaxInputRows << ",\n";
  out << "    \"max_feature_groups\": " << tact::schema::kMaxFeatureGroups
      << ",\n";
  out << "    \"max_heads\": " << tact::schema::kMaxHeads << ",\n";
  out << "    \"max_calibration_points\": "
      << tact::schema::kMaxCalibrationPoints << ",\n";
  out << "    \"max_eval_scale_q8\": " << tact::schema::kMaxEvalScaleQ8 << ",\n";
  out << "    \"max_score_cp\": " << tact::schema::kMaxScoreCp << "\n";
  out << "  },\n";
  out << "  \"quantization\": {\n";
  out << "    \"activation\": " << tact::schema::kQuantActivation << ",\n";
  out << "    \"output\": " << tact::schema::kQuantOutput << ",\n";
  out << "    \"score_denominator\": " << tact::schema::kScoreDenominator
      << ",\n";
  out << "    \"default_eval_scale_q8\": "
      << tact::schema::kDefaultEvalScaleQ8 << "\n";
  out << "  },\n";
  out << "  \"flags\": {\"calibration\": " << tact::schema::kFlagCalibration
      << "},\n";
  out << "  \"extractors\": [\n";
  out << "    {\"id\": 1, \"name\": \"piece-square\", \"version\": 1, \"rows\": "
      << tact::schema::kPieceSquareRows << "},\n";
  out << "    {\"id\": 2, \"name\": \"piece-count\", \"version\": 1, \"rows\": "
      << tact::schema::kPieceCountRows << "},\n";
  out << "    {\"id\": 3, \"name\": \"side-to-move\", \"version\": 1, \"rows\": "
      << tact::schema::kSideToMoveRows << "},\n";
  out << "    {\"id\": 4, \"name\": \"activity-motifs\", \"version\": 1, "
         "\"rows\": "
      << tact::schema::kActivityMotifRows << "}\n";
  out << "  ],\n";
  out << "  \"layouts\": {\n";
  out << "    \"v1\": {\"input_rows\": " << tact::schema::kBaseInputRows
      << ", \"feature_groups\": [";
  out << "{\"extractor_id\": 1, \"extractor_version\": 1, \"row_offset\": 0, "
         "\"row_count\": "
      << tact::schema::kPieceSquareRows << "}, ";
  out << "{\"extractor_id\": 2, \"extractor_version\": 1, \"row_offset\": "
      << tact::schema::kMaterialOffset << ", \"row_count\": "
      << tact::schema::kPieceCountRows << "}, ";
  out << "{\"extractor_id\": 3, \"extractor_version\": 1, \"row_offset\": "
      << tact::schema::kTempoRow << ", \"row_count\": "
      << tact::schema::kSideToMoveRows << "}]},\n";
  out << "    \"v2\": {\"input_rows\": " << tact::schema::kActivityInputRows
      << ", \"feature_groups\": [";
  out << "{\"extractor_id\": 1, \"extractor_version\": 1, \"row_offset\": 0, "
         "\"row_count\": "
      << tact::schema::kPieceSquareRows << "}, ";
  out << "{\"extractor_id\": 2, \"extractor_version\": 1, \"row_offset\": "
      << tact::schema::kMaterialOffset << ", \"row_count\": "
      << tact::schema::kPieceCountRows << "}, ";
  out << "{\"extractor_id\": 3, \"extractor_version\": 1, \"row_offset\": "
      << tact::schema::kTempoRow << ", \"row_count\": "
      << tact::schema::kSideToMoveRows << "}, ";
  out << "{\"extractor_id\": 4, \"extractor_version\": 1, \"row_offset\": "
      << tact::schema::kActivityOffset << ", \"row_count\": "
      << tact::schema::kActivityMotifRows << "}]}\n";
  out << "  },\n";
  out << "  \"bucket_divisors\": {";
  for (std::uint32_t buckets = 2; buckets <= 8; ++buckets) {
    if (buckets != 2) {
      out << ", ";
    }
    out << "\"" << buckets << "\": "
        << tact::schema::bucket_divisor_for(buckets);
  }
  out << "}\n";
  out << "}\n";
}

int command_schema(const std::vector<std::string>& args) {
  if (!args.empty()) {
    std::cerr << "schema takes no arguments\n";
    return 2;
  }
  print_schema_json(std::cout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage(std::cerr);
    return 2;
  }
  const std::string command = argv[1];
  const std::vector<std::string> args(argv + 2, argv + argc);
  if (command == "init") {
    return command_init(args);
  }
  if (command == "inspect") {
    return command_inspect(args);
  }
  if (command == "trace") {
    return command_trace(args);
  }
  if (command == "eval") {
    return command_eval(args);
  }
  if (command == "calibrate") {
    return command_calibrate(args);
  }
  if (command == "schema") {
    return command_schema(args);
  }
  if (command == "help" || command == "--help" || command == "-h") {
    print_usage(std::cout);
    return 0;
  }
  std::cerr << "unknown command: " << command << '\n';
  print_usage(std::cerr);
  return 2;
}
