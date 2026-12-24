#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "scent/audit.hpp"
#include "scent/eval.hpp"
#include "scent/format.hpp"
#include "scent/ledger.hpp"
#include "scent/residual.hpp"
#include "scent/schema.hpp"
#include "trioxide/fen.hpp"

namespace {

void print_usage(std::ostream& out) {
  out << "usage: scent <command> [options]\n"
      << "\n"
      << "Commands:\n"
      << "  init     write the default or scaled-width zero-residual network\n"
      << "  inspect  print network metadata and concept table\n"
      << "  trace    print the concept ledger for a FEN\n"
      << "  anchors  append white-relative concept anchors to a FEN dataset\n"
      << "  audit    run the concept invariant suite\n"
      << "  diff     compare two networks per concept over a FEN dataset\n"
      << "  schema   print the v1 layout and quantization schema as JSON\n"
      << "  residual cluster eval error and rank candidate feature groups\n"
      << "  ledger   append or list concept experiment ledger records\n"
      << "\n"
      << "Options:\n"
      << "  --net FILE        network file\n"
      << "  --net-a FILE      first network for diff\n"
      << "  --net-b FILE      second network for diff\n"
      << "  --out FILE        output path for init\n"
      << "  --hidden-percent N  percent of template hidden width for init (1..200)\n"
      << "  --layout v1|v2|v3    template layout for init (default v1)\n"
      << "  --input FILE      dataset input for anchors\n"
      << "  --data FILE       FEN dataset for diff\n"
      << "  --top N           number of largest-change positions to print\n"
      << "  --mask NAME       disable a concept in trace (repeatable)\n";
}

std::string fen_from_args(const std::vector<std::string>& args,
                          std::size_t start) {
  std::string fen;
  for (std::size_t index = start; index < args.size(); ++index) {
    if (!fen.empty()) {
      fen.push_back(' ');
    }
    fen += args[index];
  }
  return fen;
}

int command_init(const std::vector<std::string>& args) {
  std::string out_path;
  std::string layout = "v1";
  int hidden_percent = 100;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--out" && index + 1 < args.size()) {
      out_path = args[++index];
    } else if (args[index] == "--layout" && index + 1 < args.size()) {
      layout = args[++index];
      if (layout != "v1" && layout != "v2" && layout != "v3") {
        std::cerr << "init --layout expects v1, v2, or v3\n";
        return 2;
      }
    } else if (args[index] == "--hidden-percent" && index + 1 < args.size()) {
      try {
        hidden_percent = std::stoi(args[++index]);
      } catch (const std::exception&) {
        std::cerr << "init --hidden-percent expects an integer"
                  << '\n';
        return 2;
      }
      if (hidden_percent < 1 || hidden_percent > 200) {
        std::cerr << "init --hidden-percent must be between 1 and 200"
                  << '\n';
        return 2;
      }
    } else {
      std::cerr << "unknown init argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (out_path.empty()) {
    std::cerr << "init requires --out FILE\n";
    return 2;
  }
  const scent::Network network =
      layout == "v3"
          ? scent::make_v3_global_network(hidden_percent)
          : (layout == "v2" ? scent::make_v2_network(hidden_percent)
                            : scent::make_default_network(hidden_percent));
  const scent::ValidationReport report = scent::validate(network);
  if (!report.valid) {
    std::cerr << "default network invalid: " << report.error << '\n';
    return 1;
  }
  if (!scent::save(network, out_path)) {
    std::cerr << "failed to write " << out_path << '\n';
    return 1;
  }
  const std::uint32_t total_hidden = [&] {
    std::uint32_t total = 0;
    for (const auto& block : network.concepts) {
      total += block.hidden;
    }
    return total;
  }();
  std::error_code size_error;
  const std::uint64_t size =
      std::filesystem::file_size(out_path, size_error);
  std::cout << "wrote " << out_path << " (" << size << " bytes, "
            << network.concepts.size() << " concepts, " << total_hidden
            << " hidden)\n";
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
  const auto network = scent::load(net_path, &error);
  if (!network.has_value()) {
    std::cerr << "failed to load " << net_path << ": " << error << '\n';
    return 1;
  }
  std::cout << "SCENT network\n"
            << "format_version " << network->format_version << "\n"
            << "flags 0x" << std::hex << network->flags << std::dec << "\n"
            << "eval_scale_q8 " << network->eval_scale_q8 << "\n"
            << "output_buckets " << network->output_buckets << "\n"
            << "input_count " << network->input_count << "\n"
            << "feature_groups " << network->feature_groups.size() << "\n";
  for (const auto& group : network->feature_groups) {
    std::cout << "  extractor " << group.extractor_id << " v"
              << group.extractor_version << " rows " << group.row_offset
              << ".." << (group.row_offset + group.row_count - 1) << "\n";
  }
  std::cout << "anchor_schema " << network->anchor_schema_version << "\n"
            << "concepts " << network->concepts.size() << "\n";
  std::uint32_t total_hidden = 0;
  for (const auto& block : network->concepts) {
    total_hidden += block.hidden;
    std::cout << "  " << block.name_view() << " hidden=" << block.hidden
              << " features=" << block.feature_row_offset << "+"
              << block.feature_row_count
              << " active_buckets=0x" << std::hex << block.active_buckets
              << std::dec << " anchor=0x" << std::hex << block.anchor_mask
              << std::dec << " bounds=[";
    for (std::size_t bucket = 0; bucket < block.residual_bound_cp.size();
         ++bucket) {
      if (bucket != 0) {
        std::cout << ',';
      }
      std::cout << block.residual_bound_cp[bucket];
    }
    std::cout << "]\n";
  }
  std::cout << "total_hidden " << total_hidden << "\n";
  return 0;
}

int command_trace(const std::vector<std::string>& args) {
  std::string net_path;
  std::vector<std::string> masks;
  std::vector<std::string> fen_parts;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net" && index + 1 < args.size()) {
      net_path = args[++index];
    } else if (args[index] == "--mask" && index + 1 < args.size()) {
      masks.push_back(args[++index]);
    } else {
      fen_parts.push_back(args[index]);
    }
  }
  if (net_path.empty() || fen_parts.empty()) {
    std::cerr << "trace requires --net FILE and a FEN\n";
    return 2;
  }
  std::string error;
  const auto network = scent::load(net_path, &error);
  if (!network.has_value()) {
    std::cerr << "failed to load " << net_path << ": " << error << '\n';
    return 1;
  }
  const std::string fen = fen_from_args(fen_parts, 0);
  const auto position = trioxide::fen::parse_fen(fen);
  if (!position.has_value()) {
    std::cerr << "invalid FEN: " << fen << '\n';
    return 2;
  }
  std::uint32_t disabled_mask = 0;
  for (const std::string& name : masks) {
    bool found = false;
    for (std::size_t index = 0; index < network->concepts.size(); ++index) {
      if (network->concepts[index].name_view() == name) {
        disabled_mask |= 1u << index;
        found = true;
        break;
      }
    }
    if (!found) {
      std::cerr << "unknown concept: " << name << '\n';
      return 2;
    }
  }
  const scent::EvaluationTrace trace =
      scent::evaluate_trace(*network, *position, disabled_mask);
  std::cout << scent::format_trace(*network, trace);
  return 0;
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

int command_audit(const std::vector<std::string>& args) {
  std::string net_path;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net" && index + 1 < args.size()) {
      net_path = args[++index];
    } else {
      std::cerr << "unknown audit argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (net_path.empty()) {
    std::cerr << "audit requires --net FILE\n";
    return 2;
  }
  std::string error;
  const auto network = scent::load(net_path, &error);
  if (!network.has_value()) {
    std::cerr << "failed to load " << net_path << ": " << error << '\n';
    return 1;
  }
  bool all_passed = true;
  for (const scent::AuditResult& result : scent::audit(*network)) {
    const char* status =
        result.skipped ? "SKIP" : (result.passed ? "PASS" : "FAIL");
    std::cout << result.name << ' ' << status << ' ' << result.detail << '\n';
    if (!result.passed && !result.skipped) {
      all_passed = false;
    }
  }
  std::cout << "audit " << (all_passed ? "PASS" : "FAIL") << '\n';
  return all_passed ? 0 : 1;
}

struct DiffAccumulator {
  std::int64_t residual_sum = 0;
  std::int64_t term_sum = 0;
  std::int32_t max_abs_residual = 0;
  std::int32_t max_abs_term = 0;
};

struct DiffPosition {
  std::int32_t score_delta = 0;
  std::int32_t score_a = 0;
  std::int32_t score_b = 0;
  std::string fen;
};

int command_diff(const std::vector<std::string>& args) {
  std::string net_a_path;
  std::string net_b_path;
  std::string data_path;
  std::size_t top_count = 10;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net-a" && index + 1 < args.size()) {
      net_a_path = args[++index];
    } else if (args[index] == "--net-b" && index + 1 < args.size()) {
      net_b_path = args[++index];
    } else if (args[index] == "--data" && index + 1 < args.size()) {
      data_path = args[++index];
    } else if (args[index] == "--top" && index + 1 < args.size()) {
      top_count = static_cast<std::size_t>(std::stoul(args[++index]));
    } else {
      std::cerr << "unknown diff argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (net_a_path.empty() || net_b_path.empty() || data_path.empty()) {
    std::cerr << "diff requires --net-a FILE --net-b FILE --data FILE\n";
    return 2;
  }
  std::string error;
  const auto net_a = scent::load(net_a_path, &error);
  if (!net_a.has_value()) {
    std::cerr << "failed to load " << net_a_path << ": " << error << '\n';
    return 1;
  }
  const auto net_b = scent::load(net_b_path, &error);
  if (!net_b.has_value()) {
    std::cerr << "failed to load " << net_b_path << ": " << error << '\n';
    return 1;
  }
  std::unordered_map<std::string, std::size_t> b_index;
  for (std::size_t index = 0; index < net_b->concepts.size(); ++index) {
    b_index.emplace(std::string(net_b->concepts[index].name_view()), index);
  }
  std::vector<int> match(net_a->concepts.size(), -1);
  for (std::size_t index = 0; index < net_a->concepts.size(); ++index) {
    const auto found =
        b_index.find(std::string(net_a->concepts[index].name_view()));
    if (found == b_index.end()) {
      std::cerr << "concept mismatch: " << net_a->concepts[index].name_view()
                << " is missing from " << net_b_path << '\n';
      return 1;
    }
    match[index] = static_cast<int>(found->second);
  }
  std::vector<DiffAccumulator> accum(net_a->concepts.size());
  std::vector<DiffPosition> positions;
  std::int64_t score_delta_sum = 0;
  std::ifstream input{data_path};
  if (!input) {
    std::cerr << "cannot open " << data_path << '\n';
    return 1;
  }
  std::string line;
  std::size_t position_count = 0;
  while (std::getline(input, line)) {
    const std::string trimmed = trim_text(line);
    if (trimmed.empty() || trimmed[0] == '#') {
      continue;
    }
    const std::size_t separator = line.find('|');
    const std::string fen = trim_text(std::string_view(line).substr(
        0, separator == std::string::npos ? line.size() : separator));
    const auto position = trioxide::fen::parse_fen(fen);
    if (!position.has_value()) {
      std::cerr << data_path << ": invalid FEN in dataset: " << fen << '\n';
      return 1;
    }
    const scent::EvaluationTrace trace_a = scent::evaluate_trace(*net_a, *position);
    const scent::EvaluationTrace trace_b = scent::evaluate_trace(*net_b, *position);
    for (std::size_t index = 0; index < net_a->concepts.size(); ++index) {
      const auto& entry_a = trace_a.concepts[index];
      const auto& entry_b =
          trace_b.concepts[static_cast<std::size_t>(match[index])];
      const std::int32_t residual_delta = entry_b.residual - entry_a.residual;
      const std::int32_t term_delta = entry_b.term - entry_a.term;
      DiffAccumulator& entry = accum[index];
      entry.residual_sum += residual_delta;
      entry.term_sum += term_delta;
      entry.max_abs_residual =
          std::max(entry.max_abs_residual, std::abs(residual_delta));
      entry.max_abs_term = std::max(entry.max_abs_term, std::abs(term_delta));
    }
    const std::int32_t score_delta = trace_b.score - trace_a.score;
    score_delta_sum += std::abs(score_delta);
    positions.push_back(
        DiffPosition{score_delta, trace_a.score, trace_b.score, fen});
    ++position_count;
  }
  if (position_count == 0) {
    std::cerr << data_path << ": no positions\n";
    return 1;
  }
  std::cout << "SCENT diff: " << position_count << " positions, mean |score delta| "
            << std::fixed << std::setprecision(2)
            << static_cast<double>(score_delta_sum) /
                   static_cast<double>(position_count)
            << " cp\n";
  std::cout << std::left << std::setw(14) << "concept" << std::right
            << std::setw(14) << "mean_res_delta" << std::setw(16)
            << "mean_term_delta" << std::setw(16) << "max_abs_res"
            << std::setw(14) << "max_abs_term" << '\n';
  for (std::size_t index = 0; index < net_a->concepts.size(); ++index) {
    const auto& entry = accum[index];
    std::cout << std::left << std::setw(14)
              << net_a->concepts[index].name_view() << std::right
              << std::setw(14)
              << static_cast<double>(entry.residual_sum) /
                     static_cast<double>(position_count)
              << std::setw(16)
              << static_cast<double>(entry.term_sum) /
                     static_cast<double>(position_count)
              << std::setw(16) << entry.max_abs_residual << std::setw(14)
              << entry.max_abs_term << '\n';
  }
  std::sort(positions.begin(), positions.end(),
            [](const DiffPosition& left, const DiffPosition& right) {
              return std::abs(left.score_delta) > std::abs(right.score_delta);
            });
  const std::size_t count = std::min(top_count, positions.size());
  std::cout << "top " << count << " positions by |score delta|:\n";
  for (std::size_t index = 0; index < count; ++index) {
    const DiffPosition& entry = positions[index];
    std::cout << "  delta=" << entry.score_delta
              << " a=" << entry.score_a << " b=" << entry.score_b << " "
              << entry.fen << '\n';
  }
  return 0;
}

int command_anchors(const std::vector<std::string>& args) {
  std::string net_path;
  std::string input_path;
  std::string output_path;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net" && index + 1 < args.size()) {
      net_path = args[++index];
    } else if (args[index] == "--input" && index + 1 < args.size()) {
      input_path = args[++index];
    } else if (args[index] == "--output" && index + 1 < args.size()) {
      output_path = args[++index];
    } else {
      std::cerr << "unknown anchors argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (input_path.empty() || output_path.empty()) {
    std::cerr << "anchors requires --input FILE and --output FILE\n";
    return 2;
  }
  std::optional<scent::Network> network;
  if (!net_path.empty()) {
    std::string error;
    network = scent::load(net_path, &error);
    if (!network.has_value()) {
      std::cerr << "failed to load " << net_path << ": " << error << '\n';
      return 1;
    }
  } else {
    network = scent::make_default_network();
  }
  const bool anchors_enabled =
      (network->flags & scent::kFlagAnchorsEnabled) != 0;
  const bool kpk_override =
      (network->flags & scent::kFlagKpkOverride) != 0;
  std::vector<std::uint8_t> template_bytes;
  bool have_template_bytes = false;
  if (!net_path.empty()) {
    std::ifstream raw{net_path, std::ios::binary | std::ios::ate};
    if (raw) {
      const std::streampos end = raw.tellg();
      if (end > 0) {
        template_bytes.resize(static_cast<std::size_t>(end));
        raw.seekg(0);
        raw.read(reinterpret_cast<char*>(template_bytes.data()),
                 static_cast<std::streamsize>(template_bytes.size()));
        have_template_bytes = static_cast<bool>(raw);
      }
    }
  }
  std::uint32_t template_hash = 0;
  if (have_template_bytes) {
    template_hash = scent::fnv1a(template_bytes);
  } else {
    const std::vector<std::uint8_t> serialized = scent::serialize(*network);
    template_hash = scent::fnv1a(serialized);
  }
  std::ifstream input{input_path};
  if (!input) {
    std::cerr << "cannot open " << input_path << '\n';
    return 1;
  }
  std::ofstream output{output_path, std::ios::trunc};
  if (!output) {
    std::cerr << "cannot write " << output_path << '\n';
    return 1;
  }
  output << "# SCENT_ANCHORS 1 template=" << template_hash
         << " flags=" << network->flags
         << " anchor_schema=" << network->anchor_schema_version << '\n';
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    const std::string trimmed = trim_text(line);
    if (trimmed.rfind("# SCENT_ANCHORS", 0) == 0) {
      continue;
    }
    if (trimmed.empty() || trimmed[0] == '#') {
      output << line << '\n';
      continue;
    }
    const std::size_t separator = line.find('|');
    const std::string fen = trim_text(std::string_view(line).substr(
        0, separator == std::string::npos ? line.size() : separator));
    const auto position = trioxide::fen::parse_fen(fen);
    if (!position.has_value()) {
      std::cerr << input_path << ':' << line_number << ": invalid FEN\n";
      return 1;
    }
    std::array<trioxide::types::Score,
               static_cast<std::size_t>(
                   trioxide::evaluation::kConceptCount)>
        values{};
    int override_flag = 0;
    if (anchors_enabled) {
      const trioxide::evaluation::ConceptBreakdown breakdown =
          trioxide::evaluation::evaluate_breakdown(
              *position, network->anchor_parameters);
      if (breakdown.endgame_override && kpk_override) {
        override_flag = 1;
      }
      const int sign =
          position->side_to_move() == trioxide::types::Color::White ? 1 : -1;
      for (int index = 0; index < trioxide::evaluation::kConceptCount;
           ++index) {
        values[static_cast<std::size_t>(index)] =
            static_cast<trioxide::types::Score>(
                breakdown.values[static_cast<std::size_t>(index)] * sign);
      }
    }
    output << line << '\t';
    for (std::size_t index = 0; index < values.size(); ++index) {
      if (index != 0) {
        output << ',';
      }
      output << values[index];
    }
    output << ',' << override_flag << '\n';
  }
  return 0;
}

int command_schema(const std::vector<std::string>& args) {
  if (!args.empty()) {
    std::cerr << "unknown schema argument: " << args[0] << '\n';
    return 2;
  }
  std::cout << "{\n";
  std::cout << "  \"format_version\": " << scent::kFormatVersion << ",\n";
  std::cout << "  \"anchor_schema_version\": "
            << scent::kAnchorSchemaVersion << ",\n";
  std::cout << "  \"input_count\": " << scent::schema::kInputCount << ",\n";
  std::cout << "  \"v2_input_count\": " << scent::schema::kInputCountV2 << ",\n";
  std::cout << "  \"quantization\": {\"activation\": "
            << scent::schema::kQuantActivation << ", \"output\": "
            << scent::schema::kQuantOutput << ", \"denominator\": "
            << scent::schema::kOutputDenominator << "},\n";
  std::cout << "  \"feature_groups\": [\n";
  for (std::size_t index = 0;
       index < scent::schema::kFeatureGroups.size(); ++index) {
    const auto& group = scent::schema::kFeatureGroups[index];
    std::cout << "    {\"extractor_id\": " << group.extractor_id
              << ", \"extractor_version\": " << group.extractor_version
              << ", \"row_offset\": " << group.row_offset
              << ", \"row_count\": " << group.row_count << "}"
              << (index + 1 < scent::schema::kFeatureGroups.size() ? ","
                                                                   : "")
              << "\n";
  }
  std::cout << "  ],\n  \"concepts\": [\n";
  for (std::size_t index = 0;
       index < scent::schema::kDefaultConcepts.size(); ++index) {
    const auto& layout = scent::schema::kDefaultConcepts[index];
    std::cout << "    {\"name\": \"" << layout.name
              << "\", \"hidden\": " << layout.hidden
              << ", \"row_offset\": " << layout.row_offset
              << ", \"row_count\": " << layout.row_count
              << ", \"bound\": " << layout.bound << "}"
              << (index + 1 < scent::schema::kDefaultConcepts.size() ? ","
                                                                     : "")
              << "\n";
  }
  std::cout << "  ],\n  \"v2_feature_groups\": [\n";
  for (std::size_t index = 0;
       index < scent::schema::kFeatureGroupsV2.size(); ++index) {
    const auto& group = scent::schema::kFeatureGroupsV2[index];
    std::cout << "    {\"extractor_id\": " << group.extractor_id
              << ", \"extractor_version\": " << group.extractor_version
              << ", \"row_offset\": " << group.row_offset
              << ", \"row_count\": " << group.row_count << "}"
              << (index + 1 < scent::schema::kFeatureGroupsV2.size() ? ","
                                                                      : "")
              << "\n";
  }
  std::cout << "  ],\n  \"v2_concepts\": [\n";
  for (std::size_t index = 0;
       index < scent::schema::kDefaultConceptsV2.size(); ++index) {
    const auto& layout = scent::schema::kDefaultConceptsV2[index];
    std::cout << "    {\"name\": \"" << layout.name
              << "\", \"hidden\": " << layout.hidden
              << ", \"row_offset\": " << layout.row_offset
              << ", \"row_count\": " << layout.row_count
              << ", \"bound\": " << layout.bound << "}"
              << (index + 1 < scent::schema::kDefaultConceptsV2.size() ? ","
                                                                        : "")
              << "\n";
  }
  std::cout << "  ]\n}\n";
  return 0;
}

int command_ledger(const std::vector<std::string>& args) {
  std::string file_path;
  std::string date;
  std::string concept_name;
  std::string feature_group;
  std::string parent;
  std::string notes;
  std::string verdict;
  std::optional<double> cp_mae;
  std::optional<double> elo;
  std::optional<unsigned> tactics_passed;
  std::optional<unsigned> tactics_total;
  bool add = false;
  auto parse_double = [](const std::string& text, double* value) {
    char* end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0') {
      return false;
    }
    *value = parsed;
    return true;
  };
  auto parse_unsigned = [](const std::string& text, unsigned* value) {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0') {
      return false;
    }
    *value = static_cast<unsigned>(parsed);
    return true;
  };
  for (std::size_t index = 0; index < args.size(); ++index) {
    const std::string& arg = args[index];
    auto next = [&]() -> const std::string& { return args[++index]; };
    if (arg == "--file" && index + 1 < args.size()) {
      file_path = next();
    } else if (arg == "--add") {
      add = true;
    } else if (arg == "--list") {
      add = false;
    } else if (arg == "--date" && index + 1 < args.size()) {
      date = next();
    } else if (arg == "--concept" && index + 1 < args.size()) {
      concept_name = next();
    } else if (arg == "--feature-group" && index + 1 < args.size()) {
      feature_group = next();
    } else if (arg == "--parent" && index + 1 < args.size()) {
      parent = next();
    } else if (arg == "--notes" && index + 1 < args.size()) {
      notes = next();
    } else if (arg == "--verdict" && index + 1 < args.size()) {
      verdict = next();
    } else if (arg == "--cp-mae" && index + 1 < args.size()) {
      double value = 0.0;
      if (!parse_double(next(), &value)) {
        std::cerr << "invalid --cp-mae\n";
        return 2;
      }
      cp_mae = value;
    } else if (arg == "--elo" && index + 1 < args.size()) {
      double value = 0.0;
      if (!parse_double(next(), &value)) {
        std::cerr << "invalid --elo\n";
        return 2;
      }
      elo = value;
    } else if (arg == "--tactics" && index + 1 < args.size()) {
      const std::string text = next();
      const std::size_t slash = text.find('/');
      if (slash == std::string::npos ||
          !parse_unsigned(text.substr(0, slash), &tactics_passed.emplace()) ||
          !parse_unsigned(text.substr(slash + 1), &tactics_total.emplace())) {
        std::cerr << "invalid --tactics (expected PASSED/TOTAL)\n";
        return 2;
      }
    } else {
      std::cerr << "unknown ledger argument: " << arg << '\n';
      return 2;
    }
  }
  if (file_path.empty()) {
    std::cerr << "ledger requires --file FILE\n";
    return 2;
  }
  if (!add) {
    std::string error;
    const auto contents = scent::read_ledger(file_path, &error);
    if (!contents.has_value()) {
      std::cerr << "failed to read " << file_path << ": " << error << '\n';
      return 1;
    }
    std::cout << *contents;
    return 0;
  }
  if (date.empty()) {
    const std::time_t now = std::time(nullptr);
    const std::tm* utc = std::gmtime(&now);
    if (utc != nullptr) {
      char buffer[16];
      if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%d", utc) != 0) {
        date = buffer;
      }
    }
  }
  scent::LedgerRecord record;
  record.date = date;
  record.concept_name = concept_name;
  record.feature_group = feature_group;
  record.parent = parent;
  record.cp_mae = cp_mae;
  record.tactics_passed = tactics_passed;
  record.tactics_total = tactics_total;
  record.elo = elo;
  record.verdict = verdict;
  record.notes = notes;
  std::string error;
  if (!scent::append_ledger_record(file_path, record, &error)) {
    std::cerr << "failed to append ledger record: " << error << '\n';
    return 1;
  }
  std::cout << "appended ledger record for " << record.concept_name << '\n';
  return 0;
}

int command_residual(const std::vector<std::string>& args) {
  std::string net_path;
  std::string data_path;
  std::size_t min_count = 20;
  std::size_t top_count = 20;
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--net" && index + 1 < args.size()) {
      net_path = args[++index];
    } else if (args[index] == "--data" && index + 1 < args.size()) {
      data_path = args[++index];
    } else if (args[index] == "--min-count" && index + 1 < args.size()) {
      try {
        min_count = static_cast<std::size_t>(std::stoul(args[++index]));
      } catch (const std::exception&) {
        std::cerr << "invalid --min-count\n";
        return 2;
      }
    } else if (args[index] == "--top" && index + 1 < args.size()) {
      try {
        top_count = static_cast<std::size_t>(std::stoul(args[++index]));
      } catch (const std::exception&) {
        std::cerr << "invalid --top\n";
        return 2;
      }
    } else {
      std::cerr << "unknown residual argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (net_path.empty() || data_path.empty()) {
    std::cerr << "residual requires --net FILE and --data FILE\n";
    return 2;
  }
  std::string error;
  const auto network = scent::load(net_path, &error);
  if (!network.has_value()) {
    std::cerr << "failed to load " << net_path << ": " << error << '\n';
    return 1;
  }
  const auto report =
      scent::analyze_residual(*network, data_path, min_count, &error);
  if (!report.has_value()) {
    std::cerr << "residual analysis failed: " << error << '\n';
    return 1;
  }
  std::cout << "SCENT residual: " << report->positions
            << " positions, mean signed error " << std::showpos << std::fixed
            << std::setprecision(2) << report->mean_signed_cp
            << " cp, mean |error| " << std::noshowpos << report->mean_abs_cp
            << " cp\n";
  std::cout << std::left << std::setw(18) << "predicate" << std::setw(18)
            << "value" << std::right << std::setw(8) << "count"
            << std::setw(14) << "mean_signed" << std::setw(12) << "mean_abs"
            << std::setw(16) << "potential_mae\n";
  const std::size_t count =
      std::min(top_count, report->clusters.size());
  for (std::size_t index = 0; index < count; ++index) {
    const scent::ResidualCluster& cluster = report->clusters[index];
    std::cout << std::left << std::setw(18) << cluster.predicate
              << std::setw(18) << cluster.value << std::right << std::setw(8)
              << cluster.count << std::showpos << std::setw(14)
              << cluster.mean_signed_cp << std::noshowpos << std::setw(12)
              << cluster.mean_abs_cp << std::setw(16)
              << cluster.potential_mae_reduction_cp << '\n';
  }
  std::cout << "candidate feature groups:\n";
  std::vector<std::string> printed;
  for (std::size_t index = 0; index < count; ++index) {
    const std::string& predicate = report->clusters[index].predicate;
    std::string candidate;
    if (predicate == "phase" || predicate == "piece_count" ||
        predicate == "material_balance") {
      candidate = "material and phase motifs";
    } else if (predicate == "doubled_pawns" ||
               predicate == "isolated_pawns" ||
               predicate == "passed_pawns") {
      candidate = "pawn structure motifs";
    } else {
      candidate = "king safety and activity motifs";
    }
    if (std::find(printed.begin(), printed.end(), candidate) ==
        printed.end()) {
      printed.push_back(candidate);
      std::cout << "  " << candidate << " (from " << predicate << "="
                << report->clusters[index].value << ")\n";
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage(std::cerr);
    return 2;
  }
  const std::string_view command = argv[1];
  std::vector<std::string> args;
  for (int index = 2; index < argc; ++index) {
    args.emplace_back(argv[index]);
  }
  if (command == "init") {
    return command_init(args);
  }
  if (command == "inspect") {
    return command_inspect(args);
  }
  if (command == "trace") {
    return command_trace(args);
  }
  if (command == "anchors") {
    return command_anchors(args);
  }
  if (command == "audit") {
    return command_audit(args);
  }
  if (command == "diff") {
    return command_diff(args);
  }
  if (command == "schema") {
    return command_schema(args);
  }
  if (command == "residual") {
    return command_residual(args);
  }
  if (command == "ledger") {
    return command_ledger(args);
  }
  if (command == "--help" || command == "help" || command == "-h") {
    print_usage(std::cout);
    return 0;
  }
  std::cerr << "unknown command: " << command << '\n';
  print_usage(std::cerr);
  return 2;
}
