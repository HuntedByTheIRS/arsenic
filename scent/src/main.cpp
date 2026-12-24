#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "scent/eval.hpp"
#include "scent/format.hpp"
#include "trioxide/fen.hpp"

namespace {

void print_usage(std::ostream& out) {
  out << "usage: scent <command> [options]\n"
      << "\n"
      << "Commands:\n"
      << "  init     write the default zero-residual v1 network\n"
      << "  inspect  print network metadata and concept table\n"
      << "  trace    print the concept ledger for a FEN\n"
      << "\n"
      << "Options:\n"
      << "  --net FILE        network file\n"
      << "  --out FILE        output path for init\n"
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
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (args[index] == "--out" && index + 1 < args.size()) {
      out_path = args[++index];
    } else {
      std::cerr << "unknown init argument: " << args[index] << '\n';
      return 2;
    }
  }
  if (out_path.empty()) {
    std::cerr << "init requires --out FILE\n";
    return 2;
  }
  const scent::Network network = scent::make_default_network();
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
  if (command == "--help" || command == "help" || command == "-h") {
    print_usage(std::cout);
    return 0;
  }
  std::cerr << "unknown command: " << command << '\n';
  print_usage(std::cerr);
  return 2;
}
