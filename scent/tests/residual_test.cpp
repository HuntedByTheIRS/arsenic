#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

#include "scent/eval.hpp"
#include "scent/format.hpp"
#include "scent/residual.hpp"
#include "trioxide/fen.hpp"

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
  using namespace scent;
  const Network network = make_default_network();
  const std::array<std::string, 4> fens = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 3 4",
      "8/P7/8/8/8/8/7k/4K2R w - - 0 1",
      "4k3/8/8/8/4P3/8/8/4K1N1 w - - 0 1",
  };
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "scent_residual_test.txt";
  {
    std::ofstream output{path};
    for (std::size_t index = 0; index < fens.size(); ++index) {
      const auto position = trioxide::fen::parse_fen(fens[index]);
      check(position.has_value(), "parse residual test FEN");
      if (!position.has_value()) {
        continue;
      }
      const EvaluationTrace trace = evaluate_trace(network, *position);
      const int sign =
          position->side_to_move() == trioxide::types::Color::White ? 1 : -1;
      const int label = trace.score * sign + static_cast<int>(index) * 10;
      output << fens[index] << " | " << label << " | 0.5\n";
    }
  }
  std::string error;
  const auto report = analyze_residual(network, path.string(), 1, &error);
  check(report.has_value(), "residual analysis succeeds: " + error);
  if (report.has_value()) {
    check(report->positions == fens.size(), "residual counts positions");
    check(report->mean_signed_cp < 0.0, "residual signed error sign");
    check(!report->clusters.empty(), "residual emits clusters");
    bool saw_phase = false;
    for (const ResidualCluster& cluster : report->clusters) {
      saw_phase = saw_phase || cluster.predicate == "phase";
      check(cluster.count >= 1, "cluster count");
      check(std::isfinite(cluster.potential_mae_reduction_cp),
            "cluster potential finite");
    }
    check(saw_phase, "residual reports phase clusters");
  }
  std::filesystem::remove(path);
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent residual_test passed\n";
  return 0;
}
