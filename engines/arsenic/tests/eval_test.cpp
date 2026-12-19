#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>

#include "arsenic/eval.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/nnue.hpp"
#include "trioxide/types.hpp"

namespace {

std::string make_temp_path() {
  const auto stamp = static_cast<unsigned long long>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return (std::filesystem::temp_directory_path() /
          ("arsenic_eval_nnue_" + std::to_string(stamp) + ".nnue"))
      .string();
}

}  // namespace

int main() {
  using trioxide::types::Color;
  using trioxide::types::Piece;
  using trioxide::types::Square;

  const auto position =
      trioxide::fen::parse_fen("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1");
  if (!position.has_value()) {
    std::cerr << "arsenic eval_test failed to parse\n";
    return 1;
  }
  const auto embedded_network = trioxide::nnue::load_embedded();
  if (!embedded_network.has_value() || !arsenic::eval::has_nnue()) {
    std::cerr << "arsenic eval_test does not start with embedded nnue\n";
    return 1;
  }
  const auto embedded_score = arsenic::eval::evaluate(*position);
  if (embedded_score !=
      trioxide::nnue::evaluate(*embedded_network, *position)) {
    std::cerr << "arsenic eval_test default eval is not embedded nnue\n";
    return 1;
  }

  if (!arsenic::eval::load_nnue("<empty>") || arsenic::eval::has_nnue()) {
    std::cerr << "arsenic eval_test failed to clear nnue\n";
    return 1;
  }
  const auto engine_score = arsenic::eval::evaluate(*position);
  const auto default_score = trioxide::evaluation::evaluate(*position);
  if (engine_score <= 0 || engine_score == default_score) {
    std::cerr << "arsenic eval values do not take effect\n";
    return 1;
  }

  const auto mirrored =
      trioxide::fen::parse_fen("4k3/8/8/6n1/8/8/8/4KN2 w - - 0 1");
  if (!mirrored.has_value()) {
    std::cerr << "arsenic eval_test failed to parse placement\n";
    return 1;
  }
  const auto placement = arsenic::eval::evaluate(*mirrored);
  if (placement == 0 ||
      placement == trioxide::evaluation::evaluate(*mirrored)) {
    std::cerr << "arsenic placement values do not take effect\n";
    return 1;
  }

  if (!arsenic::eval::load_nnue(trioxide::nnue::kEmbeddedNetwork) ||
      !arsenic::eval::has_nnue() ||
      arsenic::eval::evaluate(*position) != embedded_score) {
    std::cerr << "arsenic eval_test failed to restore embedded nnue\n";
    return 1;
  }
  if (arsenic::eval::load_nnue("/nonexistent/path/trioxide.nnue") ||
      !arsenic::eval::has_nnue() ||
      arsenic::eval::evaluate(*position) != embedded_score) {
    std::cerr << "arsenic eval_test accepted a missing nnue file\n";
    return 1;
  }

  trioxide::nnue::Network network;
  network.hidden = 1;
  network.feature_weights.assign(trioxide::nnue::kInputs, 0);
  network.feature_bias.assign(1, 0);
  network.output_weights.assign(1, 1024);
  const int knight_feature = trioxide::nnue::feature_index(
      Piece::WhiteKnight, Square::E4, Color::White);
  network.feature_weights[static_cast<std::size_t>(knight_feature)] = 1024;
  const std::string path = make_temp_path();
  if (!trioxide::nnue::save(network, path)) {
    std::cerr << "arsenic eval_test failed to save nnue file\n";
    return 1;
  }
  if (!arsenic::eval::load_nnue(path) || !arsenic::eval::has_nnue()) {
    std::cerr << "arsenic eval_test failed to load nnue file\n";
    std::filesystem::remove(path);
    return 1;
  }
  if (arsenic::eval::evaluate(*position) != 1) {
    std::cerr << "arsenic eval_test does not use the loaded nnue network\n";
    std::filesystem::remove(path);
    return 1;
  }
  if (!arsenic::eval::load_nnue(trioxide::nnue::kEmbeddedNetwork) ||
      !arsenic::eval::has_nnue() ||
      arsenic::eval::evaluate(*position) != embedded_score) {
    std::cerr << "arsenic eval_test does not restore embedded nnue\n";
    std::filesystem::remove(path);
    return 1;
  }
  std::filesystem::remove(path);

  std::cout << "arsenic eval_test passed\n";
  return 0;
}
