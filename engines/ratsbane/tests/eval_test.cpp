#include <iostream>

#include "ratsbane/eval.hpp"
#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"

int main() {
  const auto position =
      trioxide::fen::parse_fen("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1");
  if (!position.has_value()) {
    std::cerr << "ratsbane eval_test failed to parse\n";
    return 1;
  }
  const auto engine_score = ratsbane::eval::evaluate(*position);
  const auto default_score = trioxide::evaluation::evaluate(*position);
  if (engine_score <= 0 || engine_score == default_score) {
    std::cerr << "ratsbane eval values do not take effect\n";
    return 1;
  }

  const auto mirrored =
      trioxide::fen::parse_fen("4k3/8/8/6n1/8/8/8/4KN2 w - - 0 1");
  if (!mirrored.has_value()) {
    std::cerr << "ratsbane eval_test failed to parse placement\n";
    return 1;
  }
  const auto placement = ratsbane::eval::evaluate(*mirrored);
  if (placement == 0 ||
      placement == trioxide::evaluation::evaluate(*mirrored)) {
    std::cerr << "ratsbane placement values do not take effect\n";
    return 1;
  }

  // The experimental scales must change static evaluation and reset cleanly.
  const auto attacking =
      trioxide::fen::parse_fen("6k1/8/8/8/6q1/8/5PPP/6K1 b - - 0 1");
  const auto before = ratsbane::eval::evaluate(*attacking);
  ratsbane::eval::set_experiment_option("King Attack Scale", 25);
  const auto scaled = ratsbane::eval::evaluate(*attacking);
  if (scaled == before) {
    std::cerr << "ratsbane experiment option did not change evaluation\n";
    return 1;
  }
  ratsbane::eval::reset_experiments();
  if (ratsbane::eval::evaluate(*attacking) != before) {
    std::cerr << "ratsbane experiment reset did not restore evaluation\n";
    return 1;
  }

  const auto tempo_before = ratsbane::eval::evaluate(
      *trioxide::fen::parse_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
  ratsbane::eval::set_experiment_option("Tempo Bonus", 40);
  const auto tempo_after = ratsbane::eval::evaluate(
      *trioxide::fen::parse_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
  if (tempo_after - tempo_before != 26) {
    std::cerr << "ratsbane tempo bonus option did not apply\n";
    return 1;
  }
  ratsbane::eval::reset_experiments();

  std::cout << "ratsbane eval_test passed\n";
  return 0;
}
