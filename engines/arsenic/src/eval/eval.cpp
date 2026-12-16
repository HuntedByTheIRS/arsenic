#include "arsenic/eval.hpp"

#include "trioxide/evaluation.hpp"
#include "trioxide/types.hpp"

namespace arsenic::eval {

using trioxide::evaluation::Parameters;
using trioxide::types::Score;

namespace {

// Arsenic plays long positional games, so it raises the placement weights and
// values the minor and major pieces slightly higher than the shared default.
Parameters make_parameters() noexcept {
  Parameters parameters = trioxide::evaluation::default_parameters();
  parameters.piece_values = {100, 325, 335, 500, 975, 0};
  for (auto& table : parameters.piece_square) {
    for (auto& value : table) {
      value = value * 5 / 4;
    }
  }
  return parameters;
}

const Parameters& parameters() noexcept {
  static const Parameters kParameters = make_parameters();
  return kParameters;
}

}  // namespace

Score evaluate(const trioxide::position::Position& position) noexcept {
  return trioxide::evaluation::evaluate(position, parameters());
}

}  // namespace arsenic::eval
