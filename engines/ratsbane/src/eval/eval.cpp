#include "ratsbane/eval.hpp"

#include "trioxide/evaluation.hpp"
#include "trioxide/types.hpp"

namespace ratsbane::eval {

using trioxide::evaluation::Parameters;
using trioxide::types::Score;

namespace {

// Ratsbane favors quick material decisions, so it flattens the placement
// weights and uses leaner piece values.
Parameters make_parameters() noexcept {
  Parameters parameters = trioxide::evaluation::default_parameters();
  parameters.piece_values = {100, 300, 320, 500, 900, 0};
  for (auto& table : parameters.piece_square) {
    for (auto& value : table) {
      value = value / 2;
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

}  // namespace ratsbane::eval
