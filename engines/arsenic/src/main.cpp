#include <iostream>
#include <string_view>

#include "arsenic/eval.hpp"
#include "trioxide/nnue.hpp"
#include "trioxide/time.hpp"
#include "trioxide/uci.hpp"
#include "trioxide/version.hpp"

namespace {

constexpr trioxide::uci::StringOption kStringOptions[] = {
    {"EvalFile", trioxide::nnue::kEmbeddedNetwork},
    {"EvalConceptMask", "<empty>"},
};

void on_string_option(std::string_view name, std::string_view value) {
  if (name == "EvalConceptMask") {
    arsenic::eval::set_concept_mask(value);
    return;
  }
  if (name != "EvalFile") {
    return;
  }
  if (!arsenic::eval::load_nnue(value)) {
    std::cerr << "info string failed to load nnue file: " << value << '\n';
  }
}

}  // namespace

int main() {
  trioxide::uci::EngineInfo info{
      "Arsenic", "huntedbytheirs", trioxide::util::kVersion,
      trioxide::time::Values{.default_moves = 50,
                             .increment_percent = 75,
                             .safety_margin_ms = 50,
                             .move_overhead_ms = 30,
                             .increment_moves = 25}};
  info.skeleton_eval = arsenic::eval::evaluate_skeleton;
  info.evaluator.evaluate = arsenic::eval::evaluate;
  info.evaluator.push = arsenic::eval::push_node;
  info.evaluator.pop = arsenic::eval::pop_node;
  info.string_options = kStringOptions;
  info.on_string_option = on_string_option;
  info.on_eval_trace = [](const trioxide::position::Position& position) {
    return arsenic::eval::eval_trace(position);
  };
  trioxide::uci::run(info, std::cin, std::cout, arsenic::eval::evaluate);
  return 0;
}
