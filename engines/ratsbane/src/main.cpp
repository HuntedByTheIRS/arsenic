#include <array>
#include <iostream>
#include <string_view>

#include "ratsbane/eval.hpp"
#include "ratsbane/planning.hpp"
#include "ratsbane/tuning.hpp"
#include "trioxide/time.hpp"
#include "trioxide/uci.hpp"
#include "trioxide/version.hpp"

namespace {

constexpr std::array<trioxide::uci::SpinOption, 65> kExperimentOptions{{
    {"King Attack Scale", 150, 25, 300},
    {"King Attack Stack Scale", 200, 0, 400},
    {"Mobility Scale", 125, 0, 250},
    {"Passed Pawn Scale", 150, 0, 300},
    {"Hanging Piece Scale", 150, 0, 300},
    {"Tempo Bonus", 14, -50, 100},
    {"Plan Bonus", 0, 0, 200000},
    {"Plan Extension", 0, 0, 1},
    {"Plan LMR Matched Delta", 0, 0, 3},
    {"Plan LMR Low Confidence Extra", 0, 0, 2},
    {"Plan Confidence Threshold", 500, 0, 1000},
    {"Plan Order Bonus", 0, 0, 100000},
    {"Plan Count", 2, 0, 8},
    {"Prophet Extra Percent", 0, 0, 300},
    {"Prophet Threshold", 150, 0, 1000},
    {"Plan Gain Only", 0, 0, 1},
    {"LMR Scale", 30, 0, 100},
    {"RFP Margin", 100, 0, 300},
    {"RFP Improving Margin", 75, 0, 300},
    {"RFP Declining Bonus", 15, 0, 100},
    {"RFP Max Depth", 6, 0, 12},
    {"Futility Margin", 100, 0, 300},
    {"Futility Max Depth", 4, 0, 10},
    {"LMP Base", 4, 0, 20},
    {"LMP Improving Percent", 150, 50, 300},
    {"LMP Max Depth", 4, 0, 12},
    {"Late Move Margin", 50, 0, 300},
    {"Null Reduction", 2, 0, 5},
    {"Null Extra Depth", 6, 2, 16},
    {"Null Non Improving Margin", 50, 0, 300},
    {"ProbCut Depth", 5, 2, 12},
    {"ProbCut Margin", 185, 50, 400},
    {"Singular Depth", 5, 2, 12},
    {"Singular Margin", 2, 1, 10},
    {"Aspiration Delta", 50, 10, 500},
    {"Root Ordering", 0, 0, 1},
    {"Continuation History", 0, 0, 128},
    {"Correction History", 0, 0, 128},
    {"Continuation Correction", 0, 0, 128},
    {"IIR Min Depth", 0, 0, 12},
    {"Null Adaptive Margin", 0, 0, 400},
    {"TT LMR Weight", 0, 0, 2},
    {"Pawn History", 0, 0, 128},
    {"Multi Extension Cap", 0, 0, 3},
    {"Multi Extension Budget", 0, 0, 24},
    {"LMR Fractional Weight", 0, 0, 128},
    {"See Prune Depth", 0, 0, 10},
    {"See Prune Margin", 0, 0, 500},
    {"History Malus", 0, 0, 1},
    {"Defensive Pruning", 1000, 300, 1500},
    {"Defensive LMR Delta", 0, 0, 3},
    {"Eval Gap Gate", 0, 0, 800},
    {"Eval Gap LMR Delta", 1, 0, 3},
    {"Eval Gap Prune", 1, 0, 1},
    {"Eval Gap Extra Reduction", 0, 0, 2},
    {"Overload Penalty", 0, 0, 100},
    {"Eval Profile", 0, 0, 1},
    {"King Count Scale", 50, 0, 300},
    {"King Escape Scale", 0, 0, 300},
    {"Tapered PST", 0, 0, 1},
    {"Time Default Moves", 50, 5, 200},
    {"Time Increment Percent", 75, 0, 100},
    {"Time Increment Moves", 25, 1, 200},
    {"Time Safety Margin", 50, 0, 5000},
    {"Time Move Overhead", 30, 0, 2000},
}};

void set_ratsbane_option(std::string_view name, int value) {
  ratsbane::eval::set_experiment_option(name, value);
  ratsbane::planning::set_option(name, value);
  ratsbane::tuning::set_option(name, value);
}

constexpr trioxide::uci::StringOption kStringOptions[] = {
    {"EvalFile", "<empty>"},
    {"EvalConceptMask", "<empty>"},
};

void on_string_option(std::string_view name, std::string_view value) {
  if (name == "EvalConceptMask") {
    ratsbane::eval::set_concept_mask(value);
    return;
  }
  if (name == "EvalFile") {
    if (!ratsbane::eval::load_network(value)) {
      std::cerr << "info string failed to load SCENT file: " << value << '\n';
    }
  }
}

void on_search_limits(trioxide::search::Limits& limits,
                      const trioxide::position::Position& position,
                      const trioxide::time::Clock& clock) {
  // Search tuning owns the whole Tuning struct, so it runs before planning
  // fills the plan-conditioned tuning fields and the bounded plan context.
  ratsbane::tuning::apply(limits);
  ratsbane::planning::on_search_limits(limits, position, clock);
}

}  // namespace

int main() {
  trioxide::uci::EngineInfo info{
      "Ratsbane",
      "huntedbytheirs",
      trioxide::util::kVersion,
      trioxide::time::Values{.default_moves = 50,
                             .increment_percent = 75,
                             .safety_margin_ms = 50,
                             .move_overhead_ms = 30,
                             .increment_moves = 25},
      kExperimentOptions,
      set_ratsbane_option,
      on_search_limits};
  info.skeleton_eval = ratsbane::eval::evaluate_skeleton;
  info.evaluator.evaluate = ratsbane::eval::evaluate;
  info.evaluator.push = ratsbane::eval::push_node;
  info.evaluator.pop = ratsbane::eval::pop_node;
  info.string_options = kStringOptions;
  info.on_string_option = on_string_option;
  info.on_eval_trace = [](const trioxide::position::Position& position) {
    return ratsbane::eval::eval_trace(position);
  };
  trioxide::uci::run(info, std::cin, std::cout, ratsbane::eval::evaluate);
  return 0;
}
