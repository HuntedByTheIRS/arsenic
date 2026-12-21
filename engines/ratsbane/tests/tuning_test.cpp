#include <iostream>
#include <string_view>

#include "ratsbane/tuning.hpp"
#include "trioxide/search.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace ratsbane::tuning;

  trioxide::search::Limits limits;
  reset();
  apply(limits);
  check(limits.tuning.lmr_scale == 30, "default lmr scale matches search");
  check(limits.tuning.rfp_margin == 100, "default rfp margin matches search");
  check(limits.tuning.root_previous_ordering == 0,
        "root ordering starts off");
  check(limits.tuning.continuation_history_weight == 0,
        "continuation history starts off");
  check(limits.tuning.correction_history_weight == 0,
        "correction history starts off");
  check(limits.tuning.continuation_correction_weight == 0,
        "continuation correction starts off");
  check(limits.tuning.see_prune_depth == 0, "see pruning starts off");
  check(limits.tuning.history_malus == 0, "history malus starts off");
  check(limits.tuning.defensive_prune_permille == 1000,
        "defensive pruning starts symmetric");
  check(limits.tuning.eval_gap_threshold == 0, "eval gap gate starts off");
  check(limits.tuning.iir_min_depth == 0, "iir starts off");
  check(limits.tuning.null_adaptive_margin == 0,
        "adaptive null reduction starts off");
  check(limits.tuning.tt_lmr_weight == 0, "tt lmr starts off");
  check(limits.tuning.pawn_history_weight == 0, "pawn history starts off");
  check(limits.tuning.multi_extension_cap == 0,
        "multi extension cap starts off");
  check(limits.tuning.multi_extension_budget == 0,
        "multi extension budget starts off");
  check(limits.tuning.lmr_fractional_weight == 0,
        "fractional lmr starts off");

  set_option("LMR Scale", 45);
  set_option("RFP Margin", 80);
  set_option("Root Ordering", 1);
  set_option("Continuation History", 32);
  set_option("Correction History", 48);
  set_option("Continuation Correction", 64);
  set_option("See Prune Depth", 3);
  set_option("See Prune Margin", 120);
  set_option("History Malus", 1);
  set_option("Aspiration Delta", 75);
  set_option("Defensive Pruning", 850);
  set_option("Defensive LMR Delta", 2);
  set_option("Eval Gap Gate", 120);
  set_option("Eval Gap LMR Delta", 2);
  set_option("Eval Gap Prune", 0);
  set_option("Eval Gap Extra Reduction", 1);
  set_option("IIR Min Depth", 4);
  set_option("Null Adaptive Margin", 90);
  set_option("TT LMR Weight", 2);
  set_option("Pawn History", 48);
  set_option("Multi Extension Cap", 2);
  set_option("Multi Extension Budget", 12);
  set_option("LMR Fractional Weight", 80);
  apply(limits);
  check(limits.tuning.lmr_scale == 45, "lmr option reaches limits");
  check(limits.tuning.rfp_margin == 80, "rfp option reaches limits");
  check(limits.tuning.root_previous_ordering == 1,
        "root ordering option reaches limits");
  check(limits.tuning.continuation_history_weight == 32,
        "continuation history option reaches limits");
  check(limits.tuning.correction_history_weight == 48,
        "correction history option reaches limits");
  check(limits.tuning.continuation_correction_weight == 64,
        "continuation correction option reaches limits");
  check(limits.tuning.see_prune_depth == 3, "see depth option reaches limits");
  check(limits.tuning.see_prune_margin == 120,
        "see margin option reaches limits");
  check(limits.tuning.history_malus == 1, "history malus reaches limits");
  check(limits.tuning.aspiration_initial_delta == 75,
        "aspiration delta reaches limits");
  check(limits.tuning.defensive_prune_permille == 850,
        "defensive pruning option reaches limits");
  check(limits.tuning.defensive_lmr_delta == 2,
        "defensive lmr option reaches limits");
  check(limits.tuning.eval_gap_threshold == 120,
        "eval gap gate option reaches limits");
  check(limits.tuning.eval_gap_lmr_delta == 2,
        "eval gap lmr option reaches limits");
  check(limits.tuning.eval_gap_prune == 0,
        "eval gap prune option reaches limits");
  check(limits.tuning.eval_gap_extra_reduction == 1,
        "eval gap extra reduction option reaches limits");
  check(limits.tuning.iir_min_depth == 4, "iir option reaches limits");
  check(limits.tuning.null_adaptive_margin == 90,
        "adaptive null option reaches limits");
  check(limits.tuning.tt_lmr_weight == 2, "tt lmr option reaches limits");
  check(limits.tuning.pawn_history_weight == 48,
        "pawn history option reaches limits");
  check(limits.tuning.multi_extension_cap == 2,
        "multi extension cap option reaches limits");
  check(limits.tuning.multi_extension_budget == 12,
        "multi extension budget option reaches limits");
  check(limits.tuning.lmr_fractional_weight == 80,
        "fractional lmr option reaches limits");

  set_option("unknown option", 7);
  apply(limits);
  check(limits.tuning.lmr_scale == 45, "unknown option leaves limits alone");

  reset();
  apply(limits);
  check(limits.tuning.lmr_scale == 30 && limits.tuning.root_previous_ordering == 0,
        "reset restores defaults");
  check(limits.tuning.iir_min_depth == 0 &&
            limits.tuning.null_adaptive_margin == 0 &&
            limits.tuning.tt_lmr_weight == 0 &&
            limits.tuning.continuation_correction_weight == 0 &&
            limits.tuning.lmr_fractional_weight == 0,
        "reset turns experimental reductions off");
  check(limits.tuning.pawn_history_weight == 0 &&
            limits.tuning.multi_extension_cap == 0 &&
            limits.tuning.multi_extension_budget == 0,
        "reset turns pawn history and multi extensions off");

  if (failures != 0) {
    return 1;
  }
  std::cout << "ratsbane tuning_test passed\n";
  return 0;
}
