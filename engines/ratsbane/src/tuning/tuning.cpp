#include "ratsbane/tuning.hpp"

#include <string>

namespace ratsbane::tuning {

namespace {

trioxide::search::Tuning settings;

std::string lower_copy(std::string_view text) {
  std::string result(text);
  for (char& character : result) {
    if (character >= 'A' && character <= 'Z') {
      character = static_cast<char>(character - 'A' + 'a');
    }
  }
  return result;
}

}  // namespace

void set_option(std::string_view name, int value) noexcept {
  const std::string key = lower_copy(name);
  if (key == "lmr scale") {
    settings.lmr_scale = value;
  } else if (key == "rfp margin") {
    settings.rfp_margin = value;
  } else if (key == "rfp improving margin") {
    settings.rfp_improving_margin = value;
  } else if (key == "rfp declining bonus") {
    settings.rfp_declining_bonus = value;
  } else if (key == "rfp max depth") {
    settings.rfp_max_depth = value;
  } else if (key == "futility margin") {
    settings.futility_margin = value;
  } else if (key == "futility max depth") {
    settings.futility_max_depth = value;
  } else if (key == "lmp base") {
    settings.lmp_base = value;
  } else if (key == "lmp improving percent") {
    settings.lmp_improving_percent = value;
  } else if (key == "lmp max depth") {
    settings.lmp_max_depth = value;
  } else if (key == "late move margin") {
    settings.late_move_margin = value;
  } else if (key == "null reduction") {
    settings.null_reduction_base = value;
  } else if (key == "null extra depth") {
    settings.null_extra_reduction_depth = value;
  } else if (key == "null non improving margin") {
    settings.null_non_improving_margin = value;
  } else if (key == "probcut depth") {
    settings.probcut_depth = value;
  } else if (key == "probcut margin") {
    settings.probcut_margin = value;
  } else if (key == "singular depth") {
    settings.singular_depth = value;
  } else if (key == "singular margin") {
    settings.singular_margin = value;
  } else if (key == "aspiration delta") {
    settings.aspiration_initial_delta = value;
  } else if (key == "root ordering") {
    settings.root_previous_ordering = value != 0 ? 1 : 0;
  } else if (key == "continuation history") {
    settings.continuation_history_weight = value;
  } else if (key == "correction history") {
    settings.correction_history_weight = value;
  } else if (key == "continuation correction") {
    settings.continuation_correction_weight = value;
  } else if (key == "see prune depth") {
    settings.see_prune_depth = value;
  } else if (key == "see prune margin") {
    settings.see_prune_margin = value;
  } else if (key == "history malus") {
    settings.history_malus = value != 0 ? 1 : 0;
  } else if (key == "defensive pruning") {
    settings.defensive_prune_permille = value;
  } else if (key == "defensive lmr delta") {
    settings.defensive_lmr_delta = value;
  } else if (key == "eval gap gate") {
    settings.eval_gap_threshold = value;
  } else if (key == "eval gap lmr delta") {
    settings.eval_gap_lmr_delta = value;
  } else if (key == "eval gap prune") {
    settings.eval_gap_prune = value != 0 ? 1 : 0;
  } else if (key == "eval gap extra reduction") {
    settings.eval_gap_extra_reduction = value;
  } else if (key == "iir min depth") {
    settings.iir_min_depth = value;
  } else if (key == "null adaptive margin") {
    settings.null_adaptive_margin = value;
  } else if (key == "tt lmr weight") {
    settings.tt_lmr_weight = value;
  } else if (key == "pawn history") {
    settings.pawn_history_weight = value;
  } else if (key == "multi extension cap") {
    settings.multi_extension_cap = value;
  } else if (key == "multi extension budget") {
    settings.multi_extension_budget = value;
  } else if (key == "lmr fractional weight") {
    settings.lmr_fractional_weight = value;
  }
}

void reset() noexcept { settings = trioxide::search::Tuning{}; }

void apply(trioxide::search::Limits& limits) noexcept {
  limits.tuning = settings;
}

}  // namespace ratsbane::tuning
