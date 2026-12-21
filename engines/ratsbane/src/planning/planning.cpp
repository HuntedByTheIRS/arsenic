#include "ratsbane/planning.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "trioxide/movegen.hpp"
#include "trioxide/plan.hpp"
#include "trioxide/prophet.hpp"

namespace ratsbane::planning {

namespace {

struct Settings {
  int plan_bonus = 0;
  int plan_extension = 0;
  int plan_lmr_matched_delta = 0;
  int plan_lmr_low_confidence_extra = 0;
  int plan_confidence_threshold = 500;
  int plan_order_bonus = 0;
  int plan_count = 2;
  int prophet_extra_percent = 0;
  int prophet_threshold = 150;
  bool plan_gain_only = false;
  int time_default_moves = 50;
  int time_increment_percent = 75;
  int time_increment_moves = 25;
  int time_safety_margin = 50;
  int time_move_overhead = 30;
};

Settings settings;

std::string lower_copy(std::string_view text) {
  std::string result(text);
  for (char& character : result) {
    if (character >= 'A' && character <= 'Z') {
      character = static_cast<char>(character - 'A' + 'a');
    }
  }
  return result;
}

const trioxide::prophet::Model& prophet_model() {
  static const trioxide::prophet::Model model = [] {
    trioxide::prophet::Model loaded;
    if (const char* path = std::getenv("RATSBANE_PROPHET_MODEL")) {
      loaded.load(path);
    }
    return loaded;
  }();
  return model;
}

bool contains(const std::vector<trioxide::move::Move>& moves,
              const trioxide::move::Move& move) {
  return std::find(moves.begin(), moves.end(), move) != moves.end();
}

void add_plan_moves(const trioxide::position::Position& position,
                    std::vector<trioxide::move::Move>& target) {
  if (settings.plan_count <= 0) {
    return;
  }
  const auto options = trioxide::plan::options(
      position, static_cast<std::size_t>(settings.plan_count));
  for (const auto& option : options) {
    for (const auto& plan_move : trioxide::plan::advancing_moves(position, option)) {
      if (settings.plan_gain_only && plan_move.progress_gain <= 0) {
        continue;
      }
      if (!contains(target, plan_move.move)) {
        target.push_back(plan_move.move);
      }
    }
  }
}

// The top plan value is roughly 50 to 200 in practice. Scale it so a value of
// 200 is full confidence and clamp the result to [0, 1000] permille.
int plan_confidence_permille(int plan_score) noexcept {
  return std::clamp(plan_score * 1000 / 200, 0, 1000);
}

void fill_plan_context(const trioxide::position::Position& position,
                       trioxide::search::PlanContext& context) {
  context = trioxide::search::PlanContext{};
  if (settings.plan_count <= 0) {
    return;
  }
  const auto options = trioxide::plan::options(
      position, static_cast<std::size_t>(settings.plan_count));
  if (options.empty()) {
    return;
  }
  context.plan_score = options.front().value;
  context.confidence = plan_confidence_permille(context.plan_score);
  for (const auto& option : options) {
    for (const auto& plan_move :
         trioxide::plan::advancing_moves(position, option)) {
      if (settings.plan_gain_only && plan_move.progress_gain <= 0) {
        continue;
      }
      if (context.move_count >= trioxide::search::PlanContext::kMaxMoves) {
        return;
      }
      bool present = false;
      for (std::size_t index = 0; index < context.move_count; ++index) {
        if (context.moves[index] == plan_move.move) {
          present = true;
          break;
        }
      }
      if (!present) {
        context.moves[context.move_count++] = plan_move.move;
      }
    }
  }
}

}  // namespace

void set_option(std::string_view name, int value) noexcept {
  static const std::string plan_bonus = "plan bonus";
  static const std::string plan_extension = "plan extension";
  static const std::string plan_lmr_matched_delta =
      "plan lmr matched delta";
  static const std::string plan_lmr_low_confidence_extra =
      "plan lmr low confidence extra";
  static const std::string plan_confidence_threshold =
      "plan confidence threshold";
  static const std::string plan_order_bonus = "plan order bonus";
  static const std::string plan_count = "plan count";
  static const std::string prophet_extra = "prophet extra percent";
  static const std::string prophet_threshold = "prophet threshold";
  static const std::string plan_gain_only = "plan gain only";
  static const std::string time_default_moves = "time default moves";
  static const std::string time_increment_percent = "time increment percent";
  static const std::string time_increment_moves = "time increment moves";
  static const std::string time_safety_margin = "time safety margin";
  static const std::string time_move_overhead = "time move overhead";
  const std::string key = lower_copy(name);
  if (key == plan_bonus) {
    settings.plan_bonus = std::max(value, 0);
  } else if (key == plan_extension) {
    settings.plan_extension = value != 0 ? 1 : 0;
  } else if (key == plan_lmr_matched_delta) {
    settings.plan_lmr_matched_delta = std::clamp(value, 0, 3);
  } else if (key == plan_lmr_low_confidence_extra) {
    settings.plan_lmr_low_confidence_extra = std::clamp(value, 0, 2);
  } else if (key == plan_confidence_threshold) {
    settings.plan_confidence_threshold = std::clamp(value, 0, 1000);
  } else if (key == plan_order_bonus) {
    settings.plan_order_bonus = std::clamp(value, 0, 100000);
  } else if (key == plan_count) {
    settings.plan_count = std::clamp(value, 0, 8);
  } else if (key == prophet_extra) {
    settings.prophet_extra_percent = std::clamp(value, 0, 300);
  } else if (key == prophet_threshold) {
    settings.prophet_threshold = std::clamp(value, 0, 1000);
  } else if (key == plan_gain_only) {
    settings.plan_gain_only = value != 0;
  } else if (key == time_default_moves) {
    settings.time_default_moves = std::clamp(value, 5, 200);
  } else if (key == time_increment_percent) {
    settings.time_increment_percent = std::clamp(value, 0, 100);
  } else if (key == time_increment_moves) {
    settings.time_increment_moves = std::clamp(value, 1, 200);
  } else if (key == time_safety_margin) {
    settings.time_safety_margin = std::clamp(value, 0, 5000);
  } else if (key == time_move_overhead) {
    settings.time_move_overhead = std::clamp(value, 0, 2000);
  }
}

void reset() noexcept {
  settings = Settings{};
}

void on_search_limits(trioxide::search::Limits& limits,
                      const trioxide::position::Position& position,
                      const trioxide::time::Clock& clock) {
  if (clock.remaining_ms > 0 && clock.move_time_ms == 0 &&
      limits.max_time_ms > 0 && limits.ponderhit_flag == nullptr) {
    trioxide::time::Values values;
    values.default_moves = settings.time_default_moves;
    values.increment_percent = settings.time_increment_percent;
    values.increment_moves = settings.time_increment_moves;
    values.safety_margin_ms = settings.time_safety_margin;
    values.move_overhead_ms = settings.time_move_overhead;
    const auto budget = trioxide::time::allocate_budget(clock, values);
    limits.soft_time_ms =
        budget.soft_ms > 0 ? static_cast<std::uint64_t>(budget.soft_ms) : 0;
    limits.max_time_ms =
        budget.hard_ms > 0 ? static_cast<std::uint64_t>(budget.hard_ms) : 0;
  }
  if (settings.plan_bonus > 0 || settings.plan_extension != 0) {
    std::vector<trioxide::move::Move> plan_moves;
    add_plan_moves(position, plan_moves);
    if (!plan_moves.empty()) {
      if (settings.plan_bonus > 0) {
        limits.root_bonus_moves = plan_moves;
        limits.root_ordering_bonus = settings.plan_bonus;
      }
      if (settings.plan_extension != 0) {
        limits.root_extended_moves = plan_moves;
      }
    }
  }

  limits.tuning.plan_lmr_matched_delta = settings.plan_lmr_matched_delta;
  limits.tuning.plan_lmr_low_confidence_extra =
      settings.plan_lmr_low_confidence_extra;
  limits.tuning.plan_confidence_threshold =
      settings.plan_confidence_threshold;
  limits.tuning.plan_order_bonus = settings.plan_order_bonus;
  if (settings.plan_lmr_matched_delta > 0 ||
      settings.plan_lmr_low_confidence_extra > 0 ||
      settings.plan_order_bonus > 0) {
    fill_plan_context(position, limits.plan);
  }

  if (settings.prophet_extra_percent > 0) {
    const auto& model = prophet_model();
    if (model.loaded()) {
      const auto prediction =
          model.predict_cp(trioxide::prophet::extract_features(position));
      if (prediction >= static_cast<double>(settings.prophet_threshold)) {
        const auto scale = [](std::uint64_t value, int percent) {
          return value * static_cast<std::uint64_t>(100 + percent) / 100;
        };
        limits.soft_time_ms =
            scale(limits.soft_time_ms, settings.prophet_extra_percent);
        limits.max_time_ms =
            scale(limits.max_time_ms, settings.prophet_extra_percent);
      }
    }
  }
}

}  // namespace ratsbane::planning
