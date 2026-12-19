#include "ratsbane/eval.hpp"

#include <string>
#include <string_view>

#include "trioxide/evaluation.hpp"
#include "trioxide/types.hpp"

namespace ratsbane::eval {

using trioxide::evaluation::Parameters;
using trioxide::evaluation::TaperedValue;
using trioxide::types::Score;

Parameters make_tuned_profile() noexcept;

namespace {

void scale_tapered(TaperedValue& value, int numerator, int denominator) noexcept {
  value.middlegame = value.middlegame * numerator / denominator;
  value.endgame = value.endgame * numerator / denominator;
}

constexpr trioxide::evaluation::PieceSquareTable kPawnEgView = {
    0, 0, 0, 0, 0, 0, 0, 0,
    120, 120, 120, 120, 120, 120, 120, 120,
    60, 60, 60, 60, 60, 60, 60, 60,
    30, 30, 35, 40, 40, 35, 30, 30,
    15, 15, 20, 25, 25, 20, 15, 15,
    8, 8, 10, 15, 15, 10, 8, 8,
    5, 5, 5, 5, 5, 5, 5, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
};

constexpr trioxide::evaluation::PieceSquareTable kKnightEgView = {
    -40, -30, -20, -20, -20, -20, -30, -40,
    -30, -15, 0, 0, 0, 0, -15, -30,
    -20, 0, 15, 20, 20, 15, 0, -20,
    -20, 5, 20, 28, 28, 20, 5, -20,
    -20, 5, 20, 28, 28, 20, 5, -20,
    -20, 0, 15, 20, 20, 15, 0, -20,
    -30, -15, 0, 0, 0, 0, -15, -30,
    -40, -30, -20, -20, -20, -20, -30, -40,
};

constexpr trioxide::evaluation::PieceSquareTable kBishopEgView = {
    -15, -10, -10, -10, -10, -10, -10, -15,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 10, 12, 12, 10, 0, -10,
    -10, 5, 12, 15, 15, 12, 5, -10,
    -10, 5, 12, 15, 15, 12, 5, -10,
    -10, 0, 10, 12, 12, 10, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -15, -10, -10, -10, -10, -10, -10, -15,
};

constexpr trioxide::evaluation::PieceSquareTable kRookEgView = {
    5, 5, 5, 5, 5, 5, 5, 5,
    10, 10, 10, 10, 10, 10, 10, 10,
    5, 5, 5, 5, 5, 5, 5, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 5, 5, 0, 0, 0,
};

constexpr trioxide::evaluation::PieceSquareTable kQueenEgView = {
    -10, -5, -5, 0, 0, -5, -5, -10,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 10, 10, 5, 0, 0,
    0, 0, 5, 10, 10, 5, 0, 0,
    -5, 0, 5, 5, 5, 5, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -10, -5, -5, 0, 0, -5, -5, -10,
};

void scale_percent(TaperedValue& value, int percent) noexcept {
  value.middlegame = value.middlegame * percent / 100;
  value.endgame = value.endgame * percent / 100;
}

struct ExperimentSettings {
  int king_attack_percent = 150;
  int king_stack_percent = 200;
  int mobility_percent = 125;
  int passed_pawn_percent = 150;
  int hanging_piece_percent = 150;
  int tempo_bonus = 14;
  int overload_penalty = 0;
  int eval_profile = 0;
  int king_count_scale = 50;
  int king_escape_scale = 0;
  int tapered_pst = 0;
};

ExperimentSettings settings;

std::string lower_copy(std::string_view text) {
  std::string result(text);
  for (char& character : result) {
    if (character >= 'A' && character <= 'Z') {
      character = static_cast<char>(character - 'A' + 'a');
    }
  }
  return result;
}

// Ratsbane starts from Arsenic's position values and applies stronger
// experimental scales on top. Each scale can be changed at runtime through a
// UCI spin option, so SPSA runs and A/B matches can sweep ideas without a
// rebuild. Shared terms outside the Arsenic profile stay at zero unless an
// experiment turns them on.
Parameters build_parameters(const ExperimentSettings& current) noexcept {
  if (current.eval_profile != 0) {
    Parameters parameters = make_tuned_profile();
    parameters.pawn_cache_tag =
        trioxide::evaluation::parameter_cache_tag(parameters);
    return parameters;
  }
  Parameters parameters = trioxide::evaluation::default_parameters();
  parameters.piece_values = {100, 325, 335, 500, 975, 0};
  for (auto& table : parameters.piece_square) {
    for (auto& value : table) {
      value = value * 5 / 4;
    }
  }
  for (auto& value : parameters.king_endgame) {
    value = value * 5 / 4;
  }

  scale_tapered(parameters.bishop_pair_bonus, 5, 2);
  for (auto& bonus : parameters.passed_pawn_bonus) {
    scale_tapered(bonus, 3, 2);
  }
  for (auto& weight : parameters.mobility) {
    scale_tapered(weight, 5, 4);
  }
  parameters.safe_mobility = parameters.mobility;
  parameters.mobility = {};
  scale_tapered(parameters.pawn_shield_bonus, 5, 4);
  for (auto& weight : parameters.king_attack_weight) {
    scale_tapered(weight, 5, 4);
  }
  scale_tapered(parameters.rook_open_file_bonus, 3, 2);
  scale_tapered(parameters.rook_semi_open_file_bonus, 3, 2);
  scale_tapered(parameters.king_attack_stack_bonus, 5, 4);
  parameters.rook_seventh_rank_bonus = {};
  parameters.tempo_bonus = 12;
  parameters.pawn_threat_penalty = {};
  parameters.connected_pawn_bonus = {};
  parameters.king_open_file_penalty = {};
  using trioxide::types::PieceType;
  parameters.safe_mobility[static_cast<int>(PieceType::Rook)] = {3, 4};
  parameters.safe_mobility[static_cast<int>(PieceType::Queen)] = {2, 3};
  parameters.passed_pawn_enemy_king_penalty = {0, 12};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Knight)] = {10, 10};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Bishop)] = {10, 10};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Rook)] = {12, 12};
  parameters.hanging_piece_penalty[static_cast<int>(PieceType::Queen)] = {15, 15};
  parameters.trapped_mobility_threshold = 2;
  parameters.trapped_piece_penalty[static_cast<int>(PieceType::Knight)] = {30, 30};
  parameters.trapped_piece_penalty[static_cast<int>(PieceType::Bishop)] = {25, 25};
  parameters.trapped_piece_penalty[static_cast<int>(PieceType::Rook)] = {0, 0};
  parameters.trapped_piece_penalty[static_cast<int>(PieceType::Queen)] = {0, 0};
  parameters.king_attack_missing_shield_scale = 0;
  parameters.king_attack_queen_scale = 0;
  parameters.king_attack_off_back_rank_scale = 0;
  parameters.king_attack_exposure_min_attackers = 0;

  // Experimental multipliers. These are the current candidate values for
  // testing before promotion to Arsenic.
  for (auto& weight : parameters.king_attack_weight) {
    scale_percent(weight, current.king_attack_percent);
  }
  scale_percent(parameters.king_attack_stack_bonus, current.king_stack_percent);
  for (auto& weight : parameters.safe_mobility) {
    scale_percent(weight, current.mobility_percent);
  }
  for (auto& bonus : parameters.passed_pawn_bonus) {
    scale_percent(bonus, current.passed_pawn_percent);
  }
  for (auto& penalty : parameters.hanging_piece_penalty) {
    scale_percent(penalty, current.hanging_piece_percent);
  }
  parameters.tempo_bonus = current.tempo_bonus;
  parameters.overloaded_defender_penalty = {
      static_cast<Score>(current.overload_penalty),
      static_cast<Score>(current.overload_penalty)};
  static constexpr Score kCountMg[9] = {0, 0, 3, 8, 16, 28, 44, 64, 88};
  static constexpr Score kCountEg[9] = {0, 0, 1, 2, 4, 6, 9, 12, 16};
  for (int count = 0; count < 9; ++count) {
    parameters.king_attacker_count_penalty[count] = {
        static_cast<Score>(kCountMg[count] * current.king_count_scale / 100),
        static_cast<Score>(kCountEg[count] * current.king_count_scale / 100)};
  }
  parameters.king_escape_bonus = {
      static_cast<Score>(4 * current.king_escape_scale / 100),
      static_cast<Score>(2 * current.king_escape_scale / 100)};
  parameters.piece_square_endgame_weight = current.tapered_pst != 0 ? 1 : 0;
  if (current.tapered_pst != 0) {
    const trioxide::evaluation::PieceSquareTable* eg_tables[5] = {
        &kPawnEgView, &kKnightEgView, &kBishopEgView, &kRookEgView,
        &kQueenEgView};
    for (int piece = 0; piece < 5; ++piece) {
      parameters.piece_square_endgame[piece] =
          trioxide::evaluation::make_table_from_view(*eg_tables[piece]);
      for (auto& value : parameters.piece_square_endgame[piece]) {
        value = value * 5 / 4;
      }
    }
  }
  parameters.pawn_cache_tag =
      trioxide::evaluation::parameter_cache_tag(parameters);
  return parameters;
}

Parameters active_parameters = build_parameters(settings);

}  // namespace

Score evaluate(const trioxide::position::Position& position) noexcept {
  return trioxide::evaluation::evaluate(position, active_parameters);
}

Score evaluate_skeleton(const trioxide::position::Position& position) noexcept {
  return trioxide::evaluation::evaluate_skeleton(position, active_parameters);
}

void set_experiment_option(std::string_view name, int value) {
  const std::string lowered = lower_copy(name);
  if (lowered == "king attack scale") {
    settings.king_attack_percent = value;
  } else if (lowered == "king attack stack scale") {
    settings.king_stack_percent = value;
  } else if (lowered == "mobility scale") {
    settings.mobility_percent = value;
  } else if (lowered == "passed pawn scale") {
    settings.passed_pawn_percent = value;
  } else if (lowered == "hanging piece scale") {
    settings.hanging_piece_percent = value;
  } else if (lowered == "tempo bonus") {
    settings.tempo_bonus = value;
  } else if (lowered == "overload penalty") {
    settings.overload_penalty = value;
  } else if (lowered == "eval profile") {
    settings.eval_profile = value != 0 ? 1 : 0;
  } else if (lowered == "king count scale") {
    settings.king_count_scale = value;
  } else if (lowered == "king escape scale") {
    settings.king_escape_scale = value;
  } else if (lowered == "tapered pst") {
    settings.tapered_pst = value != 0 ? 1 : 0;
  } else {
    return;
  }
  active_parameters = build_parameters(settings);
  trioxide::evaluation::clear_caches();
}

void reset_experiments() noexcept {
  settings = ExperimentSettings{};
  active_parameters = build_parameters(settings);
  trioxide::evaluation::clear_caches();
}

}  // namespace ratsbane::eval
