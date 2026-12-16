#include <iostream>
#include <string_view>

#include "trioxide/evaluation.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/types.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

trioxide::types::Score score_of(
    std::string_view fen_string,
    const trioxide::evaluation::Parameters& parameters) {
  const auto position = trioxide::fen::parse_fen(fen_string);
  check(position.has_value(), fen_string);
  if (!position.has_value()) {
    return 0;
  }
  return trioxide::evaluation::evaluate(*position, parameters);
}

}  // namespace

int main() {
  using namespace trioxide;
  using types::PieceType;
  using types::Score;
  using types::Square;

  const auto start = fen::parse_fen(fen::kStartFen);
  check(start.has_value(), "parse start");
  if (start.has_value()) {
    check(evaluation::evaluate(*start) == 0, "start position is even");
  }

  evaluation::Parameters material;
  material.piece_values = {1, 3, 3, 5, 9, 0};
  const auto white_up = fen::parse_fen("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1");
  check(white_up.has_value(), "parse white up");
  if (white_up.has_value()) {
    check(evaluation::evaluate(*white_up, material) == 9,
          "white queen counts for white");
  }

  const auto black_to_move = fen::parse_fen("4k3/8/8/8/8/8/8/4KQ2 b - - 0 1");
  check(black_to_move.has_value(), "parse black to move");
  if (black_to_move.has_value()) {
    check(evaluation::evaluate(*black_to_move, material) == -9,
          "score is from side to move");
  }

  evaluation::PieceSquareTable view{};
  view[0] = 7;
  const auto table = evaluation::make_table_from_view(view);
  check(table[56] == 7, "view a8 lands on square a8");

  evaluation::Parameters mirrored;
  mirrored.piece_square[static_cast<int>(PieceType::Knight)]
                       [static_cast<int>(Square::E4)] = 11;
  const auto white_knight =
      fen::parse_fen("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1");
  const auto black_knight =
      fen::parse_fen("4k3/8/8/4n3/8/8/8/4K3 b - - 0 1");
  check(white_knight.has_value() && black_knight.has_value(),
        "parse knight positions");
  if (white_knight.has_value() && black_knight.has_value()) {
    check(evaluation::evaluate(*white_knight, mirrored) == 11,
          "white piece uses table square");
    check(evaluation::evaluate(*black_knight, mirrored) == 11,
          "black piece uses mirrored table square");
  }

  evaluation::Parameters changed = evaluation::default_parameters();
  const auto knight_position =
      fen::parse_fen("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1");
  check(knight_position.has_value(), "parse default knight position");
  if (knight_position.has_value()) {
    const Score original = evaluation::evaluate(*knight_position);
    changed.piece_values[static_cast<int>(PieceType::Knight)] += 50;
    const Score modified = evaluation::evaluate(*knight_position, changed);
    check(modified == original + 50, "custom piece value changes score");
  }

  // Pawn structure terms are isolated with zeroed default terms.
  evaluation::Parameters doubled;
  doubled.doubled_pawn_penalty = {15, 15};
  check(score_of("4k3/8/8/8/8/P7/P7/4K3 w - - 0 1", doubled) == -15,
        "doubled pawns take a penalty");
  check(score_of("4k3/8/8/8/8/8/P6P/4K3 w - - 0 1", doubled) == 0,
        "split pawns are not doubled");
  check(score_of("4k3/p7/p7/8/8/8/8/4K3 w - - 0 1", doubled) == 15,
        "black doubled pawns count for white");

  evaluation::Parameters isolated;
  isolated.isolated_pawn_penalty = {10, 10};
  check(score_of("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1", isolated) == -10,
        "isolated pawn takes a penalty");
  check(score_of("4k3/8/8/8/3PP3/8/8/4K3 w - - 0 1", isolated) == 0,
        "connected pawns are not isolated");

  evaluation::Parameters passed;
  passed.passed_pawn_bonus[4] = {30, 30};
  check(score_of("4k3/8/8/4P3/8/8/8/4K3 w - - 0 1", passed) == 30,
        "passed pawn scores by rank");
  check(score_of("4k3/3p4/8/4P3/8/8/8/4K3 w - - 0 1", passed) == 0,
        "enemy pawn ahead blocks a passed pawn");

  evaluation::Parameters bishop_pair;
  bishop_pair.bishop_pair_bonus = {25, 25};
  check(score_of("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1", bishop_pair) == 25,
        "bishop pair awards a bonus");
  check(score_of("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1", bishop_pair) == 0,
        "single bishop has no pair bonus");

  evaluation::Parameters mobility;
  mobility.mobility[static_cast<int>(PieceType::Knight)] = {5, 5};
  check(score_of("n3k3/8/8/8/4N3/8/8/4K3 w - - 0 1", mobility) == 30,
        "knight mobility scores the difference");

  evaluation::Parameters shield;
  shield.pawn_shield_bonus = {10, 10};
  check(score_of("4k3/8/8/8/8/8/3PPP2/4K3 w - - 0 1", shield) == 30,
        "pawn shield covers the king");

  evaluation::Parameters king_attack;
  king_attack.king_attack_weight[static_cast<int>(PieceType::Queen)] = {15, 15};
  check(score_of("4k3/8/8/6Q1/8/8/8/4K3 w - - 0 1", king_attack) == 15,
        "piece pressure on the king zone is penalized");

  evaluation::Parameters taper;
  taper.king_endgame_weight = 1;
  const int king_index = static_cast<int>(PieceType::King);
  const int d1 = static_cast<int>(Square::D1);
  taper.piece_square[king_index][d1] = 10;
  taper.king_endgame[d1] = 100;
  check(score_of("4k3/8/8/8/8/8/8/3K4 w - - 0 1", taper) == 100,
        "endgame king table is used with no material");
  check(score_of("3qk3/8/8/8/8/8/8/Q2K4 w - - 0 1", taper) == 70,
        "king score blends by game phase");
  taper.king_endgame_weight = 0;
  check(score_of("4k3/8/8/8/8/8/8/3K4 w - - 0 1", taper) == 10,
        "zero taper weight keeps piece-square value");

  const auto& defaults = evaluation::default_parameters();
  check(score_of("7k/8/8/8/3K4/8/8/8 w - - 0 1", defaults) >
            score_of("7k/8/8/8/8/8/8/K7 w - - 0 1", defaults),
        "endgame king favors centralization");

  evaluation::Parameters king_only = defaults;
  king_only.piece_values = {};
  king_only.piece_square = {};
  king_only.piece_square[king_index] = defaults.piece_square[king_index];
  king_only.bishop_pair_bonus = {};
  king_only.doubled_pawn_penalty = {};
  king_only.isolated_pawn_penalty = {};
  king_only.passed_pawn_bonus = {};
  king_only.mobility = {};
  king_only.pawn_shield_bonus = {};
  king_only.king_attack_weight = {};
  king_only.tempo_bonus = 0;
  const Score middlegame_safe =
      score_of("Q1Q1k3/rr6/8/8/8/8/RR6/QQ4K1 w - - 0 1", king_only);
  const Score middlegame_central =
      score_of("Q1Q1k3/rr6/8/8/4K3/8/RR6/QQ6 w - - 0 1", king_only);
  check(middlegame_safe > middlegame_central,
        "middlegame king stays safer than centralizing");
  check(score_of("4k3/8/8/8/4K3/8/8/8 w - - 0 1", king_only) >
            score_of("4k3/8/8/8/8/8/8/6K1 w - - 0 1", king_only),
        "endgame table centralizes the king");

  evaluation::Parameters tempo;
  tempo.tempo_bonus = 10;
  check(score_of("4k3/8/8/8/8/8/8/4K3 w - - 0 1", tempo) == 10,
        "white receives tempo bonus");
  check(score_of("4k3/8/8/8/8/8/8/4K3 b - - 0 1", tempo) == 10,
        "black receives tempo bonus");

  check(score_of("4k3/2p2ppp/8/3n4/8/5N2/PPP2PPP/4K3 w - - 0 1", defaults) ==
            score_of("4k3/ppp2ppp/5n2/8/3N4/8/2P2PPP/4K3 b - - 0 1", defaults),
        "evaluation is symmetric under color swap");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "evaluation_test passed\n";
  return 0;
}
