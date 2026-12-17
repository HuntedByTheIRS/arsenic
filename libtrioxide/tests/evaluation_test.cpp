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

  evaluation::Parameters rook_files;
  rook_files.rook_open_file_bonus = {25, 25};
  rook_files.rook_semi_open_file_bonus = {12, 12};
  check(score_of("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", rook_files) == 25,
        "rook on an open file scores");
  check(score_of("4k3/p7/8/8/8/8/8/R3K3 w - - 0 1", rook_files) == 12,
        "rook on a semi-open file scores");
  check(score_of("4k3/p7/8/8/8/8/P7/R3K3 w - - 0 1", rook_files) == 0,
        "rook behind an own pawn gets no file bonus");
  check(score_of("r3k3/8/8/8/8/8/8/4K3 b - - 0 1", rook_files) == 25,
        "black rook open file is symmetric");

  evaluation::Parameters rook_seventh;
  rook_seventh.rook_seventh_rank_bonus = {18, 18};
  check(score_of("4k3/R7/8/8/8/8/8/4K3 w - - 0 1", rook_seventh) == 18,
        "rook on the seventh rank scores");
  check(score_of("4k3/8/8/8/8/8/r7/4K3 b - - 0 1", rook_seventh) == 18,
        "black rook on the seventh rank is symmetric");

  evaluation::Parameters rook_taper;
  rook_taper.rook_open_file_bonus = {10, 30};
  check(score_of("4k3/8/8/8/8/8/8/RQ2K3 w - - 0 1", rook_taper) == 25,
        "rook open file bonus blends by phase");

  evaluation::Parameters outpost;
  outpost.knight_outpost_bonus = {20, 20};
  check(score_of("4k3/8/8/4N3/3P4/8/8/4K3 w - - 0 1", outpost) == 20,
        "supported knight on an outpost scores");
  check(score_of("4k3/8/8/4N3/8/8/8/4K3 w - - 0 1", outpost) == 0,
        "undefended knight gets no outpost bonus");
  check(score_of("4k3/8/3p4/4N3/3P4/8/8/4K3 w - - 0 1", outpost) == 0,
        "enemy pawn attacking the knight denies the outpost");
  check(score_of("4k3/8/8/8/8/3N4/2P5/4K3 w - - 0 1", outpost) == 0,
        "knight below rank four gets no outpost bonus");
  check(score_of("4k3/8/8/3p4/4n3/8/8/4K3 b - - 0 1", outpost) == 20,
        "black knight outpost is symmetric");

  evaluation::Parameters passed_king;
  passed_king.passed_pawn_king_bonus = {0, 10};
  check(score_of("4k3/8/8/4P3/4K3/8/8/8 w - - 0 1", passed_king) == 40,
        "king next to a passed pawn adds an endgame bonus");
  check(score_of("7k/8/8/8/P7/8/8/7K w - - 0 1", passed_king) == 0,
        "distant king gets no passed pawn bonus");
  check(score_of("4k3/8/8/4P3/4K3/8/8/Q7 w - - 0 1", passed_king) == 32,
        "passed pawn king bonus blends by phase");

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

  evaluation::Parameters safe_mobility;
  safe_mobility.safe_mobility[static_cast<int>(PieceType::Knight)] = {5, 5};
  check(score_of("4k3/4p3/8/8/4N3/8/8/4K3 w - - 0 1", safe_mobility) == 30,
        "safe mobility ignores squares attacked by enemy pawns");
  check(score_of("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1", safe_mobility) == 40,
        "safe mobility counts all moves without enemy pawn pressure");
  check(score_of("4k3/8/8/4n3/8/8/4P3/4K3 b - - 0 1", safe_mobility) == 30,
        "safe mobility is symmetric");

  evaluation::Parameters shield;
  shield.pawn_shield_bonus = {10, 10};
  check(score_of("4k3/8/8/8/8/8/3PPP2/4K3 w - - 0 1", shield) == 30,
        "pawn shield covers the king");

  evaluation::Parameters king_attack;
  king_attack.king_attack_weight[static_cast<int>(PieceType::Queen)] = {15, 15};
  check(score_of("4k3/8/8/6Q1/8/8/8/4K3 w - - 0 1", king_attack) == 15,
        "piece pressure on the king zone is penalized");

  evaluation::Parameters king_stack;
  king_stack.king_attack_stack_bonus = {10, 10};
  check(score_of("4k3/8/5N2/1Q6/8/8/8/4K3 w - - 0 1", king_stack) == 10,
        "multiple attackers add a stack penalty");
  check(score_of("4k3/8/8/1Q6/8/8/8/4K3 w - - 0 1", king_stack) == 0,
        "single attacker has no stack penalty");
  king_stack.king_attack_stack_bonus = {20, 0};
  check(score_of("4k3/8/5N2/1Q6/8/8/8/4K3 w - - 0 1", king_stack) == 4,
        "king attack stack penalty blends by phase");

  evaluation::Parameters king_quadratic;
  king_quadratic.king_attack_quadratic_bonus = {10, 10};
  check(score_of("4k3/8/5N2/1Q6/8/8/8/4K3 w - - 0 1", king_quadratic) == 10,
        "two king-zone attackers add a quadratic penalty");
  check(score_of("4k3/8/8/1Q6/8/8/8/4K3 w - - 0 1", king_quadratic) == 0,
        "single attacker has no quadratic penalty");
  check(score_of("4k3/8/5N2/1Q6/2B5/8/8/4K3 w - - 0 1", king_quadratic) == 30,
        "three attackers scale quadratically");
  king_quadratic.king_attack_quadratic_bonus = {24, 0};
  check(score_of("4k3/8/5N2/1Q6/8/8/8/4K3 w - - 0 1", king_quadratic) == 5,
        "king quadratic penalty blends by phase");

  evaluation::Parameters off_back;
  off_back.king_off_back_rank_penalty = {10, 10};
  check(score_of("4k3/8/8/8/4K3/8/8/8 w - - 0 1", off_back) == -10,
        "king off the back rank takes a penalty");
  check(score_of("4k3/8/8/8/8/8/8/4K3 w - - 0 1", off_back) == 0,
        "king on the back rank takes no penalty");
  check(score_of("8/8/8/4k3/8/8/8/4K3 b - - 0 1", off_back) == -10,
        "black king off the back rank is symmetric");

  evaluation::Parameters center_open;
  center_open.king_center_open_file_penalty = {10, 10};
  check(score_of("k7/8/8/8/8/8/8/3K4 w - - 0 1", center_open) == -30,
        "central king with three open files takes penalties");
  check(score_of("k7/8/8/8/8/8/2PP4/3K4 w - - 0 1", center_open) == -10,
        "own pawns leave one center file open");
  check(score_of("k7/8/8/8/8/8/8/7K w - - 0 1", center_open) == 0,
        "wing king takes no center open file penalty");

  evaluation::Parameters bearing;
  bearing.king_bearing_weight[static_cast<int>(PieceType::Bishop)] = {10, 10};
  check(score_of("k7/8/8/8/1b6/8/8/4K3 w - - 0 1", bearing) == -10,
        "enemy bishop bearing on the king takes a penalty");
  check(score_of("k7/8/8/8/6b1/8/8/4K3 w - - 0 1", bearing) == -10,
        "bishop bearing on the king ring takes a penalty");
  check(score_of("k6b/8/8/8/8/8/8/4K3 w - - 0 1", bearing) == 0,
        "distant bishop gets no bearing penalty");
  bearing.king_bearing_weight[static_cast<int>(PieceType::Bishop)] = {};
  bearing.king_bearing_weight[static_cast<int>(PieceType::Queen)] = {10, 10};
  check(score_of("7k/8/8/8/8/8/8/q3K3 w - - 0 1", bearing) == -10,
        "enemy queen bearing on the king takes a penalty");

  evaluation::Parameters shield_missing;
  shield_missing.king_shield_missing_penalty = {10, 10};
  check(score_of("k7/pp6/8/8/8/8/8/4K3 w - - 0 1", shield_missing) == -30,
        "king with no pawn cover takes missing shield penalties");
  check(score_of("k7/pp6/8/8/8/8/3PP3/4K3 w - - 0 1", shield_missing) == -10,
        "two covered files leave one missing shield penalty");
  check(score_of("k7/pp6/8/8/8/4P3/8/4K3 w - - 0 1", shield_missing) == -20,
        "pawn two ranks ahead still covers its file");
  check(score_of("4k3/pp6/8/8/8/8/PP6/K7 b - - 0 1", shield_missing) == -30,
        "black missing pawn shield is symmetric");

  evaluation::Parameters pawn_threat;
  pawn_threat.pawn_threat_penalty[static_cast<int>(PieceType::Knight)] = {
      15, 15};
  check(score_of("4k3/8/8/3p4/4N3/8/8/4K3 w - - 0 1", pawn_threat) == -15,
        "piece attacked by an enemy pawn takes a penalty");
  check(score_of("4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1", pawn_threat) == 15,
        "enemy piece attacked by a pawn scores for white");
  check(score_of("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1", pawn_threat) == 0,
        "unattacked piece gets no pawn threat penalty");
  check(score_of("4k3/8/8/4n3/3P4/8/8/4K3 b - - 0 1", pawn_threat) == -15,
        "black piece pawn threat is symmetric");

  evaluation::Parameters connected;
  connected.connected_pawn_bonus = {10, 10};
  check(score_of("4k3/8/8/8/3PP3/8/8/4K3 w - - 0 1", connected) == 20,
        "connected pawn phalanx scores");
  check(score_of("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1", connected) == 0,
        "single pawn gets no connected bonus");
  check(score_of("4k3/8/8/8/4P3/8/3P4/4K3 w - - 0 1", connected) == 0,
        "neighboring files two ranks apart are not connected");
  check(score_of("4k3/8/8/8/4P3/8/3P4/4K3 b - - 0 1", connected) == 0,
        "distant pawns are symmetric");
  check(score_of("4k3/8/8/4p3/3p4/8/8/4K3 b - - 0 1", connected) == 20,
        "black connected pawns are symmetric");

  evaluation::Parameters rook_passed;
  rook_passed.rook_behind_passed_pawn_bonus = {10, 10};
  check(score_of("4k3/8/8/8/4P3/8/8/4R1K1 w - - 0 1", rook_passed) == 10,
        "rook behind a passed pawn scores");
  check(score_of("4k3/8/8/4R3/4P3/8/8/6K1 w - - 0 1", rook_passed) == 0,
        "rook ahead of a passed pawn gets no bonus");
  check(score_of("4k3/8/3p4/8/4P3/8/8/4R1K1 w - - 0 1", rook_passed) == 0,
        "blocked pawn is not passed for rook bonus");
  check(score_of("4r1k1/8/8/8/4p3/8/8/6K1 b - - 0 1", rook_passed) == 10,
        "black rook behind passed pawn is symmetric");

  evaluation::Parameters king_open;
  king_open.king_open_file_penalty = {10, 10};
  check(score_of("4k3/3ppp2/8/8/8/8/4P3/4K3 w - - 0 1", king_open) == -20,
        "open files near the king take a penalty");
  check(score_of("4k3/3ppp2/8/8/8/8/3PPP2/4K3 w - - 0 1", king_open) == 0,
        "pawn cover removes the king open file penalty");
  check(score_of("4k3/4p3/8/8/8/8/3PPP2/4K3 b - - 0 1", king_open) == -20,
        "black king open file penalty is symmetric");

  evaluation::Parameters bishop_outpost;
  bishop_outpost.bishop_outpost_bonus = {20, 20};
  check(score_of("4k3/8/8/4B3/3P4/8/8/4K3 w - - 0 1", bishop_outpost) == 20,
        "supported bishop on an outpost scores");
  check(score_of("4k3/8/8/4B3/8/8/8/4K3 w - - 0 1", bishop_outpost) == 0,
        "undefended bishop gets no outpost bonus");
  check(score_of("4k3/8/3p4/4B3/3P4/8/8/4K3 w - - 0 1", bishop_outpost) == 0,
        "enemy pawn attacking the bishop denies the outpost");
  check(score_of("4k3/8/8/8/8/3B4/2P5/4K3 w - - 0 1", bishop_outpost) == 0,
        "bishop below rank four gets no outpost bonus");
  check(score_of("4k3/8/8/3p4/4b3/8/8/4K3 b - - 0 1", bishop_outpost) == 20,
        "black bishop outpost is symmetric");

  evaluation::Parameters backward;
  backward.backward_pawn_penalty = {10, 10};
  check(score_of("4k3/8/2p5/4P3/3P4/8/8/4K3 w - - 0 1", backward) == -10,
        "backward pawn takes a penalty");
  check(score_of("4k3/8/2p5/8/3PP3/8/8/4K3 w - - 0 1", backward) == 0,
        "same-rank neighboring pawn supports the advance");
  check(score_of("4k3/2p5/8/4P3/3P4/8/8/4K3 w - - 0 1", backward) == 0,
        "unattacked advance square is not backward");
  check(score_of("4k3/8/2p5/8/3P4/8/8/4K3 w - - 0 1", backward) == 0,
        "isolated pawn gets no separate backward penalty");
  check(score_of("4k3/8/8/3p4/4p3/2P5/8/4K3 b - - 0 1", backward) == -10,
        "black backward pawn is symmetric");

  evaluation::Parameters passed_enemy_king;
  passed_enemy_king.passed_pawn_enemy_king_penalty = {0, 10};
  check(score_of("8/4k3/8/4P3/8/8/8/4K3 w - - 0 1", passed_enemy_king) == -30,
        "enemy king close to a passed pawn takes a penalty");
  check(score_of("7k/P7/8/8/8/8/8/4K3 w - - 0 1", passed_enemy_king) == 0,
        "distant enemy king leaves no passed pawn penalty");
  check(score_of("4k3/8/8/4P3/8/8/8/3QK3 w - - 0 1", passed_enemy_king) == -16,
        "passed pawn enemy king penalty blends by phase");

  evaluation::Parameters central;
  central.central_pawn_bonus = {10, 10};
  check(score_of("4k3/8/8/8/3P4/8/8/4K3 w - - 0 1", central) == 10,
        "central pawn on the fourth rank scores");
  check(score_of("4k3/8/8/8/P7/8/8/4K3 w - - 0 1", central) == 0,
        "wing pawn gets no central pawn bonus");
  check(score_of("4k3/8/8/8/8/3P4/8/4K3 w - - 0 1", central) == 0,
        "unadvanced central pawn gets no bonus");
  check(score_of("4k3/8/8/4p3/8/8/8/4K3 b - - 0 1", central) == 10,
        "black central pawn bonus is symmetric");

  evaluation::Parameters storm;
  storm.pawn_storm_bonus = {10, 10};
  check(score_of("6k1/8/5P2/8/8/8/8/4K3 w - - 0 1", storm) == 10,
        "advanced pawn near the enemy king scores a storm bonus");
  check(score_of("6k1/8/8/4P3/8/8/8/4K3 w - - 0 1", storm) == 0,
        "pawn two files away from the enemy king gets no storm bonus");
  check(score_of("6k1/8/5P2/8/8/8/8/4K3 w - - 0 1", storm) ==
            score_of("4k3/8/8/8/8/5p2/8/6K1 b - - 0 1", storm),
        "pawn storm is symmetric under color swap");
  check(score_of("6k1/5P2/8/8/8/8/8/4K3 w - - 0 1", storm) == 10,
        "seventh-rank pawn still counts for the storm bonus");
  storm.pawn_storm_bonus = {24, 0};
  check(score_of("6k1/8/5P2/8/8/8/8/Q3K2q w - - 0 1", storm) == 8,
        "pawn storm bonus uses phase");

  evaluation::Parameters blockade;
  blockade.passed_pawn_blockade_penalty = {10, 10};
  check(score_of("4k3/8/4n3/4P3/8/8/8/4K3 w - - 0 1", blockade) == -10,
        "enemy piece blocking a passed pawn takes a penalty");
  check(score_of("4k3/8/8/4P3/8/8/8/4K3 w - - 0 1", blockade) == 0,
        "unblocked passed pawn gets no blockade penalty");
  check(score_of("4k3/8/8/4r3/4P3/8/8/6K1 w - - 0 1", blockade) == -10,
        "rook blockade counts like any enemy piece");
  check(score_of("6k1/8/8/4p3/4N3/8/8/4K3 b - - 0 1", blockade) == -10,
        "black blocked passed pawn is symmetric");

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
  check(defaults.king_shield_missing_penalty.middlegame == 0 &&
            defaults.king_shield_missing_penalty.endgame == 0 &&
            defaults.king_attack_quadratic_bonus.middlegame == 0 &&
            defaults.king_off_back_rank_penalty.middlegame == 0 &&
            defaults.king_center_open_file_penalty.middlegame == 0 &&
            defaults.king_bearing_weight[static_cast<int>(PieceType::Bishop)]
                    .middlegame == 0,
        "new king safety terms default to zero");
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
  king_only.pawn_threat_penalty = {};
  king_only.connected_pawn_bonus = {};
  king_only.rook_behind_passed_pawn_bonus = {};
  king_only.king_open_file_penalty = {};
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

  evaluation::Parameters island;
  island.pawn_island_penalty = {10, 10};
  check(score_of("4k3/8/8/8/8/8/PP2P1P1/4K3 w - - 0 1", island) == -20,
        "extra pawn islands take a penalty");
  check(score_of("4k3/8/8/8/8/8/PP6/4K3 w - - 0 1", island) == 0,
        "one pawn island gets no penalty");
  check(score_of("4k3/8/8/8/8/8/8/4K3 w - - 0 1", island) == 0,
        "no pawns get no island penalty");
  check(score_of("4k3/8/8/8/8/8/pp2p1p1/4K3 b - - 0 1", island) == -20,
        "black pawn islands are symmetric");

  evaluation::Parameters hanging;
  hanging.hanging_piece_penalty[static_cast<int>(PieceType::Knight)] = {15,
                                                                        15};
  check(score_of("4k3/8/8/8/4r3/8/4N3/K7 w - - 0 1", hanging) == -15,
        "undefended piece attacked by an enemy piece takes a penalty");
  check(score_of("4k3/8/8/8/4r3/8/4N3/K3R3 w - - 0 1", hanging) == 0,
        "defended piece gets no hanging penalty");
  check(score_of("4k3/8/8/8/8/8/4N3/K7 w - - 0 1", hanging) == 0,
        "unattacked piece gets no hanging penalty");
  check(score_of("k7/4n3/8/4R3/8/8/8/4K3 b - - 0 1", hanging) == -15,
        "black hanging piece is symmetric");

  evaluation::Parameters front_pawn;
  front_pawn.king_front_pawn_bonus = {10, 10};
  check(score_of("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", front_pawn) == 10,
        "pawn directly in front of the king scores");
  check(score_of("4k3/8/8/8/8/8/3P4/4K3 w - - 0 1", front_pawn) == 0,
        "pawn on a neighboring file gets no front bonus");
  check(score_of("4k3/8/8/8/8/8/8/4K3 w - - 0 1", front_pawn) == 0,
        "no pawn in front of the king gets no bonus");
  check(score_of("4k3/4p3/8/8/8/8/8/4K3 b - - 0 1", front_pawn) == 10,
        "black front pawn is symmetric");

  evaluation::Parameters tapered_tempo;
  tapered_tempo.tapered_tempo_bonus = {0, 20};
  check(score_of("4k3/8/8/8/8/8/8/4K3 w - - 0 1", tapered_tempo) == 20,
        "tapered tempo adds its endgame value");
  check(score_of("4k3/8/8/8/8/8/8/4K3 b - - 0 1", tapered_tempo) == 20,
        "tapered tempo goes to the side to move");
  check(score_of(fen::kStartFen, tapered_tempo) == 0,
        "tapered tempo uses the middlegame value");

  evaluation::Parameters scaled = material;
  scaled.eval_scale_permille = 2000;
  check(score_of("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1", scaled) == 18,
        "eval scale permille scales the score");
  scaled.eval_scale_permille = 0;
  check(score_of("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1", scaled) == 9,
        "zero eval scale leaves the score unchanged");

  check(score_of("4k3/2p2ppp/8/3n4/8/5N2/PPP2PPP/4K3 w - - 0 1", defaults) ==
            score_of("4k3/ppp2ppp/5n2/8/3N4/8/2P2PPP/4K3 b - - 0 1", defaults),
        "evaluation is symmetric under color swap");
  check(score_of("4k3/8/8/4P3/3N4/2P5/8/4K2R w - - 0 1", defaults) ==
            score_of("4k2r/8/2p5/3n4/4p3/8/8/4K3 b - - 0 1", defaults),
        "positional terms are symmetric under color swap");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "evaluation_test passed\n";
  return 0;
}
