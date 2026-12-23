#pragma once

#include <cstdint>
#include <vector>

#include "datagen/format.hpp"
#include "datagen/openings.hpp"
#include "datagen/rng.hpp"
#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/types.hpp"

namespace datagen {

struct GameSettings {
  trioxide::types::Depth max_depth = 4;
  std::uint64_t max_nodes = 0;
  int max_plies = 160;
  int skip_plies = 8;
  int random_plies = 8;
  int random_move_permille = 0;
  int positions_per_game = 32;
  bool filter_quiet = true;
  int resign_score = 0;
  int resign_plies = 3;
  // Optional deeper search used only to label sampled positions. Zero keeps
  // the play budget for labels.
  trioxide::types::Depth label_max_depth = 0;
  std::uint64_t label_max_nodes = 0;
  // Optional deeper label depth for positions with at most this many pieces.
  // Zero disables the adaptive endgame label budget.
  trioxide::types::Depth label_endgame_depth = 0;
  int label_endgame_pieces = 0;
  // Sample one position every label_interval plies.
  int label_interval = 1;
};

struct GameResult {
  std::vector<Sample> samples;
  double result = 0.5;
  int plies = 0;
};

// Plays one deterministic self-play game from the given starting position.
// start_keys must end with start.position.key(). opening_plies is the number
// of moves already played to reach start, counted toward the ply limits.
GameResult play_game(const Opening& start, const GameSettings& settings,
                     Rng& rng, const trioxide::search::Evaluator& evaluator);

// Same game play with label searches deferred so callers can schedule them.
GameResult play_game_unlabeled(
    const Opening& start, const GameSettings& settings, Rng& rng,
    const trioxide::search::Evaluator& evaluator);

// Runs the label search for one sampled position.
void label_sample(Sample& sample, const GameSettings& settings,
                  const trioxide::search::Evaluator& evaluator);

// Returns the search depth used to label a position with the given piece
// count, applying the adaptive endgame depth when configured.
trioxide::types::Depth label_depth_for_position(
    const GameSettings& settings, int piece_count) noexcept;

// Opening from a parsed FEN or the start position with no moves played.
Opening make_fen_opening(const trioxide::position::Position& position);

}  // namespace datagen
