#include "datagen/game.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/position.hpp"
#include "trioxide/search.hpp"
#include "trioxide/types.hpp"

namespace datagen {

using trioxide::move::Move;
using trioxide::position::Position;
using trioxide::types::Bitboard;
using trioxide::types::Color;
using trioxide::types::Key;
using trioxide::types::PieceType;
using trioxide::types::Score;

namespace {

bool is_insufficient_material(const Position& position) noexcept {
  if (position.pieces(Color::White, PieceType::Pawn) != 0 ||
      position.pieces(Color::Black, PieceType::Pawn) != 0 ||
      position.pieces(Color::White, PieceType::Rook) != 0 ||
      position.pieces(Color::Black, PieceType::Rook) != 0 ||
      position.pieces(Color::White, PieceType::Queen) != 0 ||
      position.pieces(Color::Black, PieceType::Queen) != 0) {
    return false;
  }
  const Bitboard white_bishops = position.pieces(Color::White, PieceType::Bishop);
  const Bitboard black_bishops = position.pieces(Color::Black, PieceType::Bishop);
  const int white_knights =
      trioxide::bitboard::popcount(position.pieces(Color::White, PieceType::Knight));
  const int black_knights =
      trioxide::bitboard::popcount(position.pieces(Color::Black, PieceType::Knight));
  const int white_bishop_count = trioxide::bitboard::popcount(white_bishops);
  const int black_bishop_count = trioxide::bitboard::popcount(black_bishops);
  const int total_minors = white_knights + black_knights +
                           white_bishop_count + black_bishop_count;
  if (total_minors == 0) {
    return true;
  }
  if (total_minors == 1 && white_bishop_count + black_bishop_count == 1) {
    return true;
  }
  if (white_knights == 0 && black_knights == 0 &&
      white_bishop_count == 1 && black_bishop_count == 1) {
    const auto white_square = trioxide::bitboard::lsb(white_bishops);
    const auto black_square = trioxide::bitboard::lsb(black_bishops);
    const int white_color =
        (trioxide::types::file_of(white_square) + trioxide::types::rank_of(white_square)) & 1;
    const int black_color =
        (trioxide::types::file_of(black_square) + trioxide::types::rank_of(black_square)) & 1;
    return white_color == black_color;
  }
  return false;
}

double outcome_for_mated_side(Color side_to_move) noexcept {
  return side_to_move == Color::White ? 0.0 : 1.0;
}

}  // namespace

Opening make_fen_opening(const Position& position) {
  Opening opening;
  opening.name = "fen";
  opening.position = position;
  opening.keys.push_back(position.key());
  opening.plies = 0;
  return opening;
}

trioxide::types::Depth label_depth_for_position(
    const GameSettings& settings, int piece_count) noexcept {
  if (settings.label_endgame_depth > 0 &&
      settings.label_endgame_pieces > 0 &&
      piece_count <= settings.label_endgame_pieces) {
    return settings.label_endgame_depth;
  }
  return settings.label_max_depth > 0 ? settings.label_max_depth
                                      : settings.max_depth;
}

// Searches the sampled position at the configured label budget and replaces
// the sample score with the deeper result when a move is found.
void label_sample(Sample& sample, const GameSettings& settings,
                  const trioxide::search::Evaluator& evaluator) {
  const auto parsed = trioxide::fen::parse_fen(sample.fen);
  if (!parsed.has_value()) {
    return;
  }
  const int piece_count = trioxide::bitboard::popcount(parsed->occupancy());
  trioxide::search::Limits label_limits;
  label_limits.max_depth =
      label_depth_for_position(settings, piece_count);
  label_limits.max_nodes = settings.label_max_nodes > 0
                               ? settings.label_max_nodes
                               : settings.max_nodes;
  label_limits.threads = 1;
  const trioxide::search::Result label_result =
      trioxide::search::search(*parsed, label_limits, evaluator);
  if (!label_result.best_move.is_null()) {
    const bool white_to_move = parsed->side_to_move() == Color::White;
    sample.score =
        white_to_move ? label_result.score : -label_result.score;
  }
}

namespace {

GameResult play_game_impl(const Opening& start, const GameSettings& settings,
                          Rng& rng,
                          const trioxide::search::Evaluator& evaluator,
                          bool label_samples) {
  Position position = start.position;
  std::vector<Key> keys = start.keys;
  if (keys.empty() || keys.back() != position.key()) {
    keys.push_back(position.key());
  }
  std::unordered_map<Key, int> repetitions;
  repetitions.reserve(keys.size() * 2);
  for (const Key key : keys) {
    ++repetitions[key];
  }

  std::vector<Sample> collected;
  collected.reserve(static_cast<std::size_t>(std::max(0, settings.max_plies)));
  double result = 0.5;
  int losing_streak = 0;
  int plies_played = start.plies;
  std::vector<Move> legal;
  legal.reserve(256);

  for (int ply = start.plies; ply < settings.max_plies; ++ply) {
    const Color side = position.side_to_move();
    trioxide::movegen::generate_legal(position, legal);
    if (legal.empty()) {
      result = trioxide::attack::is_in_check(position, side)
                   ? outcome_for_mated_side(side)
                   : 0.5;
      break;
    }
    const auto found = repetitions.find(position.key());
    if (found != repetitions.end() && found->second >= 3) {
      result = 0.5;
      break;
    }
    if (position.halfmove_clock() >= 100 || is_insufficient_material(position)) {
      result = 0.5;
      break;
    }

    Move move = Move::none();
    Score score = 0;
    if (ply < settings.random_plies) {
      const std::size_t choice =
          static_cast<std::size_t>(rng.below(legal.size()));
      move = legal[choice];
    } else {
      trioxide::search::Limits limits;
      limits.max_depth = settings.max_depth;
      limits.max_nodes = settings.max_nodes;
      limits.threads = 1;
      limits.history_keys.assign(keys.begin(), keys.end() - 1);
      const trioxide::search::Result search_result =
          trioxide::search::search(position, limits, evaluator);
      move = search_result.best_move;
      score = search_result.score;
      if (move.is_null()) {
        break;
      }
      if (settings.resign_score > 0) {
        if (score <= -settings.resign_score) {
          ++losing_streak;
          if (losing_streak >= settings.resign_plies) {
            result = outcome_for_mated_side(side);
            break;
          }
        } else {
          losing_streak = 0;
        }
      }
      const bool interval_match =
          settings.label_interval <= 1 || ply % settings.label_interval == 0;
      if (ply >= settings.skip_plies && interval_match &&
          (!settings.filter_quiet || is_quiet_position(position, move))) {
        Sample sample;
        sample.fen = trioxide::fen::to_fen(position);
        sample.score = side == Color::White ? score : -score;
        collected.push_back(std::move(sample));
      }
      if (settings.random_move_permille > 0 && legal.size() > 1 &&
          rng.below(1000) <
              static_cast<std::uint64_t>(settings.random_move_permille)) {
        const std::size_t choice =
            static_cast<std::size_t>(rng.below(legal.size()));
        move = legal[choice];
      }
    }

    position.apply_move(move);
    ++plies_played;
    keys.push_back(position.key());
    ++repetitions[position.key()];
  }

  if (settings.positions_per_game > 0 &&
      collected.size() >
          static_cast<std::size_t>(settings.positions_per_game)) {
    const std::size_t limit =
        static_cast<std::size_t>(settings.positions_per_game);
    const std::size_t count = collected.size();
    std::vector<std::size_t> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    for (std::size_t index = 0; index < limit; ++index) {
      const std::size_t pick =
          index + static_cast<std::size_t>(rng.below(count - index));
      std::swap(indices[index], indices[pick]);
    }
    indices.resize(limit);
    std::sort(indices.begin(), indices.end());
    std::vector<Sample> selected;
    selected.reserve(limit);
    for (const std::size_t index : indices) {
      selected.push_back(std::move(collected[index]));
    }
    collected = std::move(selected);
  }

  if (label_samples &&
      (settings.label_max_depth > 0 || settings.label_max_nodes > 0 ||
       settings.label_endgame_depth > 0)) {
    for (Sample& sample : collected) {
      label_sample(sample, settings, evaluator);
    }
  }

  GameResult output;
  output.samples = std::move(collected);
  output.result = result;
  output.plies = plies_played;
  return output;
}

}  // namespace

GameResult play_game(const Opening& start, const GameSettings& settings,
                     Rng& rng, const trioxide::search::Evaluator& evaluator) {
  return play_game_impl(start, settings, rng, evaluator, true);
}

GameResult play_game_unlabeled(
    const Opening& start, const GameSettings& settings, Rng& rng,
    const trioxide::search::Evaluator& evaluator) {
  return play_game_impl(start, settings, rng, evaluator, false);
}

}  // namespace datagen
