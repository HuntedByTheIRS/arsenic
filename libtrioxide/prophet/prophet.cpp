#include "trioxide/prophet.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <utility>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
#include "trioxide/movegen.hpp"

namespace trioxide::prophet {

namespace {

using types::Bitboard;
using types::Color;
using types::Piece;
using types::PieceType;
using types::Square;

constexpr Bitboard kCenter =
    (Bitboard{1} << static_cast<unsigned>(Square::D4)) |
    (Bitboard{1} << static_cast<unsigned>(Square::E4)) |
    (Bitboard{1} << static_cast<unsigned>(Square::D5)) |
    (Bitboard{1} << static_cast<unsigned>(Square::E5));

int piece_value(PieceType type) noexcept {
  switch (type) {
    case PieceType::Pawn:
      return 1;
    case PieceType::Knight:
    case PieceType::Bishop:
      return 3;
    case PieceType::Rook:
      return 5;
    case PieceType::Queen:
      return 9;
    default:
      return 0;
  }
}

int material(const position::Position& position, Color color) noexcept {
  int total = 0;
  Bitboard pieces = position.occupancy(color);
  while (pieces != 0) {
    const Square square = bitboard::pop_lsb(pieces);
    total += piece_value(types::type_of(position.piece_on(square)));
  }
  return total;
}

Bitboard king_ring(Square square) noexcept {
  Bitboard ring = 0;
  if (square == Square::None) {
    return ring;
  }
  const int file = types::file_of(square);
  const int rank = types::rank_of(square);
  for (int df = -1; df <= 1; ++df) {
    for (int dr = -1; dr <= 1; ++dr) {
      if (df == 0 && dr == 0) {
        continue;
      }
      const int f = file + df;
      const int r = rank + dr;
      if (f >= 0 && f < 8 && r >= 0 && r < 8) {
        ring |= bitboard::square_bb(types::make_square(f, r));
      }
    }
  }
  return ring;
}

int king_attackers(const position::Position& position, Color king_color) noexcept {
  const Square king = position.king_square(king_color);
  if (king == Square::None) {
    return 0;
  }
  const Color enemy = types::opposite(king_color);
  const Bitboard zone = king_ring(king) | bitboard::square_bb(king);
  const Bitboard occupied = position.occupancy();
  int attackers = 0;
  for (const PieceType type :
       {PieceType::Queen, PieceType::Rook, PieceType::Bishop,
        PieceType::Knight}) {
    Bitboard pieces = position.pieces(enemy, type);
    while (pieces != 0) {
      const Square square = bitboard::pop_lsb(pieces);
      if ((attack::attacks_from(type, enemy, square, occupied) & zone) != 0) {
        ++attackers;
      }
    }
  }
  return attackers;
}

int pawn_shield(const position::Position& position, Color color) noexcept {
  const Square king = position.king_square(color);
  if (king == Square::None) {
    return 0;
  }
  const int file = types::file_of(king);
  const int rank = types::rank_of(king);
  const int step = color == Color::White ? 1 : -1;
  int shield = 0;
  for (int df = -1; df <= 1; ++df) {
    const int f = file + df;
    if (f < 0 || f >= 8) {
      continue;
    }
    for (int distance = 1; distance <= 2; ++distance) {
      const int r = rank + step * distance;
      if (r >= 0 && r < 8) {
        const Square square = types::make_square(f, r);
        if (position.piece_on(square) == types::make_piece(color, PieceType::Pawn)) {
          ++shield;
        }
      }
    }
  }
  return shield;
}

int center_control(const position::Position& position, Color color) noexcept {
  int total = 0;
  const Bitboard occupied = position.occupancy();
  Bitboard pieces = position.occupancy(color);
  while (pieces != 0) {
    const Square square = bitboard::pop_lsb(pieces);
    const Piece piece = position.piece_on(square);
    const PieceType type = types::type_of(piece);
    total += bitboard::popcount(
        attack::attacks_from(type, color, square, occupied) & kCenter);
  }
  return total;
}

int attacked_pieces(const position::Position& position, Color color) noexcept {
  const Color enemy = types::opposite(color);
  int count = 0;
  Bitboard pieces = position.occupancy(color);
  while (pieces != 0) {
    const Square square = bitboard::pop_lsb(pieces);
    if (types::type_of(position.piece_on(square)) == PieceType::King) {
      continue;
    }
    if (attack::is_attacked(position, square, enemy)) {
      ++count;
    }
  }
  return count;
}

int advanced_pieces(const position::Position& position, Color color) noexcept {
  int count = 0;
  Bitboard pieces = position.occupancy(color);
  while (pieces != 0) {
    const Square square = bitboard::pop_lsb(pieces);
    const PieceType type = types::type_of(position.piece_on(square));
    if (type != PieceType::Knight && type != PieceType::Bishop &&
        type != PieceType::Rook && type != PieceType::Queen) {
      continue;
    }
    const int rank = types::rank_of(square);
    const int relative = color == Color::White ? rank : 7 - rank;
    if (relative >= 4) {
      ++count;
    }
  }
  return count;
}

int castling_count(const position::Position& position, Color color) noexcept {
  int count = 0;
  if (color == Color::White) {
    if (types::has_castling(position.castling_rights(),
                            types::CastlingRight::WhiteKingSide)) {
      ++count;
    }
    if (types::has_castling(position.castling_rights(),
                            types::CastlingRight::WhiteQueenSide)) {
      ++count;
    }
  } else {
    if (types::has_castling(position.castling_rights(),
                            types::CastlingRight::BlackKingSide)) {
      ++count;
    }
    if (types::has_castling(position.castling_rights(),
                            types::CastlingRight::BlackQueenSide)) {
      ++count;
    }
  }
  return count;
}

struct PawnStats {
  int doubled = 0;
  int isolated = 0;
  int passed = 0;
};

PawnStats pawn_stats(const position::Position& position, Color color) noexcept {
  PawnStats stats;
  const Bitboard pawns = position.pieces(color, PieceType::Pawn);
  const Bitboard enemy_pawns = position.pieces(types::opposite(color), PieceType::Pawn);
  bool files_seen[8] = {};
  Bitboard remaining = pawns;
  while (remaining != 0) {
    const Square square = bitboard::pop_lsb(remaining);
    files_seen[types::file_of(square)] = true;
  }
  int unique_files = 0;
  for (const bool seen : files_seen) {
    unique_files += seen ? 1 : 0;
  }
  stats.doubled = bitboard::popcount(pawns) - unique_files;

  remaining = pawns;
  while (remaining != 0) {
    const Square square = bitboard::pop_lsb(remaining);
    const int file = types::file_of(square);
    bool has_adjacent = false;
    if (file > 0 && (pawns & bitboard::file_bb(file - 1)) != 0) {
      has_adjacent = true;
    }
    if (file < 7 && (pawns & bitboard::file_bb(file + 1)) != 0) {
      has_adjacent = true;
    }
    if (!has_adjacent) {
      ++stats.isolated;
    }
    const int rank = types::rank_of(square);
    Bitboard files = bitboard::file_bb(file);
    if (file > 0) {
      files |= bitboard::file_bb(file - 1);
    }
    if (file < 7) {
      files |= bitboard::file_bb(file + 1);
    }
    Bitboard blockers = enemy_pawns & files;
    bool blocked = false;
    while (blockers != 0) {
      const Square enemy_square = bitboard::pop_lsb(blockers);
      const int enemy_rank = types::rank_of(enemy_square);
      if (color == Color::White ? enemy_rank > rank : enemy_rank < rank) {
        blocked = true;
        break;
      }
    }
    if (!blocked) {
      ++stats.passed;
    }
  }
  return stats;
}

}  // namespace

Features extract_features(const position::Position& position) {
  Features values{};
  const Color own = position.side_to_move();
  const Color enemy = types::opposite(own);
  const PieceType own_pawn = PieceType::Pawn;

  std::vector<move::Move> legal;
  legal.reserve(64);
  movegen::generate_legal(position, legal);
  int checks = 0;
  int captures = 0;
  int promotions = 0;
  for (const move::Move& move : legal) {
    if (move.is_capture()) {
      ++captures;
    }
    if (move.is_promotion()) {
      ++promotions;
    }
    position::Position next = position;
    next.apply_move_no_key(move);
    if (attack::is_in_check(next, next.side_to_move())) {
      ++checks;
    }
  }

  position::Position flipped = position;
  flipped.set_side_to_move(enemy);
  const std::size_t enemy_legal = movegen::count_legal(flipped);

  int phase = 0;
  for (const auto& [type, weight] :
       {std::pair{PieceType::Knight, 1}, std::pair{PieceType::Bishop, 1},
        std::pair{PieceType::Rook, 2}, std::pair{PieceType::Queen, 4}}) {
    phase += weight *
             (bitboard::popcount(position.pieces(Color::White, type)) +
              bitboard::popcount(position.pieces(Color::Black, type)));
  }
  phase = std::min(phase, 24);

  const PawnStats own_pawns = pawn_stats(position, own);
  const PawnStats enemy_pawns = pawn_stats(position, enemy);
  const auto soft_cap = [](int value, int cap) {
    return value > cap ? cap : value;
  };

  values[0] = static_cast<float>(material(position, own) - material(position, enemy)) / 10.0F;
  values[1] = static_cast<float>(phase) / 24.0F;
  values[2] = static_cast<float>(bitboard::popcount(position.occupancy())) / 32.0F;
  values[3] = static_cast<float>(bitboard::popcount(position.pieces(own, own_pawn))) / 8.0F;
  values[4] = static_cast<float>(bitboard::popcount(position.pieces(enemy, own_pawn))) / 8.0F;
  values[5] = static_cast<float>(own_pawns.doubled) / 4.0F;
  values[6] = static_cast<float>(enemy_pawns.doubled) / 4.0F;
  values[7] = static_cast<float>(own_pawns.isolated) / 4.0F;
  values[8] = static_cast<float>(enemy_pawns.isolated) / 4.0F;
  values[9] = static_cast<float>(own_pawns.passed) / 4.0F;
  values[10] = static_cast<float>(enemy_pawns.passed) / 4.0F;
  values[11] = attack::is_in_check(position, own) ? 1.0F : 0.0F;
  values[12] = static_cast<float>(soft_cap(static_cast<int>(legal.size()), 60)) / 40.0F;
  values[13] = static_cast<float>(soft_cap(static_cast<int>(enemy_legal), 60)) / 40.0F;
  values[14] = static_cast<float>(soft_cap(checks, 10)) / 5.0F;
  values[15] = static_cast<float>(soft_cap(captures, 20)) / 10.0F;
  values[16] = promotions != 0 ? 1.0F : 0.0F;
  values[17] = static_cast<float>(king_attackers(position, own)) / 5.0F;
  values[18] = static_cast<float>(king_attackers(position, enemy)) / 5.0F;
  values[19] = static_cast<float>(pawn_shield(position, own)) / 3.0F;
  values[20] = static_cast<float>(pawn_shield(position, enemy)) / 3.0F;
  values[21] = static_cast<float>(soft_cap(center_control(position, own), 30)) / 15.0F;
  values[22] = static_cast<float>(soft_cap(center_control(position, enemy), 30)) / 15.0F;
  values[23] = static_cast<float>(attacked_pieces(position, own)) / 6.0F;
  values[24] = static_cast<float>(attacked_pieces(position, enemy)) / 6.0F;
  values[25] = static_cast<float>(advanced_pieces(position, own)) / 6.0F;
  values[26] = static_cast<float>(advanced_pieces(position, enemy)) / 6.0F;
  values[27] = static_cast<float>(castling_count(position, own)) / 2.0F;
  values[28] = static_cast<float>(castling_count(position, enemy)) / 2.0F;
  values[29] = static_cast<float>(std::min<std::uint32_t>(position.halfmove_clock(), 100)) / 100.0F;
  return values;
}

bool Model::load(std::string_view path) {
  std::ifstream input{std::string(path)};
  if (!input) {
    return false;
  }
  std::string magic;
  std::size_t feature_count = 0;
  std::size_t layer_count = 0;
  if (!(input >> magic >> feature_count >> layer_count >> target_cap_ >> threshold_) ||
      magic != "SPRP1" || feature_count != kFeatureCount) {
    return false;
  }
  mean_.resize(feature_count);
  scale_.resize(feature_count);
  for (std::size_t i = 0; i < feature_count; ++i) {
    if (!(input >> mean_[i])) {
      return false;
    }
  }
  for (std::size_t i = 0; i < feature_count; ++i) {
    if (!(input >> scale_[i])) {
      return false;
    }
  }
  layers_.clear();
  layers_.reserve(layer_count);
  for (std::size_t layer_index = 0; layer_index < layer_count; ++layer_index) {
    Layer layer;
    if (!(input >> layer.output_size >> layer.input_size)) {
      return false;
    }
    layer.bias.resize(layer.output_size);
    layer.weights.resize(layer.output_size * layer.input_size);
    for (float& value : layer.bias) {
      if (!(input >> value)) {
        return false;
      }
    }
    for (float& value : layer.weights) {
      if (!(input >> value)) {
        return false;
      }
    }
    layers_.push_back(std::move(layer));
  }
  loaded_ = true;
  return true;
}

float Model::predict(const Features& features) const noexcept {
  if (!loaded_ || layers_.empty()) {
    return 0.0F;
  }
  std::vector<float> current(features.begin(), features.end());
  for (std::size_t i = 0; i < current.size(); ++i) {
    current[i] = (current[i] - mean_[i]) / scale_[i];
  }
  for (std::size_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
    const Layer& layer = layers_[layer_index];
    std::vector<float> next(layer.output_size, 0.0F);
    for (std::size_t out = 0; out < layer.output_size; ++out) {
      float sum = layer.bias[out];
      const float* row = layer.weights.data() + out * layer.input_size;
      for (std::size_t in = 0; in < layer.input_size; ++in) {
        sum += row[in] * current[in];
      }
      if (layer_index + 1 < layers_.size() && sum < 0.0F) {
        sum = 0.0F;
      }
      next[out] = sum;
    }
    current = std::move(next);
  }
  const float logit = current.front();
  return 1.0F / (1.0F + std::exp(-logit));
}

double Model::predict_cp(const Features& features) const noexcept {
  const double value = std::clamp(static_cast<double>(predict(features)), 0.0, 1.0);
  return std::expm1(value * std::log1p(target_cap_));
}

}  // namespace trioxide::prophet
