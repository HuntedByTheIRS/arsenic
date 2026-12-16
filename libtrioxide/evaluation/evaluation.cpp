#include "trioxide/evaluation.hpp"

#include "trioxide/bitboard.hpp"
#include "trioxide/types.hpp"

namespace trioxide::evaluation {

namespace {

using types::Color;
using types::PieceType;
using types::Score;
using types::Square;

constexpr PieceSquareTable kPawnView = {
    0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,
    10,  10,  20,  30,  30,  20,  10,  10,
    5,   5,   10,  25,  25,  10,  5,   5,
    0,   0,   0,   20,  20,  0,   0,   0,
    5,   -5,  -10, 0,   0,   -10, -5,  5,
    5,   10,  10,  -20, -20, 10,  10,  5,
    0,   0,   0,   0,   0,   0,   0,   0,
};

constexpr PieceSquareTable kKnightView = {
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0,   0,   0,   0,   -20, -40,
    -30, 0,   10,  15,  15,  10,  0,   -30,
    -30, 5,   15,  20,  20,  15,  5,   -30,
    -30, 0,   15,  20,  20,  15,  0,   -30,
    -30, 5,   10,  15,  15,  10,  5,   -30,
    -40, -20, 0,   5,   5,   0,   -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
};

constexpr PieceSquareTable kBishopView = {
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0,   0,   0,   0,   0,   0,   -10,
    -10, 0,   5,   10,  10,  5,   0,   -10,
    -10, 5,   5,   10,  10,  5,   5,   -10,
    -10, 0,   10,  10,  10,  10,  0,   -10,
    -10, 10,  10,  10,  10,  10,  10,  -10,
    -10, 5,   0,   0,   0,   0,   5,   -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
};

constexpr PieceSquareTable kRookView = {
    0,  0,  0,  0,  0,  0,  0,  0,
    5,  10, 10, 10, 10, 10, 10, 5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    -5, 0,  0,  0,  0,  0,  0,  -5,
    0,  0,  0,  5,  5,  0,  0,  0,
};

constexpr PieceSquareTable kQueenView = {
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0,   0,   0,  0,  0,   0,   -10,
    -10, 0,   5,   5,  5,  5,   0,   -10,
    -5,  0,   5,   5,  5,  5,   0,   -5,
    0,   0,   5,   5,  5,  5,   0,   -5,
    -10, 5,   5,   5,  5,  5,   0,   -10,
    -10, 0,   5,   0,  0,  0,   0,   -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
};

constexpr PieceSquareTable kKingView = {
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20,  20,  0,   0,   0,   0,   20,  20,
    20,  30,  10,  0,   0,   10,  30,  20,
};

Parameters make_default_parameters() noexcept {
  Parameters parameters;
  parameters.piece_values = {100, 320, 330, 500, 900, 0};
  const int pawn = static_cast<int>(PieceType::Pawn);
  const int knight = static_cast<int>(PieceType::Knight);
  const int bishop = static_cast<int>(PieceType::Bishop);
  const int rook = static_cast<int>(PieceType::Rook);
  const int queen = static_cast<int>(PieceType::Queen);
  const int king = static_cast<int>(PieceType::King);
  parameters.piece_square[pawn] = make_table_from_view(kPawnView);
  parameters.piece_square[knight] = make_table_from_view(kKnightView);
  parameters.piece_square[bishop] = make_table_from_view(kBishopView);
  parameters.piece_square[rook] = make_table_from_view(kRookView);
  parameters.piece_square[queen] = make_table_from_view(kQueenView);
  parameters.piece_square[king] = make_table_from_view(kKingView);
  return parameters;
}

Score score_for_color(const position::Position& position, Color color,
                      const Parameters& parameters) noexcept {
  Score total = 0;
  const bool is_white = color == Color::White;
  for (int index = 0; index < 6; ++index) {
    const auto type = static_cast<PieceType>(index);
    types::Bitboard pieces = position.pieces(color, type);
    total += parameters.piece_values[index] *
             static_cast<Score>(bitboard::popcount(pieces));
    while (pieces != 0) {
      const Square square = bitboard::pop_lsb(pieces);
      const int table_index =
          is_white ? static_cast<int>(square)
                   : (static_cast<int>(square) ^ 56);
      total += parameters.piece_square[index][table_index];
    }
  }
  return total;
}

}  // namespace

const Parameters& default_parameters() noexcept {
  static const Parameters kDefaultParameters = make_default_parameters();
  return kDefaultParameters;
}

types::Score evaluate(const position::Position& position,
                      const Parameters& parameters) noexcept {
  const Score white =
      score_for_color(position, Color::White, parameters);
  const Score black =
      score_for_color(position, Color::Black, parameters);
  const Score difference = white - black;
  return position.side_to_move() == Color::White ? difference : -difference;
}

types::Score evaluate(const position::Position& position) noexcept {
  return evaluate(position, default_parameters());
}

}  // namespace trioxide::evaluation
