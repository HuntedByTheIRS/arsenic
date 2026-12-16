#include "trioxide/zobrist.hpp"

#include "trioxide/bitboard.hpp"

namespace trioxide::zobrist {

using types::CastlingRight;
using types::Color;
using types::Piece;
using types::PieceType;
using types::Square;
using types::make_piece;
using bitboard::pop_lsb;

Key compute_key(const position::Position& position) noexcept {
  Key key = 0;
  for (const Color color : {Color::White, Color::Black}) {
    for (const PieceType type : {PieceType::Pawn, PieceType::Knight, PieceType::Bishop,
                                 PieceType::Rook, PieceType::Queen, PieceType::King}) {
      types::Bitboard pieces = position.pieces(color, type);
      const Piece piece = make_piece(color, type);
      while (pieces != 0) {
        const Square square = pop_lsb(pieces);
        key ^= piece_key(piece, square);
      }
    }
  }
  key ^= castling_key(position.castling_rights());
  if (position.ep_square() != Square::None) {
    key ^= ep_key(position.ep_square());
  }
  if (position.side_to_move() == Color::Black) {
    key ^= side_key();
  }
  return key;
}

}  // namespace trioxide::zobrist
