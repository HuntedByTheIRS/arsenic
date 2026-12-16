#include <iostream>
#include <string_view>

#include "trioxide/position.hpp"
#include "trioxide/zobrist.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::position;
  using namespace trioxide::bitboard;
  using namespace trioxide::zobrist;

  static_assert(make_piece(Color::White, PieceType::King) == Piece::WhiteKing);
  static_assert(make_piece(Color::Black, PieceType::Pawn) == Piece::BlackPawn);
  static_assert(make_piece(Color::White, PieceType::None) == Piece::None);
  static_assert(type_of(Piece::WhiteKnight) == PieceType::Knight);
  static_assert(type_of(Piece::BlackQueen) == PieceType::Queen);
  static_assert(type_of(Piece::None) == PieceType::None);
  static_assert(color_of(Piece::WhiteRook) == Color::White);
  static_assert(color_of(Piece::BlackRook) == Color::Black);

  const CastlingRight both = CastlingRight::WhiteKingSide | CastlingRight::WhiteQueenSide;
  check(has_castling(both, CastlingRight::WhiteKingSide), "has_castling K");
  check(has_castling(both, CastlingRight::WhiteQueenSide), "has_castling Q");
  check(!has_castling(both, CastlingRight::BlackKingSide), "has_castling no k");

  Position pos;
  check(pos.side_to_move() == Color::White, "default side");
  check(pos.castling_rights() == CastlingRight::None, "default castling");
  check(pos.ep_square() == Square::None, "default ep");
  check(pos.halfmove_clock() == 0, "default halfmove");
  check(pos.fullmove_number() == 1, "default fullmove");
  check(pos.occupancy() == 0, "default occupancy");
  check(pos.piece_on(Square::A1) == Piece::None, "default A1 empty");
  check(pos.is_empty(Square::A1), "default A1 is_empty");
  check(pos.king_square(Color::White) == Square::None, "default white king");
  check(pos.pieces(Color::White, PieceType::None) == 0, "pieces none type");
  check(pos.key() == 0, "default key");
  check(pos.key() == compute_key(pos), "default key matches recompute");

  pos.put_piece(Square::E4, Piece::WhitePawn);
  check(pos.pieces(Color::White, PieceType::Pawn) == square_bb(Square::E4), "put white pawn");
  check(pos.occupancy(Color::White) == square_bb(Square::E4), "white occupancy");
  check(pos.occupancy() == square_bb(Square::E4), "total occupancy");
  check(pos.piece_on(Square::E4) == Piece::WhitePawn, "piece_on E4");
  check(!pos.is_empty(Square::E4), "E4 not empty");
  check(pos.key() == piece_key(Piece::WhitePawn, Square::E4), "put white pawn key");
  check(pos.key() == compute_key(pos), "put white pawn key matches recompute");

  pos.put_piece(Square::E4, Piece::BlackKnight);
  check(pos.pieces(Color::White, PieceType::Pawn) == 0, "replaced clears white pawn");
  check(pos.pieces(Color::Black, PieceType::Knight) == square_bb(Square::E4), "replaced sets black knight");
  check(pos.occupancy(Color::White) == 0, "replaced white occupancy");
  check(pos.occupancy(Color::Black) == square_bb(Square::E4), "replaced black occupancy");
  check(pos.piece_on(Square::E4) == Piece::BlackKnight, "replaced piece_on");
  check(pos.key() == piece_key(Piece::BlackKnight, Square::E4), "replaced piece key");
  check(pos.key() == compute_key(pos), "replaced piece key matches recompute");

  pos.put_piece(Square::None, Piece::WhitePawn);
  check(pos.occupancy() == square_bb(Square::E4), "put_piece None square ignored");
  pos.put_piece(Square::E4, Piece::None);
  check(pos.occupancy() == 0, "put_piece None clears");
  check(pos.piece_on(Square::E4) == Piece::None, "piece_on cleared");
  check(pos.key() == 0, "cleared piece key");
  check(pos.key() == compute_key(pos), "cleared piece key matches recompute");

  pos.put_piece(Square::D1, Piece::WhiteKing);
  pos.put_piece(Square::D8, Piece::BlackKing);
  check(pos.king_square(Color::White) == Square::D1, "white king square");
  check(pos.king_square(Color::Black) == Square::D8, "black king square");
  check(pos.key() == (piece_key(Piece::WhiteKing, Square::D1) ^
                      piece_key(Piece::BlackKing, Square::D8)),
        "two kings key");
  check(pos.key() == compute_key(pos), "two kings key matches recompute");

  pos.clear_square(Square::D1);
  check(pos.piece_on(Square::D1) == Piece::None, "clear_square D1");
  check(pos.king_square(Color::White) == Square::None, "king removed");
  pos.clear_square(Square::None);
  pos.clear_square(Square::E4);
  check(pos.piece_on(Square::D8) == Piece::BlackKing, "unrelated piece kept");
  check(pos.key() == piece_key(Piece::BlackKing, Square::D8), "cleared king key");
  check(pos.key() == compute_key(pos), "cleared king key matches recompute");

  const Key before_setters = pos.key();
  pos.set_side_to_move(Color::Black);
  pos.set_castling_rights(both);
  pos.set_ep_square(Square::E3);
  const Key before_clocks = pos.key();
  pos.set_halfmove_clock(12);
  pos.set_fullmove_number(34);
  check(pos.side_to_move() == Color::Black, "set side");
  check(pos.castling_rights() == both, "set castling");
  check(pos.ep_square() == Square::E3, "set ep");
  check(pos.halfmove_clock() == 12, "set halfmove");
  check(pos.fullmove_number() == 34, "set fullmove");
  check(pos.key() == (before_setters ^ side_key() ^ castling_key(both) ^
                      ep_key(Square::E3)),
        "setters update key incrementally");
  check(pos.key() == before_clocks, "clocks keep key");
  check(pos.key() == compute_key(pos), "setters key matches recompute");
  pos.refresh_key();
  check(pos.key() == before_clocks, "refresh_key reproduces key");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "position_test passed\n";
  return 0;
}
