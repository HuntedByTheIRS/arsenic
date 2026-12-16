#include <iostream>
#include <string_view>

#include "trioxide/bitboard.hpp"
#include "trioxide/fen.hpp"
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
  using namespace trioxide::fen;
  using namespace trioxide::zobrist;

  const auto start = parse_fen(kStartFen);
  check(start.has_value(), "parse start");
  if (!start.has_value()) {
    return 1;
  }

  const Key start_key = compute_key(*start);
  check(start_key != 0, "start key nonzero");
  check(compute_key(*start) == start_key, "start key deterministic");

  Position copy = *start;
  copy.put_piece(Square::E2, Piece::WhitePawn);
  check(compute_key(copy) == start_key, "put_piece does not change key");

  Position moved = *start;
  moved.clear_square(Square::E2);
  moved.put_piece(Square::E4, Piece::WhitePawn);
  const Key moved_key = compute_key(moved);
  check(moved_key != start_key, "pawn move changes key");
  check(moved_key == (start_key ^ piece_key(Piece::WhitePawn, Square::E2) ^
                      piece_key(Piece::WhitePawn, Square::E4)),
        "piece key xor matches incremental change");

  Position flipped = *start;
  flipped.set_side_to_move(Color::Black);
  check(compute_key(flipped) == (start_key ^ side_key()), "side key toggles");

  Position no_castling = *start;
  no_castling.set_castling_rights(CastlingRight::None);
  check(compute_key(no_castling) ==
            (start_key ^ castling_key(CastlingRight::WhiteKingSide |
                                      CastlingRight::WhiteQueenSide |
                                      CastlingRight::BlackKingSide |
                                      CastlingRight::BlackQueenSide)),
        "castling key changes");

  Position with_ep = *start;
  with_ep.set_ep_square(Square::E3);
  check(compute_key(with_ep) == (start_key ^ ep_key(Square::E3)), "ep key changes");

  Position clocks = *start;
  clocks.set_halfmove_clock(42);
  clocks.set_fullmove_number(99);
  check(compute_key(clocks) == start_key, "clocks do not affect key");

  check(castling_key(CastlingRight::None) == 0, "castling key none zero");
  check(ep_key(Square::None) == 0, "ep key none zero");
  check(piece_key(Piece::None, Square::E4) == 0, "piece key none zero");
  check(piece_key(Piece::WhitePawn, Square::E4) != piece_key(Piece::BlackPawn, Square::E4),
        "piece key color differs");
  check(piece_key(Piece::WhitePawn, Square::E4) != piece_key(Piece::WhitePawn, Square::D4),
        "piece key square differs");
  check(side_key() != 0, "side key nonzero");

  Position empty;
  check(compute_key(empty) == 0, "empty position key zero");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "zobrist_test passed\n";
  return 0;
}
