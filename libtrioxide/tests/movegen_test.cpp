#include <iostream>
#include <optional>
#include <string_view>

#include "trioxide/fen.hpp"
#include "trioxide/move.hpp"
#include "trioxide/movegen.hpp"
#include "trioxide/position.hpp"

namespace {

int failures = 0;

void check(bool cond, std::string_view what) {
  if (!cond) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

std::optional<trioxide::position::Position> parse(std::string_view fen) {
  return trioxide::fen::parse_fen(fen);
}

bool has_move(const std::vector<trioxide::move::Move>& moves,
              trioxide::move::Move wanted) {
  for (const auto& move : moves) {
    if (move == wanted) {
      return true;
    }
  }
  return false;
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::move;
  using namespace trioxide::movegen;
  using namespace trioxide::position;

  const auto start = parse(trioxide::fen::kStartFen);
  check(start.has_value(), "parse start");
  if (start.has_value()) {
    const auto moves = generate_legal(*start);
    check(moves.size() == 20, "start legal move count");
    check(has_move(moves, Move(Square::E2, Square::E4, PieceType::None,
                               MoveFlags::DoublePush)),
          "start has e2e4 double push");
    check(has_move(moves, Move(Square::G1, Square::F3)), "start has Nf3");
  }

  const auto castle = parse("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
  check(castle.has_value(), "parse castle position");
  if (castle.has_value()) {
    const auto moves = generate_legal(*castle);
    const Move king_side(Square::E1, Square::G1, PieceType::None,
                         MoveFlags::Castle);
    check(has_move(moves, king_side), "white can castle kingside");
    Position after = *castle;
    after.apply_move(king_side);
    check(after.piece_on(Square::G1) == Piece::WhiteKing, "king on G1 after castle");
    check(after.piece_on(Square::F1) == Piece::WhiteRook, "rook on F1 after castle");
    check(after.piece_on(Square::E1) == Piece::None, "E1 empty after castle");
    check(after.piece_on(Square::H1) == Piece::None, "H1 empty after castle");
    check(after.castling_rights() == CastlingRight::None, "castling rights cleared");
  }

  const auto blocked_castle = parse("4k3/8/8/8/8/8/5r2/4K2R w K - 0 1");
  check(blocked_castle.has_value(), "parse blocked castle position");
  if (blocked_castle.has_value()) {
    const auto moves = generate_legal(*blocked_castle);
    bool found_castle = false;
    for (const auto& move : moves) {
      found_castle = found_castle || move.is_castle();
    }
    check(!found_castle, "cannot castle through attacked square");
  }

  const auto no_rights = parse("4k3/8/8/8/8/8/8/4K2R w - - 0 1");
  check(no_rights.has_value(), "parse no castling rights position");
  if (no_rights.has_value()) {
    const auto moves = generate_legal(*no_rights);
    bool found_castle = false;
    for (const auto& move : moves) {
      found_castle = found_castle || move.is_castle();
    }
    check(!found_castle, "no castle without rights");
  }

  const auto ep_position =
      parse("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3");
  check(ep_position.has_value(), "parse en passant position");
  if (ep_position.has_value()) {
    const auto moves = generate_legal(*ep_position);
    const Move ep(Square::D4, Square::E3, PieceType::None,
                  MoveFlags::Capture | MoveFlags::EnPassant);
    check(has_move(moves, ep), "black en passant move generated");
    Position after = *ep_position;
    after.apply_move(ep);
    check(after.piece_on(Square::E3) == Piece::BlackPawn, "ep pawn lands on E3");
    check(after.piece_on(Square::E4) == Piece::None, "ep captured pawn removed");
    check(after.piece_on(Square::D4) == Piece::None, "ep origin emptied");
    check(after.ep_square() == Square::None, "ep square cleared");
  }

  const auto promotion = parse("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  check(promotion.has_value(), "parse promotion position");
  if (promotion.has_value()) {
    const auto moves = generate_legal(*promotion);
    int promotions = 0;
    int capture_promotions = 0;
    for (const auto& move : moves) {
      if (move.is_promotion()) {
        ++promotions;
        if (move.to() == Square::B8 && move.is_capture()) {
          ++capture_promotions;
        }
      }
    }
    check(promotions == 8, "eight promotion moves generated");
    check(capture_promotions == 4, "four capture promotions generated");
    check(has_move(moves, Move(Square::A7, Square::A8, PieceType::Knight)),
          "underpromotion to knight generated");
  }

  const auto rook_move = parse("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
  check(rook_move.has_value(), "parse rook rights position");
  if (rook_move.has_value()) {
    Position after = *rook_move;
    after.apply_move(Move(Square::A1, Square::A2));
    check(has_castling(after.castling_rights(), CastlingRight::WhiteKingSide),
          "rook move keeps kingside right");
    check(!has_castling(after.castling_rights(), CastlingRight::WhiteQueenSide),
          "rook move clears queenside right");
    check(after.side_to_move() == Color::Black, "side flips after move");
    check(after.fullmove_number() == 1, "fullmove unchanged after white move");
    check(after.halfmove_clock() == 1, "halfmove increments after quiet move");
    after.apply_move(Move(Square::E8, Square::D8));
    check(after.fullmove_number() == 2, "fullmove increments after black move");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "movegen_test passed\n";
  return 0;
}
