#include <iostream>
#include <optional>
#include <string>
#include <string_view>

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

void check_invalid(std::string_view fen, std::string_view what) {
  check(!trioxide::fen::parse_fen(fen).has_value(), what);
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::position;
  using namespace trioxide::bitboard;
  using namespace trioxide::fen;
  using namespace trioxide::zobrist;

  const auto start = parse_fen(kStartFen);
  check(start.has_value(), "parse start FEN");
  if (start.has_value()) {
    check(start->side_to_move() == Color::White, "start side");
    check(start->castling_rights() ==
              (CastlingRight::WhiteKingSide | CastlingRight::WhiteQueenSide |
               CastlingRight::BlackKingSide | CastlingRight::BlackQueenSide),
          "start castling");
    check(start->ep_square() == Square::None, "start ep");
    check(start->halfmove_clock() == 0, "start halfmove");
    check(start->fullmove_number() == 1, "start fullmove");
    check(start->piece_on(Square::E1) == Piece::WhiteKing, "start white king");
    check(start->piece_on(Square::E8) == Piece::BlackKing, "start black king");
    check(start->piece_on(Square::A1) == Piece::WhiteRook, "start white rook");
    check(start->piece_on(Square::D8) == Piece::BlackQueen, "start black queen");
    check(start->piece_on(Square::E4) == Piece::None, "start E4 empty");
    check(start->king_square(Color::White) == Square::E1, "start king square");
    check(popcount(start->occupancy()) == 32, "start piece count");
    check(popcount(start->occupancy(Color::White)) == 16, "start white count");
    check(popcount(start->occupancy(Color::Black)) == 16, "start black count");
    check(start->key() == compute_key(*start), "start FEN key matches compute_key");
    check(to_fen(*start) == kStartFen, "start FEN round trip");
  }

  const std::string_view kiwipete =
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
  const auto kp = parse_fen(kiwipete);
  check(kp.has_value(), "parse Kiwipete");
  if (kp.has_value()) {
    check(kp->piece_on(Square::F3) == Piece::WhiteQueen, "Kiwipete white queen");
    check(kp->piece_on(Square::F6) == Piece::BlackKnight, "Kiwipete black knight");
    check(kp->piece_on(Square::E4) == Piece::WhitePawn, "Kiwipete white pawn");
    check(kp->key() == compute_key(*kp), "Kiwipete FEN key matches compute_key");
    check(to_fen(*kp) == kiwipete, "Kiwipete FEN round trip");
  }

  const std::string_view ep_fen =
      "rnbqkbnr/pppp1ppp/8/4p3/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 2";
  const auto ep_pos = parse_fen(ep_fen);
  check(ep_pos.has_value(), "parse en passant FEN");
  if (ep_pos.has_value()) {
    check(ep_pos->side_to_move() == Color::Black, "ep side");
    check(ep_pos->ep_square() == Square::D3, "ep square");
    check(ep_pos->fullmove_number() == 2, "ep fullmove");
    check(ep_pos->key() == compute_key(*ep_pos), "ep FEN key matches compute_key");
    check(to_fen(*ep_pos) == ep_fen, "ep FEN round trip");
  }

  const std::string_view castle_fen = "4k3/8/8/8/8/8/8/4K2R w K - 0 1";
  const auto castle_pos = parse_fen(castle_fen);
  check(castle_pos.has_value(), "parse partial castling FEN");
  if (castle_pos.has_value()) {
    check(has_castling(castle_pos->castling_rights(), CastlingRight::WhiteKingSide),
          "partial castling has K");
    check(!has_castling(castle_pos->castling_rights(), CastlingRight::WhiteQueenSide),
          "partial castling no Q");
    check(!has_castling(castle_pos->castling_rights(), CastlingRight::BlackKingSide),
          "partial castling no k");
    check(castle_pos->key() == compute_key(*castle_pos),
          "partial castling FEN key matches compute_key");
    check(to_fen(*castle_pos) == castle_fen, "partial castling round trip");
  }

  const auto short_fen = parse_fen("4k3/8/8/8/8/8/8/4K2R w K -");
  check(short_fen.has_value(), "parse 4-field FEN");
  if (short_fen.has_value()) {
    check(short_fen->halfmove_clock() == 0, "short FEN halfmove default");
    check(short_fen->fullmove_number() == 1, "short FEN fullmove default");
    check(short_fen->key() == compute_key(*short_fen),
          "short FEN key matches compute_key");
    check(to_fen(*short_fen) == "4k3/8/8/8/8/8/8/4K2R w K - 0 1", "short FEN writes six fields");
  }

  check_invalid("", "empty FEN");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w K", "too few fields");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w K - 0 1 extra", "too many fields");
  check_invalid("8/8/8/8/8/8/4K2k w - - 0 1", "seven ranks");
  check_invalid("4k3/8/8/8/8/8/8/8/4K2R w - - 0 1", "nine ranks");
  check_invalid("4k3/8/8/8/8/8/8/4K2x w - - 0 1", "bad piece letter");
  check_invalid("4k3/9/8/8/8/8/8/4K2R w - - 0 1", "bad empty count");
  check_invalid("4k3/55/8/8/8/8/8/4K2R w - - 0 1", "rank overflow");
  check_invalid("4k3/8/8/8/8/8/8/4K2R x - - 0 1", "bad side");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w KK - 0 1", "duplicate castling");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w W - 0 1", "bad castling letter");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w - e9 0 1", "bad ep rank");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w - e3 0 1", "ep rank wrong for side");
  check_invalid("8/8/8/8/8/8/8/4K3 w - - 0 1", "missing black king");
  check_invalid("4k3/8/8/8/8/8/8/8 w - - 0 1", "missing white king");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w - - -1 1", "negative halfmove");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w - - 0 0", "zero fullmove");
  check_invalid("4k3/8/8/8/8/8/8/4K2R w - - 0 x", "bad fullmove");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "fen_test passed\n";
  return 0;
}
