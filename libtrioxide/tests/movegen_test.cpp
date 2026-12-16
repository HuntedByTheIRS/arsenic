#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "trioxide/attack.hpp"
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
    for (const PieceType type :
         {PieceType::Queen, PieceType::Rook, PieceType::Bishop,
          PieceType::Knight}) {
      check(has_move(moves, Move(Square::A7, Square::A8, type,
                                 MoveFlags::None)),
            "white quiet promotion to every piece");
      check(has_move(moves, Move(Square::A7, Square::B8, type,
                                 MoveFlags::Capture)),
            "white capture promotion to every piece");
    }
  }

  const auto black_promotion =
      parse("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1");
  check(black_promotion.has_value(), "parse black promotion position");
  if (black_promotion.has_value()) {
    const auto moves = generate_legal(*black_promotion);
    int promotions = 0;
    for (const auto& move : moves) {
      if (move.is_promotion()) {
        ++promotions;
      }
    }
    check(promotions == 8, "eight black promotion moves generated");
    for (const PieceType type :
         {PieceType::Queen, PieceType::Rook, PieceType::Bishop,
          PieceType::Knight}) {
      check(has_move(moves, Move(Square::A2, Square::A1, type,
                                 MoveFlags::None)),
            "black quiet promotion to every piece");
      check(has_move(moves, Move(Square::A2, Square::B1, type,
                                 MoveFlags::Capture)),
            "black capture promotion to every piece");
    }
  }

  const auto ep_pin =
      parse("4k3/8/8/K2pP2r/8/8/8/8 w - d6 0 1");
  check(ep_pin.has_value(), "parse pinned en passant position");
  if (ep_pin.has_value()) {
    const Move ep(Square::E5, Square::D6, PieceType::None,
                  MoveFlags::Capture | MoveFlags::EnPassant);
    std::vector<Move> pseudo;
    generate_pseudo_legal(*ep_pin, pseudo);
    check(has_move(pseudo, ep), "pseudo generates pinned en passant");
    const auto legal = generate_legal(*ep_pin);
    check(!has_move(legal, ep), "pinned en passant is illegal");
    check(has_move(legal, Move(Square::E5, Square::E6)),
          "pinned pawn can still push");
  }

  const auto ep_free =
      parse("4k3/8/8/K2pP3/8/8/8/8 w - d6 0 1");
  check(ep_free.has_value(), "parse free en passant position");
  if (ep_free.has_value()) {
    const auto legal = generate_legal(*ep_free);
    const Move ep(Square::E5, Square::D6, PieceType::None,
                  MoveFlags::Capture | MoveFlags::EnPassant);
    check(has_move(legal, ep), "unpinned en passant is legal");
  }

  const auto ep_diagonal_pin =
      parse("k6b/8/8/3pP3/8/8/8/K7 w - d6 0 1");
  check(ep_diagonal_pin.has_value(), "parse diagonal en passant pin position");
  if (ep_diagonal_pin.has_value()) {
    const Move ep(Square::E5, Square::D6, PieceType::None,
                  MoveFlags::Capture | MoveFlags::EnPassant);
    std::vector<Move> pseudo;
    generate_pseudo_legal(*ep_diagonal_pin, pseudo);
    check(has_move(pseudo, ep), "pseudo generates diagonal pinned en passant");
    const auto legal = generate_legal(*ep_diagonal_pin);
    check(!has_move(legal, ep),
          "en passant exposing a bishop check is illegal");
    check(!has_move(legal, Move(Square::E5, Square::E6)),
          "pawn cannot vacate the diagonal and expose a bishop check");
    check(has_move(legal, Move(Square::A1, Square::B1)),
          "king can step away while the bishop is blocked");
  }

  const auto castle_in_check =
      parse("4r1k1/8/8/8/8/8/8/4K2R w K - 0 1");
  check(castle_in_check.has_value(), "parse castle in check position");
  if (castle_in_check.has_value()) {
    const auto legal = generate_legal(*castle_in_check);
    bool found_castle = false;
    for (const auto& move : legal) {
      found_castle = found_castle || move.is_castle();
    }
    check(!found_castle, "cannot castle while in check");
  }

  const auto castle_occupied =
      parse("4k3/8/8/8/8/8/8/4KB1R w K - 0 1");
  check(castle_occupied.has_value(), "parse occupied castle position");
  if (castle_occupied.has_value()) {
    const auto legal = generate_legal(*castle_occupied);
    bool found_castle = false;
    for (const auto& move : legal) {
      found_castle = found_castle || move.is_castle();
    }
    check(!found_castle, "cannot castle through occupied square");
  }

  const auto castle_b1_attacked =
      parse("1r2k3/8/8/8/8/8/8/R3K3 w Q - 0 1");
  check(castle_b1_attacked.has_value(), "parse b1 attacked castle position");
  if (castle_b1_attacked.has_value()) {
    const auto legal = generate_legal(*castle_b1_attacked);
    check(has_move(legal, Move(Square::E1, Square::C1, PieceType::None,
                               MoveFlags::Castle)),
          "queenside castle allowed when only b1 is attacked");
  }

  const auto castle_wrong_rook =
      parse("4k3/8/8/8/8/8/8/4K2B w K - 0 1");
  check(castle_wrong_rook.has_value(), "parse wrong rook castle position");
  if (castle_wrong_rook.has_value()) {
    const auto legal = generate_legal(*castle_wrong_rook);
    bool found_castle = false;
    for (const auto& move : legal) {
      found_castle = found_castle || move.is_castle();
    }
    check(!found_castle, "cannot castle without a rook on the corner");
  }

  const auto black_castle =
      parse("r3k2r/8/8/8/8/8/8/4K2R b kq - 0 1");
  check(black_castle.has_value(), "parse black castling position");
  if (black_castle.has_value()) {
    const auto legal = generate_legal(*black_castle);
    const Move king_side(Square::E8, Square::G8, PieceType::None,
                         MoveFlags::Castle);
    const Move queen_side(Square::E8, Square::C8, PieceType::None,
                          MoveFlags::Castle);
    check(has_move(legal, king_side), "black can castle kingside");
    check(has_move(legal, queen_side), "black can castle queenside");
    Position after = *black_castle;
    after.apply_move(king_side);
    check(after.piece_on(Square::G8) == Piece::BlackKing,
          "black king on G8 after castle");
    check(after.piece_on(Square::F8) == Piece::BlackRook,
          "black rook on F8 after castle");
    check(after.piece_on(Square::H8) == Piece::None,
          "black H8 empty after castle");
  }

  const auto basic_check = parse("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1");
  check(basic_check.has_value(), "parse basic check position");
  if (basic_check.has_value()) {
    std::vector<Move> pseudo;
    generate_pseudo_legal(*basic_check, pseudo);
    check(has_move(pseudo, Move(Square::E1, Square::D2, PieceType::None,
                                MoveFlags::None)),
          "pseudo legal includes king move into check");
    check(pseudo.size() == 5, "pseudo legal has five king moves in check");
    const auto legal = generate_legal(*basic_check);
    check(legal.size() == 3, "three legal check evasions");
    check(has_move(legal, Move(Square::E1, Square::D1)),
          "king can step to D1");
    check(has_move(legal, Move(Square::E1, Square::F1)),
          "king can step to F1");
    check(has_move(legal, Move(Square::E1, Square::E2, PieceType::None,
                               MoveFlags::Capture)),
          "king can capture the checker on E2");
    check(!has_move(legal, Move(Square::E1, Square::D2)),
          "king cannot step into rook attack on D2");
    check(!has_move(legal, Move(Square::E1, Square::F2)),
          "king cannot step into rook attack on F2");
  }

  const auto block_check = parse("4r1k1/R7/8/8/8/8/8/4K3 w - - 0 1");
  check(block_check.has_value(), "parse block check position");
  if (block_check.has_value()) {
    std::vector<Move> pseudo;
    generate_pseudo_legal(*block_check, pseudo);
    check(has_move(pseudo, Move(Square::A7, Square::A8)),
          "pseudo legal includes unrelated rook move");
    const auto legal = generate_legal(*block_check);
    check(legal.size() == 5, "five legal block or king evasions");
    check(has_move(legal, Move(Square::A7, Square::E7)),
          "rook can block the check on E7");
    check(!has_move(legal, Move(Square::A7, Square::A8)),
          "unrelated rook move is not legal in check");
    check(has_move(legal, Move(Square::E1, Square::D1)),
          "king can step to D1 in blocking position");
    check(has_move(legal, Move(Square::E1, Square::D2)),
          "king can step to D2 in blocking position");
    check(has_move(legal, Move(Square::E1, Square::F1)),
          "king can step to F1 in blocking position");
    check(has_move(legal, Move(Square::E1, Square::F2)),
          "king can step to F2 in blocking position");
  }

  const auto double_check =
      parse("4k3/8/8/8/1b6/8/8/4K2r w - - 0 1");
  check(double_check.has_value(), "parse double check position");
  if (double_check.has_value()) {
    const auto legal = generate_legal(*double_check);
    check(legal.size() == 2, "double check has only two king moves");
    check(has_move(legal, Move(Square::E1, Square::E2)),
          "double check allows E2");
    check(has_move(legal, Move(Square::E1, Square::F2)),
          "double check allows F2");
  }

  const auto pinned_rook = parse("k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1");
  check(pinned_rook.has_value(), "parse pinned rook position");
  if (pinned_rook.has_value()) {
    const auto legal = generate_legal(*pinned_rook);
    check(!has_move(legal, Move(Square::E2, Square::D2)),
          "pinned rook cannot leave the pin line");
    check(has_move(legal, Move(Square::E2, Square::E3)),
          "pinned rook can slide along the pin line");
    check(has_move(legal, Move(Square::E2, Square::E8, PieceType::None,
                               MoveFlags::Capture)),
          "pinned rook can capture the pinning rook");
  }

  const auto pinned_knight =
      parse("k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1");
  check(pinned_knight.has_value(), "parse pinned knight position");
  if (pinned_knight.has_value()) {
    const auto legal = generate_legal(*pinned_knight);
    bool knight_moved = false;
    for (const auto& move : legal) {
      knight_moved = knight_moved || move.from() == Square::E2;
    }
    check(!knight_moved, "pinned knight has no legal moves");
    check(has_move(legal, Move(Square::E1, Square::D1)),
          "king can move off the pin line");
  }

  const auto pinned_bishop =
      parse("k3r3/8/8/8/8/8/4B3/4K3 w - - 0 1");
  check(pinned_bishop.has_value(), "parse pinned bishop position");
  if (pinned_bishop.has_value()) {
    const auto legal = generate_legal(*pinned_bishop);
    bool bishop_moved = false;
    for (const auto& move : legal) {
      bishop_moved = bishop_moved || move.from() == Square::E2;
    }
    check(!bishop_moved, "pinned bishop has no legal moves");
  }

  const auto pinned_pawn_push =
      parse("k3r3/8/8/8/8/8/4P3/4K3 w - - 0 1");
  check(pinned_pawn_push.has_value(), "parse pinned pawn push position");
  if (pinned_pawn_push.has_value()) {
    const auto legal = generate_legal(*pinned_pawn_push);
    check(has_move(legal, Move(Square::E2, Square::E3)),
          "pinned pawn can push one square along the pin");
    check(has_move(legal, Move(Square::E2, Square::E4, PieceType::None,
                               MoveFlags::DoublePush)),
          "pinned pawn can double push along the pin");
  }

  const auto pinned_pawn_capture =
      parse("k3r3/8/8/8/8/3b4/4P3/4K3 w - - 0 1");
  check(pinned_pawn_capture.has_value(),
        "parse pinned pawn capture position");
  if (pinned_pawn_capture.has_value()) {
    const Move capture(Square::E2, Square::D3, PieceType::None,
                       MoveFlags::Capture);
    const auto legal = generate_legal(*pinned_pawn_capture);
    check(!has_move(legal, capture),
          "pinned pawn cannot capture off the pin line");
    check(has_move(legal, Move(Square::E2, Square::E3)),
          "pinned pawn still pushes along the pin");
  }

  const auto double_check_capture =
      parse("4k3/8/8/8/8/8/2n1r3/4K3 w - - 0 1");
  check(double_check_capture.has_value(), "parse double check capture position");
  if (double_check_capture.has_value()) {
    const auto legal = generate_legal(*double_check_capture);
    check(legal.size() == 3, "double check has three king-only evasions");
    check(has_move(legal, Move(Square::E1, Square::D1)),
          "double check allows D1");
    check(has_move(legal, Move(Square::E1, Square::F1)),
          "double check allows F1");
    check(has_move(legal, Move(Square::E1, Square::E2, PieceType::None,
                               MoveFlags::Capture)),
          "double check allows capturing one checker");
    check(!has_move(legal, Move(Square::E1, Square::D2)),
          "double check blocks non-king moves");
  }

  const auto black_double_check =
      parse("4k3/2N1R3/8/8/8/8/8/4K3 b - - 0 1");
  check(black_double_check.has_value(), "parse black double check position");
  if (black_double_check.has_value()) {
    const auto legal = generate_legal(*black_double_check);
    check(legal.size() == 3, "black double check has three king evasions");
    check(has_move(legal, Move(Square::E8, Square::D8)),
          "black double check allows D8");
    check(has_move(legal, Move(Square::E8, Square::F8)),
          "black double check allows F8");
    check(has_move(legal, Move(Square::E8, Square::E7, PieceType::None,
                               MoveFlags::Capture)),
          "black double check allows capturing the rook");
  }

  const auto xray_king_capture =
      parse("k3r3/8/8/8/8/8/4r3/4K3 w - - 0 1");
  check(xray_king_capture.has_value(), "parse x-ray king capture position");
  if (xray_king_capture.has_value()) {
    const auto legal = generate_legal(*xray_king_capture);
    check(legal.size() == 2, "defended checking piece limits king to two moves");
    check(!has_move(legal, Move(Square::E1, Square::E2, PieceType::None,
                                MoveFlags::Capture)),
          "king cannot capture a piece defended through the capture square");
    check(has_move(legal, Move(Square::E1, Square::D1)),
          "x-ray check allows D1");
    check(has_move(legal, Move(Square::E1, Square::F1)),
          "x-ray check allows F1");
  }

  const auto ep_in_check =
      parse("4k3/8/8/3pP3/2K5/8/8/8 w - d6 0 1");
  check(ep_in_check.has_value(), "parse en passant check evasion position");
  if (ep_in_check.has_value()) {
    const auto legal = generate_legal(*ep_in_check);
    check(has_move(legal, Move(Square::E5, Square::D6, PieceType::None,
                               MoveFlags::Capture | MoveFlags::EnPassant)),
          "en passant can capture a checking pawn");
  }

  const auto black_pinned_ep =
      parse("8/8/8/8/k2Pp2R/8/8/4K3 b - d3 0 1");
  check(black_pinned_ep.has_value(), "parse black pinned en passant position");
  if (black_pinned_ep.has_value()) {
    const Move ep(Square::E4, Square::D3, PieceType::None,
                  MoveFlags::Capture | MoveFlags::EnPassant);
    std::vector<Move> pseudo;
    generate_pseudo_legal(*black_pinned_ep, pseudo);
    check(has_move(pseudo, ep), "pseudo generates black pinned en passant");
    const auto legal = generate_legal(*black_pinned_ep);
    check(!has_move(legal, ep),
          "black en passant exposing rank check is illegal");
    check(has_move(legal, Move(Square::E4, Square::E3)),
          "black pinned pawn can still push");
  }

  const auto promotion_capture_check =
      parse("1r2k3/P7/8/8/8/8/8/1K6 w - - 0 1");
  check(promotion_capture_check.has_value(),
        "parse promotion capture check position");
  if (promotion_capture_check.has_value()) {
    const auto legal = generate_legal(*promotion_capture_check);
    for (const PieceType type :
         {PieceType::Queen, PieceType::Rook, PieceType::Bishop,
          PieceType::Knight}) {
      check(has_move(legal, Move(Square::A7, Square::B8, type,
                                 MoveFlags::Capture)),
            "promotion capture of checker exists for every piece");
    }
    check(has_move(legal, Move(Square::B1, Square::A1)),
          "king can step out of the rook check");
    check(has_move(legal, Move(Square::B1, Square::C1)),
          "king can step out of the rook check on the other side");
  }

  const auto black_queenside_attacked =
      parse("r3k2r/8/8/8/8/8/8/3RK3 b kq - 0 1");
  check(black_queenside_attacked.has_value(),
        "parse black queenside attacked position");
  if (black_queenside_attacked.has_value()) {
    const auto legal = generate_legal(*black_queenside_attacked);
    check(!has_move(legal, Move(Square::E8, Square::C8, PieceType::None,
                                MoveFlags::Castle)),
          "black cannot castle queenside through attacked D8");
    check(has_move(legal, Move(Square::E8, Square::G8, PieceType::None,
                               MoveFlags::Castle)),
          "black can still castle kingside when D8 is attacked");
  }

  const auto white_castle_d1_attacked =
      parse("3rk3/8/8/8/8/8/8/R3K3 w Q - 0 1");
  check(white_castle_d1_attacked.has_value(),
        "parse white queenside D1 attacked position");
  if (white_castle_d1_attacked.has_value()) {
    const auto legal = generate_legal(*white_castle_d1_attacked);
    check(!has_move(legal, Move(Square::E1, Square::C1, PieceType::None,
                                MoveFlags::Castle)),
          "white cannot castle queenside through attacked D1");
  }

  const auto castle_destination_attacked =
      parse("4k3/8/8/8/8/8/6r1/4K2R w K - 0 1");
  check(castle_destination_attacked.has_value(),
        "parse castle destination attacked position");
  if (castle_destination_attacked.has_value()) {
    const auto legal = generate_legal(*castle_destination_attacked);
    check(!has_move(legal, Move(Square::E1, Square::G1, PieceType::None,
                                MoveFlags::Castle)),
          "cannot castle into an attacked G1");
  }

  const auto knight_promotion_check =
      parse("8/3k1P2/8/8/8/8/8/4K3 w - - 0 1");
  check(knight_promotion_check.has_value(),
        "parse knight promotion check position");
  if (knight_promotion_check.has_value()) {
    const Move promote_knight(Square::F7, Square::F8, PieceType::Knight,
                              MoveFlags::None);
    const auto legal = generate_legal(*knight_promotion_check);
    check(has_move(legal, promote_knight),
          "knight promotion giving check is generated");
    Position after = *knight_promotion_check;
    after.apply_move(promote_knight);
    check(trioxide::attack::is_in_check(after, Color::Black),
          "knight promotion checks the black king");
  }

  const auto king_adjacent =
      parse("8/8/8/4k3/8/4K3/8/8 w - - 0 1");
  check(king_adjacent.has_value(), "parse adjacent kings position");
  if (king_adjacent.has_value()) {
    const auto legal = generate_legal(*king_adjacent);
    check(!has_move(legal, Move(Square::E3, Square::E4)),
          "king cannot step next to the enemy king on the file");
    check(!has_move(legal, Move(Square::E3, Square::D4)),
          "king cannot step next to the enemy king on the left diagonal");
    check(!has_move(legal, Move(Square::E3, Square::F4)),
          "king cannot step next to the enemy king on the right diagonal");
    check(has_move(legal, Move(Square::E3, Square::D3)),
          "king can step away from the enemy king");
  }

  const auto castle_missing_rook =
      parse("4k3/8/8/8/8/8/8/R3K3 w KQ - 0 1");
  check(castle_missing_rook.has_value(), "parse missing rook castle position");
  if (castle_missing_rook.has_value()) {
    const auto legal = generate_legal(*castle_missing_rook);
    check(!has_move(legal, Move(Square::E1, Square::G1, PieceType::None,
                                MoveFlags::Castle)),
          "no kingside castle without the H1 rook");
    check(has_move(legal, Move(Square::E1, Square::C1, PieceType::None,
                               MoveFlags::Castle)),
          "queenside castle still available with the A1 rook");
  }

  const auto black_ep_and_castle =
      parse("r3k2r/8/8/8/3pP3/8/8/R3K2R b KQkq e3 0 1");
  check(black_ep_and_castle.has_value(),
        "parse black en passant and castling position");
  if (black_ep_and_castle.has_value()) {
    const auto legal = generate_legal(*black_ep_and_castle);
    check(has_move(legal, Move(Square::D4, Square::E3, PieceType::None,
                               MoveFlags::Capture | MoveFlags::EnPassant)),
          "black en passant generated with castling rights");
    check(has_move(legal, Move(Square::E8, Square::G8, PieceType::None,
                               MoveFlags::Castle)),
          "black kingside castle generated alongside en passant");
    check(has_move(legal, Move(Square::E8, Square::C8, PieceType::None,
                               MoveFlags::Castle)),
          "black queenside castle generated alongside en passant");
  }

  if (start.has_value()) {
    check(count_legal(*start) == 20, "start legal move count helper");
  }
  check(count_legal(Position{}) == 0, "count_legal on empty position");

  const std::pair<std::string_view, std::string_view> count_positions[] = {
      {"start", trioxide::fen::kStartFen},
      {"kiwipete",
       "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"},
      {"position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"},
      {"position 4",
       "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"},
      {"position 5",
       "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"},
      {"position 6",
       "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"},
      {"pinned en passant", "4k3/8/8/K2pP2r/8/8/8/8 w - d6 0 1"},
      {"check evasions", "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1"},
      {"double check", "4k3/8/8/8/1b6/8/8/4K2r w - - 0 1"},
      {"pinned pawn push", "k3r3/8/8/8/8/8/4P3/4K3 w - - 0 1"},
      {"pinned pawn capture", "k3r3/8/8/8/8/3b4/4P3/4K3 w - - 0 1"},
      {"white diagonal ep pin", "k6b/8/8/3pP3/8/8/8/K7 w - d6 0 1"},
      {"black pinned ep", "8/8/8/8/k2Pp2R/8/8/4K3 b - d3 0 1"},
      {"promotion captures", "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1"},
      {"black promotion", "4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1"},
      {"knight promotion check", "8/3k1P2/8/8/8/8/8/4K3 w - - 0 1"},
      {"castling", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"},
      {"castling through check", "4k3/8/8/8/8/8/5r2/4K2R w K - 0 1"},
  };
  for (const auto& [name, fen_text] : count_positions) {
    const auto position = parse(fen_text);
    check(position.has_value(), std::string("parse count ") + std::string(name));
    if (position.has_value()) {
      check(count_legal(*position) == generate_legal(*position).size(),
            std::string("count_legal matches generate_legal for ") +
                std::string(name));
    }
  }

  if (start.has_value()) {
    std::vector<Move> moves{Move(Square::A1, Square::A2)};
    generate_pseudo_legal(*start, moves);
    check(moves.size() == 20, "pseudo legal clears and fills start moves");
    moves.push_back(Move(Square::A1, Square::A2));
    generate_legal(*start, moves);
    check(moves.size() == 20, "legal clears and fills start moves");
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
