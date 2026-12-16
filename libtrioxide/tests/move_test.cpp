#include <cstdint>
#include <iostream>
#include <string_view>

#include "trioxide/move.hpp"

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
  using namespace trioxide::move;

  const Move none = Move::none();
  check(none.is_null(), "none is_null");
  check(none.raw() == 0, "none raw zero");
  check(!none.is_promotion(), "none not promotion");
  check(!none.is_capture(), "none not capture");

  const Move e2e4(Square::E2, Square::E4);
  check(!e2e4.is_null(), "e2e4 not null");
  check(e2e4.from() == Square::E2, "e2e4 from");
  check(e2e4.to() == Square::E4, "e2e4 to");
  check(e2e4.promotion() == PieceType::None, "e2e4 promotion");
  check(e2e4.flags() == MoveFlags::None, "e2e4 flags");
  check(!e2e4.is_capture(), "e2e4 not capture");
  check(!e2e4.is_en_passant(), "e2e4 not en passant");
  check(!e2e4.is_castle(), "e2e4 not castle");
  check(!e2e4.is_double_push(), "e2e4 not double push");

  const Move queen_promo(Square::E7, Square::E8, PieceType::Queen);
  check(queen_promo.is_promotion(), "queen promotion is_promotion");
  check(queen_promo.promotion() == PieceType::Queen, "queen promotion type");
  check(queen_promo.from() == Square::E7 && queen_promo.to() == Square::E8,
        "queen promotion squares");

  const Move knight_promo(Square::A7, Square::A8, PieceType::Knight);
  check(knight_promo.promotion() == PieceType::Knight, "knight promotion");
  const Move bishop_promo(Square::A7, Square::A8, PieceType::Bishop);
  check(bishop_promo.promotion() == PieceType::Bishop, "bishop promotion");
  const Move rook_promo(Square::A7, Square::A8, PieceType::Rook);
  check(rook_promo.promotion() == PieceType::Rook, "rook promotion");
  const Move invalid_promo(Square::A7, Square::A8, PieceType::Pawn);
  check(invalid_promo.promotion() == PieceType::None, "pawn promotion ignored");

  const Move capture(Square::D4, Square::E5, PieceType::None, MoveFlags::Capture);
  check(capture.is_capture(), "capture flag");
  check(!capture.is_en_passant(), "capture not en passant");

  const Move ep(Square::D5, Square::E6, PieceType::None, MoveFlags::Capture | MoveFlags::EnPassant);
  check(ep.is_capture() && ep.is_en_passant(), "capture plus en passant");
  check(has_flag(ep.flags(), MoveFlags::EnPassant), "has_flag en passant");

  const Move castle(Square::E1, Square::G1, PieceType::None, MoveFlags::Castle);
  check(castle.is_castle(), "castle flag");
  const Move double_push(Square::E2, Square::E4, PieceType::None, MoveFlags::DoublePush);
  check(double_push.is_double_push(), "double push flag");

  const Move promo_capture(Square::A7, Square::B8, PieceType::Queen, MoveFlags::Capture);
  check(promo_capture.is_promotion() && promo_capture.is_capture(), "promotion capture");
  check(promo_capture.promotion() == PieceType::Queen, "promotion capture type");

  check(Move(Square::E2, Square::E4) == e2e4, "move equality");
  check(Move(Square::E2, Square::E4) != Move(Square::D2, Square::D4), "move inequality");
  check(Move(Square::D4, Square::E5) != capture, "flags affect equality");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "move_test passed\n";
  return 0;
}
