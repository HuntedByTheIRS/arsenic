#include <iostream>
#include <string_view>

#include "trioxide/attack.hpp"
#include "trioxide/fen.hpp"
#include "trioxide/position.hpp"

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
  using namespace trioxide::attack;
  using namespace trioxide::fen;

  check(pawn_attacks(Color::White, Square::E4) ==
            (trioxide::bitboard::square_bb(Square::D5) |
             trioxide::bitboard::square_bb(Square::F5)),
        "white pawn attacks E4");
  check(pawn_attacks(Color::Black, Square::E4) ==
            (trioxide::bitboard::square_bb(Square::D3) |
             trioxide::bitboard::square_bb(Square::F3)),
        "black pawn attacks E4");
  check(pawn_attacks(Color::White, Square::A2) ==
            trioxide::bitboard::square_bb(Square::B3),
        "white pawn edge attack");
  check(trioxide::bitboard::popcount(knight_attacks(Square::D4)) == 8,
        "knight D4 has 8 attacks");
  check(knight_attacks(Square::A1) ==
            (trioxide::bitboard::square_bb(Square::B3) |
             trioxide::bitboard::square_bb(Square::C2)),
        "knight A1 corner attacks");
  check(trioxide::bitboard::popcount(king_attacks(Square::E4)) == 8,
        "king E4 has 8 attacks");
  check(king_attacks(Square::H8) ==
            (trioxide::bitboard::square_bb(Square::G8) |
             trioxide::bitboard::square_bb(Square::G7) |
             trioxide::bitboard::square_bb(Square::H7)),
        "king H8 corner attacks");
  check(trioxide::bitboard::popcount(bishop_attacks(Square::D4, 0)) == 13,
        "bishop D4 empty board");
  check(bishop_attacks(Square::D4, trioxide::bitboard::square_bb(Square::E5)) ==
            (trioxide::bitboard::square_bb(Square::E5) |
             trioxide::bitboard::square_bb(Square::C5) |
             trioxide::bitboard::square_bb(Square::B6) |
             trioxide::bitboard::square_bb(Square::A7) |
             trioxide::bitboard::square_bb(Square::E3) |
             trioxide::bitboard::square_bb(Square::F2) |
             trioxide::bitboard::square_bb(Square::G1) |
             trioxide::bitboard::square_bb(Square::C3) |
             trioxide::bitboard::square_bb(Square::B2) |
             trioxide::bitboard::square_bb(Square::A1)),
        "bishop D4 blocked at E5");
  check(trioxide::bitboard::popcount(rook_attacks(Square::A1, 0)) == 14,
        "rook A1 empty board");
  check(rook_attacks(Square::A1, trioxide::bitboard::square_bb(Square::A3) |
                                      trioxide::bitboard::square_bb(Square::C1)) ==
            (trioxide::bitboard::square_bb(Square::A2) |
             trioxide::bitboard::square_bb(Square::A3) |
             trioxide::bitboard::square_bb(Square::B1) |
             trioxide::bitboard::square_bb(Square::C1)),
        "rook A1 blocked");

  const auto start = parse_fen(kStartFen);
  check(start.has_value(), "parse start");
  if (start.has_value()) {
    check(!is_attacked(*start, Square::E4, Color::Black), "start E4 safe");
    check(!is_in_check(*start, Color::White), "start white not in check");
  }

  const auto checked = parse_fen("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1");
  check(checked.has_value(), "parse check position");
  if (checked.has_value()) {
    check(is_in_check(*checked, Color::White), "white is in check");
    check(is_attacked(*checked, Square::E1, Color::Black), "E1 attacked by rook");
  }

  const auto pawn_check = parse_fen("4k3/8/8/8/8/4p3/8/4K3 w - - 0 1");
  check(pawn_check.has_value(), "parse pawn check position");
  if (pawn_check.has_value()) {
    check(is_attacked(*pawn_check, Square::D2, Color::Black), "D2 attacked by pawn");
    check(is_attacked(*pawn_check, Square::F2, Color::Black), "F2 attacked by pawn");
    check(!is_attacked(*pawn_check, Square::E2, Color::Black), "E2 not attacked by pawn");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "attack_test passed\n";
  return 0;
}
