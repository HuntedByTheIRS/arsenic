#include <iostream>
#include <string_view>

#include "trioxide/attack.hpp"
#include "trioxide/bitboard.hpp"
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

using trioxide::types::Bitboard;
using trioxide::types::Square;

Bitboard reference_sliding(Square square, bool diagonal,
                           Bitboard occupied) {
  using trioxide::types::file_of;
  using trioxide::types::make_square;
  using trioxide::types::rank_of;
  using trioxide::bitboard::square_bb;

  static constexpr int kBishopDeltas[4][2] = {
      {1, 1}, {-1, 1}, {-1, -1}, {1, -1},
  };
  static constexpr int kRookDeltas[4][2] = {
      {1, 0}, {-1, 0}, {0, 1}, {0, -1},
  };
  const int (*deltas)[2] = diagonal ? kBishopDeltas : kRookDeltas;

  Bitboard attacks = 0;
  const int start_file = file_of(square);
  const int start_rank = rank_of(square);
  for (int i = 0; i < 4; ++i) {
    int file = start_file + deltas[i][0];
    int rank = start_rank + deltas[i][1];
    while (file >= 0 && file < 8 && rank >= 0 && rank < 8) {
      const Bitboard target = square_bb(make_square(file, rank));
      attacks |= target;
      if ((occupied & target) != 0) {
        break;
      }
      file += deltas[i][0];
      rank += deltas[i][1];
    }
  }
  return attacks;
}

}  // namespace

int main() {
  using namespace trioxide::types;
  using namespace trioxide::attack;
  using namespace trioxide::fen;
  using trioxide::bitboard::square_bb;
  using trioxide::position::Position;

  check(pawn_attacks(Color::White, Square::E4) ==
            (square_bb(Square::D5) | square_bb(Square::F5)),
        "white pawn attacks E4");
  check(pawn_attacks(Color::Black, Square::E4) ==
            (square_bb(Square::D3) | square_bb(Square::F3)),
        "black pawn attacks E4");
  check(pawn_attacks(Color::White, Square::A2) ==
            square_bb(Square::B3),
        "white pawn edge attack");
  check(trioxide::bitboard::popcount(knight_attacks(Square::D4)) == 8,
        "knight D4 has 8 attacks");
  check(knight_attacks(Square::A1) ==
            (square_bb(Square::B3) | square_bb(Square::C2)),
        "knight A1 corner attacks");
  check(trioxide::bitboard::popcount(king_attacks(Square::E4)) == 8,
        "king E4 has 8 attacks");
  check(king_attacks(Square::H8) ==
            (square_bb(Square::G8) | square_bb(Square::G7) |
             square_bb(Square::H7)),
        "king H8 corner attacks");
  check(trioxide::bitboard::popcount(bishop_attacks(Square::D4, 0)) == 13,
        "bishop D4 empty board");
  check(bishop_attacks(Square::D4, square_bb(Square::E5)) ==
            (square_bb(Square::E5) | square_bb(Square::C5) |
             square_bb(Square::B6) | square_bb(Square::A7) |
             square_bb(Square::E3) | square_bb(Square::F2) |
             square_bb(Square::G1) | square_bb(Square::C3) |
             square_bb(Square::B2) | square_bb(Square::A1)),
        "bishop D4 blocked at E5");
  check(trioxide::bitboard::popcount(rook_attacks(Square::A1, 0)) == 14,
        "rook A1 empty board");
  check(rook_attacks(Square::A1, square_bb(Square::A3) |
                                   square_bb(Square::C1)) ==
            (square_bb(Square::A2) | square_bb(Square::A3) |
             square_bb(Square::B1) | square_bb(Square::C1)),
        "rook A1 blocked");

  // Leaper boundaries for both colors and Square::None.
  check(pawn_attacks(Color::White, Square::None) == 0,
        "white pawn None attacks");
  check(pawn_attacks(Color::Black, Square::None) == 0,
        "black pawn None attacks");
  check(pawn_attacks(Color::White, Square::A8) == 0,
        "white pawn A8 has no attacks");
  check(pawn_attacks(Color::White, Square::H8) == 0,
        "white pawn H8 has no attacks");
  check(pawn_attacks(Color::Black, Square::A1) == 0,
        "black pawn A1 has no attacks");
  check(pawn_attacks(Color::Black, Square::H1) == 0,
        "black pawn H1 has no attacks");
  check(pawn_attacks(Color::White, Square::H2) == square_bb(Square::G3),
        "white pawn H2 file edge");
  check(pawn_attacks(Color::Black, Square::A7) == square_bb(Square::B6),
        "black pawn A7 file edge");
  check(pawn_attacks(Color::Black, Square::H7) == square_bb(Square::G6),
        "black pawn H7 file edge");
  check(pawn_attacks(Color::White, Square::A7) == square_bb(Square::B8),
        "white pawn A7 attacks promotion square");
  check(pawn_attacks(Color::Black, Square::H2) == square_bb(Square::G1),
        "black pawn H2 attacks promotion square");
  check(knight_attacks(Square::None) == 0, "knight None attacks");
  check(king_attacks(Square::None) == 0, "king None attacks");
  check(knight_attacks(Square::H1) ==
            (square_bb(Square::F2) | square_bb(Square::G3)),
        "knight H1 corner");
  check(knight_attacks(Square::A8) ==
            (square_bb(Square::B6) | square_bb(Square::C7)),
        "knight A8 corner");
  check(knight_attacks(Square::H8) ==
            (square_bb(Square::F7) | square_bb(Square::G6)),
        "knight H8 corner");
  check(king_attacks(Square::A1) ==
            (square_bb(Square::A2) | square_bb(Square::B1) |
             square_bb(Square::B2)),
        "king A1 corner");
  check(king_attacks(Square::H1) ==
            (square_bb(Square::G1) | square_bb(Square::G2) |
             square_bb(Square::H2)),
        "king H1 corner");
  check(king_attacks(Square::A8) ==
            (square_bb(Square::A7) | square_bb(Square::B7) |
             square_bb(Square::B8)),
        "king A8 corner");

  // Sliding attacks at edges, with blockers at the edge and beyond.
  check(bishop_attacks(Square::None, ~Bitboard{0}) == 0,
        "bishop None attacks");
  check(rook_attacks(Square::None, ~Bitboard{0}) == 0,
        "rook None attacks");
  check(queen_attacks(Square::None, ~Bitboard{0}) == 0,
        "queen None attacks");
  check(rook_attacks(Square::A1, square_bb(Square::H1)) ==
            (square_bb(Square::B1) | square_bb(Square::C1) |
             square_bb(Square::D1) | square_bb(Square::E1) |
             square_bb(Square::F1) | square_bb(Square::G1) |
             square_bb(Square::H1) | square_bb(Square::A2) |
             square_bb(Square::A3) | square_bb(Square::A4) |
             square_bb(Square::A5) | square_bb(Square::A6) |
             square_bb(Square::A7) | square_bb(Square::A8)),
        "rook A1 blocked on edge H1");
  check(rook_attacks(Square::H8, square_bb(Square::H5) |
                                  square_bb(Square::D8)) ==
            (square_bb(Square::H7) | square_bb(Square::H6) |
             square_bb(Square::H5) | square_bb(Square::G8) |
             square_bb(Square::F8) | square_bb(Square::E8) |
             square_bb(Square::D8)),
        "rook H8 blocked on edge");
  check(bishop_attacks(Square::A1, square_bb(Square::C3)) ==
            (square_bb(Square::B2) | square_bb(Square::C3)),
        "bishop A1 blocked at C3");
  check(bishop_attacks(Square::A1, square_bb(Square::C3) |
                                     square_bb(Square::D4)) ==
            (square_bb(Square::B2) | square_bb(Square::C3)),
        "bishop A1 blocker stops ray");
  check(bishop_attacks(Square::H8, square_bb(Square::F6)) ==
            (square_bb(Square::G7) | square_bb(Square::F6)),
        "bishop H8 blocked at F6");
  check(rook_attacks(Square::E4, ~Bitboard{0}) ==
            (square_bb(Square::E5) | square_bb(Square::E3) |
             square_bb(Square::D4) | square_bb(Square::F4)),
        "rook E4 full board");
  check(bishop_attacks(Square::E4, ~Bitboard{0}) ==
            (square_bb(Square::D5) | square_bb(Square::F5) |
             square_bb(Square::D3) | square_bb(Square::F3)),
        "bishop E4 full board");
  check(rook_attacks(Square::A1, square_bb(Square::A1) |
                                   square_bb(Square::A3)) ==
            rook_attacks(Square::A1, square_bb(Square::A3)),
        "rook occupancy on own square is ignored");
  check(queen_attacks(Square::D4, square_bb(Square::D6) |
                                   square_bb(Square::F6)) ==
            (bishop_attacks(Square::D4, square_bb(Square::D6) |
                                          square_bb(Square::F6)) |
             rook_attacks(Square::D4, square_bb(Square::D6) |
                                     square_bb(Square::F6))),
        "queen equals bishop or rook");

  // Magic table lookups agree with a ray walk for every square and many
  // occupancy patterns.
  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  const auto next_random = [&rng]() {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return rng;
  };
  for (int i = 0; i < 64; ++i) {
    const Square square = static_cast<Square>(i);
    Bitboard patterns[8] = {
        0,
        ~Bitboard{0},
        next_random() & next_random(),
        next_random() | next_random(),
        next_random() & next_random() & next_random(),
        next_random() | next_random() | next_random(),
        next_random(),
        next_random() & next_random(),
    };
    for (const Bitboard occupied : patterns) {
      check(bishop_attacks(square, occupied) ==
                reference_sliding(square, true, occupied),
            "bishop lookup matches ray walk");
      check(rook_attacks(square, occupied) ==
                reference_sliding(square, false, occupied),
            "rook lookup matches ray walk");
      check(queen_attacks(square, occupied) ==
                (reference_sliding(square, true, occupied) |
                 reference_sliding(square, false, occupied)),
            "queen lookup matches ray walk");
    }
  }

  check(attacks_from(PieceType::None, Color::White, Square::D4,
                     ~Bitboard{0}) == 0,
        "attacks_from None piece");
  check(attacks_from(PieceType::Knight, Color::Black, Square::None, 0) == 0,
        "attacks_from knight None square");
  check(attacks_from(PieceType::Pawn, Color::Black, Square::E4, 0) ==
            pawn_attacks(Color::Black, Square::E4),
        "attacks_from black pawn");
  check(attacks_from(PieceType::Queen, Color::White, Square::D4,
                     square_bb(Square::E5)) ==
            queen_attacks(Square::D4, square_bb(Square::E5)),
        "attacks_from queen");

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

  // Multiple attackers of both colors, with sliders and leapers mixed.
  const auto many_attackers =
      parse_fen("B3r2k/8/8/2n3N1/8/3P4/8/K3R3 w - - 0 1");
  check(many_attackers.has_value(), "parse multiple attackers position");
  if (many_attackers.has_value()) {
    const Bitboard expected_white = square_bb(Square::D3) |
                                    square_bb(Square::G5) |
                                    square_bb(Square::A8) |
                                    square_bb(Square::E1);
    check(attackers_to(*many_attackers, Square::E4, Color::White) ==
              expected_white,
          "attackers_to E4 white multiple");
    const Bitboard expected_black =
        square_bb(Square::C5) | square_bb(Square::E8);
    check(attackers_to(*many_attackers, Square::E4, Color::Black) ==
              expected_black,
          "attackers_to E4 black multiple");
    check(is_attacked(*many_attackers, Square::E4, Color::White),
          "E4 attacked by white");
    check(is_attacked(*many_attackers, Square::E4, Color::Black),
          "E4 attacked by black");

    Position edited = *many_attackers;
    check(attackers_to(edited, Square::None, Color::White) == 0,
          "attackers_to None square");
    check(!is_attacked(edited, Square::None, Color::White),
          "is_attacked None square");
  }
  // A pinned knight still counts as an attacker for attack detection.
  const auto pinned_knight =
      parse_fen("k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1");
  check(pinned_knight.has_value(), "parse pinned knight position");
  if (pinned_knight.has_value()) {
    check(!is_in_check(*pinned_knight, Color::White),
          "pinned knight blocks rook check");
    check(attackers_to(*pinned_knight, Square::D4, Color::White) ==
              square_bb(Square::E2),
          "pinned knight attacks D4");
    check(attackers_to(*pinned_knight, Square::C1, Color::White) ==
              square_bb(Square::E2),
          "pinned knight attacks C1");
    check(attackers_to(*pinned_knight, Square::D4, Color::Black) == 0,
          "black does not attack D4");
  }

  // A pawn pinned on the e-file still attacks diagonally.
  const auto pinned_pawn =
      parse_fen("k3r3/8/8/8/8/8/4P3/4K3 w - - 0 1");
  check(pinned_pawn.has_value(), "parse pinned pawn position");
  if (pinned_pawn.has_value()) {
    check(!is_in_check(*pinned_pawn, Color::White),
          "pinned pawn blocks rook check");
    check(attackers_to(*pinned_pawn, Square::D3, Color::White) ==
              square_bb(Square::E2),
          "pinned pawn attacks D3");
    check(attackers_to(*pinned_pawn, Square::F3, Color::White) ==
              square_bb(Square::E2),
          "pinned pawn attacks F3");
  }

  const Position empty;
  check(!is_in_check(empty, Color::White), "no king is not in check");
  check(!is_in_check(empty, Color::Black), "no black king is not in check");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "attack_test passed\n";
  return 0;
}
