#include <iostream>
#include <string_view>

#include "trioxide/bitboard.hpp"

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
  using namespace trioxide::bitboard;

  static_assert(static_cast<int>(Square::A1) == 0);
  static_assert(static_cast<int>(Square::H1) == 7);
  static_assert(static_cast<int>(Square::A8) == 56);
  static_assert(static_cast<int>(Square::H8) == 63);
  static_assert(static_cast<int>(Square::None) == 64);

  check(square_bb(Square::A1) == 1ULL, "square_bb A1");
  check(square_bb(Square::H8) == (1ULL << 63), "square_bb H8");
  check(square_bb(Square::None) == 0, "square_bb None");

  check(popcount(0) == 0, "popcount empty");
  check(popcount(kAllSquares) == 64, "popcount full");
  check(popcount(0xFFULL) == 8, "popcount rank");

  check(lsb(0) == Square::None, "lsb empty");
  check(lsb(square_bb(Square::E4)) == Square::E4, "lsb E4");
  check(msb(square_bb(Square::E4)) == Square::E4, "msb E4");
  check(msb(square_bb(Square::A1) | square_bb(Square::H8)) == Square::H8, "msb A1|H8");

  Bitboard bb = square_bb(Square::A1) | square_bb(Square::D1) | square_bb(Square::H1);
  check(pop_lsb(bb) == Square::A1, "pop_lsb A1");
  check(pop_lsb(bb) == Square::D1, "pop_lsb D1");
  check(pop_lsb(bb) == Square::H1, "pop_lsb H1");
  check(pop_lsb(bb) == Square::None, "pop_lsb empty");
  check(bb == 0, "pop_lsb leaves empty");

  bb = square_bb(Square::A1) | square_bb(Square::D1) | square_bb(Square::H1);
  check(pop_msb(bb) == Square::H1, "pop_msb H1");
  check(pop_msb(bb) == Square::D1, "pop_msb D1");
  check(pop_msb(bb) == Square::A1, "pop_msb A1");
  check(pop_msb(bb) == Square::None, "pop_msb empty");
  check(bb == 0, "pop_msb leaves empty");

  check(!test(0, Square::A1), "test empty");
  check(test(square_bb(Square::E4), Square::E4), "test E4");
  check(!test(square_bb(Square::E4), Square::D4), "test wrong square");
  check(set(0, Square::E4) == square_bb(Square::E4), "set E4");
  check(set(square_bb(Square::E4), Square::E4) == square_bb(Square::E4), "set already set");
  check(clear(square_bb(Square::E4), Square::E4) == 0, "clear E4");
  check(toggle(0, Square::E4) == square_bb(Square::E4), "toggle on");
  check(toggle(square_bb(Square::E4), Square::E4) == 0, "toggle off");

  check(empty(0), "empty empty");
  check(!empty(square_bb(Square::A1)), "empty nonempty");
  check(!more_than_one(0), "more_than_one empty");
  check(!more_than_one(square_bb(Square::A1)), "more_than_one single");
  check(more_than_one(square_bb(Square::A1) | square_bb(Square::H8)), "more_than_one two");
  check(!is_single(0), "is_single empty");
  check(is_single(square_bb(Square::A1)), "is_single single");
  check(!is_single(square_bb(Square::A1) | square_bb(Square::H8)), "is_single two");

  check(file_bb(0) == kFileA, "file_bb A");
  check(file_bb(7) == kFileH, "file_bb H");
  check(rank_bb(0) == kRank1, "rank_bb 1");
  check(rank_bb(7) == kRank8, "rank_bb 8");

  check(file_of(Square::H8) == 7, "file_of H8");
  check(rank_of(Square::H8) == 7, "rank_of H8");
  check(make_square(4, 3) == Square::E4, "make_square E4");
  check(opposite(Color::White) == Color::Black, "opposite White");
  check(opposite(Color::Black) == Color::White, "opposite Black");

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "bitboard_test passed\n";
  return 0;
}
