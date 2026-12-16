#include <cstdint>
#include <iostream>
#include <string_view>

#include "trioxide/move.hpp"
#include "trioxide/tt.hpp"
#include "trioxide/types.hpp"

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
  using namespace trioxide::tt;

  set_hash_size(1);
  clear();
  check(hashfull_permille() == 0, "clear resets occupancy");

  const Key key_a = 0x123456789ABCDEF0ULL;
  const Key key_b = 0x0FEDCBA987654321ULL;
  const Move move_a(Square::E2, Square::E4, PieceType::None,
                    MoveFlags::DoublePush);
  const Move move_b(Square::G1, Square::F3);

  {
    const Probe missing = probe(key_a);
    check(!missing.found, "empty table does not report a hit");
  }

  {
    store(key_a, 4, 42, Bound::Exact, move_a);
    const Probe hit = probe(key_a);
    check(hit.found, "stored entry is found");
    check(hit.score == 42, "stored score round-trips");
    check(hit.depth == 4, "stored depth round-trips");
    check(hit.bound == Bound::Exact, "stored exact bound round-trips");
    check(hit.best_move == move_a, "stored move round-trips");
  }

  {
    store(key_a, 6, -120, Bound::Lower, move_b);
    const Probe hit = probe(key_a);
    check(hit.found && hit.depth == 6 && hit.score == -120,
          "deeper entry replaces same-key entry");
    check(hit.bound == Bound::Lower, "replacement updates bound");
    check(hit.best_move == move_b, "replacement updates move");
  }

  {
    store(key_a, 2, 900, Bound::Upper, move_a);
    const Probe hit = probe(key_a);
    check(hit.found && hit.depth == 6 && hit.score == -120,
          "shallower entry does not replace deeper entry");
    check(hit.bound == Bound::Lower, "shallower entry keeps bound");
  }

  {
    store(key_b, 5, 77, Bound::Upper, move_a);
    const Probe hit = probe(key_b);
    check(hit.found, "second key stored");
    check(hit.bound == Bound::Upper, "upper bound stored");
    check(hit.score == 77, "second key score stored");
    const Probe other = probe(0x1111111111111111ULL);
    check(!other.found, "unrelated key misses");
  }

  {
    for (Key i = 0; i < 400; ++i) {
      store(0xABC0000000000000ULL + i, 3, static_cast<Score>(i),
            static_cast<Bound>(1 + (i % 3)), move_a);
    }
    const std::uint64_t full = hashfull_permille();
    check(full > 0 && full <= 1000, "occupancy stays in permille range");
  }

  clear();
  check(hashfull_permille() == 0, "clear resets occupancy after stores");
  check(!probe(key_a).found, "clear removes exact entry");
  check(!probe(key_b).found, "clear removes upper-bound entry");

  set_hash_size(0);
  store(key_a, 4, 42, Bound::Exact, move_a);
  check(!probe(key_a).found, "disabled table drops stores");
  check(hashfull_permille() == 0, "disabled table reports empty occupancy");

  set_hash_size(1);
  clear();
  check(!probe(key_a).found, "resizing clears the table");

  {
    // Fill more than one bucket's worth of entries to exercise replacement.
    for (Key i = 0; i < 2000; ++i) {
      const Key key = (i * 0x9E3779B97F4A7C15ULL) | 1ULL;
      store(key, static_cast<Depth>(i % 12), static_cast<Score>(i),
            Bound::Exact, move_a);
    }
    const std::uint64_t full = hashfull_permille();
    check(full > 0 && full <= 1000, "replacement keeps occupancy valid");
    const Probe sample = probe((1999ULL * 0x9E3779B97F4A7C15ULL) | 1ULL);
    check(sample.found, "recent entry survives replacement");
  }

  {
    set_hash_size(1);
    clear();
    const Move promo_capture(Square::A7, Square::B8, PieceType::Queen,
                             MoveFlags::Capture);
    store(key_a, 3, 30099, Bound::Lower, promo_capture);
    const Probe promo_hit = probe(key_a);
    check(promo_hit.found && promo_hit.best_move == promo_capture,
          "promotion capture move round-trips through packed entry");
    check(promo_hit.score == 30099, "high score round-trips through packed entry");
    check(hashfull_permille() > 0, "occupied packed entry shows in hashfull");

    store(key_a, 3, -30000, Bound::Upper, move_b);
    const Probe negative_hit = probe(key_a);
    check(negative_hit.found && negative_hit.score == -30000,
          "negative score round-trips through packed entry");

    clear();
    store(key_a, 4, 42, Bound::None, move_a);
    check(hashfull_permille() == 0 && !probe(key_a).found,
          "none bound is not stored");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "tt_test passed\n";
  return 0;
}
