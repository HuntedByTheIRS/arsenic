#include <atomic>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <thread>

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

  {
    set_hash_size(1);
    clear();
    constexpr int kThreads = 8;
    constexpr int kIterations = 5000;
    std::atomic<int> mismatches{0};
    std::atomic<int> hits{0};
    std::thread workers[kThreads];
    for (int thread = 0; thread < kThreads; ++thread) {
      workers[thread] = std::thread([thread, &mismatches, &hits]() {
        const Key base = 0x1234567000000000ULL +
                         static_cast<Key>(thread + 1) * 0x1000000ULL;
        const Move move(Square::E2, Square::E4, PieceType::None,
                        MoveFlags::DoublePush);
        for (int i = 0; i < kIterations; ++i) {
          const Key key = base + static_cast<Key>(i);
          const Depth depth = static_cast<Depth>(i % 8 + 1);
          const Score score = static_cast<Score>((i % 2000) - 1000);
          const Bound bound = static_cast<Bound>(1 + (i % 3));
          store(key, depth, score, bound, move);
          const Probe hit = probe(key);
          if (hit.found) {
            hits.fetch_add(1, std::memory_order_relaxed);
            if (hit.depth != depth || hit.score != score ||
                hit.bound != bound || hit.best_move != move) {
              mismatches.fetch_add(1, std::memory_order_relaxed);
            }
          }
          const int other_thread = (thread + 1) % kThreads;
          const Key other = 0x1234567000000000ULL +
                            static_cast<Key>(other_thread + 1) * 0x1000000ULL +
                            static_cast<Key>(i);
          (void)probe(other);
        }
      });
    }
    for (std::thread& worker : workers) {
      worker.join();
    }
    check(mismatches.load() == 0,
          "concurrent probe returns the stored entry fields");
    check(hits.load() > 0, "concurrent probe finds stored entries");
    const std::uint64_t full = hashfull_permille();
    check(full > 0 && full <= 1000,
          "concurrent stores keep occupancy in range");
  }

  {
    set_hash_size(1);
    clear();
    store(key_a, 4, 42, Bound::Exact, move_a, -123, true, true);
    const Probe hit = probe(key_a);
    check(hit.found && hit.eval == -123 && hit.has_eval && hit.is_pv,
          "static eval and pv flag round-trip");
    store(key_b, 4, 43, Bound::Lower, move_b, 0, false, false);
    const Probe plain = probe(key_b);
    check(plain.found && !plain.has_eval && !plain.is_pv,
          "missing eval and pv flags stay clear");
    new_generation();
    new_generation();
    check(probe(key_a).found, "new generation keeps entries probeable");
    clear();
    check(probe(key_a).found == false,
          "clear resets entries after generation changes");
  }

  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "tt_test passed\n";
  return 0;
}
