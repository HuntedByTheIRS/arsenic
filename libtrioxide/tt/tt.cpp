#include "trioxide/tt.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

#include "trioxide/move.hpp"
#include "trioxide/types.hpp"

namespace trioxide::tt {

namespace {

using types::Depth;
using types::Key;
using types::Score;

constexpr std::size_t kDefaultSizeMb = 4;
constexpr std::size_t kBucketSize = 4;

struct Entry {
  Key key = 0;
  std::int16_t score = 0;
  std::int16_t depth = 0;
  std::uint32_t move_bound = 0;
};

static_assert(sizeof(Entry) == 16);

constexpr std::uint32_t kMoveMask = 0x00FFFFFFu;
constexpr int kBoundShift = 24;

std::uint32_t pack_move_bound(move::Move best_move, Bound bound) noexcept {
  return (best_move.raw() & kMoveMask) |
         (static_cast<std::uint32_t>(bound) << kBoundShift);
}

Bound unpack_bound(std::uint32_t move_bound) noexcept {
  return static_cast<Bound>((move_bound >> kBoundShift) & 0x03u);
}

move::Move unpack_move(std::uint32_t move_bound) noexcept {
  const std::uint32_t raw = move_bound & kMoveMask;
  const auto from = static_cast<types::Square>(raw & 0x3Fu);
  const auto to = static_cast<types::Square>((raw >> 6) & 0x3Fu);
  types::PieceType promotion = types::PieceType::None;
  switch ((raw >> 12) & 0x07u) {
    case 1:
      promotion = types::PieceType::Knight;
      break;
    case 2:
      promotion = types::PieceType::Bishop;
      break;
    case 3:
      promotion = types::PieceType::Rook;
      break;
    case 4:
      promotion = types::PieceType::Queen;
      break;
    default:
      break;
  }
  const auto flags = static_cast<move::MoveFlags>((raw >> 16) & 0xFFu);
  return move::Move(from, to, promotion, flags);
}

Entry make_entry(Key key, std::int16_t depth, Score score, Bound bound,
                 move::Move best_move) noexcept {
  Entry entry;
  entry.key = key;
  entry.score = static_cast<std::int16_t>(
      std::clamp<Score>(score, static_cast<Score>(-32768),
                        static_cast<Score>(32767)));
  entry.depth = depth;
  entry.move_bound = pack_move_bound(best_move, bound);
  return entry;
}

struct Table {
  std::unique_ptr<Entry[]> entries;
  std::unique_ptr<std::atomic_flag[]> locks;
  std::size_t entries_count = 0;
  std::size_t buckets = 0;
  std::atomic<std::uint64_t> occupied{0};
  std::atomic<bool> initialized{false};
  std::mutex init_mutex;
};

class BucketGuard {
 public:
  explicit BucketGuard(std::atomic_flag& flag) noexcept : flag_(&flag) {
    while (flag_->test_and_set(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }

  ~BucketGuard() { flag_->clear(std::memory_order_release); }

  BucketGuard(const BucketGuard&) = delete;
  BucketGuard& operator=(const BucketGuard&) = delete;

 private:
  std::atomic_flag* flag_;
};

Table& table() {
  static Table instance;
  return instance;
}

std::size_t entries_for_megabytes(std::size_t megabytes) noexcept {
  const std::size_t bytes = megabytes * 1024ULL * 1024ULL;
  const std::size_t count = bytes / sizeof(Entry);
  return count - (count % kBucketSize);
}

bool allocate_storage(Table& t, std::size_t count) noexcept {
  try {
    std::unique_ptr<Entry[]> entries = std::make_unique<Entry[]>(count);
    const std::size_t buckets = count / kBucketSize;
    std::unique_ptr<std::atomic_flag[]> locks;
    if (buckets > 0) {
      locks = std::make_unique<std::atomic_flag[]>(buckets);
      for (std::size_t i = 0; i < buckets; ++i) {
        locks[i].clear(std::memory_order_relaxed);
      }
    }
    t.entries = std::move(entries);
    t.locks = std::move(locks);
    t.entries_count = count;
    t.buckets = buckets;
    t.occupied.store(0, std::memory_order_relaxed);
    return true;
  } catch (...) {
    t.entries.reset();
    t.locks.reset();
    t.entries_count = 0;
    t.buckets = 0;
    t.occupied.store(0, std::memory_order_relaxed);
    return false;
  }
}

void ensure_allocated(Table& t) noexcept {
  if (t.initialized.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> lock(t.init_mutex);
  if (t.initialized.load(std::memory_order_relaxed)) {
    return;
  }
  allocate_storage(t, entries_for_megabytes(kDefaultSizeMb));
  t.initialized.store(true, std::memory_order_release);
}

int entry_value(const Entry& entry) noexcept {
  const Bound bound = unpack_bound(entry.move_bound);
  const int exact = bound == Bound::Exact ? 2 : 0;
  const int has_move = (entry.move_bound & kMoveMask) == 0 ? 0 : 1;
  return static_cast<int>(entry.depth) * 4 + exact + has_move;
}

std::size_t bucket_of(const Table& t, Key key) noexcept {
  const Key mixed = key * 0x9E3779B97F4A7C15ULL;
  const std::uint32_t high = static_cast<std::uint32_t>(mixed >> 32);
  return static_cast<std::size_t>(
      (static_cast<std::uint64_t>(high) * t.buckets) >> 32);
}

}  // namespace

void set_hash_size(std::size_t megabytes) noexcept {
  Table& t = table();
  std::lock_guard<std::mutex> lock(t.init_mutex);
  allocate_storage(t, entries_for_megabytes(megabytes));
  t.initialized.store(true, std::memory_order_release);
}

void clear() noexcept {
  Table& t = table();
  std::lock_guard<std::mutex> lock(t.init_mutex);
  if (t.entries != nullptr) {
    std::fill_n(t.entries.get(), t.entries_count, Entry{});
  }
  t.occupied.store(0, std::memory_order_relaxed);
}

std::uint64_t hashfull_permille() noexcept {
  Table& t = table();
  const std::uint64_t count = t.entries_count;
  const std::uint64_t occupied = t.occupied.load(std::memory_order_relaxed);
  if (count == 0 || occupied == 0) {
    return 0;
  }
  const std::uint64_t permille = (occupied * 1000ULL + count - 1ULL) / count;
  return std::min<std::uint64_t>(permille, 1000);
}

Probe probe(Key key) noexcept {
  Table& t = table();
  ensure_allocated(t);
  Probe result;
  if (t.buckets == 0) {
    return result;
  }
  const std::size_t bucket = bucket_of(t, key);
  const std::size_t base = bucket * kBucketSize;
  BucketGuard guard(t.locks[bucket]);
  for (std::size_t i = 0; i < kBucketSize; ++i) {
    const Entry& entry = t.entries[base + i];
    const Bound bound = unpack_bound(entry.move_bound);
    if (bound != Bound::None && entry.key == key) {
      result.found = true;
      result.score = entry.score;
      result.depth = static_cast<Depth>(entry.depth);
      result.bound = bound;
      result.best_move = unpack_move(entry.move_bound);
      return result;
    }
  }
  return result;
}

void store(Key key, Depth depth, Score score, Bound bound,
           move::Move best_move) noexcept {
  Table& t = table();
  ensure_allocated(t);
  if (t.buckets == 0 || bound == Bound::None) {
    return;
  }
  const std::int16_t stored_depth = static_cast<std::int16_t>(
      std::clamp(depth, static_cast<Depth>(-32768), static_cast<Depth>(32767)));
  const Entry candidate = make_entry(key, stored_depth, score, bound, best_move);
  const std::size_t bucket = bucket_of(t, key);
  const std::size_t base = bucket * kBucketSize;
  BucketGuard guard(t.locks[bucket]);

  std::size_t victim = base;
  int victim_value = entry_value(t.entries[base]);
  for (std::size_t i = 0; i < kBucketSize; ++i) {
    Entry& entry = t.entries[base + i];
    if (unpack_bound(entry.move_bound) == Bound::None) {
      entry = candidate;
      t.occupied.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (entry.key == key) {
      if (entry_value(candidate) >= entry_value(entry)) {
        entry = candidate;
      }
      return;
    }
    const int value = entry_value(entry);
    if (value < victim_value) {
      victim_value = value;
      victim = base + i;
    }
  }

  if (entry_value(candidate) >= victim_value) {
    t.entries[victim] = candidate;
  }
}

}  // namespace trioxide::tt
