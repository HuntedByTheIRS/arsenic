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
  // Low 48 bits of the key alongside the packed score. A 48-bit signature
  // keeps the whole entry at 16 bytes so a four-entry bucket fits one cache
  // line, matching the replacement capacity of the former 24-byte layout.
  std::uint64_t key_score = 0;
  // Bits 0..15 eval, 16..31 depth, 32..63 packed move/bound/pv/age/eval flag.
  std::uint64_t eval_depth_move = 0;
};

static_assert(sizeof(Entry) == 16);

std::uint64_t load_entry_word(const std::uint64_t& word) noexcept {
  return std::atomic_ref<std::uint64_t>(
             const_cast<std::uint64_t&>(word))
      .load(std::memory_order_relaxed);
}

void store_entry_word(std::uint64_t& word, std::uint64_t value) noexcept {
  std::atomic_ref<std::uint64_t>(word).store(value,
                                             std::memory_order_relaxed);
}

Entry load_entry(const Entry& entry) noexcept {
  return Entry{load_entry_word(entry.key_score),
               load_entry_word(entry.eval_depth_move)};
}

void store_entry(Entry& target, const Entry& value) noexcept {
  store_entry_word(target.key_score, value.key_score);
  store_entry_word(target.eval_depth_move, value.eval_depth_move);
}

constexpr std::uint64_t kKeyMask = (std::uint64_t{1} << 48) - 1;
constexpr std::size_t kEntriesPerMegabyteDivisor = 24;

std::uint32_t entry_move_info(const Entry& entry) noexcept {
  return static_cast<std::uint32_t>(entry.eval_depth_move >> 32);
}

std::int16_t entry_score(const Entry& entry) noexcept {
  return static_cast<std::int16_t>(entry.key_score >> 48);
}

std::int16_t entry_eval(const Entry& entry) noexcept {
  return static_cast<std::int16_t>(entry.eval_depth_move & 0xFFFFu);
}

std::int16_t entry_depth(const Entry& entry) noexcept {
  return static_cast<std::int16_t>((entry.eval_depth_move >> 16) & 0xFFFFu);
}

std::uint64_t entry_signature(const Entry& entry) noexcept {
  return entry.key_score & kKeyMask;
}

constexpr std::uint32_t kMoveBits = 19;
constexpr std::uint32_t kMoveMask = (1u << kMoveBits) - 1u;
constexpr int kBoundShift = 19;
constexpr int kPvShift = 21;
constexpr int kAgeShift = 22;
constexpr int kEvalValidShift = 31;
constexpr std::uint32_t kAgeMask = 0x1FFu;

std::uint32_t pack_move(move::Move best_move) noexcept {
  const std::uint32_t raw = best_move.raw();
  const std::uint32_t from = raw & 0x3Fu;
  const std::uint32_t to = (raw >> 6) & 0x3Fu;
  const std::uint32_t promotion = (raw >> 12) & 0x07u;
  const std::uint32_t flags = (raw >> 16) & 0x0Fu;
  return from | (to << 6) | (promotion << 12) | (flags << 15);
}

std::uint32_t pack_move_info(move::Move best_move, Bound bound, bool is_pv,
                             std::uint32_t age, bool has_eval) noexcept {
  return pack_move(best_move) |
         (static_cast<std::uint32_t>(bound) << kBoundShift) |
         (static_cast<std::uint32_t>(is_pv ? 1u : 0u) << kPvShift) |
         ((age & kAgeMask) << kAgeShift) |
         (static_cast<std::uint32_t>(has_eval ? 1u : 0u) << kEvalValidShift);
}

Bound unpack_bound(std::uint32_t move_info) noexcept {
  return static_cast<Bound>((move_info >> kBoundShift) & 0x03u);
}

bool unpack_pv(std::uint32_t move_info) noexcept {
  return ((move_info >> kPvShift) & 0x01u) != 0;
}

std::uint32_t unpack_age(std::uint32_t move_info) noexcept {
  return (move_info >> kAgeShift) & kAgeMask;
}

bool unpack_has_eval(std::uint32_t move_info) noexcept {
  return ((move_info >> kEvalValidShift) & 0x01u) != 0;
}

move::Move unpack_move(std::uint32_t move_info) noexcept {
  const std::uint32_t raw = move_info & kMoveMask;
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
  const auto flags =
      static_cast<move::MoveFlags>((raw >> 15) & 0x0Fu);
  return move::Move(from, to, promotion, flags);
}

Entry make_entry(Key key, std::int16_t depth, Score score, Bound bound,
                 move::Move best_move, Score static_eval, bool is_pv,
                 bool has_eval, std::uint32_t age) noexcept {
  Entry entry;
  const auto stored_score = static_cast<std::uint16_t>(static_cast<std::int16_t>(
      std::clamp<Score>(score, static_cast<Score>(-32768),
                        static_cast<Score>(32767))));
  const auto stored_eval = static_cast<std::uint16_t>(static_cast<std::int16_t>(
      std::clamp<Score>(static_eval, static_cast<Score>(-32768),
                        static_cast<Score>(32767))));
  const std::uint32_t move_info =
      pack_move_info(best_move, bound, is_pv, age, has_eval);
  entry.key_score =
      (static_cast<std::uint64_t>(key) & kKeyMask) |
      (static_cast<std::uint64_t>(stored_score) << 48);
  entry.eval_depth_move =
      static_cast<std::uint64_t>(stored_eval) |
      (static_cast<std::uint64_t>(static_cast<std::uint16_t>(depth)) << 16) |
      (static_cast<std::uint64_t>(move_info) << 32);
  return entry;
}

struct Table {
  std::unique_ptr<Entry[]> entries;
  std::unique_ptr<std::atomic_flag[]> locks;
  std::size_t entries_count = 0;
  std::size_t buckets = 0;
  std::atomic<std::uint64_t> occupied{0};
  std::atomic<std::uint32_t> age{0};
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
  const std::size_t count = bytes / kEntriesPerMegabyteDivisor;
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
    t.age.store(0, std::memory_order_relaxed);
    return true;
  } catch (...) {
    t.entries.reset();
    t.locks.reset();
    t.entries_count = 0;
    t.buckets = 0;
    t.occupied.store(0, std::memory_order_relaxed);
    t.age.store(0, std::memory_order_relaxed);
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

int entry_value(const Entry& entry, std::uint32_t current_age) noexcept {
  const std::uint32_t move_info = entry_move_info(entry);
  const Bound bound = unpack_bound(move_info);
  const int exact = bound == Bound::Exact ? 2 : 0;
  const int has_move = (move_info & kMoveMask) == 0 ? 0 : 1;
  const int pv = unpack_pv(move_info) ? 1 : 0;
  const std::uint32_t age_distance =
      (current_age + kAgeMask + 1u - unpack_age(move_info)) &
      kAgeMask;
  const int base =
      static_cast<int>(entry_depth(entry)) * 4 + exact + has_move;
  return base * 16 + pv * 8 -
         static_cast<int>(std::min<std::uint32_t>(age_distance, 15u));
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
  t.age.store(0, std::memory_order_relaxed);
}

void new_generation() noexcept {
  Table& t = table();
  std::uint32_t age = t.age.load(std::memory_order_relaxed);
  age = (age + 1u) & kAgeMask;
  t.age.store(age, std::memory_order_relaxed);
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
  const Key signature = key & static_cast<Key>(kKeyMask);
  for (std::size_t i = 0; i < kBucketSize; ++i) {
    const Entry entry = load_entry(t.entries[base + i]);
    const std::uint32_t move_info = entry_move_info(entry);
    const Bound bound = unpack_bound(move_info);
    if (bound != Bound::None && entry_signature(entry) == signature) {
      result.found = true;
      result.score = entry_score(entry);
      result.eval = entry_eval(entry);
      result.has_eval = unpack_has_eval(move_info);
      result.is_pv = unpack_pv(move_info);
      result.depth = static_cast<Depth>(entry_depth(entry));
      result.bound = bound;
      result.best_move = unpack_move(move_info);
      return result;
    }
  }
  return result;
}

void prefetch(Key key) noexcept {
  Table& t = table();
  if (t.buckets == 0 || t.entries == nullptr) {
    return;
  }
  const std::size_t bucket = bucket_of(t, key);
  __builtin_prefetch(&t.entries[bucket * kBucketSize], 0, 3);
}

void store(Key key, Depth depth, Score score, Bound bound,
           move::Move best_move, Score static_eval, bool is_pv,
           bool has_eval) noexcept {
  Table& t = table();
  ensure_allocated(t);
  if (t.buckets == 0 || bound == Bound::None) {
    return;
  }
  const std::int16_t stored_depth = static_cast<std::int16_t>(
      std::clamp(depth, static_cast<Depth>(-32768), static_cast<Depth>(32767)));
  const std::uint32_t age = t.age.load(std::memory_order_relaxed) & kAgeMask;
  const Entry candidate = make_entry(key, stored_depth, score, bound, best_move,
                                     static_eval, is_pv, has_eval, age);
  const std::size_t bucket = bucket_of(t, key);
  const std::size_t base = bucket * kBucketSize;
  BucketGuard guard(t.locks[bucket]);
  const std::uint32_t current_age =
      t.age.load(std::memory_order_relaxed) & kAgeMask;

  std::size_t victim = base;
  int victim_value = entry_value(load_entry(t.entries[base]), current_age);
  const Key candidate_signature = entry_signature(candidate);
  for (std::size_t i = 0; i < kBucketSize; ++i) {
    const Entry entry = load_entry(t.entries[base + i]);
    if (unpack_bound(entry_move_info(entry)) == Bound::None) {
      store_entry(t.entries[base + i], candidate);
      t.occupied.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (entry_signature(entry) == candidate_signature) {
      if (entry_value(candidate, current_age) >=
          entry_value(entry, current_age)) {
        store_entry(t.entries[base + i], candidate);
      }
      return;
    }
    const int value = entry_value(entry, current_age);
    if (value < victim_value) {
      victim_value = value;
      victim = base + i;
    }
  }

  if (entry_value(candidate, current_age) >= victim_value) {
    store_entry(t.entries[victim], candidate);
  }
}

}  // namespace trioxide::tt
