#include "trioxide/tt.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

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
  Score score = 0;
  move::Move best_move;
  std::int16_t depth = 0;
  Bound bound = Bound::None;
};

struct Table {
  std::vector<Entry> entries;
  std::size_t buckets = 0;
  std::size_t occupied = 0;
  bool initialized = false;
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

void ensure_allocated(Table& t) noexcept {
  if (!t.initialized) {
    t.initialized = true;
    const std::size_t count = entries_for_megabytes(kDefaultSizeMb);
    try {
      t.entries.resize(count);
      t.buckets = count / kBucketSize;
      t.occupied = 0;
    } catch (...) {
      t.entries.clear();
      t.buckets = 0;
      t.occupied = 0;
    }
  }
}

int entry_value(const Entry& entry) noexcept {
  const int exact = entry.bound == Bound::Exact ? 2 : 0;
  const int has_move = entry.best_move.is_null() ? 0 : 1;
  return static_cast<int>(entry.depth) * 4 + exact + has_move;
}

std::size_t bucket_of(Table& t, Key key) noexcept {
  const std::uint64_t mixed =
      key ^ (key >> 29) ^ (key >> 43);
  return static_cast<std::size_t>(mixed & 0xFFFFFFFFULL) % t.buckets;
}

}  // namespace

void set_hash_size(std::size_t megabytes) noexcept {
  Table& t = table();
  t.initialized = true;
  const std::size_t count = entries_for_megabytes(megabytes);
  try {
    std::vector<Entry> fresh(count);
    t.entries.swap(fresh);
    t.buckets = count / kBucketSize;
    t.occupied = 0;
  } catch (...) {
    t.entries.clear();
    t.buckets = 0;
    t.occupied = 0;
  }
}

void clear() noexcept {
  Table& t = table();
  std::fill(t.entries.begin(), t.entries.end(), Entry{});
  t.occupied = 0;
}

std::uint64_t hashfull_permille() noexcept {
  Table& t = table();
  if (t.entries.empty()) {
    return 0;
  }
  return static_cast<std::uint64_t>(t.occupied) * 1000ULL /
         static_cast<std::uint64_t>(t.entries.size());
}

Probe probe(Key key) noexcept {
  Table& t = table();
  ensure_allocated(t);
  Probe result;
  if (t.buckets == 0) {
    return result;
  }
  const std::size_t base = bucket_of(t, key) * kBucketSize;
  for (std::size_t i = 0; i < kBucketSize; ++i) {
    const Entry& entry = t.entries[base + i];
    if (entry.bound != Bound::None && entry.key == key) {
      result.found = true;
      result.score = entry.score;
      result.depth = static_cast<Depth>(entry.depth);
      result.bound = entry.bound;
      result.best_move = entry.best_move;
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
  const std::size_t base = bucket_of(t, key) * kBucketSize;

  std::size_t victim = base;
  int victim_value = entry_value(t.entries[base]);
  for (std::size_t i = 0; i < kBucketSize; ++i) {
    Entry& entry = t.entries[base + i];
    if (entry.bound == Bound::None) {
      entry.key = key;
      entry.score = score;
      entry.best_move = best_move;
      entry.depth = stored_depth;
      entry.bound = bound;
      ++t.occupied;
      return;
    }
    if (entry.key == key) {
      const Entry candidate{key, score, best_move, stored_depth, bound};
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

  const Entry candidate{key, score, best_move, stored_depth, bound};
  if (entry_value(candidate) >= victim_value) {
    t.entries[victim] = candidate;
  }
}

}  // namespace trioxide::tt
