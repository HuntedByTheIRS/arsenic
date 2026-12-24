#include "axcp/dedup.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "axcp/record.hpp"

namespace axcp {

namespace {

constexpr std::size_t kInitialSlots = 1024;

std::uint64_t mix64(std::uint64_t value) {
  value ^= value >> 30;
  value *= 0xbf58476d1ce4e5b9ull;
  value ^= value >> 27;
  value *= 0x94d049bb133111ebull;
  value ^= value >> 31;
  return value;
}

}  // namespace

PositionKeySet::PositionKeySet() : slots_(kInitialSlots) {}

void PositionKeySet::clear() {
  for (Slot& slot : slots_) {
    slot.first = 0;
    slot.second = 0;
  }
  count_ = 0;
}

PositionKeySet::Slot PositionKeySet::key_of(const Record& record) {
  std::uint64_t first = 0x9e3779b97f4a7c15ull;
  std::uint64_t second = 0xd1b54a32d192ed03ull;
  for (std::size_t square = 0; square < record.board.size(); ++square) {
    const std::uint64_t value =
        static_cast<std::uint64_t>(square + 1) * 0x100000001b3ull +
        record.board[square];
    first = mix64(first ^ value);
    second = mix64(second + value * 0x94d049bb133111ebull);
  }
  const std::uint64_t extras =
      (static_cast<std::uint64_t>(record.castling) << 8) |
      static_cast<std::uint64_t>(
          static_cast<std::uint8_t>(record.ep_file + 1));
  first = mix64(first ^ extras);
  second = mix64(second ^ (extras + 0x9e3779b97f4a7c15ull));
  if (first == 0 && second == 0) {
    first = 1;
  }
  return Slot{first, second};
}

void PositionKeySet::grow() {
  std::vector<Slot> old = std::move(slots_);
  slots_.assign(old.size() * 2, Slot{});
  count_ = 0;
  const std::size_t mask = slots_.size() - 1;
  for (const Slot& slot : old) {
    if (is_empty(slot)) {
      continue;
    }
    std::size_t index =
        static_cast<std::size_t>(slot.first ^ (slot.second >> 17)) & mask;
    while (!is_empty(slots_[index])) {
      index = (index + 1) & mask;
    }
    slots_[index] = slot;
    ++count_;
  }
}

bool PositionKeySet::insert(const Record& record) {
  if ((count_ + 1) * 10 >= slots_.size() * 7) {
    grow();
  }
  const Slot key = key_of(record);
  const std::size_t mask = slots_.size() - 1;
  std::size_t index =
      static_cast<std::size_t>(key.first ^ (key.second >> 17)) & mask;
  while (true) {
    Slot& slot = slots_[index];
    if (is_empty(slot)) {
      slot = key;
      ++count_;
      return true;
    }
    if (slot.first == key.first && slot.second == key.second) {
      return false;
    }
    index = (index + 1) & mask;
  }
}

}  // namespace axcp
