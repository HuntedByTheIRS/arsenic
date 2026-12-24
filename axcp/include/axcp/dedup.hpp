#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "axcp/record.hpp"

namespace axcp {

// Exact canonical position-key set using 128-bit fingerprints in an
// open-addressed table. The key is the canonical board, castling mask, and
// en passant file. Score and result are ignored.
class PositionKeySet {
 public:
  PositionKeySet();

  void clear();
  bool insert(const Record& record);
  std::size_t size() const { return count_; }

 private:
  struct Slot {
    std::uint64_t first = 0;
    std::uint64_t second = 0;
  };

  void grow();
  static Slot key_of(const Record& record);
  static bool is_empty(const Slot& slot) {
    return slot.first == 0 && slot.second == 0;
  }

  std::vector<Slot> slots_;
  std::size_t count_ = 0;
};

}  // namespace axcp
