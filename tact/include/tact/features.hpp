#pragma once

#include <array>
#include <cstdint>

#include "tact/format.hpp"
#include "trioxide/position.hpp"

namespace tact {

struct ActiveRows {
  std::array<std::uint32_t, schema::kMaxActiveRows> rows{};
  std::uint32_t count = 0;

  void clear() noexcept { count = 0; }

  bool push(std::uint32_t row) noexcept {
    if (count >= rows.size()) {
      return false;
    }
    rows[count++] = row;
    return true;
  }
};

// Extracts the active feature rows for one perspective of the board. A white
// perspective treats white pieces as own and keeps squares as is; a black
// perspective treats black pieces as own and flips the rank.
bool extract_active_rows(const Network& network,
                         const trioxide::position::Position& position,
                         bool white_perspective,
                         ActiveRows& active) noexcept;

}  // namespace tact
