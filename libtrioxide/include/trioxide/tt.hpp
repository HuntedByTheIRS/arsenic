#pragma once

#include <cstddef>
#include <cstdint>

#include "trioxide/move.hpp"
#include "trioxide/types.hpp"

namespace trioxide::tt {

enum class Bound : std::uint8_t {
  None = 0,
  Exact = 1,
  Lower = 2,
  Upper = 3,
};

struct Probe {
  bool found = false;
  types::Score score = 0;
  types::Score eval = 0;
  bool has_eval = false;
  bool is_pv = false;
  types::Depth depth = 0;
  Bound bound = Bound::None;
  move::Move best_move;
};

// The table is a single module-level table. Probes and stores are safe to call
// from several threads at once. Resizing and clearing expect no active probes
// or stores. Sizes are in megabytes; zero disables storage.
void set_hash_size(std::size_t megabytes) noexcept;
void clear() noexcept;
void new_generation() noexcept;
std::uint64_t hashfull_permille() noexcept;
Probe probe(types::Key key) noexcept;
void store(types::Key key, types::Depth depth, types::Score score, Bound bound,
           move::Move best_move, types::Score static_eval = 0,
           bool is_pv = false, bool has_eval = false) noexcept;

}  // namespace trioxide::tt
