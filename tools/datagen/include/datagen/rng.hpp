#pragma once

#include <cstdint>

namespace datagen {

// SplitMix64 gives portable, reproducible pseudo-random numbers from a seed.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) noexcept : state_(seed) {}

  std::uint64_t next_u64() noexcept {
    state_ += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  // Uniform value in [0, bound). Returns 0 when bound is 0 or 1. Uses
  // rejection sampling so the distribution has no modulo bias.
  std::uint64_t below(std::uint64_t bound) noexcept {
    if (bound <= 1) {
      return 0;
    }
    const std::uint64_t threshold = (0ULL - bound) % bound;
    for (;;) {
      const std::uint64_t value = next_u64();
      if (value >= threshold) {
        return value % bound;
      }
    }
  }

 private:
  std::uint64_t state_;
};

inline std::uint64_t mix_seed(std::uint64_t value) noexcept {
  value += 0x9E3779B97F4A7C15ULL;
  value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31);
}

// Derives a per-game seed so every game depends only on the base seed and its
// index, independent of worker scheduling.
inline std::uint64_t derive_game_seed(std::uint64_t base_seed,
                                      std::uint64_t game_index) noexcept {
  return mix_seed(base_seed ^ (game_index * 0xD1B54A32D192ED03ULL));
}

}  // namespace datagen
