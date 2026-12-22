#pragma once

#include <cstddef>
#include <cstdint>

#include "arsp/arithmetic.hpp"

namespace arsp {

template <typename Allowed>
void encode_symbol(ArithmeticEncoder& encoder, const std::uint16_t* frequencies,
                   std::size_t alphabet, std::uint32_t symbol,
                   Allowed&& allowed) {
  std::uint32_t total = 0;
  std::uint32_t cumulative = 0;
  for (std::size_t candidate = 0; candidate < alphabet; ++candidate) {
    if (!allowed(candidate)) {
      continue;
    }
    if (candidate < symbol) {
      cumulative += frequencies[candidate];
    }
    total += frequencies[candidate];
  }
  encoder.encode(cumulative, cumulative + frequencies[symbol], total);
}

template <typename Allowed>
std::uint32_t decode_symbol(ArithmeticDecoder& decoder,
                            const std::uint16_t* frequencies,
                            std::size_t alphabet, Allowed&& allowed) {
  std::uint32_t total = 0;
  for (std::size_t candidate = 0; candidate < alphabet; ++candidate) {
    if (allowed(candidate)) {
      total += frequencies[candidate];
    }
  }
  const std::uint32_t target = decoder.decode_target(total);
  std::uint32_t cumulative = 0;
  for (std::size_t candidate = 0; candidate < alphabet; ++candidate) {
    if (!allowed(candidate)) {
      continue;
    }
    const std::uint32_t next = cumulative + frequencies[candidate];
    if (target < next) {
      decoder.consume(cumulative, next, total);
      return static_cast<std::uint32_t>(candidate);
    }
    cumulative = next;
  }
  return 0;
}

}  // namespace arsp
