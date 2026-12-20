#pragma once

#include <cstdint>

namespace trioxide::simd {

struct Features {
  bool sse41 = false;
  bool popcnt = false;
  bool avx2 = false;
  bool bmi2 = false;
  bool neon = false;
};

enum class Isa : std::uint8_t { Scalar, Sse41, Avx2, Neon };

Features detect_features() noexcept;
const Features& features() noexcept;
Isa select_isa(const Features& features) noexcept;
Isa active_isa() noexcept;
const char* isa_name(Isa isa) noexcept;

}  // namespace trioxide::simd
