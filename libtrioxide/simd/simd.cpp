#include "trioxide/simd.hpp"

#include <cstdlib>
#include <cstring>

namespace trioxide::simd {

namespace {

bool is_isa_supported(Isa isa, const Features& features) noexcept {
  switch (isa) {
    case Isa::Scalar:
      return true;
    case Isa::Sse41:
      return features.sse41;
    case Isa::Avx2:
      return features.avx2;
    case Isa::Neon:
      return features.neon;
  }
  return false;
}

bool parse_forced_isa(Isa& isa) noexcept {
  const char* value = std::getenv("TRIOXIDE_SIMD_ISA");
  if (value == nullptr) {
    return false;
  }
  if (std::strcmp(value, "scalar") == 0) {
    isa = Isa::Scalar;
    return true;
  }
  if (std::strcmp(value, "sse41") == 0) {
    isa = Isa::Sse41;
    return true;
  }
  if (std::strcmp(value, "avx2") == 0) {
    isa = Isa::Avx2;
    return true;
  }
  if (std::strcmp(value, "neon") == 0) {
    isa = Isa::Neon;
    return true;
  }
  return false;
}

}  // namespace

Features detect_features() noexcept {
  Features detected;
#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  detected.sse41 = __builtin_cpu_supports("sse4.1");
  detected.popcnt = __builtin_cpu_supports("popcnt");
  detected.avx2 = __builtin_cpu_supports("avx2");
  detected.bmi2 = __builtin_cpu_supports("bmi2");
#endif
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
  detected.neon = true;
#endif
  return detected;
}

const Features& features() noexcept {
  static const Features detected = detect_features();
  return detected;
}

Isa select_isa(const Features& detected) noexcept {
  if (detected.avx2) {
    return Isa::Avx2;
  }
  if (detected.neon) {
    return Isa::Neon;
  }
  if (detected.sse41) {
    return Isa::Sse41;
  }
  return Isa::Scalar;
}

Isa active_isa() noexcept {
  static const Isa selected = [] {
    const Features& detected = features();
    Isa requested = Isa::Scalar;
    if (parse_forced_isa(requested) &&
        is_isa_supported(requested, detected)) {
      return requested;
    }
    return select_isa(detected);
  }();
  return selected;
}

const char* isa_name(Isa isa) noexcept {
  switch (isa) {
    case Isa::Scalar:
      return "scalar";
    case Isa::Sse41:
      return "sse41";
    case Isa::Avx2:
      return "avx2";
    case Isa::Neon:
      return "neon";
  }
  return "scalar";
}

}  // namespace trioxide::simd
