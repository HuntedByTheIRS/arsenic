#include <iostream>
#include <string_view>

#include "trioxide/simd.hpp"

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace trioxide::simd;

  check(select_isa(Features{}) == Isa::Scalar, "empty features select scalar");
  check(select_isa(Features{.sse41 = true}) == Isa::Sse41,
        "sse4.1 selects sse41");
  check(select_isa(Features{.avx2 = true}) == Isa::Avx2,
        "avx2 selects avx2");
  check(select_isa(Features{.neon = true}) == Isa::Neon,
        "neon selects neon");
  check(select_isa(Features{.sse41 = true, .avx2 = true}) == Isa::Avx2,
        "avx2 outranks sse4.1");
  check(select_isa(Features{.sse41 = true, .neon = true}) == Isa::Neon,
        "neon outranks sse4.1");

  check(std::string_view(isa_name(Isa::Scalar)) == "scalar",
        "scalar name");
  check(std::string_view(isa_name(Isa::Sse41)) == "sse41", "sse41 name");
  check(std::string_view(isa_name(Isa::Avx2)) == "avx2", "avx2 name");
  check(std::string_view(isa_name(Isa::Neon)) == "neon", "neon name");

  const Features detected = detect_features();
  check(detected.popcnt == features().popcnt, "cached popcount feature");
  check(detected.avx2 == features().avx2, "cached avx2 feature");
  check(active_isa() == select_isa(features()),
        "active isa is the best supported isa");

  return failures == 0 ? 0 : 1;
}
