#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "../src/kernels.hpp"

namespace {

int failures = 0;

void check(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

std::int32_t reference_dual_output(const std::int32_t* stm,
                                   const std::int32_t* ntm,
                                   const std::int16_t* weights, int hidden,
                                   std::int32_t output_bias,
                                   std::uint32_t eval_scale_q8,
                                   std::int32_t bound) {
  const auto activate = [](std::int32_t value) {
    const std::int32_t clamped = std::clamp(value, 0, 255);
    return static_cast<std::int64_t>(clamped) * clamped;
  };
  std::int64_t total = 0;
  for (int index = 0; index < hidden; ++index) {
    total += activate(stm[index]) * weights[index];
    total += activate(ntm[index]) * weights[hidden + index];
  }
  total /= 255;
  total += output_bias;
  total *= static_cast<std::int64_t>(eval_scale_q8);
  total /= 255 * 64 * 256;
  const std::int64_t clamped =
      std::clamp(total, -static_cast<std::int64_t>(bound),
                 static_cast<std::int64_t>(bound));
  return static_cast<std::int32_t>(clamped);
}

std::uint32_t next_random(std::uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return state;
}

}  // namespace

void run_checks() {
  using namespace scent::kernels;
  const std::vector<int> hidden_sizes = {1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 64, 65, 96, 128};
  const std::vector<std::int32_t> scales = {0, 400 * 256, 271 * 256 + 128};
  const std::vector<std::int32_t> biases = {0, 1234, -5678};
  const std::vector<std::int32_t> bounds = {1, 60, 1000, 100000};
  std::uint32_t state = 7;
  for (const int hidden : hidden_sizes) {
    std::vector<std::int32_t> stm(static_cast<std::size_t>(hidden));
    std::vector<std::int32_t> ntm(static_cast<std::size_t>(hidden));
    for (int index = 0; index < hidden; ++index) {
      const std::int32_t a = static_cast<std::int32_t>(next_random(state) % 400);
      const std::int32_t b = static_cast<std::int32_t>(next_random(state) % 400);
      stm[static_cast<std::size_t>(index)] = a - 100;
      ntm[static_cast<std::size_t>(index)] = b - 100;
    }
    for (const bool narrow : {true, false}) {
      std::vector<std::int16_t> weights(static_cast<std::size_t>(2) * hidden);
      for (int index = 0; index < 2 * hidden; ++index) {
        if (narrow) {
          weights[static_cast<std::size_t>(index)] =
              static_cast<std::int16_t>(
                  static_cast<int>(next_random(state) % 255) - 127);
        } else {
          weights[static_cast<std::size_t>(index)] =
              static_cast<std::int16_t>(
                  static_cast<int>(next_random(state) % 40001) - 20000);
        }
      }
      for (const std::int32_t scale : scales) {
        for (const std::int32_t bias : biases) {
          for (const std::int32_t bound : bounds) {
            const std::int32_t expected = reference_dual_output(
                stm.data(), ntm.data(), weights.data(), hidden, bias,
                static_cast<std::uint32_t>(scale), bound);
            const std::int32_t actual = dual_output(
                stm.data(), ntm.data(), weights.data(), hidden, bias,
                static_cast<std::uint32_t>(scale), bound, narrow);
            check(actual == expected, "dual_output matches scalar reference");
          }
        }
      }
    }
    std::vector<std::int32_t> dst(static_cast<std::size_t>(hidden));
    std::vector<std::int32_t> expected(static_cast<std::size_t>(hidden));
    std::vector<std::int16_t> row(static_cast<std::size_t>(hidden));
    for (int index = 0; index < hidden; ++index) {
      dst[static_cast<std::size_t>(index)] =
          static_cast<std::int32_t>(next_random(state) % 10000) - 5000;
      expected[static_cast<std::size_t>(index)] = dst[static_cast<std::size_t>(index)];
      row[static_cast<std::size_t>(index)] =
          static_cast<std::int16_t>(
              static_cast<int>(next_random(state) % 40001) - 20000);
    }
    add_row(dst.data(), row.data(), hidden);
    for (int index = 0; index < hidden; ++index) {
      expected[static_cast<std::size_t>(index)] += row[static_cast<std::size_t>(index)];
    }
    check(dst == expected, "add_row matches scalar reference");
    subtract_row(dst.data(), row.data(), hidden);
    for (int index = 0; index < hidden; ++index) {
      expected[static_cast<std::size_t>(index)] -= row[static_cast<std::size_t>(index)];
    }
    check(dst == expected, "subtract_row matches scalar reference");
    std::vector<std::int16_t> stm16(static_cast<std::size_t>(hidden));
    std::vector<std::int16_t> ntm16(static_cast<std::size_t>(hidden));
    for (int index = 0; index < hidden; ++index) {
      stm16[static_cast<std::size_t>(index)] = static_cast<std::int16_t>(
          stm[static_cast<std::size_t>(index)]);
      ntm16[static_cast<std::size_t>(index)] = static_cast<std::int16_t>(
          ntm[static_cast<std::size_t>(index)]);
    }
    for (const bool narrow : {true, false}) {
      std::vector<std::int16_t> weights(static_cast<std::size_t>(2) * hidden);
      for (int index = 0; index < 2 * hidden; ++index) {
        if (narrow) {
          weights[static_cast<std::size_t>(index)] =
              static_cast<std::int16_t>(
                  static_cast<int>(next_random(state) % 255) - 127);
        } else {
          weights[static_cast<std::size_t>(index)] =
              static_cast<std::int16_t>(
                  static_cast<int>(next_random(state) % 40001) - 20000);
        }
      }
      for (const std::int32_t scale : scales) {
        for (const std::int32_t bias : biases) {
          for (const std::int32_t bound : bounds) {
            const std::int32_t expected_output = reference_dual_output(
                stm.data(), ntm.data(), weights.data(), hidden, bias,
                static_cast<std::uint32_t>(scale), bound);
            const std::int32_t actual_output = dual_output16(
                stm16.data(), ntm16.data(), weights.data(), hidden, bias,
                static_cast<std::uint32_t>(scale), bound, narrow);
            check(actual_output == expected_output,
                  "dual_output16 matches scalar reference");
          }
        }
      }
    }
    std::vector<std::int16_t> dst16(static_cast<std::size_t>(hidden));
    std::vector<std::int16_t> expected16(static_cast<std::size_t>(hidden));
    std::vector<std::int16_t> row16(static_cast<std::size_t>(hidden));
    for (int index = 0; index < hidden; ++index) {
      dst16[static_cast<std::size_t>(index)] = static_cast<std::int16_t>(
          static_cast<int>(next_random(state) % 10000) - 5000);
      expected16[static_cast<std::size_t>(index)] =
          dst16[static_cast<std::size_t>(index)];
      row16[static_cast<std::size_t>(index)] = static_cast<std::int16_t>(
          static_cast<int>(next_random(state) % 4001) - 2000);
    }
    add_row16(dst16.data(), row16.data(), hidden);
    for (int index = 0; index < hidden; ++index) {
      expected16[static_cast<std::size_t>(index)] =
          static_cast<std::int16_t>(
              expected16[static_cast<std::size_t>(index)] +
              row16[static_cast<std::size_t>(index)]);
    }
    check(dst16 == expected16, "add_row16 matches scalar reference");
    subtract_row16(dst16.data(), row16.data(), hidden);
    for (int index = 0; index < hidden; ++index) {
      expected16[static_cast<std::size_t>(index)] =
          static_cast<std::int16_t>(
              expected16[static_cast<std::size_t>(index)] -
              row16[static_cast<std::size_t>(index)]);
    }
    check(dst16 == expected16, "subtract_row16 matches scalar reference");
    std::vector<std::int16_t> copy_src(static_cast<std::size_t>(hidden));
    for (int index = 0; index < hidden; ++index) {
      copy_src[static_cast<std::size_t>(index)] = static_cast<std::int16_t>(
          static_cast<int>(next_random(state) % 2001) - 1000);
    }
    std::vector<std::int16_t> copy_dst(static_cast<std::size_t>(hidden));
    std::vector<std::int16_t> copy_expected(static_cast<std::size_t>(hidden));
    const std::int16_t* rows[3] = {row16.data(), dst16.data(), row16.data()};
    const std::int8_t signs[3] = {1, -1, 1};
    copy_add_rows16(copy_dst.data(), copy_src.data(), rows, signs, 3, hidden);
    for (int index = 0; index < hidden; ++index) {
      copy_expected[static_cast<std::size_t>(index)] =
          static_cast<std::int16_t>(
              static_cast<int>(copy_src[static_cast<std::size_t>(index)]) +
              static_cast<int>(row16[static_cast<std::size_t>(index)]) -
              static_cast<int>(dst16[static_cast<std::size_t>(index)]) +
              static_cast<int>(row16[static_cast<std::size_t>(index)]));
    }
    check(copy_dst == copy_expected,
          "copy_add_rows16 matches scalar reference");
  }
  // Saturated activations at the int8 weight limit: catches int32 lane
  // overflow in the fast kernels at large hidden widths.
  const std::vector<int> stress_hidden = {256, 257, 512, 513, 768, 1024};
  for (const int hidden : stress_hidden) {
    std::vector<std::int32_t> stm(static_cast<std::size_t>(hidden), 255);
    std::vector<std::int32_t> ntm(static_cast<std::size_t>(hidden), 255);
    std::vector<std::int16_t> weights(static_cast<std::size_t>(2) * hidden, 127);
    const std::int32_t expected = reference_dual_output(
        stm.data(), ntm.data(), weights.data(), hidden, 0, 400u * 256u,
        10000000);
    const std::int32_t actual = dual_output(
        stm.data(), ntm.data(), weights.data(), hidden, 0, 400u * 256u,
        10000000, true);
    check(actual == expected,
          "saturated narrow weights match scalar reference");
    std::vector<std::int16_t> stm16(static_cast<std::size_t>(hidden), 255);
    std::vector<std::int16_t> ntm16(static_cast<std::size_t>(hidden), 255);
    const std::int32_t actual16 = dual_output16(
        stm16.data(), ntm16.data(), weights.data(), hidden, 0, 400u * 256u,
        10000000, true);
    check(actual16 == expected,
          "saturated narrow weights match scalar reference (int16)");
  }
}

int main() {
  using namespace scent::kernels;
  const char* const isas[] = {"scalar", "sse41", "avx2", "neon"};
  std::string tested;
  for (const char* isa : isas) {
    if (!set_test_isa(isa)) {
      continue;
    }
    run_checks();
    if (!tested.empty()) {
      tested += ",";
    }
    tested += isa;
  }
  set_test_isa(nullptr);
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent kernel_test passed (" << tested << ")\n";
  return 0;
}
