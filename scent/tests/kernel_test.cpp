#include <algorithm>
#include <cstdint>
#include <iostream>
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

int main() {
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
  }
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "scent kernel_test passed (" << active_kernel_name() << ")\n";
  return 0;
}
