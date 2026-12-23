#include "trioxide/nnue.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "trioxide/simd.hpp"
#include "trioxide/types.hpp"

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TRIOXIDE_HAS_X86_SIMD 1
#else
#define TRIOXIDE_HAS_X86_SIMD 0
#endif

#if TRIOXIDE_HAS_X86_SIMD && defined(__GNUC__) && !defined(__clang__) && \
    __GNUC__ >= 13
#define TRIOXIDE_HAS_AVXVNNI_TARGET 1
#else
#define TRIOXIDE_HAS_AVXVNNI_TARGET 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define TRIOXIDE_HAS_NEON 1
#else
#define TRIOXIDE_HAS_NEON 0
#endif

namespace trioxide::nnue {

namespace {

using types::Color;
using types::Piece;
using types::Score;
using types::Square;

using ResetFn = void (*)(std::int32_t*, const std::int16_t*, int) noexcept;
using RowFn = void (*)(std::int32_t*, const std::int16_t*, int) noexcept;
using EvaluateFn = Score (*)(const Network&, const Accumulator&) noexcept;
using EvaluateDualFn = Score (*)(const Network&, const Accumulator&,
                                 const Accumulator&, int) noexcept;
using UpdateDualFn = void (*)(std::int32_t*, std::int32_t*,
                              const std::int32_t*, const std::int32_t*,
                              const std::int16_t* const*,
                              const std::int16_t* const*, const std::int8_t*,
                              int, int) noexcept;
using Reset16Fn = void (*)(std::int16_t*, const std::int16_t*, int) noexcept;
using UpdateDual16Fn = void (*)(std::int16_t*, std::int16_t*,
                                const std::int16_t*, const std::int16_t*,
                                const std::int16_t* const*,
                                const std::int16_t* const*, const std::int8_t*,
                                int, int) noexcept;
using Evaluate16Fn = Score (*)(const Network&, const Accumulator16&) noexcept;
using EvaluateDual16Fn = Score (*)(const Network&, const Accumulator16&,
                                   const Accumulator16&, int) noexcept;

struct KernelSet {
  ResetFn reset = nullptr;
  RowFn add = nullptr;
  RowFn subtract = nullptr;
  EvaluateFn evaluate = nullptr;
  EvaluateDualFn evaluate_dual = nullptr;
  UpdateDualFn update_dual = nullptr;
  Reset16Fn reset16 = nullptr;
  UpdateDual16Fn update_dual16 = nullptr;
  Evaluate16Fn evaluate16 = nullptr;
  EvaluateDual16Fn evaluate_dual16 = nullptr;
  const char* name = "scalar";
};

std::int32_t activate(std::int32_t value) noexcept {
  const std::int32_t shifted = value >> kActivationShift;
  return std::clamp(shifted, 0, kActivationLimit);
}

void reset_scalar(std::int32_t* values, const std::int16_t* bias,
                  int hidden) noexcept {
  int index = 0;
  for (; index < hidden; ++index) {
    values[index] = bias[index];
  }
  for (; index < kMaxHidden; ++index) {
    values[index] = 0;
  }
}

void add_scalar(std::int32_t* values, const std::int16_t* weights,
                int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    values[index] += weights[index];
  }
}

void subtract_scalar(std::int32_t* values, const std::int16_t* weights,
                     int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    values[index] -= weights[index];
  }
}

void update_dual_scalar(std::int32_t* dst_white, std::int32_t* dst_black,
                        const std::int32_t* src_white,
                        const std::int32_t* src_black,
                        const std::int16_t* const* white_rows,
                        const std::int16_t* const* black_rows,
                        const std::int8_t* signs, int count,
                        int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    std::int32_t white_value = src_white[index];
    std::int32_t black_value = src_black[index];
    for (int row = 0; row < count; ++row) {
      white_value += signs[row] * white_rows[row][index];
      black_value += signs[row] * black_rows[row][index];
    }
    dst_white[index] = white_value;
    dst_black[index] = black_value;
  }
}

void reset_scalar16(std::int16_t* values, const std::int16_t* bias,
                    int hidden) noexcept {
  int index = 0;
  for (; index < hidden; ++index) {
    values[index] = bias[index];
  }
  for (; index < kMaxHidden; ++index) {
    values[index] = 0;
  }
}

void update_dual_scalar16(std::int16_t* dst_white, std::int16_t* dst_black,
                          const std::int16_t* src_white,
                          const std::int16_t* src_black,
                          const std::int16_t* const* white_rows,
                          const std::int16_t* const* black_rows,
                          const std::int8_t* signs, int count,
                          int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    std::int32_t white_value = src_white[index];
    std::int32_t black_value = src_black[index];
    for (int row = 0; row < count; ++row) {
      white_value += signs[row] * white_rows[row][index];
      black_value += signs[row] * black_rows[row][index];
    }
    dst_white[index] = static_cast<std::int16_t>(white_value);
    dst_black[index] = static_cast<std::int16_t>(black_value);
  }
}

Score evaluate_scalar(const Network& network,
                      const Accumulator& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  for (int index = 0; index < network.hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate(accumulator.values[static_cast<std::size_t>(index)])) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

Score evaluate_scalar16(const Network& network,
                        const Accumulator16& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  for (int index = 0; index < network.hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate(accumulator.values[static_cast<std::size_t>(index)])) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

std::int32_t activate_dual(std::int32_t value) noexcept {
  const std::int32_t clamped =
      std::clamp(value, 0, kDualActivationLimit);
  return clamped * clamped;
}

Score finish_dual_output(std::int64_t total, const Network& network,
                         int output_bucket) noexcept {
  total /= kDualActivationLimit;
  total += network.output_biases[static_cast<std::size_t>(output_bucket)];
  total *= network.eval_scale;
  total /= kDualActivationLimit * kDualOutputWeightScale * 256;
  return static_cast<Score>(total);
}

Score evaluate_dual_scalar(const Network& network,
                           const Accumulator& stm,
                           const Accumulator& ntm,
                           int output_bucket) noexcept {
  if (output_bucket < 0 || output_bucket >= network.output_buckets) {
    return 0;
  }
  const std::size_t hidden =
      static_cast<std::size_t>(network.hidden);
  const std::size_t offset =
      static_cast<std::size_t>(output_bucket) * 2 * hidden;
  const std::int16_t* weights = network.output_weights.data() + offset;
  std::int64_t total = 0;
  for (std::size_t index = 0; index < hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(
                 activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}

Score evaluate_dual_scalar16(const Network& network,
                             const Accumulator16& stm,
                             const Accumulator16& ntm,
                             int output_bucket) noexcept {
  if (output_bucket < 0 || output_bucket >= network.output_buckets) {
    return 0;
  }
  const std::size_t hidden =
      static_cast<std::size_t>(network.hidden);
  const std::size_t offset =
      static_cast<std::size_t>(output_bucket) * 2 * hidden;
  const std::int16_t* weights = network.output_weights.data() + offset;
  std::int64_t total = 0;
  for (std::size_t index = 0; index < hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(
                 activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}

#if TRIOXIDE_HAS_X86_SIMD

__attribute__((target("sse4.1"))) void reset_sse41(
    std::int32_t* values, const std::int16_t* bias, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i packed = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(bias + index));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(values + index),
                     _mm_cvtepi16_epi32(packed));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(values + index + 4),
                     _mm_cvtepi16_epi32(_mm_srli_si128(packed, 8)));
  }
  for (; index < hidden; ++index) {
    values[index] = bias[index];
  }
  for (; index < kMaxHidden; ++index) {
    values[index] = 0;
  }
}

__attribute__((target("sse4.1"))) void add_sse41(
    std::int32_t* values, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i packed = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(weights + index));
    const __m128i low = _mm_cvtepi16_epi32(packed);
    const __m128i high = _mm_cvtepi16_epi32(_mm_srli_si128(packed, 8));
    const __m128i current_low =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + index));
    const __m128i current_high =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + index + 4));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(values + index),
                     _mm_add_epi32(current_low, low));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(values + index + 4),
                     _mm_add_epi32(current_high, high));
  }
  for (; index < hidden; ++index) {
    values[index] += weights[index];
  }
}

__attribute__((target("sse4.1"))) void subtract_sse41(
    std::int32_t* values, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i packed = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(weights + index));
    const __m128i low = _mm_cvtepi16_epi32(packed);
    const __m128i high = _mm_cvtepi16_epi32(_mm_srli_si128(packed, 8));
    const __m128i current_low =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + index));
    const __m128i current_high =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + index + 4));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(values + index),
                     _mm_sub_epi32(current_low, low));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(values + index + 4),
                     _mm_sub_epi32(current_high, high));
  }
  for (; index < hidden; ++index) {
    values[index] -= weights[index];
  }
}

__attribute__((target("sse4.1"))) void update_dual_sse41(
    std::int32_t* dst_white, std::int32_t* dst_black,
    const std::int32_t* src_white, const std::int32_t* src_black,
    const std::int16_t* const* white_rows,
    const std::int16_t* const* black_rows, const std::int8_t* signs,
    int count, int hidden) noexcept {
  __m128i sign_vectors[4];
  for (int row = 0; row < count; ++row) {
    sign_vectors[row] = _mm_set1_epi32(signs[row]);
  }
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    __m128i white_low =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_white + index));
    __m128i white_high =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_white + index + 4));
    __m128i black_low =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_black + index));
    __m128i black_high =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_black + index + 4));
    for (int row = 0; row < count; ++row) {
      const __m128i white_packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(white_rows[row] + index));
      const __m128i black_packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(black_rows[row] + index));
      white_low = _mm_add_epi32(
          white_low, _mm_sign_epi32(_mm_cvtepi16_epi32(white_packed),
                                    sign_vectors[row]));
      white_high = _mm_add_epi32(
          white_high,
          _mm_sign_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(white_packed, 8)),
                         sign_vectors[row]));
      black_low = _mm_add_epi32(
          black_low, _mm_sign_epi32(_mm_cvtepi16_epi32(black_packed),
                                    sign_vectors[row]));
      black_high = _mm_add_epi32(
          black_high,
          _mm_sign_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(black_packed, 8)),
                         sign_vectors[row]));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_white + index), white_low);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_white + index + 4),
                     white_high);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_black + index), black_low);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_black + index + 4),
                     black_high);
  }
  for (; index < hidden; ++index) {
    std::int32_t white_value = src_white[index];
    std::int32_t black_value = src_black[index];
    for (int row = 0; row < count; ++row) {
      white_value += signs[row] * white_rows[row][index];
      black_value += signs[row] * black_rows[row][index];
    }
    dst_white[index] = white_value;
    dst_black[index] = black_value;
  }
}

__attribute__((target("sse4.1"))) Score evaluate_sse41(
    const Network& network, const Accumulator& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  const __m128i zero = _mm_setzero_si128();
  const __m128i limit = _mm_set1_epi32(kActivationLimit);
  __m128i sum = _mm_setzero_si128();
  int index = 0;
  for (; index + 8 <= network.hidden; index += 8) {
    __m128i value_low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
        &accumulator.values[static_cast<std::size_t>(index)]));
    __m128i value_high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
        &accumulator.values[static_cast<std::size_t>(index + 4)]));
    value_low = _mm_srai_epi32(value_low, kActivationShift);
    value_high = _mm_srai_epi32(value_high, kActivationShift);
    value_low = _mm_max_epi32(value_low, zero);
    value_high = _mm_max_epi32(value_high, zero);
    value_low = _mm_min_epi32(value_low, limit);
    value_high = _mm_min_epi32(value_high, limit);
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
        network.output_weights.data() + index));
    sum = _mm_add_epi32(sum, _mm_mullo_epi32(
        value_low, _mm_cvtepi16_epi32(packed)));
    sum = _mm_add_epi32(sum, _mm_mullo_epi32(
        value_high, _mm_cvtepi16_epi32(_mm_srli_si128(packed, 8))));
  }
  alignas(16) std::int32_t lanes[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(lanes), sum);
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < network.hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate(accumulator.values[static_cast<std::size_t>(index)])) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

__attribute__((target("sse4.1"))) Score evaluate_dual_sse41(
    const Network& network, const Accumulator& stm, const Accumulator& ntm,
    int output_bucket) noexcept {
  if (output_bucket < 0 || output_bucket >= network.output_buckets) {
    return 0;
  }
  const std::size_t hidden = static_cast<std::size_t>(network.hidden);
  const std::size_t offset =
      static_cast<std::size_t>(output_bucket) * 2 * hidden;
  const std::int16_t* weights = network.output_weights.data() + offset;
  const __m128i zero = _mm_setzero_si128();
  const __m128i limit = _mm_set1_epi32(kDualActivationLimit);
  __m128i sum_even = _mm_setzero_si128();
  __m128i sum_odd = _mm_setzero_si128();
  std::size_t index = 0;
  for (; index + 4 <= hidden; index += 4) {
    for (int side = 0; side < 2; ++side) {
      const Accumulator& accumulator = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m128i value = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
          &accumulator.values[index]));
      value = _mm_max_epi32(value, zero);
      value = _mm_min_epi32(value, limit);
      value = _mm_mullo_epi32(value, value);
      const __m128i packed =
          _mm_loadl_epi64(reinterpret_cast<const __m128i*>(side_weights));
      const __m128i wide = _mm_cvtepi16_epi32(packed);
      sum_even = _mm_add_epi64(sum_even, _mm_mul_epi32(value, wide));
      sum_odd = _mm_add_epi64(
          sum_odd, _mm_mul_epi32(_mm_srli_epi64(value, 32),
                                 _mm_srli_epi64(wide, 32)));
    }
  }
  alignas(16) std::int64_t even[2];
  alignas(16) std::int64_t odd[2];
  _mm_store_si128(reinterpret_cast<__m128i*>(even), sum_even);
  _mm_store_si128(reinterpret_cast<__m128i*>(odd), sum_odd);
  std::int64_t total = even[0] + even[1] + odd[0] + odd[1];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}

__attribute__((target("sse4.1"))) void reset16_sse41(
    std::int16_t* values, const std::int16_t* bias, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i packed = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(bias + index));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(values + index), packed);
  }
  for (; index < hidden; ++index) {
    values[index] = bias[index];
  }
  for (; index < kMaxHidden; ++index) {
    values[index] = 0;
  }
}

__attribute__((target("sse4.1"))) void update_dual16_sse41(
    std::int16_t* dst_white, std::int16_t* dst_black,
    const std::int16_t* src_white, const std::int16_t* src_black,
    const std::int16_t* const* white_rows,
    const std::int16_t* const* black_rows, const std::int8_t* signs,
    int count, int hidden) noexcept {
  __m128i sign_vectors[4];
  for (int row = 0; row < count; ++row) {
    sign_vectors[row] = _mm_set1_epi16(static_cast<short>(signs[row]));
  }
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    __m128i white_values = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(src_white + index));
    __m128i black_values = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(src_black + index));
    for (int row = 0; row < count; ++row) {
      const __m128i white_packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(white_rows[row] + index));
      const __m128i black_packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(black_rows[row] + index));
      white_values = _mm_add_epi16(
          white_values, _mm_sign_epi16(white_packed, sign_vectors[row]));
      black_values = _mm_add_epi16(
          black_values, _mm_sign_epi16(black_packed, sign_vectors[row]));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_white + index),
                     white_values);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_black + index),
                     black_values);
  }
  for (; index < hidden; ++index) {
    std::int32_t white_value = src_white[index];
    std::int32_t black_value = src_black[index];
    for (int row = 0; row < count; ++row) {
      white_value += signs[row] * white_rows[row][index];
      black_value += signs[row] * black_rows[row][index];
    }
    dst_white[index] = static_cast<std::int16_t>(white_value);
    dst_black[index] = static_cast<std::int16_t>(black_value);
  }
}

__attribute__((target("sse4.1"))) Score evaluate16_sse41(
    const Network& network, const Accumulator16& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  const __m128i zero = _mm_setzero_si128();
  const __m128i limit = _mm_set1_epi16(kActivationLimit);
  __m128i sum = _mm_setzero_si128();
  int index = 0;
  for (; index + 8 <= network.hidden; index += 8) {
    __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
        &accumulator.values[static_cast<std::size_t>(index)]));
    values = _mm_srai_epi16(values, kActivationShift);
    values = _mm_max_epi16(values, zero);
    values = _mm_min_epi16(values, limit);
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
        network.output_weights.data() + index));
    const __m128i low = _mm_cvtepi16_epi32(values);
    const __m128i high = _mm_cvtepi16_epi32(_mm_srli_si128(values, 8));
    const __m128i weight_low = _mm_cvtepi16_epi32(packed);
    const __m128i weight_high =
        _mm_cvtepi16_epi32(_mm_srli_si128(packed, 8));
    sum = _mm_add_epi32(sum, _mm_mullo_epi32(low, weight_low));
    sum = _mm_add_epi32(sum, _mm_mullo_epi32(high, weight_high));
  }
  alignas(16) std::int32_t lanes[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(lanes), sum);
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < network.hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate(accumulator.values[static_cast<std::size_t>(index)])) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

__attribute__((target("sse4.1"))) Score evaluate_dual16_sse41(
    const Network& network, const Accumulator16& stm,
    const Accumulator16& ntm, int output_bucket) noexcept {
  if (output_bucket < 0 || output_bucket >= network.output_buckets) {
    return 0;
  }
  const std::size_t hidden = static_cast<std::size_t>(network.hidden);
  const std::size_t offset =
      static_cast<std::size_t>(output_bucket) * 2 * hidden;
  const std::int16_t* weights = network.output_weights.data() + offset;
  const __m128i zero = _mm_setzero_si128();
  const __m128i limit = _mm_set1_epi32(kDualActivationLimit);
  __m128i sum_even = _mm_setzero_si128();
  __m128i sum_odd = _mm_setzero_si128();
  std::size_t index = 0;
  for (; index + 4 <= hidden; index += 4) {
    for (int side = 0; side < 2; ++side) {
      const Accumulator16& accumulator = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(
          &accumulator.values[index]));
      __m128i value = _mm_cvtepi16_epi32(packed);
      value = _mm_max_epi32(value, zero);
      value = _mm_min_epi32(value, limit);
      value = _mm_mullo_epi32(value, value);
      const __m128i weight_packed =
          _mm_loadl_epi64(reinterpret_cast<const __m128i*>(side_weights));
      const __m128i wide = _mm_cvtepi16_epi32(weight_packed);
      sum_even = _mm_add_epi64(sum_even, _mm_mul_epi32(value, wide));
      sum_odd = _mm_add_epi64(
          sum_odd, _mm_mul_epi32(_mm_srli_epi64(value, 32),
                                 _mm_srli_epi64(wide, 32)));
    }
  }
  alignas(16) std::int64_t even[2];
  alignas(16) std::int64_t odd[2];
  _mm_store_si128(reinterpret_cast<__m128i*>(even), sum_even);
  _mm_store_si128(reinterpret_cast<__m128i*>(odd), sum_odd);
  std::int64_t total = even[0] + even[1] + odd[0] + odd[1];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(
                 activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}

__attribute__((target("avx2"))) void reset_avx2(
    std::int32_t* values, const std::int16_t* bias, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i packed = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(bias + index));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(values + index),
                        _mm256_cvtepi16_epi32(packed));
  }
  for (; index < hidden; ++index) {
    values[index] = bias[index];
  }
  for (; index < kMaxHidden; ++index) {
    values[index] = 0;
  }
}

__attribute__((target("avx2"))) void add_avx2(
    std::int32_t* values, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i packed = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(weights + index));
    const __m256i wide = _mm256_cvtepi16_epi32(packed);
    const __m256i current =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + index));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(values + index),
                        _mm256_add_epi32(current, wide));
  }
  for (; index < hidden; ++index) {
    values[index] += weights[index];
  }
}

__attribute__((target("avx2"))) void subtract_avx2(
    std::int32_t* values, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i packed = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(weights + index));
    const __m256i wide = _mm256_cvtepi16_epi32(packed);
    const __m256i current =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + index));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(values + index),
                        _mm256_sub_epi32(current, wide));
  }
  for (; index < hidden; ++index) {
    values[index] -= weights[index];
  }
}

template <int Count>
__attribute__((target("avx2"))) void update_dual_avx2_count(
    std::int32_t* dst_white, std::int32_t* dst_black,
    const std::int32_t* src_white, const std::int32_t* src_black,
    const std::int16_t* const* white_rows,
    const std::int16_t* const* black_rows, const std::int8_t* signs,
    int hidden) noexcept {
  __m256i sign_vectors[Count];
  for (int row = 0; row < Count; ++row) {
    sign_vectors[row] = _mm256_set1_epi32(signs[row]);
  }
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    __m256i white_values = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(src_white + index));
    __m256i black_values = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(src_black + index));
    for (int row = 0; row < Count; ++row) {
      const __m128i white_packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(white_rows[row] + index));
      const __m128i black_packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(black_rows[row] + index));
      white_values = _mm256_add_epi32(
          white_values,
          _mm256_sign_epi32(_mm256_cvtepi16_epi32(white_packed),
                            sign_vectors[row]));
      black_values = _mm256_add_epi32(
          black_values,
          _mm256_sign_epi32(_mm256_cvtepi16_epi32(black_packed),
                            sign_vectors[row]));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_white + index),
                        white_values);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_black + index),
                        black_values);
  }
  for (; index < hidden; ++index) {
    std::int32_t white_value = src_white[index];
    std::int32_t black_value = src_black[index];
    for (int row = 0; row < Count; ++row) {
      white_value += signs[row] * white_rows[row][index];
      black_value += signs[row] * black_rows[row][index];
    }
    dst_white[index] = white_value;
    dst_black[index] = black_value;
  }
}

__attribute__((target("avx2"))) void update_dual_avx2(
    std::int32_t* dst_white, std::int32_t* dst_black,
    const std::int32_t* src_white, const std::int32_t* src_black,
    const std::int16_t* const* white_rows,
    const std::int16_t* const* black_rows, const std::int8_t* signs,
    int count, int hidden) noexcept {
  switch (count) {
    case 1:
      update_dual_avx2_count<1>(dst_white, dst_black, src_white, src_black,
                                white_rows, black_rows, signs, hidden);
      return;
    case 2:
      update_dual_avx2_count<2>(dst_white, dst_black, src_white, src_black,
                                white_rows, black_rows, signs, hidden);
      return;
    case 3:
      update_dual_avx2_count<3>(dst_white, dst_black, src_white, src_black,
                                white_rows, black_rows, signs, hidden);
      return;
    case 4:
      update_dual_avx2_count<4>(dst_white, dst_black, src_white, src_black,
                                white_rows, black_rows, signs, hidden);
      return;
    default:
      update_dual_avx2_count<1>(dst_white, dst_black, src_white, src_black,
                                white_rows, black_rows, signs, hidden);
      return;
  }
}

__attribute__((target("avx2"))) Score evaluate_avx2(
    const Network& network, const Accumulator& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi32(kActivationLimit);
  __m256i sum = _mm256_setzero_si256();
  int index = 0;
  for (; index + 16 <= network.hidden; index += 16) {
    __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
        &accumulator.values[static_cast<std::size_t>(index)]));
    __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
        &accumulator.values[static_cast<std::size_t>(index + 8)]));
    low = _mm256_srai_epi32(low, kActivationShift);
    high = _mm256_srai_epi32(high, kActivationShift);
    low = _mm256_max_epi32(low, zero);
    high = _mm256_max_epi32(high, zero);
    low = _mm256_min_epi32(low, limit);
    high = _mm256_min_epi32(high, limit);
    // Pack to signed 16-bit and restore sequential order after the per-lane
    // AVX2 pack, then multiply-add adjacent pairs against the int16 weights.
    __m256i activations = _mm256_packs_epi32(low, high);
    activations = _mm256_permute4x64_epi64(activations, 0xD8);
    const __m256i weights = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(network.output_weights.data() + index));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(activations, weights));
  }
  alignas(32) std::int32_t lanes[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < network.hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate(accumulator.values[static_cast<std::size_t>(index)])) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

__attribute__((target("avx2"))) Score evaluate_dual_avx2_fast(
    const Network& network, const Accumulator& stm, const Accumulator& ntm,
    const std::int16_t* weights, int output_bucket) noexcept {
  const std::size_t hidden = static_cast<std::size_t>(network.hidden);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi32(kDualActivationLimit);
  // Each int32 lane sums at most 256 terms of |weight| * 255^2 with
  // |weight| <= 127, which stays below INT32_MAX for hidden <= kMaxHidden.
  __m256i sum = _mm256_setzero_si256();
  std::size_t index = 0;
  for (; index + 16 <= hidden; index += 16) {
    for (int side = 0; side < 2; ++side) {
      const Accumulator& accumulator = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
          &accumulator.values[index]));
      __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
          &accumulator.values[index + 8]));
      low = _mm256_min_epi32(_mm256_max_epi32(low, zero), limit);
      high = _mm256_min_epi32(_mm256_max_epi32(high, zero), limit);
      __m256i activations = _mm256_packs_epi32(low, high);
      activations = _mm256_permute4x64_epi64(activations, 0xD8);
      const __m256i packed_weights = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(side_weights));
      // Lizard SCReLU: (weight * activation) * activation keeps the
      // intermediate inside signed int16 when |weight| <= 127 and
      // activation <= 255; madd then sums adjacent pairs into int32.
      const __m256i products =
          _mm256_mullo_epi16(packed_weights, activations);
      const __m256i pairs = _mm256_madd_epi16(products, activations);
      sum = _mm256_add_epi32(sum, pairs);
    }
  }
  alignas(32) std::int32_t lanes[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
  std::int64_t total = 0;
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}

__attribute__((target("avx2"))) Score evaluate_dual_avx2(
    const Network& network, const Accumulator& stm, const Accumulator& ntm,
    int output_bucket) noexcept {
  if (output_bucket < 0 || output_bucket >= network.output_buckets) {
    return 0;
  }
  const std::size_t hidden = static_cast<std::size_t>(network.hidden);
  const std::size_t offset =
      static_cast<std::size_t>(output_bucket) * 2 * hidden;
  const std::int16_t* weights = network.output_weights.data() + offset;
  if (network.output_weights_fit_int8) {
    return evaluate_dual_avx2_fast(network, stm, ntm, weights, output_bucket);
  }
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi32(kDualActivationLimit);
  __m256i sum_even = _mm256_setzero_si256();
  __m256i sum_odd = _mm256_setzero_si256();
  std::size_t index = 0;
  for (; index + 8 <= hidden; index += 8) {
    for (int side = 0; side < 2; ++side) {
      const Accumulator& accumulator = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m256i value = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
          &accumulator.values[index]));
      value = _mm256_max_epi32(value, zero);
      value = _mm256_min_epi32(value, limit);
      value = _mm256_mullo_epi32(value, value);
      const __m128i packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(side_weights));
      const __m256i wide = _mm256_cvtepi16_epi32(packed);
      sum_even = _mm256_add_epi64(sum_even, _mm256_mul_epi32(value, wide));
      sum_odd = _mm256_add_epi64(
          sum_odd, _mm256_mul_epi32(_mm256_srli_epi64(value, 32),
                                   _mm256_srli_epi64(wide, 32)));
    }
  }
  alignas(32) std::int64_t even[4];
  alignas(32) std::int64_t odd[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(even), sum_even);
  _mm256_store_si256(reinterpret_cast<__m256i*>(odd), sum_odd);
  std::int64_t total = even[0] + even[1] + even[2] + even[3] + odd[0] +
                       odd[1] + odd[2] + odd[3];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}

__attribute__((target("avx2"))) void reset16_avx2(
    std::int16_t* values, const std::int16_t* bias, int hidden) noexcept {
  int index = 0;
  for (; index + 16 <= hidden; index += 16) {
    const __m256i packed = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(bias + index));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(values + index), packed);
  }
  for (; index < hidden; ++index) {
    values[index] = bias[index];
  }
  for (; index < kMaxHidden; ++index) {
    values[index] = 0;
  }
}

template <int Count>
__attribute__((target("avx2")))
[[gnu::always_inline]] inline void update_dual16_avx2_block(
    std::int16_t* dst_white, std::int16_t* dst_black,
    const std::int16_t* src_white, const std::int16_t* src_black,
    const std::int16_t* w0, const std::int16_t* b0,
    const std::int16_t* w1, const std::int16_t* b1,
    const std::int16_t* w2, const std::int16_t* b2,
    const std::int16_t* w3, const std::int16_t* b3,
    __m256i s0, __m256i s1, __m256i s2, __m256i s3, int offset) noexcept {
  __m256i white_values = _mm256_load_si256(
      reinterpret_cast<const __m256i*>(src_white + offset));
  __m256i black_values = _mm256_load_si256(
      reinterpret_cast<const __m256i*>(src_black + offset));
  white_values = _mm256_add_epi16(
      white_values,
      _mm256_sign_epi16(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + offset)),
          s0));
  black_values = _mm256_add_epi16(
      black_values,
      _mm256_sign_epi16(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + offset)),
          s0));
  if constexpr (Count > 1) {
    white_values = _mm256_add_epi16(
        white_values,
        _mm256_sign_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + offset)),
            s1));
    black_values = _mm256_add_epi16(
        black_values,
        _mm256_sign_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + offset)),
            s1));
  }
  if constexpr (Count > 2) {
    white_values = _mm256_add_epi16(
        white_values,
        _mm256_sign_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + offset)),
            s2));
    black_values = _mm256_add_epi16(
        black_values,
        _mm256_sign_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + offset)),
            s2));
  }
  if constexpr (Count > 3) {
    white_values = _mm256_add_epi16(
        white_values,
        _mm256_sign_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + offset)),
            s3));
    black_values = _mm256_add_epi16(
        black_values,
        _mm256_sign_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + offset)),
            s3));
  }
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_white + offset),
                     white_values);
  _mm256_store_si256(reinterpret_cast<__m256i*>(dst_black + offset),
                     black_values);
}

template <int Count>
__attribute__((target("avx2"))) void update_dual16_avx2_count(
    std::int16_t* dst_white, std::int16_t* dst_black,
    const std::int16_t* src_white, const std::int16_t* src_black,
    const std::int16_t* const* white_rows,
    const std::int16_t* const* black_rows, const std::int8_t* signs,
    int hidden) noexcept {
  const std::int16_t* w0 = white_rows[0];
  const std::int16_t* b0 = black_rows[0];
  const std::int16_t* w1 = nullptr;
  const std::int16_t* b1 = nullptr;
  const std::int16_t* w2 = nullptr;
  const std::int16_t* b2 = nullptr;
  const std::int16_t* w3 = nullptr;
  const std::int16_t* b3 = nullptr;
  __m256i s1 = _mm256_setzero_si256();
  __m256i s2 = _mm256_setzero_si256();
  __m256i s3 = _mm256_setzero_si256();
  if constexpr (Count > 1) {
    w1 = white_rows[1];
    b1 = black_rows[1];
    s1 = _mm256_set1_epi16(static_cast<short>(signs[1]));
  }
  if constexpr (Count > 2) {
    w2 = white_rows[2];
    b2 = black_rows[2];
    s2 = _mm256_set1_epi16(static_cast<short>(signs[2]));
  }
  if constexpr (Count > 3) {
    w3 = white_rows[3];
    b3 = black_rows[3];
    s3 = _mm256_set1_epi16(static_cast<short>(signs[3]));
  }
  const __m256i s0 = _mm256_set1_epi16(static_cast<short>(signs[0]));
  int index = 0;
  for (; index + 32 <= hidden; index += 32) {
    update_dual16_avx2_block<Count>(dst_white, dst_black, src_white,
                                    src_black, w0, b0, w1, b1, w2, b2, w3, b3,
                                    s0, s1, s2, s3, index);
    update_dual16_avx2_block<Count>(dst_white, dst_black, src_white,
                                    src_black, w0, b0, w1, b1, w2, b2, w3, b3,
                                    s0, s1, s2, s3, index + 16);
  }
  if (index + 16 <= hidden) {
    update_dual16_avx2_block<Count>(dst_white, dst_black, src_white,
                                    src_black, w0, b0, w1, b1, w2, b2, w3, b3,
                                    s0, s1, s2, s3, index);
    index += 16;
  }
  for (; index < hidden; ++index) {
    std::int32_t white_value = src_white[index];
    std::int32_t black_value = src_black[index];
    for (int row = 0; row < Count; ++row) {
      white_value += signs[row] * white_rows[row][index];
      black_value += signs[row] * black_rows[row][index];
    }
    dst_white[index] = static_cast<std::int16_t>(white_value);
    dst_black[index] = static_cast<std::int16_t>(black_value);
  }
}

__attribute__((target("avx2"))) void update_dual16_avx2(
    std::int16_t* dst_white, std::int16_t* dst_black,
    const std::int16_t* src_white, const std::int16_t* src_black,
    const std::int16_t* const* white_rows,
    const std::int16_t* const* black_rows, const std::int8_t* signs,
    int count, int hidden) noexcept {
  switch (count) {
    case 1:
      update_dual16_avx2_count<1>(dst_white, dst_black, src_white, src_black,
                                  white_rows, black_rows, signs, hidden);
      return;
    case 2:
      update_dual16_avx2_count<2>(dst_white, dst_black, src_white, src_black,
                                  white_rows, black_rows, signs, hidden);
      return;
    case 3:
      update_dual16_avx2_count<3>(dst_white, dst_black, src_white, src_black,
                                  white_rows, black_rows, signs, hidden);
      return;
    case 4:
      update_dual16_avx2_count<4>(dst_white, dst_black, src_white, src_black,
                                  white_rows, black_rows, signs, hidden);
      return;
    default:
      update_dual_scalar16(dst_white, dst_black, src_white, src_black,
                           white_rows, black_rows, signs, count, hidden);
      return;
  }
}

__attribute__((target("avx2"))) Score evaluate16_avx2(
    const Network& network, const Accumulator16& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi16(kActivationLimit);
  __m256i sum0 = _mm256_setzero_si256();
  __m256i sum1 = _mm256_setzero_si256();
  int index = 0;
  for (; index + 32 <= network.hidden; index += 32) {
    for (int block = 0; block < 2; ++block) {
      const int offset = index + block * 16;
      __m256i values = _mm256_load_si256(reinterpret_cast<const __m256i*>(
          &accumulator.values[static_cast<std::size_t>(offset)]));
      values = _mm256_srai_epi16(values, kActivationShift);
      values = _mm256_max_epi16(values, zero);
      values = _mm256_min_epi16(values, limit);
      const __m256i weights = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(network.output_weights.data() +
                                           offset));
      __m256i& sum = block == 0 ? sum0 : sum1;
      sum = _mm256_add_epi32(sum, _mm256_madd_epi16(values, weights));
    }
  }
  if (index + 16 <= network.hidden) {
    __m256i values = _mm256_load_si256(reinterpret_cast<const __m256i*>(
        &accumulator.values[static_cast<std::size_t>(index)]));
    values = _mm256_srai_epi16(values, kActivationShift);
    values = _mm256_max_epi16(values, zero);
    values = _mm256_min_epi16(values, limit);
    const __m256i weights = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(network.output_weights.data() +
                                         index));
    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(values, weights));
    index += 16;
  }
  const __m256i sum = _mm256_add_epi32(sum0, sum1);
  alignas(32) std::int32_t lanes[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < network.hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate(accumulator.values[static_cast<std::size_t>(index)])) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

__attribute__((target("avx2"))) Score evaluate_dual16_avx2(
    const Network& network, const Accumulator16& stm,
    const Accumulator16& ntm, int output_bucket) noexcept {
  if (output_bucket < 0 || output_bucket >= network.output_buckets) {
    return 0;
  }
  const std::size_t hidden = static_cast<std::size_t>(network.hidden);
  const std::size_t offset =
      static_cast<std::size_t>(output_bucket) * 2 * hidden;
  const std::int16_t* weights = network.output_weights.data() + offset;
  if (network.output_weights_fit_int8) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i limit = _mm256_set1_epi16(kDualActivationLimit);
    // Each int32 lane sums at most 256 terms of |weight| * 255^2 with
    // |weight| <= 127, which stays below INT32_MAX for hidden <= kMaxHidden.
    __m256i sum0 = _mm256_setzero_si256();
    __m256i sum1 = _mm256_setzero_si256();
    __m256i sum2 = _mm256_setzero_si256();
    __m256i sum3 = _mm256_setzero_si256();
    const std::int16_t* ntm_weights = weights + hidden;
    std::size_t index = 0;
    for (; index + 32 <= hidden; index += 32) {
      for (int side = 0; side < 2; ++side) {
        const Accumulator16& accumulator = side == 0 ? stm : ntm;
        const std::int16_t* base_weights = side == 0 ? weights : ntm_weights;
        __m256i activations = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(&accumulator.values[index]));
        activations =
            _mm256_min_epi16(_mm256_max_epi16(activations, zero), limit);
        const __m256i packed_weights = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base_weights + index));
        __m256i& sum = side == 0 ? sum0 : sum1;
        sum = _mm256_add_epi32(
            sum, _mm256_madd_epi16(
                     _mm256_mullo_epi16(packed_weights, activations),
                     activations));

        __m256i activations_b = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(&accumulator.values[index + 16]));
        activations_b =
            _mm256_min_epi16(_mm256_max_epi16(activations_b, zero), limit);
        const __m256i packed_weights_b = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base_weights + index + 16));
        __m256i& sum_b = side == 0 ? sum2 : sum3;
        sum_b = _mm256_add_epi32(
            sum_b, _mm256_madd_epi16(
                       _mm256_mullo_epi16(packed_weights_b, activations_b),
                       activations_b));
      }
    }
    if (index + 16 <= hidden) {
      for (int side = 0; side < 2; ++side) {
        const Accumulator16& accumulator = side == 0 ? stm : ntm;
        const std::int16_t* base_weights = side == 0 ? weights : ntm_weights;
        __m256i activations = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(&accumulator.values[index]));
        activations =
            _mm256_min_epi16(_mm256_max_epi16(activations, zero), limit);
        const __m256i packed_weights = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base_weights + index));
        __m256i& sum = side == 0 ? sum0 : sum1;
        sum = _mm256_add_epi32(
            sum, _mm256_madd_epi16(
                     _mm256_mullo_epi16(packed_weights, activations),
                     activations));
      }
      index += 16;
    }
    const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(sum0, sum1),
                                         _mm256_add_epi32(sum2, sum3));
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
    std::int64_t total = 0;
    for (const std::int32_t lane : lanes) {
      total += lane;
    }
    for (; index < hidden; ++index) {
      total += static_cast<std::int64_t>(
                   activate_dual(stm.values[index])) *
               weights[index];
      total += static_cast<std::int64_t>(
                   activate_dual(ntm.values[index])) *
               weights[hidden + index];
    }
    return finish_dual_output(total, network, output_bucket);
  }
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi32(kDualActivationLimit);
  __m256i sum_even = _mm256_setzero_si256();
  __m256i sum_odd = _mm256_setzero_si256();
  std::size_t index = 0;
  for (; index + 8 <= hidden; index += 8) {
    for (int side = 0; side < 2; ++side) {
      const Accumulator16& accumulator = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      const __m128i packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(&accumulator.values[index]));
      __m256i value = _mm256_cvtepi16_epi32(packed);
      value = _mm256_max_epi32(value, zero);
      value = _mm256_min_epi32(value, limit);
      value = _mm256_mullo_epi32(value, value);
      const __m128i weight_packed = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(side_weights));
      const __m256i wide = _mm256_cvtepi16_epi32(weight_packed);
      sum_even = _mm256_add_epi64(sum_even, _mm256_mul_epi32(value, wide));
      sum_odd = _mm256_add_epi64(
          sum_odd, _mm256_mul_epi32(_mm256_srli_epi64(value, 32),
                                   _mm256_srli_epi64(wide, 32)));
    }
  }
  alignas(32) std::int64_t even[4];
  alignas(32) std::int64_t odd[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(even), sum_even);
  _mm256_store_si256(reinterpret_cast<__m256i*>(odd), sum_odd);
  std::int64_t total = even[0] + even[1] + even[2] + even[3] + odd[0] +
                       odd[1] + odd[2] + odd[3];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(
                 activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}

#if TRIOXIDE_HAS_AVXVNNI_TARGET
__attribute__((target("avx2,avxvnni"))) Score evaluate_dual16_avxvnni(
    const Network& network, const Accumulator16& stm,
    const Accumulator16& ntm, int output_bucket) noexcept {
  if (output_bucket < 0 || output_bucket >= network.output_buckets) {
    return 0;
  }
  if (!network.output_weights_fit_int8) {
    return evaluate_dual16_avx2(network, stm, ntm, output_bucket);
  }
  const std::size_t hidden = static_cast<std::size_t>(network.hidden);
  const std::size_t offset =
      static_cast<std::size_t>(output_bucket) * 2 * hidden;
  const std::int16_t* weights = network.output_weights.data() + offset;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi16(kDualActivationLimit);
  // Each int32 lane sums at most 256 terms of |weight| * 255^2 with
  // |weight| <= 127, which stays below INT32_MAX for hidden <= kMaxHidden.
  // Independent accumulators per side and per 16-column block keep the
  // vpdpwssd dependency chain off the critical path.
  __m256i sum_stm0 = _mm256_setzero_si256();
  __m256i sum_ntm0 = _mm256_setzero_si256();
  __m256i sum_stm1 = _mm256_setzero_si256();
  __m256i sum_ntm1 = _mm256_setzero_si256();
  const std::int16_t* ntm_weights = weights + hidden;
  std::size_t index = 0;
  for (; index + 32 <= hidden; index += 32) {
    __m256i activations = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(&stm.values[index]));
    activations = _mm256_min_epi16(_mm256_max_epi16(activations, zero), limit);
    __m256i packed_weights = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(weights + index));
    sum_stm0 = _mm256_dpwssd_epi32(
        sum_stm0, _mm256_mullo_epi16(packed_weights, activations),
        activations);

    __m256i activations_b = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(&ntm.values[index]));
    activations_b = _mm256_min_epi16(_mm256_max_epi16(activations_b, zero), limit);
    __m256i packed_weights_b = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(ntm_weights + index));
    sum_ntm0 = _mm256_dpwssd_epi32(
        sum_ntm0, _mm256_mullo_epi16(packed_weights_b, activations_b),
        activations_b);

    __m256i activations_c = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(&stm.values[index + 16]));
    activations_c = _mm256_min_epi16(_mm256_max_epi16(activations_c, zero), limit);
    __m256i packed_weights_c = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(weights + index + 16));
    sum_stm1 = _mm256_dpwssd_epi32(
        sum_stm1, _mm256_mullo_epi16(packed_weights_c, activations_c),
        activations_c);

    __m256i activations_d = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(&ntm.values[index + 16]));
    activations_d = _mm256_min_epi16(_mm256_max_epi16(activations_d, zero), limit);
    __m256i packed_weights_d = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(ntm_weights + index + 16));
    sum_ntm1 = _mm256_dpwssd_epi32(
        sum_ntm1, _mm256_mullo_epi16(packed_weights_d, activations_d),
        activations_d);
  }
  if (index + 16 <= hidden) {
    __m256i activations = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(&stm.values[index]));
    activations = _mm256_min_epi16(_mm256_max_epi16(activations, zero), limit);
    __m256i packed_weights = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(weights + index));
    sum_stm0 = _mm256_dpwssd_epi32(
        sum_stm0, _mm256_mullo_epi16(packed_weights, activations),
        activations);
    __m256i activations_b = _mm256_load_si256(
        reinterpret_cast<const __m256i*>(&ntm.values[index]));
    activations_b = _mm256_min_epi16(_mm256_max_epi16(activations_b, zero), limit);
    __m256i packed_weights_b = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(ntm_weights + index));
    sum_ntm0 = _mm256_dpwssd_epi32(
        sum_ntm0, _mm256_mullo_epi16(packed_weights_b, activations_b),
        activations_b);
    index += 16;
  }
  const __m256i sum = _mm256_add_epi32(
      _mm256_add_epi32(sum_stm0, sum_stm1),
      _mm256_add_epi32(sum_ntm0, sum_ntm1));
  alignas(32) std::int32_t lanes[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
  std::int64_t total = 0;
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(
                 activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}
#endif

#endif

#if TRIOXIDE_HAS_NEON

void reset_neon(std::int32_t* values, const std::int16_t* bias,
                int hidden) noexcept {
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    const int16x4_t packed = vld1_s16(bias + index);
    vst1q_s32(values + index, vmovl_s16(packed));
  }
  for (; index < hidden; ++index) {
    values[index] = bias[index];
  }
  for (; index < kMaxHidden; ++index) {
    values[index] = 0;
  }
}

void add_neon(std::int32_t* values, const std::int16_t* weights,
              int hidden) noexcept {
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    const int16x4_t packed = vld1_s16(weights + index);
    const int32x4_t wide = vmovl_s16(packed);
    const int32x4_t current = vld1q_s32(values + index);
    vst1q_s32(values + index, vaddq_s32(current, wide));
  }
  for (; index < hidden; ++index) {
    values[index] += weights[index];
  }
}

void subtract_neon(std::int32_t* values, const std::int16_t* weights,
                   int hidden) noexcept {
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    const int16x4_t packed = vld1_s16(weights + index);
    const int32x4_t wide = vmovl_s16(packed);
    const int32x4_t current = vld1q_s32(values + index);
    vst1q_s32(values + index, vsubq_s32(current, wide));
  }
  for (; index < hidden; ++index) {
    values[index] -= weights[index];
  }
}

void update_dual_neon(std::int32_t* dst_white, std::int32_t* dst_black,
                      const std::int32_t* src_white,
                      const std::int32_t* src_black,
                      const std::int16_t* const* white_rows,
                      const std::int16_t* const* black_rows,
                      const std::int8_t* signs, int count,
                      int hidden) noexcept {
  int32x4_t sign_vectors[4];
  for (int row = 0; row < count; ++row) {
    sign_vectors[row] = vdupq_n_s32(signs[row]);
  }
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    int32x4_t white_values = vld1q_s32(src_white + index);
    int32x4_t black_values = vld1q_s32(src_black + index);
    for (int row = 0; row < count; ++row) {
      const int32x4_t white_wide =
          vmovl_s16(vld1_s16(white_rows[row] + index));
      const int32x4_t black_wide =
          vmovl_s16(vld1_s16(black_rows[row] + index));
      white_values = vaddq_s32(
          white_values, vmulq_s32(white_wide, sign_vectors[row]));
      black_values = vaddq_s32(
          black_values, vmulq_s32(black_wide, sign_vectors[row]));
    }
    vst1q_s32(dst_white + index, white_values);
    vst1q_s32(dst_black + index, black_values);
  }
  for (; index < hidden; ++index) {
    std::int32_t white_value = src_white[index];
    std::int32_t black_value = src_black[index];
    for (int row = 0; row < count; ++row) {
      white_value += signs[row] * white_rows[row][index];
      black_value += signs[row] * black_rows[row][index];
    }
    dst_white[index] = white_value;
    dst_black[index] = black_value;
  }
}

Score evaluate_neon(const Network& network,
                    const Accumulator& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t limit = vdupq_n_s32(kActivationLimit);
  int32x4_t sum = vdupq_n_s32(0);
  int index = 0;
  for (; index + 4 <= network.hidden; index += 4) {
    int32x4_t value = vld1q_s32(
        &accumulator.values[static_cast<std::size_t>(index)]);
    value = vshrq_n_s32(value, kActivationShift);
    value = vmaxq_s32(value, zero);
    value = vminq_s32(value, limit);
    const int16x4_t activations = vmovn_s32(value);
    const int16x4_t weights =
        vld1_s16(network.output_weights.data() + index);
    sum = vaddq_s32(sum, vmull_s16(activations, weights));
  }
  alignas(16) std::int32_t lanes[4];
  vst1q_s32(lanes, sum);
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < network.hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate(accumulator.values[static_cast<std::size_t>(index)])) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

void reset16_neon(std::int16_t* values, const std::int16_t* bias,
                  int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    vst1q_s16(values + index, vld1q_s16(bias + index));
  }
  for (; index < hidden; ++index) {
    values[index] = bias[index];
  }
  for (; index < kMaxHidden; ++index) {
    values[index] = 0;
  }
}

void update_dual16_neon(std::int16_t* dst_white, std::int16_t* dst_black,
                        const std::int16_t* src_white,
                        const std::int16_t* src_black,
                        const std::int16_t* const* white_rows,
                        const std::int16_t* const* black_rows,
                        const std::int8_t* signs, int count,
                        int hidden) noexcept {
  int16x8_t sign_vectors[4];
  for (int row = 0; row < count; ++row) {
    sign_vectors[row] = vdupq_n_s16(signs[row]);
  }
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    int16x8_t white_values = vld1q_s16(src_white + index);
    int16x8_t black_values = vld1q_s16(src_black + index);
    for (int row = 0; row < count; ++row) {
      white_values = vaddq_s16(
          white_values,
          vmulq_s16(vld1q_s16(white_rows[row] + index), sign_vectors[row]));
      black_values = vaddq_s16(
          black_values,
          vmulq_s16(vld1q_s16(black_rows[row] + index), sign_vectors[row]));
    }
    vst1q_s16(dst_white + index, white_values);
    vst1q_s16(dst_black + index, black_values);
  }
  for (; index < hidden; ++index) {
    std::int32_t white_value = src_white[index];
    std::int32_t black_value = src_black[index];
    for (int row = 0; row < count; ++row) {
      white_value += signs[row] * white_rows[row][index];
      black_value += signs[row] * black_rows[row][index];
    }
    dst_white[index] = static_cast<std::int16_t>(white_value);
    dst_black[index] = static_cast<std::int16_t>(black_value);
  }
}

Score evaluate16_neon(const Network& network,
                      const Accumulator16& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t limit = vdupq_n_s32(kActivationLimit);
  int32x4_t sum = vdupq_n_s32(0);
  int index = 0;
  for (; index + 4 <= network.hidden; index += 4) {
    int32x4_t value = vmovl_s16(vld1_s16(
        &accumulator.values[static_cast<std::size_t>(index)]));
    value = vshrq_n_s32(value, kActivationShift);
    value = vmaxq_s32(value, zero);
    value = vminq_s32(value, limit);
    const int16x4_t activations = vmovn_s32(value);
    const int16x4_t weights =
        vld1_s16(network.output_weights.data() + index);
    sum = vaddq_s32(sum, vmull_s16(activations, weights));
  }
  alignas(16) std::int32_t lanes[4];
  vst1q_s32(lanes, sum);
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < network.hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate(accumulator.values[static_cast<std::size_t>(index)])) *
             network.output_weights[static_cast<std::size_t>(index)];
  }
  return static_cast<Score>(total >> kOutputShift);
}

Score evaluate_dual16_neon(const Network& network,
                           const Accumulator16& stm,
                           const Accumulator16& ntm,
                           int output_bucket) noexcept {
  if (output_bucket < 0 || output_bucket >= network.output_buckets) {
    return 0;
  }
  const std::size_t hidden = static_cast<std::size_t>(network.hidden);
  const std::size_t offset =
      static_cast<std::size_t>(output_bucket) * 2 * hidden;
  const std::int16_t* weights = network.output_weights.data() + offset;
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t limit = vdupq_n_s32(kDualActivationLimit);
  int64x2_t sum_low = vdupq_n_s64(0);
  int64x2_t sum_high = vdupq_n_s64(0);
  std::size_t index = 0;
  for (; index + 4 <= hidden; index += 4) {
    for (int side = 0; side < 2; ++side) {
      const Accumulator16& accumulator = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      int32x4_t value = vmovl_s16(vld1_s16(&accumulator.values[index]));
      value = vmaxq_s32(value, zero);
      value = vminq_s32(value, limit);
      value = vmulq_s32(value, value);
      const int32x4_t wide =
          vmovl_s16(vld1_s16(side_weights));
      sum_low = vaddq_s64(
          sum_low,
          vmull_s32(vget_low_s32(value), vget_low_s32(wide)));
      sum_high = vaddq_s64(
          sum_high,
          vmull_s32(vget_high_s32(value), vget_high_s32(wide)));
    }
  }
  alignas(16) std::int64_t low[2];
  alignas(16) std::int64_t high[2];
  vst1q_s64(low, sum_low);
  vst1q_s64(high, sum_high);
  std::int64_t total = low[0] + low[1] + high[0] + high[1];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(
                 activate_dual(stm.values[index])) *
             weights[index];
    total += static_cast<std::int64_t>(
                 activate_dual(ntm.values[index])) *
             weights[hidden + index];
  }
  return finish_dual_output(total, network, output_bucket);
}

#endif

const KernelSet& kernels_for(simd::Isa isa) noexcept {
  static const KernelSet kScalar{reset_scalar, add_scalar, subtract_scalar,
                                 evaluate_scalar, evaluate_dual_scalar,
                                 update_dual_scalar, reset_scalar16,
                                 update_dual_scalar16, evaluate_scalar16,
                                 evaluate_dual_scalar16, "scalar"};
  switch (isa) {
#if TRIOXIDE_HAS_X86_SIMD
    case simd::Isa::Sse41: {
      static const KernelSet kSse41{reset_sse41, add_sse41, subtract_sse41,
                                    evaluate_sse41, evaluate_dual_sse41,
                                    update_dual_sse41, reset16_sse41,
                                    update_dual16_sse41, evaluate16_sse41,
                                    evaluate_dual16_sse41, "sse41"};
      return kSse41;
    }
    case simd::Isa::Avx2: {
#if TRIOXIDE_HAS_AVXVNNI_TARGET
      __builtin_cpu_init();
      if (__builtin_cpu_supports("avxvnni")) {
        static const KernelSet kAvx2Vnni{
            reset_avx2, add_avx2, subtract_avx2, evaluate_avx2,
            evaluate_dual_avx2, update_dual_avx2, reset16_avx2,
            update_dual16_avx2, evaluate16_avx2, evaluate_dual16_avxvnni,
            "avx2"};
        return kAvx2Vnni;
      }
#endif
      static const KernelSet kAvx2{reset_avx2, add_avx2, subtract_avx2,
                                   evaluate_avx2, evaluate_dual_avx2,
                                   update_dual_avx2, reset16_avx2,
                                   update_dual16_avx2, evaluate16_avx2,
                                   evaluate_dual16_avx2, "avx2"};
      return kAvx2;
    }
#else
    case simd::Isa::Sse41:
    case simd::Isa::Avx2:
#endif
#if TRIOXIDE_HAS_NEON
    case simd::Isa::Neon: {
      static const KernelSet kNeon{reset_neon, add_neon, subtract_neon,
                                   evaluate_neon, evaluate_dual_scalar,
                                   update_dual_neon, reset16_neon,
                                   update_dual16_neon, evaluate16_neon,
                                   evaluate_dual16_neon, "neon"};
      return kNeon;
    }
#else
    case simd::Isa::Neon:
#endif
    case simd::Isa::Scalar:
      break;
  }
  return kScalar;
}

const KernelSet& active_kernels() noexcept {
  static const KernelSet* kernels = &kernels_for(simd::active_isa());
  return *kernels;
}

const std::int16_t* feature_row(const Network& network, Piece piece,
                                Square square, Color perspective,
                                const BucketContext& context) noexcept {
  const int piece_value = static_cast<int>(piece);
  const int square_value = static_cast<int>(square);
  if (network.hidden <= 0 || piece_value < 1 || piece_value > 12 ||
      square_value < 0 || square_value >= 64) {
    return nullptr;
  }
  int piece_index = piece_value - 1;
  if (network.format_version >= 2 && perspective == Color::Black) {
    piece_index = piece_index < 6 ? piece_index + 6 : piece_index - 6;
  }
  const int relative_square =
      perspective == Color::White ? square_value : (square_value ^ 56);
  if (network.format_version == static_cast<int>(kFormatVersionV5)) {
    const int mirrored_square = relative_square ^ context.flip;
    const std::size_t row =
        static_cast<std::size_t>(context.bucket) *
            static_cast<std::size_t>(kInputs) +
        static_cast<std::size_t>(piece_index * 64 + mirrored_square);
    return network.feature_weights.data() +
           row * static_cast<std::size_t>(network.hidden);
  }
  return network.feature_weights.data() +
         static_cast<std::size_t>(piece_index * 64 + relative_square) *
             static_cast<std::size_t>(network.hidden);
}

void apply_feature_changes(std::int32_t* dst_white, std::int32_t* dst_black,
                           const std::int32_t* src_white,
                           const std::int32_t* src_black,
                           const Network& network,
                           const FeatureChange* changes, int count,
                           const BucketContext& white_bucket,
                           const BucketContext& black_bucket) noexcept {
  if (network.hidden <= 0) {
    return;
  }
  if (changes == nullptr || count <= 0) {
    if (dst_white != src_white) {
      std::copy_n(src_white, network.hidden, dst_white);
    }
    if (dst_black != src_black) {
      std::copy_n(src_black, network.hidden, dst_black);
    }
    return;
  }
  const KernelSet& kernels = active_kernels();
  const std::int16_t* white_rows[4];
  const std::int16_t* black_rows[4];
  std::int8_t signs[4];
  int index = 0;
  while (index < count) {
    int chunk = 0;
    while (chunk < 4 && index < count) {
      const FeatureChange change = changes[index++];
      if (change.piece == Piece::None) {
        continue;
      }
      const std::int16_t* white_row = feature_row(
          network, change.piece, change.square, Color::White, white_bucket);
      const std::int16_t* black_row = feature_row(
          network, change.piece, change.square, Color::Black, black_bucket);
      if (white_row == nullptr || black_row == nullptr) {
        continue;
      }
      white_rows[chunk] = white_row;
      black_rows[chunk] = black_row;
      signs[chunk] = change.add ? 1 : -1;
      ++chunk;
    }
    if (chunk > 0) {
      kernels.update_dual(dst_white, dst_black, src_white, src_black,
                          white_rows, black_rows, signs, chunk,
                          network.hidden);
    }
  }
}

void apply_feature_changes16(std::int16_t* dst_white, std::int16_t* dst_black,
                             const std::int16_t* src_white,
                             const std::int16_t* src_black,
                             const Network& network,
                             const FeatureChange* changes, int count,
                             const BucketContext& white_bucket,
                             const BucketContext& black_bucket) noexcept {
  if (network.hidden <= 0) {
    return;
  }
  if (changes == nullptr || count <= 0) {
    if (dst_white != src_white) {
      std::copy_n(src_white, network.hidden, dst_white);
    }
    if (dst_black != src_black) {
      std::copy_n(src_black, network.hidden, dst_black);
    }
    return;
  }
  const KernelSet& kernels = active_kernels();
  const std::int16_t* white_rows[4];
  const std::int16_t* black_rows[4];
  std::int8_t signs[4];
  const std::int16_t* current_white = src_white;
  const std::int16_t* current_black = src_black;
  bool applied = false;
  int index = 0;
  if (network.format_version != static_cast<int>(kFormatVersionV5)) {
    const bool color_relative = network.format_version >= 2;
    const std::size_t hidden = static_cast<std::size_t>(network.hidden);
    const std::int16_t* base = network.feature_weights.data();
    if (count <= 4) {
      int chunk = 0;
      for (int entry = 0; entry < count; ++entry) {
        const FeatureChange change = changes[entry];
        const int piece_value = static_cast<int>(change.piece);
        const int square_value = static_cast<int>(change.square);
        if (piece_value < 1 || piece_value > 12 || square_value >= 64) {
          continue;
        }
        const int white_piece = piece_value - 1;
        const int black_piece =
            color_relative
                ? (white_piece < 6 ? white_piece + 6 : white_piece - 6)
                : white_piece;
        white_rows[chunk] =
            base + static_cast<std::size_t>(white_piece * 64 + square_value) *
                       hidden;
        black_rows[chunk] =
            base + static_cast<std::size_t>(black_piece * 64 +
                                            (square_value ^ 56)) *
                       hidden;
        signs[chunk] = change.add ? 1 : -1;
        ++chunk;
      }
      if (chunk > 0) {
        kernels.update_dual16(dst_white, dst_black, src_white, src_black,
                              white_rows, black_rows, signs, chunk,
                              network.hidden);
      } else if (dst_white != src_white) {
        std::copy_n(src_white, network.hidden, dst_white);
        if (dst_black != src_black) {
          std::copy_n(src_black, network.hidden, dst_black);
        }
      } else if (dst_black != src_black) {
        std::copy_n(src_black, network.hidden, dst_black);
      }
      return;
    }
    while (index < count) {
      int chunk = 0;
      while (chunk < 4 && index < count) {
        const FeatureChange change = changes[index++];
        const int piece_value = static_cast<int>(change.piece);
        const int square_value = static_cast<int>(change.square);
        if (piece_value < 1 || piece_value > 12 || square_value >= 64) {
          continue;
        }
        const int white_piece = piece_value - 1;
        const int black_piece =
            color_relative
                ? (white_piece < 6 ? white_piece + 6 : white_piece - 6)
                : white_piece;
        white_rows[chunk] =
            base + static_cast<std::size_t>(white_piece * 64 + square_value) *
                       hidden;
        black_rows[chunk] =
            base + static_cast<std::size_t>(black_piece * 64 +
                                            (square_value ^ 56)) *
                       hidden;
        signs[chunk] = change.add ? 1 : -1;
        ++chunk;
      }
      if (chunk > 0) {
        kernels.update_dual16(dst_white, dst_black, current_white,
                             current_black, white_rows, black_rows, signs,
                             chunk, network.hidden);
        current_white = dst_white;
        current_black = dst_black;
        applied = true;
      }
    }
  } else {
    const std::size_t hidden = static_cast<std::size_t>(network.hidden);
    const std::int16_t* base = network.feature_weights.data();
    const std::size_t white_bucket_offset =
        static_cast<std::size_t>(white_bucket.bucket) *
        static_cast<std::size_t>(kInputs);
    const std::size_t black_bucket_offset =
        static_cast<std::size_t>(black_bucket.bucket) *
        static_cast<std::size_t>(kInputs);
    while (index < count) {
      int chunk = 0;
      while (chunk < 4 && index < count) {
        const FeatureChange change = changes[index++];
        const int piece_value = static_cast<int>(change.piece);
        const int square_value = static_cast<int>(change.square);
        if (piece_value < 1 || piece_value > 12 || square_value >= 64) {
          continue;
        }
        const int white_piece = piece_value - 1;
        const int black_piece =
            white_piece < 6 ? white_piece + 6 : white_piece - 6;
        const int white_square = square_value ^ white_bucket.flip;
        const int black_square =
            (square_value ^ 56) ^ black_bucket.flip;
        white_rows[chunk] =
            base + (white_bucket_offset +
                    static_cast<std::size_t>(white_piece * 64 + white_square)) *
                       hidden;
        black_rows[chunk] =
            base + (black_bucket_offset +
                    static_cast<std::size_t>(black_piece * 64 + black_square)) *
                       hidden;
        signs[chunk] = change.add ? 1 : -1;
        ++chunk;
      }
      if (chunk > 0) {
        kernels.update_dual16(dst_white, dst_black, current_white,
                              current_black, white_rows, black_rows, signs,
                              chunk, network.hidden);
        current_white = dst_white;
        current_black = dst_black;
        applied = true;
      }
    }
  }
  if (!applied) {
    if (dst_white != src_white) {
      std::copy_n(src_white, network.hidden, dst_white);
    }
    if (dst_black != src_black) {
      std::copy_n(src_black, network.hidden, dst_black);
    }
  }
}

void apply_single_changes(std::int32_t* values, const Network& network,
                          Color perspective, const BucketContext& context,
                          const FeatureChange* changes,
                          int count) noexcept {
  if (network.hidden <= 0 || changes == nullptr || count <= 0) {
    return;
  }
  const KernelSet& kernels = active_kernels();
  const std::int16_t* rows[4];
  std::int8_t signs[4];
  int index = 0;
  while (index < count) {
    int chunk = 0;
    while (chunk < 4 && index < count) {
      const FeatureChange change = changes[index++];
      if (change.piece == Piece::None) {
        continue;
      }
      const std::int16_t* row =
          feature_row(network, change.piece, change.square, perspective,
                      context);
      if (row == nullptr) {
        continue;
      }
      rows[chunk] = row;
      signs[chunk] = change.add ? 1 : -1;
      ++chunk;
    }
    if (chunk > 0) {
      // Aliasing both perspectives to the same accumulator reuses the dual
      // update kernels for a single-perspective Finny refresh.
      kernels.update_dual(values, values, values, values, rows, rows, signs,
                          chunk, network.hidden);
    }
  }
}

void apply_single_changes16(std::int16_t* values, const Network& network,
                            Color perspective, const BucketContext& context,
                            const FeatureChange* changes,
                            int count) noexcept {
  if (network.hidden <= 0 || changes == nullptr || count <= 0) {
    return;
  }
  const KernelSet& kernels = active_kernels();
  const std::int16_t* rows[4];
  std::int8_t signs[4];
  int index = 0;
  while (index < count) {
    int chunk = 0;
    while (chunk < 4 && index < count) {
      const FeatureChange change = changes[index++];
      if (change.piece == Piece::None) {
        continue;
      }
      const std::int16_t* row =
          feature_row(network, change.piece, change.square, perspective,
                      context);
      if (row == nullptr) {
        continue;
      }
      rows[chunk] = row;
      signs[chunk] = change.add ? 1 : -1;
      ++chunk;
    }
    if (chunk > 0) {
      kernels.update_dual16(values, values, values, values, rows, rows, signs,
                            chunk, network.hidden);
    }
  }
}

BucketContext king_context_or_default(const Network& network,
                                      Color perspective,
                                      Square king_square) noexcept {
  if (network.format_version != static_cast<int>(kFormatVersionV5)) {
    return BucketContext{};
  }
  return king_bucket_context(network, perspective, king_square);
}

Square infer_new_king(const FeatureChange* changes, int count,
                      Piece king_piece, Square fallback) noexcept {
  if (changes == nullptr) {
    return fallback;
  }
  Square result = fallback;
  for (int index = 0; index < count; ++index) {
    if (changes[index].piece == king_piece && changes[index].add) {
      result = changes[index].square;
    }
  }
  return result;
}

}  // namespace

void reset_accumulator(Accumulator& accumulator,
                       const Network& network) noexcept {
  active_kernels().reset(accumulator.values.data(),
                         network.feature_bias.data(), network.hidden);
}

void reset_accumulator(Accumulator16& accumulator,
                       const Network& network) noexcept {
  active_kernels().reset16(accumulator.values.data(),
                           network.feature_bias.data(), network.hidden);
}

void add_piece(Accumulator& accumulator, const Network& network, Piece piece,
               Square square, Color perspective) noexcept {
  add_piece(accumulator, network, piece, square, perspective, Square::None);
}

void add_piece(Accumulator& accumulator, const Network& network, Piece piece,
               Square square, Color perspective,
               Square king_square) noexcept {
  const BucketContext context =
      king_context_or_default(network, perspective, king_square);
  if (const std::int16_t* weights =
          feature_row(network, piece, square, perspective, context)) {
    active_kernels().add(accumulator.values.data(), weights, network.hidden);
  }
}

void remove_piece(Accumulator& accumulator, const Network& network, Piece piece,
                  Square square, Color perspective) noexcept {
  remove_piece(accumulator, network, piece, square, perspective, Square::None);
}

void remove_piece(Accumulator& accumulator, const Network& network, Piece piece,
                  Square square, Color perspective,
                  Square king_square) noexcept {
  const BucketContext context =
      king_context_or_default(network, perspective, king_square);
  if (const std::int16_t* weights =
          feature_row(network, piece, square, perspective, context)) {
    active_kernels().subtract(accumulator.values.data(), weights,
                              network.hidden);
  }
}

void update_accumulator(Accumulator& accumulator, const Network& network,
                        Color perspective, Square king_square,
                        const FeatureChange* changes, int count) noexcept {
  const BucketContext context =
      king_context_or_default(network, perspective, king_square);
  apply_single_changes(accumulator.values.data(), network, perspective,
                       context, changes, count);
}

void update_accumulator(Accumulator16& accumulator, const Network& network,
                        Color perspective, Square king_square,
                        const FeatureChange* changes, int count) noexcept {
  const BucketContext context =
      king_context_or_default(network, perspective, king_square);
  apply_single_changes16(accumulator.values.data(), network, perspective,
                         context, changes, count);
}

void update_accumulators(Accumulator& white, Accumulator& black,
                         const Network& network, const FeatureChange* changes,
                         int count) noexcept {
  update_accumulators(white, black, network, changes, count, Square::None,
                      Square::None);
}

void update_accumulators(Accumulator& white, Accumulator& black,
                         const Network& network, const FeatureChange* changes,
                         int count, Square white_king,
                         Square black_king) noexcept {
  const Square inferred_white =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? infer_new_king(changes, count, Piece::WhiteKing, white_king)
          : white_king;
  const Square inferred_black =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? infer_new_king(changes, count, Piece::BlackKing, black_king)
          : black_king;
  const BucketContext white_context =
      king_context_or_default(network, Color::White, inferred_white);
  const BucketContext black_context =
      king_context_or_default(network, Color::Black, inferred_black);
  apply_feature_changes(white.values.data(), black.values.data(),
                        white.values.data(), black.values.data(), network,
                        changes, count, white_context, black_context);
}

void update_accumulators(Accumulator& dst_white, Accumulator& dst_black,
                         const Accumulator& src_white,
                         const Accumulator& src_black, const Network& network,
                         const FeatureChange* changes, int count) noexcept {
  update_accumulators(dst_white, dst_black, src_white, src_black, network,
                      changes, count, Square::None, Square::None);
}

void update_accumulators(Accumulator& dst_white, Accumulator& dst_black,
                         const Accumulator& src_white,
                         const Accumulator& src_black, const Network& network,
                         const FeatureChange* changes, int count,
                         Square white_king, Square black_king) noexcept {
  const Square inferred_white =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? infer_new_king(changes, count, Piece::WhiteKing, white_king)
          : white_king;
  const Square inferred_black =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? infer_new_king(changes, count, Piece::BlackKing, black_king)
          : black_king;
  const BucketContext white_context =
      king_context_or_default(network, Color::White, inferred_white);
  const BucketContext black_context =
      king_context_or_default(network, Color::Black, inferred_black);
  apply_feature_changes(dst_white.values.data(), dst_black.values.data(),
                        src_white.values.data(), src_black.values.data(),
                        network, changes, count, white_context, black_context);
}

void update_accumulators(Accumulator16& white, Accumulator16& black,
                         const Network& network, const FeatureChange* changes,
                         int count) noexcept {
  update_accumulators(white, black, network, changes, count, Square::None,
                      Square::None);
}

void update_accumulators(Accumulator16& white, Accumulator16& black,
                         const Network& network, const FeatureChange* changes,
                         int count, Square white_king,
                         Square black_king) noexcept {
  const Square inferred_white =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? infer_new_king(changes, count, Piece::WhiteKing, white_king)
          : white_king;
  const Square inferred_black =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? infer_new_king(changes, count, Piece::BlackKing, black_king)
          : black_king;
  const BucketContext white_context =
      king_context_or_default(network, Color::White, inferred_white);
  const BucketContext black_context =
      king_context_or_default(network, Color::Black, inferred_black);
  apply_feature_changes16(white.values.data(), black.values.data(),
                          white.values.data(), black.values.data(), network,
                          changes, count, white_context, black_context);
}

void update_accumulators(Accumulator16& dst_white, Accumulator16& dst_black,
                         const Accumulator16& src_white,
                         const Accumulator16& src_black,
                         const Network& network, const FeatureChange* changes,
                         int count) noexcept {
  update_accumulators(dst_white, dst_black, src_white, src_black, network,
                      changes, count, Square::None, Square::None);
}

void update_accumulators(Accumulator16& dst_white, Accumulator16& dst_black,
                         const Accumulator16& src_white,
                         const Accumulator16& src_black,
                         const Network& network, const FeatureChange* changes,
                         int count, Square white_king,
                         Square black_king) noexcept {
  if (network.format_version != static_cast<int>(kFormatVersionV5)) {
    apply_feature_changes16(dst_white.values.data(), dst_black.values.data(),
                            src_white.values.data(), src_black.values.data(),
                            network, changes, count, BucketContext{},
                            BucketContext{});
    return;
  }
  const Square inferred_white =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? infer_new_king(changes, count, Piece::WhiteKing, white_king)
          : white_king;
  const Square inferred_black =
      network.format_version == static_cast<int>(kFormatVersionV5)
          ? infer_new_king(changes, count, Piece::BlackKing, black_king)
          : black_king;
  const BucketContext white_context =
      king_context_or_default(network, Color::White, inferred_white);
  const BucketContext black_context =
      king_context_or_default(network, Color::Black, inferred_black);
  apply_feature_changes16(dst_white.values.data(), dst_black.values.data(),
                          src_white.values.data(), src_black.values.data(),
                          network, changes, count, white_context,
                          black_context);
}

Score evaluate(const Network& network, const Accumulator& accumulator) noexcept {
  return active_kernels().evaluate(network, accumulator);
}

Score evaluate(const Network& network,
               const Accumulator16& accumulator) noexcept {
  return active_kernels().evaluate16(network, accumulator);
}

Score evaluate_dual(const Network& network, const Accumulator& stm,
                    const Accumulator& ntm, int output_bucket) noexcept {
  return active_kernels().evaluate_dual(network, stm, ntm, output_bucket);
}

Score evaluate_dual(const Network& network, const Accumulator16& stm,
                    const Accumulator16& ntm, int output_bucket) noexcept {
  return active_kernels().evaluate_dual16(network, stm, ntm, output_bucket);
}

}  // namespace trioxide::nnue
