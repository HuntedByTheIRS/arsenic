#include "kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "trioxide/simd.hpp"

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SCENT_HAS_X86_SIMD 1
#else
#define SCENT_HAS_X86_SIMD 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SCENT_HAS_NEON 1
#else
#define SCENT_HAS_NEON 0
#endif

namespace scent::kernels {

namespace {

constexpr std::int32_t kActivationLimit = 255;
constexpr std::int64_t kOutputDenominator = 255 * 64 * 256;

std::int32_t activate(std::int32_t value) noexcept {
  const std::int32_t clamped = std::clamp(value, 0, kActivationLimit);
  return clamped * clamped;
}

std::int32_t finish_output(std::int64_t total, std::int32_t output_bias,
                           std::uint32_t eval_scale_q8,
                           std::int32_t bound) noexcept {
  total /= kActivationLimit;
  total += output_bias;
  total *= static_cast<std::int64_t>(eval_scale_q8);
  total /= kOutputDenominator;
  const std::int64_t clamped =
      std::clamp(total, -static_cast<std::int64_t>(bound),
                 static_cast<std::int64_t>(bound));
  return static_cast<std::int32_t>(clamped);
}

void add_row_scalar(std::int32_t* dst, const std::int16_t* weights,
                    int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    dst[index] += weights[index];
  }
}

void subtract_row_scalar(std::int32_t* dst, const std::int16_t* weights,
                         int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    dst[index] -= weights[index];
  }
}

std::int32_t dual_output_scalar(const std::int32_t* stm,
                                const std::int32_t* ntm,
                                const std::int16_t* weights, int hidden,
                                std::int32_t output_bias,
                                std::uint32_t eval_scale_q8, std::int32_t bound,
                                bool weights_fit_int8) noexcept {
  (void)weights_fit_int8;
  std::int64_t total = 0;
  for (int index = 0; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate(ntm[index])) *
             weights[hidden + index];
  }
  return finish_output(total, output_bias, eval_scale_q8, bound);
}

std::int32_t activate16(std::int16_t value) noexcept {
  const std::int32_t clamped =
      std::clamp<std::int32_t>(value, 0, kActivationLimit);
  return clamped * clamped;
}

std::int32_t dual_output16_scalar(const std::int16_t* stm,
                                  const std::int16_t* ntm,
                                  const std::int16_t* weights, int hidden,
                                  std::int32_t output_bias,
                                  std::uint32_t eval_scale_q8,
                                  std::int32_t bound,
                                  bool weights_fit_int8) noexcept {
  (void)weights_fit_int8;
  std::int64_t total = 0;
  for (int index = 0; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate16(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate16(ntm[index])) *
             weights[hidden + index];
  }
  return finish_output(total, output_bias, eval_scale_q8, bound);
}

void copy_add_rows16_scalar(std::int16_t* dst, const std::int16_t* src,
                            const std::int16_t* const* rows,
                            const std::int8_t* signs, int count,
                            int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    std::int32_t value = src[index];
    for (int row = 0; row < count; ++row) {
      value += static_cast<std::int32_t>(signs[row]) * rows[row][index];
    }
    dst[index] = static_cast<std::int16_t>(value);
  }
}

void add_row16_scalar(std::int16_t* dst, const std::int16_t* weights,
                      int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    dst[index] = static_cast<std::int16_t>(dst[index] + weights[index]);
  }
}

void subtract_row16_scalar(std::int16_t* dst, const std::int16_t* weights,
                           int hidden) noexcept {
  for (int index = 0; index < hidden; ++index) {
    dst[index] = static_cast<std::int16_t>(dst[index] - weights[index]);
  }
}

#if SCENT_HAS_X86_SIMD

__attribute__((target("sse4.1"))) void add_row_sse41(std::int32_t* dst,
                                                    const std::int16_t* weights,
                                                    int hidden) noexcept {
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    const __m128i wide = _mm_cvtepi16_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(weights + index)));
    const __m128i current =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + index));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + index),
                     _mm_add_epi32(current, wide));
  }
  for (; index < hidden; ++index) {
    dst[index] += weights[index];
  }
}

__attribute__((target("sse4.1"))) void subtract_row_sse41(
    std::int32_t* dst, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    const __m128i wide = _mm_cvtepi16_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(weights + index)));
    const __m128i current =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + index));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + index),
                     _mm_sub_epi32(current, wide));
  }
  for (; index < hidden; ++index) {
    dst[index] -= weights[index];
  }
}

__attribute__((target("sse4.1"))) std::int64_t dual_output_sse41_fast(
    const std::int32_t* stm, const std::int32_t* ntm,
    const std::int16_t* weights, int hidden) noexcept {
  const __m128i zero = _mm_setzero_si128();
  const __m128i limit = _mm_set1_epi32(kActivationLimit);
  __m128i sum = _mm_setzero_si128();
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    for (int side = 0; side < 2; ++side) {
      const std::int32_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m128i low =
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc + index));
      __m128i high =
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc + index + 4));
      low = _mm_min_epi32(_mm_max_epi32(low, zero), limit);
      high = _mm_min_epi32(_mm_max_epi32(high, zero), limit);
      const __m128i activations = _mm_packs_epi32(low, high);
      const __m128i packed_weights = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(side_weights));
      const __m128i products =
          _mm_mullo_epi16(packed_weights, activations);
      const __m128i pairs = _mm_madd_epi16(products, activations);
      sum = _mm_add_epi32(sum, pairs);
    }
  }
  alignas(16) std::int32_t lanes[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(lanes), sum);
  std::int64_t total = 0;
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate(ntm[index])) *
             weights[hidden + index];
  }
  return total;
}

__attribute__((target("sse4.1"))) std::int32_t dual_output_sse41(
    const std::int32_t* stm, const std::int32_t* ntm,
    const std::int16_t* weights, int hidden, std::int32_t output_bias,
    std::uint32_t eval_scale_q8, std::int32_t bound,
    bool weights_fit_int8) noexcept {
  // The fast path sums pair products in four int32 lanes. With int8 weights
  // at +-127 and saturated activations, a lane grows by at most
  // 2 * 2 * 127 * 255 * 255 = 33,020,700 per 8 hidden units, so hidden above
  // 256 can exceed INT32_MAX. Larger blocks use the int64 general path.
  constexpr int kSse41FastMaxHidden = 256;
  if (weights_fit_int8 && hidden <= kSse41FastMaxHidden) {
    return finish_output(
        dual_output_sse41_fast(stm, ntm, weights, hidden), output_bias,
        eval_scale_q8, bound);
  }
  const __m128i zero = _mm_setzero_si128();
  const __m128i limit = _mm_set1_epi32(kActivationLimit);
  __m128i sum_even = _mm_setzero_si128();
  __m128i sum_odd = _mm_setzero_si128();
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    for (int side = 0; side < 2; ++side) {
      const std::int32_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m128i value =
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc + index));
      value = _mm_max_epi32(value, zero);
      value = _mm_min_epi32(value, limit);
      value = _mm_mullo_epi32(value, value);
      const __m128i wide = _mm_cvtepi16_epi32(_mm_loadl_epi64(
          reinterpret_cast<const __m128i*>(side_weights)));
      sum_even = _mm_add_epi64(sum_even, _mm_mul_epi32(value, wide));
      sum_odd = _mm_add_epi64(
          sum_odd,
          _mm_mul_epi32(_mm_srli_epi64(value, 32), _mm_srli_epi64(wide, 32)));
    }
  }
  alignas(16) std::int64_t even[2];
  alignas(16) std::int64_t odd[2];
  _mm_store_si128(reinterpret_cast<__m128i*>(even), sum_even);
  _mm_store_si128(reinterpret_cast<__m128i*>(odd), sum_odd);
  std::int64_t total = even[0] + even[1] + odd[0] + odd[1];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate(ntm[index])) *
             weights[hidden + index];
  }
  return finish_output(total, output_bias, eval_scale_q8, bound);
}

__attribute__((target("sse4.1"))) std::int64_t dual_output16_sse41_fast(
    const std::int16_t* stm, const std::int16_t* ntm,
    const std::int16_t* weights, int hidden) noexcept {
  const __m128i zero = _mm_setzero_si128();
  const __m128i limit = _mm_set1_epi16(kActivationLimit);
  __m128i sum = _mm_setzero_si128();
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    for (int side = 0; side < 2; ++side) {
      const std::int16_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m128i activations = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(acc + index));
      activations = _mm_min_epi16(_mm_max_epi16(activations, zero), limit);
      const __m128i packed_weights = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(side_weights));
      const __m128i products =
          _mm_mullo_epi16(packed_weights, activations);
      const __m128i pairs = _mm_madd_epi16(products, activations);
      sum = _mm_add_epi32(sum, pairs);
    }
  }
  alignas(16) std::int32_t lanes[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(lanes), sum);
  std::int64_t total = 0;
  for (const std::int32_t lane : lanes) {
    total += lane;
  }
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate16(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate16(ntm[index])) *
             weights[hidden + index];
  }
  return total;
}

__attribute__((target("sse4.1"))) std::int32_t dual_output16_sse41(
    const std::int16_t* stm, const std::int16_t* ntm,
    const std::int16_t* weights, int hidden, std::int32_t output_bias,
    std::uint32_t eval_scale_q8, std::int32_t bound,
    bool weights_fit_int8) noexcept {
  constexpr int kSse41FastMaxHidden = 256;
  if (weights_fit_int8 && hidden <= kSse41FastMaxHidden) {
    return finish_output(
        dual_output16_sse41_fast(stm, ntm, weights, hidden), output_bias,
        eval_scale_q8, bound);
  }
  const __m128i zero = _mm_setzero_si128();
  const __m128i limit = _mm_set1_epi32(kActivationLimit);
  __m128i sum_even = _mm_setzero_si128();
  __m128i sum_odd = _mm_setzero_si128();
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    for (int side = 0; side < 2; ++side) {
      const std::int16_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m128i value = _mm_cvtepi16_epi32(_mm_loadl_epi64(
          reinterpret_cast<const __m128i*>(acc + index)));
      value = _mm_max_epi32(value, zero);
      value = _mm_min_epi32(value, limit);
      value = _mm_mullo_epi32(value, value);
      const __m128i wide = _mm_cvtepi16_epi32(_mm_loadl_epi64(
          reinterpret_cast<const __m128i*>(side_weights)));
      sum_even = _mm_add_epi64(sum_even, _mm_mul_epi32(value, wide));
      sum_odd = _mm_add_epi64(
          sum_odd,
          _mm_mul_epi32(_mm_srli_epi64(value, 32), _mm_srli_epi64(wide, 32)));
    }
  }
  alignas(16) std::int64_t even[2];
  alignas(16) std::int64_t odd[2];
  _mm_store_si128(reinterpret_cast<__m128i*>(even), sum_even);
  _mm_store_si128(reinterpret_cast<__m128i*>(odd), sum_odd);
  std::int64_t total = even[0] + even[1] + odd[0] + odd[1];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate16(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate16(ntm[index])) *
             weights[hidden + index];
  }
  return finish_output(total, output_bias, eval_scale_q8, bound);
}

__attribute__((target("sse4.1"))) void copy_add_rows16_sse41(
    std::int16_t* dst, const std::int16_t* src,
    const std::int16_t* const* rows, const std::int8_t* signs, int count,
    int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    __m128i value =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + index));
    for (int row = 0; row < count; ++row) {
      const __m128i weight = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(rows[row] + index));
      if (signs[row] >= 0) {
        value = _mm_add_epi16(value, weight);
      } else {
        value = _mm_sub_epi16(value, weight);
      }
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + index), value);
  }
  for (; index < hidden; ++index) {
    std::int32_t value = src[index];
    for (int row = 0; row < count; ++row) {
      value += static_cast<std::int32_t>(signs[row]) * rows[row][index];
    }
    dst[index] = static_cast<std::int16_t>(value);
  }
}

__attribute__((target("sse4.1"))) void add_row16_sse41(
    std::int16_t* dst, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i current =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + index));
    const __m128i weight =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + index));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + index),
                     _mm_add_epi16(current, weight));
  }
  for (; index < hidden; ++index) {
    dst[index] = static_cast<std::int16_t>(dst[index] + weights[index]);
  }
}

__attribute__((target("sse4.1"))) void subtract_row16_sse41(
    std::int16_t* dst, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m128i current =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + index));
    const __m128i weight =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + index));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + index),
                     _mm_sub_epi16(current, weight));
  }
  for (; index < hidden; ++index) {
    dst[index] = static_cast<std::int16_t>(dst[index] - weights[index]);
  }
}

__attribute__((target("avx2"))) void add_row_avx2(std::int32_t* dst,
                                                  const std::int16_t* weights,
                                                  int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m256i wide = _mm256_cvtepi16_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + index)));
    const __m256i current =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + index));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + index),
                        _mm256_add_epi32(current, wide));
  }
  for (; index < hidden; ++index) {
    dst[index] += weights[index];
  }
}

__attribute__((target("avx2"))) void subtract_row_avx2(
    std::int32_t* dst, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const __m256i wide = _mm256_cvtepi16_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + index)));
    const __m256i current =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + index));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + index),
                        _mm256_sub_epi32(current, wide));
  }
  for (; index < hidden; ++index) {
    dst[index] -= weights[index];
  }
}

__attribute__((target("avx2"))) std::int64_t dual_output_avx2_fast(
    const std::int32_t* stm, const std::int32_t* ntm,
    const std::int16_t* weights, int hidden) noexcept {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi32(kActivationLimit);
  __m256i sum = _mm256_setzero_si256();
  int index = 0;
  for (; index + 16 <= hidden; index += 16) {
    for (int side = 0; side < 2; ++side) {
      const std::int32_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m256i low = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(acc + index));
      __m256i high = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(acc + index + 8));
      low = _mm256_min_epi32(_mm256_max_epi32(low, zero), limit);
      high = _mm256_min_epi32(_mm256_max_epi32(high, zero), limit);
      __m256i activations = _mm256_packs_epi32(low, high);
      activations = _mm256_permute4x64_epi64(activations, 0xD8);
      const __m256i packed_weights = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(side_weights));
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
    total += static_cast<std::int64_t>(activate(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate(ntm[index])) *
             weights[hidden + index];
  }
  return total;
}

__attribute__((target("avx2"))) std::int32_t dual_output_avx2(
    const std::int32_t* stm, const std::int32_t* ntm,
    const std::int16_t* weights, int hidden, std::int32_t output_bias,
    std::uint32_t eval_scale_q8, std::int32_t bound,
    bool weights_fit_int8) noexcept {
  // Same int32-lane bound as SSE4.1, spread over eight lanes. Hidden above
  // 512 leaves too little margin below INT32_MAX, so use the int64 path.
  constexpr int kAvx2FastMaxHidden = 512;
  if (weights_fit_int8 && hidden <= kAvx2FastMaxHidden) {
    const std::int64_t fast_total = dual_output_avx2_fast(
        stm, ntm, weights, hidden);
    return finish_output(fast_total, output_bias, eval_scale_q8, bound);
  }
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi32(kActivationLimit);
  __m256i sum_even = _mm256_setzero_si256();
  __m256i sum_odd = _mm256_setzero_si256();
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    for (int side = 0; side < 2; ++side) {
      const std::int32_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m256i value = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(acc + index));
      value = _mm256_max_epi32(value, zero);
      value = _mm256_min_epi32(value, limit);
      value = _mm256_mullo_epi32(value, value);
      const __m256i wide = _mm256_cvtepi16_epi32(_mm_loadu_si128(
          reinterpret_cast<const __m128i*>(side_weights)));
      sum_even = _mm256_add_epi64(sum_even, _mm256_mul_epi32(value, wide));
      sum_odd = _mm256_add_epi64(
          sum_odd,
          _mm256_mul_epi32(_mm256_srli_epi64(value, 32),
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
    total += static_cast<std::int64_t>(activate(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate(ntm[index])) *
             weights[hidden + index];
  }
  return finish_output(total, output_bias, eval_scale_q8, bound);
}

__attribute__((target("avx2"))) std::int64_t dual_output16_avx2_fast(
    const std::int16_t* stm, const std::int16_t* ntm,
    const std::int16_t* weights, int hidden) noexcept {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi16(kActivationLimit);
  __m256i sum = _mm256_setzero_si256();
  int index = 0;
  for (; index + 16 <= hidden; index += 16) {
    for (int side = 0; side < 2; ++side) {
      const std::int16_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m256i activations = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(acc + index));
      activations = _mm256_min_epi16(_mm256_max_epi16(activations, zero),
                                     limit);
      const __m256i packed_weights = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(side_weights));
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
    total += static_cast<std::int64_t>(activate16(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate16(ntm[index])) *
             weights[hidden + index];
  }
  return total;
}

__attribute__((target("avx2"))) std::int32_t dual_output16_avx2(
    const std::int16_t* stm, const std::int16_t* ntm,
    const std::int16_t* weights, int hidden, std::int32_t output_bias,
    std::uint32_t eval_scale_q8, std::int32_t bound,
    bool weights_fit_int8) noexcept {
  constexpr int kAvx2FastMaxHidden = 512;
  if (weights_fit_int8 && hidden <= kAvx2FastMaxHidden) {
    return finish_output(
        dual_output16_avx2_fast(stm, ntm, weights, hidden), output_bias,
        eval_scale_q8, bound);
  }
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi32(kActivationLimit);
  __m256i sum_even = _mm256_setzero_si256();
  __m256i sum_odd = _mm256_setzero_si256();
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    for (int side = 0; side < 2; ++side) {
      const std::int16_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      __m256i value = _mm256_cvtepi16_epi32(_mm_loadu_si128(
          reinterpret_cast<const __m128i*>(acc + index)));
      value = _mm256_max_epi32(value, zero);
      value = _mm256_min_epi32(value, limit);
      value = _mm256_mullo_epi32(value, value);
      const __m256i wide = _mm256_cvtepi16_epi32(_mm_loadu_si128(
          reinterpret_cast<const __m128i*>(side_weights)));
      sum_even = _mm256_add_epi64(sum_even, _mm256_mul_epi32(value, wide));
      sum_odd = _mm256_add_epi64(
          sum_odd,
          _mm256_mul_epi32(_mm256_srli_epi64(value, 32),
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
    total += static_cast<std::int64_t>(activate16(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate16(ntm[index])) *
             weights[hidden + index];
  }
  return finish_output(total, output_bias, eval_scale_q8, bound);
}

__attribute__((target("avx2"))) void copy_add_rows16_avx2(
    std::int16_t* dst, const std::int16_t* src,
    const std::int16_t* const* rows, const std::int8_t* signs, int count,
    int hidden) noexcept {
  int index = 0;
  for (; index + 16 <= hidden; index += 16) {
    __m256i value =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + index));
    for (int row = 0; row < count; ++row) {
      const __m256i weight = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(rows[row] + index));
      if (signs[row] >= 0) {
        value = _mm256_add_epi16(value, weight);
      } else {
        value = _mm256_sub_epi16(value, weight);
      }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + index), value);
  }
  for (; index < hidden; ++index) {
    std::int32_t value = src[index];
    for (int row = 0; row < count; ++row) {
      value += static_cast<std::int32_t>(signs[row]) * rows[row][index];
    }
    dst[index] = static_cast<std::int16_t>(value);
  }
}

__attribute__((target("avx2"))) void add_row16_avx2(std::int16_t* dst,
                                                    const std::int16_t* weights,
                                                    int hidden) noexcept {
  int index = 0;
  for (; index + 16 <= hidden; index += 16) {
    const __m256i current =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + index));
    const __m256i weight = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(weights + index));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + index),
                        _mm256_add_epi16(current, weight));
  }
  for (; index < hidden; ++index) {
    dst[index] = static_cast<std::int16_t>(dst[index] + weights[index]);
  }
}

__attribute__((target("avx2"))) void subtract_row16_avx2(
    std::int16_t* dst, const std::int16_t* weights, int hidden) noexcept {
  int index = 0;
  for (; index + 16 <= hidden; index += 16) {
    const __m256i current =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + index));
    const __m256i weight = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(weights + index));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + index),
                        _mm256_sub_epi16(current, weight));
  }
  for (; index < hidden; ++index) {
    dst[index] = static_cast<std::int16_t>(dst[index] - weights[index]);
  }
}

#endif

#if SCENT_HAS_NEON

void add_row_neon(std::int32_t* dst, const std::int16_t* weights,
                  int hidden) noexcept {
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    const int32x4_t wide = vmovl_s16(vld1_s16(weights + index));
    const int32x4_t current = vld1q_s32(dst + index);
    vst1q_s32(dst + index, vaddq_s32(current, wide));
  }
  for (; index < hidden; ++index) {
    dst[index] += weights[index];
  }
}

void subtract_row_neon(std::int32_t* dst, const std::int16_t* weights,
                       int hidden) noexcept {
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    const int32x4_t wide = vmovl_s16(vld1_s16(weights + index));
    const int32x4_t current = vld1q_s32(dst + index);
    vst1q_s32(dst + index, vsubq_s32(current, wide));
  }
  for (; index < hidden; ++index) {
    dst[index] -= weights[index];
  }
}

std::int32_t dual_output_neon(const std::int32_t* stm,
                              const std::int32_t* ntm,
                              const std::int16_t* weights, int hidden,
                              std::int32_t output_bias,
                              std::uint32_t eval_scale_q8, std::int32_t bound,
                              bool weights_fit_int8) noexcept {
  (void)weights_fit_int8;
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t limit = vdupq_n_s32(kActivationLimit);
  int64x2_t sum_low = vdupq_n_s64(0);
  int64x2_t sum_high = vdupq_n_s64(0);
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    for (int side = 0; side < 2; ++side) {
      const std::int32_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      int32x4_t value = vld1q_s32(acc + index);
      value = vmaxq_s32(value, zero);
      value = vminq_s32(value, limit);
      value = vmulq_s32(value, value);
      const int32x4_t wide = vmovl_s16(vld1_s16(side_weights));
      sum_low = vaddq_s64(sum_low,
                          vmull_s32(vget_low_s32(value), vget_low_s32(wide)));
      sum_high =
          vaddq_s64(sum_high,
                    vmull_s32(vget_high_s32(value), vget_high_s32(wide)));
    }
  }
  alignas(16) std::int64_t low[2];
  alignas(16) std::int64_t high[2];
  vst1q_s64(low, sum_low);
  vst1q_s64(high, sum_high);
  std::int64_t total = low[0] + low[1] + high[0] + high[1];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate(ntm[index])) *
             weights[hidden + index];
  }
  return finish_output(total, output_bias, eval_scale_q8, bound);
}

std::int32_t dual_output16_neon(const std::int16_t* stm,
                                const std::int16_t* ntm,
                                const std::int16_t* weights, int hidden,
                                std::int32_t output_bias,
                                std::uint32_t eval_scale_q8, std::int32_t bound,
                                bool weights_fit_int8) noexcept {
  (void)weights_fit_int8;
  const int32x4_t zero = vdupq_n_s32(0);
  const int32x4_t limit = vdupq_n_s32(kActivationLimit);
  int64x2_t sum_low = vdupq_n_s64(0);
  int64x2_t sum_high = vdupq_n_s64(0);
  int index = 0;
  for (; index + 4 <= hidden; index += 4) {
    for (int side = 0; side < 2; ++side) {
      const std::int16_t* acc = side == 0 ? stm : ntm;
      const std::int16_t* side_weights =
          weights + (side == 0 ? 0 : hidden) + index;
      int32x4_t value = vmovl_s16(vld1_s16(acc + index));
      value = vmaxq_s32(value, zero);
      value = vminq_s32(value, limit);
      value = vmulq_s32(value, value);
      const int32x4_t wide = vmovl_s16(vld1_s16(side_weights));
      sum_low = vaddq_s64(sum_low,
                          vmull_s32(vget_low_s32(value), vget_low_s32(wide)));
      sum_high =
          vaddq_s64(sum_high,
                    vmull_s32(vget_high_s32(value), vget_high_s32(wide)));
    }
  }
  alignas(16) std::int64_t low[2];
  alignas(16) std::int64_t high[2];
  vst1q_s64(low, sum_low);
  vst1q_s64(high, sum_high);
  std::int64_t total = low[0] + low[1] + high[0] + high[1];
  for (; index < hidden; ++index) {
    total += static_cast<std::int64_t>(activate16(stm[index])) * weights[index];
    total += static_cast<std::int64_t>(activate16(ntm[index])) *
             weights[hidden + index];
  }
  return finish_output(total, output_bias, eval_scale_q8, bound);
}

void copy_add_rows16_neon(std::int16_t* dst, const std::int16_t* src,
                          const std::int16_t* const* rows,
                          const std::int8_t* signs, int count,
                          int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    int16x8_t value = vld1q_s16(src + index);
    for (int row = 0; row < count; ++row) {
      const int16x8_t weight = vld1q_s16(rows[row] + index);
      if (signs[row] >= 0) {
        value = vaddq_s16(value, weight);
      } else {
        value = vsubq_s16(value, weight);
      }
    }
    vst1q_s16(dst + index, value);
  }
  for (; index < hidden; ++index) {
    std::int32_t value = src[index];
    for (int row = 0; row < count; ++row) {
      value += static_cast<std::int32_t>(signs[row]) * rows[row][index];
    }
    dst[index] = static_cast<std::int16_t>(value);
  }
}

void add_row16_neon(std::int16_t* dst, const std::int16_t* weights,
                    int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const int16x8_t current = vld1q_s16(dst + index);
    const int16x8_t weight = vld1q_s16(weights + index);
    vst1q_s16(dst + index, vaddq_s16(current, weight));
  }
  for (; index < hidden; ++index) {
    dst[index] = static_cast<std::int16_t>(dst[index] + weights[index]);
  }
}

void subtract_row16_neon(std::int16_t* dst, const std::int16_t* weights,
                         int hidden) noexcept {
  int index = 0;
  for (; index + 8 <= hidden; index += 8) {
    const int16x8_t current = vld1q_s16(dst + index);
    const int16x8_t weight = vld1q_s16(weights + index);
    vst1q_s16(dst + index, vsubq_s16(current, weight));
  }
  for (; index < hidden; ++index) {
    dst[index] = static_cast<std::int16_t>(dst[index] - weights[index]);
  }
}

#endif

struct KernelSet {
  DualOutputFn dual_output = nullptr;
  RowFn add_row = nullptr;
  RowFn subtract_row = nullptr;
  DualOutput16Fn dual_output16 = nullptr;
  CopyAddRows16Fn copy_add_rows16 = nullptr;
  Row16Fn add_row16 = nullptr;
  Row16Fn subtract_row16 = nullptr;
  const char* name = "scalar";
};

const KernelSet& kernels_for(trioxide::simd::Isa isa) noexcept {
  static const KernelSet kScalar{dual_output_scalar,
                                 add_row_scalar,
                                 subtract_row_scalar,
                                 dual_output16_scalar,
                                 copy_add_rows16_scalar,
                                 add_row16_scalar,
                                 subtract_row16_scalar,
                                 "scalar"};
#if SCENT_HAS_X86_SIMD
  static const KernelSet kSse41{dual_output_sse41,
                                add_row_sse41,
                                subtract_row_sse41,
                                dual_output16_sse41,
                                copy_add_rows16_sse41,
                                add_row16_sse41,
                                subtract_row16_sse41,
                                "sse41"};
  static const KernelSet kAvx2{dual_output_avx2,
                               add_row_avx2,
                               subtract_row_avx2,
                               dual_output16_avx2,
                               copy_add_rows16_avx2,
                               add_row16_avx2,
                               subtract_row16_avx2,
                               "avx2"};
#endif
#if SCENT_HAS_NEON
  static const KernelSet kNeon{dual_output_neon,
                               add_row_neon,
                               subtract_row_neon,
                               dual_output16_neon,
                               copy_add_rows16_neon,
                               add_row16_neon,
                               subtract_row16_neon,
                               "neon"};
#endif
  switch (isa) {
#if SCENT_HAS_X86_SIMD
    case trioxide::simd::Isa::Sse41:
      return kSse41;
    case trioxide::simd::Isa::Avx2:
      return kAvx2;
#else
    case trioxide::simd::Isa::Sse41:
    case trioxide::simd::Isa::Avx2:
#endif
#if SCENT_HAS_NEON
    case trioxide::simd::Isa::Neon:
      return kNeon;
#else
    case trioxide::simd::Isa::Neon:
#endif
    case trioxide::simd::Isa::Scalar:
      break;
  }
  return kScalar;
}

const KernelSet* test_override = nullptr;

const KernelSet& active() noexcept {
  if (test_override != nullptr) {
    return *test_override;
  }
  static const KernelSet* kernels = &kernels_for(trioxide::simd::active_isa());
  return *kernels;
}

}  // namespace

std::int32_t dual_output(const std::int32_t* stm, const std::int32_t* ntm,
                         const std::int16_t* weights, int hidden,
                         std::int32_t output_bias, std::uint32_t eval_scale_q8,
                         std::int32_t bound, bool weights_fit_int8) noexcept {
  return active().dual_output(stm, ntm, weights, hidden, output_bias,
                              eval_scale_q8, bound, weights_fit_int8);
}

void add_row(std::int32_t* dst, const std::int16_t* weights,
             int hidden) noexcept {
  active().add_row(dst, weights, hidden);
}

void subtract_row(std::int32_t* dst, const std::int16_t* weights,
                  int hidden) noexcept {
  active().subtract_row(dst, weights, hidden);
}

std::int32_t dual_output16(const std::int16_t* stm, const std::int16_t* ntm,
                           const std::int16_t* weights, int hidden,
                           std::int32_t output_bias,
                           std::uint32_t eval_scale_q8, std::int32_t bound,
                           bool weights_fit_int8) noexcept {
  return active().dual_output16(stm, ntm, weights, hidden, output_bias,
                                eval_scale_q8, bound, weights_fit_int8);
}

void copy_add_rows16(std::int16_t* dst, const std::int16_t* src,
                     const std::int16_t* const* rows,
                     const std::int8_t* signs, int count,
                     int hidden) noexcept {
  active().copy_add_rows16(dst, src, rows, signs, count, hidden);
}

void add_row16(std::int16_t* dst, const std::int16_t* weights,
               int hidden) noexcept {
  active().add_row16(dst, weights, hidden);
}

void subtract_row16(std::int16_t* dst, const std::int16_t* weights,
                    int hidden) noexcept {
  active().subtract_row16(dst, weights, hidden);
}

const char* active_kernel_name() noexcept { return active().name; }

bool set_test_isa(const char* name) noexcept {
  if (name == nullptr) {
    test_override = nullptr;
    return true;
  }
  const trioxide::simd::Isa candidates[] = {
      trioxide::simd::Isa::Scalar, trioxide::simd::Isa::Sse41,
      trioxide::simd::Isa::Avx2, trioxide::simd::Isa::Neon};
  for (const trioxide::simd::Isa isa : candidates) {
    const KernelSet& set = kernels_for(isa);
    if (std::strcmp(set.name, name) == 0) {
      test_override = &set;
      return true;
    }
  }
  return false;
}

}  // namespace scent::kernels
