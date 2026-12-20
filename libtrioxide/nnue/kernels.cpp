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

struct KernelSet {
  ResetFn reset = nullptr;
  RowFn add = nullptr;
  RowFn subtract = nullptr;
  EvaluateFn evaluate = nullptr;
  EvaluateDualFn evaluate_dual = nullptr;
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

__attribute__((target("avx2"))) Score evaluate_avx2(
    const Network& network, const Accumulator& accumulator) noexcept {
  std::int64_t total = network.output_bias;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i limit = _mm256_set1_epi32(kActivationLimit);
  __m256i sum = _mm256_setzero_si256();
  int index = 0;
  for (; index + 8 <= network.hidden; index += 8) {
    __m256i value = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
        &accumulator.values[static_cast<std::size_t>(index)]));
    value = _mm256_srai_epi32(value, kActivationShift);
    value = _mm256_max_epi32(value, zero);
    value = _mm256_min_epi32(value, limit);
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
        network.output_weights.data() + index));
    const __m256i weights = _mm256_cvtepi16_epi32(packed);
    sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(value, weights));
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

#endif

const KernelSet& kernels_for(simd::Isa isa) noexcept {
  static const KernelSet kScalar{reset_scalar, add_scalar, subtract_scalar,
                                 evaluate_scalar, evaluate_dual_scalar,
                                 "scalar"};
  switch (isa) {
#if TRIOXIDE_HAS_X86_SIMD
    case simd::Isa::Sse41: {
      static const KernelSet kSse41{reset_sse41, add_sse41, subtract_sse41,
                                    evaluate_sse41, evaluate_dual_sse41,
                                    "sse41"};
      return kSse41;
    }
    case simd::Isa::Avx2: {
      static const KernelSet kAvx2{reset_avx2, add_avx2, subtract_avx2,
                                   evaluate_avx2, evaluate_dual_avx2,
                                   "avx2"};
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
                                   "neon"};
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

const std::int16_t* weights_for(const Network& network, Piece piece,
                                Square square, Color perspective) noexcept {
  if (network.hidden <= 0) {
    return nullptr;
  }
  const int feature = feature_index(piece, square, perspective,
                                    network.format_version >= 2);
  if (feature < 0) {
    return nullptr;
  }
  return network.feature_weights.data() +
         static_cast<std::size_t>(feature) *
             static_cast<std::size_t>(network.hidden);
}

}  // namespace

void reset_accumulator(Accumulator& accumulator,
                       const Network& network) noexcept {
  active_kernels().reset(accumulator.values.data(),
                         network.feature_bias.data(), network.hidden);
}

void add_piece(Accumulator& accumulator, const Network& network, Piece piece,
               Square square, Color perspective) noexcept {
  if (const std::int16_t* weights =
          weights_for(network, piece, square, perspective)) {
    active_kernels().add(accumulator.values.data(), weights, network.hidden);
  }
}

void remove_piece(Accumulator& accumulator, const Network& network, Piece piece,
                  Square square, Color perspective) noexcept {
  if (const std::int16_t* weights =
          weights_for(network, piece, square, perspective)) {
    active_kernels().subtract(accumulator.values.data(), weights,
                              network.hidden);
  }
}

Score evaluate(const Network& network, const Accumulator& accumulator) noexcept {
  return active_kernels().evaluate(network, accumulator);
}

Score evaluate_dual(const Network& network, const Accumulator& stm,
                    const Accumulator& ntm, int output_bucket) noexcept {
  return active_kernels().evaluate_dual(network, stm, ntm, output_bucket);
}

}  // namespace trioxide::nnue
