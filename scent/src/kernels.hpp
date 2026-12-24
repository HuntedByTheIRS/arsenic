#pragma once

#include <cstdint>

namespace scent::kernels {

using DualOutputFn = std::int32_t (*)(const std::int32_t* stm,
                                      const std::int32_t* ntm,
                                      const std::int16_t* weights, int hidden,
                                      std::int32_t output_bias,
                                      std::uint32_t eval_scale_q8,
                                      std::int32_t bound,
                                      bool weights_fit_int8) noexcept;
using RowFn = void (*)(std::int32_t* dst, const std::int16_t* weights,
                       int hidden) noexcept;
using DualOutput16Fn = std::int32_t (*)(const std::int16_t* stm,
                                        const std::int16_t* ntm,
                                        const std::int16_t* weights,
                                        int hidden, std::int32_t output_bias,
                                        std::uint32_t eval_scale_q8,
                                        std::int32_t bound,
                                        bool weights_fit_int8) noexcept;
using CopyAddRows16Fn = void (*)(std::int16_t* dst, const std::int16_t* src,
                                 const std::int16_t* const* rows,
                                 const std::int8_t* signs, int count,
                                 int hidden) noexcept;
using Row16Fn = void (*)(std::int16_t* dst, const std::int16_t* weights,
                         int hidden) noexcept;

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

const KernelSet& current_kernels() noexcept;

std::int32_t dual_output(const std::int32_t* stm, const std::int32_t* ntm,
                         const std::int16_t* weights, int hidden,
                         std::int32_t output_bias, std::uint32_t eval_scale_q8,
                         std::int32_t bound, bool weights_fit_int8) noexcept;

void add_row(std::int32_t* dst, const std::int16_t* weights,
             int hidden) noexcept;
void subtract_row(std::int32_t* dst, const std::int16_t* weights,
                  int hidden) noexcept;

std::int32_t dual_output16(const std::int16_t* stm, const std::int16_t* ntm,
                           const std::int16_t* weights, int hidden,
                           std::int32_t output_bias,
                           std::uint32_t eval_scale_q8, std::int32_t bound,
                           bool weights_fit_int8) noexcept;

void copy_add_rows16(std::int16_t* dst, const std::int16_t* src,
                     const std::int16_t* const* rows,
                     const std::int8_t* signs, int count,
                     int hidden) noexcept;

void add_row16(std::int16_t* dst, const std::int16_t* weights,
               int hidden) noexcept;
void subtract_row16(std::int16_t* dst, const std::int16_t* weights,
                    int hidden) noexcept;

const char* active_kernel_name() noexcept;

// Test-only: force a specific kernel implementation for the current process.
// Pass nullptr to restore dispatch. Returns false when the named kernel is
// not built for this target.
bool set_test_isa(const char* name) noexcept;

}  // namespace scent::kernels
