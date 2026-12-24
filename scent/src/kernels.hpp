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

std::int32_t dual_output(const std::int32_t* stm, const std::int32_t* ntm,
                         const std::int16_t* weights, int hidden,
                         std::int32_t output_bias, std::uint32_t eval_scale_q8,
                         std::int32_t bound, bool weights_fit_int8) noexcept;

void add_row(std::int32_t* dst, const std::int16_t* weights,
             int hidden) noexcept;
void subtract_row(std::int32_t* dst, const std::int16_t* weights,
                  int hidden) noexcept;

const char* active_kernel_name() noexcept;

// Test-only: force a specific kernel implementation for the current process.
// Pass nullptr to restore dispatch. Returns false when the named kernel is
// not built for this target.
bool set_test_isa(const char* name) noexcept;

}  // namespace scent::kernels
