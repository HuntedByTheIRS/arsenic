#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace trioxide::eval_file {

enum class Format {
  Unknown,
  Troxnnue,
  Scent,
};

inline constexpr std::array<std::uint8_t, 8> kScentMagic = {
    'S', 'C', 'E', 'N', 'T', 'N', 'N', '\0'};
inline constexpr std::string_view kTroxnnueMagic = "TROXNNUE";

// Reads the file magic and returns the evaluation network format.
Format detect(std::string_view path) noexcept;
const char* format_name(Format format) noexcept;

}  // namespace trioxide::eval_file
