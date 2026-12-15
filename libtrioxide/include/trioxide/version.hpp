#pragma once

#include <string_view>

namespace trioxide {

inline constexpr std::string_view kName = "libtrioxide";
inline constexpr std::string_view kVersion = "0.1.0";

std::string_view version() noexcept;
std::string_view name() noexcept;

}  // namespace trioxide
