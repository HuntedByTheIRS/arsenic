#pragma once

#include <string_view>

#ifndef TRIOXIDE_VERSION
#define TRIOXIDE_VERSION "0.0.0"
#endif

namespace trioxide::util {

inline constexpr std::string_view kName = "libtrioxide";
inline constexpr std::string_view kVersion = TRIOXIDE_VERSION;

std::string_view version() noexcept;
std::string_view name() noexcept;

}  // namespace trioxide::util
