#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace trioxide::util {

std::vector<std::string_view> split_fields(std::string_view text, char delimiter = ' ');
bool parse_unsigned(std::string_view text, std::uint32_t minimum, std::uint32_t& value);

}  // namespace trioxide::util
