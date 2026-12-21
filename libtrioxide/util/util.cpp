#include "trioxide/util.hpp"

#include <cstddef>
#include <limits>

namespace trioxide::util {

std::vector<std::string_view> split_fields(std::string_view text, char delimiter) {
  std::vector<std::string_view> fields;
  std::size_t index = 0;
  while (index < text.size()) {
    while (index < text.size() && text[index] == delimiter) {
      ++index;
    }
    if (index >= text.size()) {
      break;
    }
    const std::size_t start = index;
    while (index < text.size() && text[index] != delimiter) {
      ++index;
    }
    fields.push_back(text.substr(start, index - start));
  }
  return fields;
}

bool parse_unsigned(std::string_view text, std::uint32_t minimum, std::uint32_t& value) {
  if (text.empty()) {
    return false;
  }
  std::uint32_t parsed = 0;
  for (const char c : text) {
    if (c < '0' || c > '9') {
      return false;
    }
    const std::uint32_t digit = static_cast<std::uint32_t>(c - '0');
    constexpr std::uint32_t kMax = std::numeric_limits<std::uint32_t>::max();
    if (parsed > (kMax - digit) / 10U) {
      return false;
    }
    parsed = parsed * 10U + digit;
  }
  if (parsed < minimum) {
    return false;
  }
  value = parsed;
  return true;
}

}  // namespace trioxide::util
