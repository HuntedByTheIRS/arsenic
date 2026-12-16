#include "trioxide/util.hpp"

#include <charconv>
#include <cstddef>
#include <system_error>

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
  for (const char c : text) {
    if (c < '0' || c > '9') {
      return false;
    }
  }
  std::uint32_t parsed = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || parsed < minimum) {
    return false;
  }
  value = parsed;
  return true;
}

}  // namespace trioxide::util
