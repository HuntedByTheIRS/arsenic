#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace arsp {

using Bytes = std::vector<std::uint8_t>;

inline void append_u16(Bytes& out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFu));
}

inline void append_u32(Bytes& out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFu));
  }
}

inline void append_u64(Bytes& out, std::uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFu));
  }
}

inline void append_bytes(Bytes& out, std::span<const std::uint8_t> bytes) {
  out.insert(out.end(), bytes.begin(), bytes.end());
}

inline bool read_u16(std::span<const std::uint8_t> bytes, std::size_t& offset,
                     std::uint16_t& value) {
  if (bytes.size() - offset < 2) {
    return false;
  }
  value = static_cast<std::uint16_t>(bytes[offset]) |
          static_cast<std::uint16_t>(bytes[offset + 1] << 8);
  offset += 2;
  return true;
}

inline bool read_u32(std::span<const std::uint8_t> bytes, std::size_t& offset,
                     std::uint32_t& value) {
  if (bytes.size() - offset < 4) {
    return false;
  }
  value = 0;
  for (int shift = 0; shift < 32; shift += 8) {
    value |= static_cast<std::uint32_t>(bytes[offset]) << shift;
    ++offset;
  }
  return true;
}

inline bool read_u64(std::span<const std::uint8_t> bytes, std::size_t& offset,
                     std::uint64_t& value) {
  if (bytes.size() - offset < 8) {
    return false;
  }
  value = 0;
  for (int shift = 0; shift < 64; shift += 8) {
    value |= static_cast<std::uint64_t>(bytes[offset]) << shift;
    ++offset;
  }
  return true;
}

inline bool is_hex_digit(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

inline std::string to_hex(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string text;
  text.reserve(bytes.size() * 2);
  for (const std::uint8_t byte : bytes) {
    text.push_back(kDigits[byte >> 4]);
    text.push_back(kDigits[byte & 0x0F]);
  }
  return text;
}

inline bool parse_hex(std::string_view text, std::span<std::uint8_t> bytes) {
  if (text.size() != bytes.size() * 2) {
    return false;
  }
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    const char high = text[index * 2];
    const char low = text[index * 2 + 1];
    if (!is_hex_digit(high) || !is_hex_digit(low)) {
      return false;
    }
    const auto nibble = [](char c) -> std::uint8_t {
      return static_cast<std::uint8_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    };
    bytes[index] = static_cast<std::uint8_t>((nibble(high) << 4) | nibble(low));
  }
  return true;
}

}  // namespace arsp
