#include "trioxide/eval_file.hpp"

#include <cstring>
#include <fstream>
#include <string>

namespace trioxide::eval_file {

Format detect(std::string_view path) noexcept {
  std::ifstream input{std::string(path), std::ios::binary};
  if (!input) {
    return Format::Unknown;
  }
  std::array<std::uint8_t, 8> magic{};
  input.read(reinterpret_cast<char*>(magic.data()),
             static_cast<std::streamsize>(magic.size()));
  if (!input) {
    return Format::Unknown;
  }
  if (std::memcmp(magic.data(), kTroxnnueMagic.data(), magic.size()) == 0) {
    return Format::Troxnnue;
  }
  if (magic == kScentMagic) {
    return Format::Scent;
  }
  return Format::Unknown;
}

const char* format_name(Format format) noexcept {
  switch (format) {
    case Format::Troxnnue:
      return "TROXNNUE";
    case Format::Scent:
      return "SCENT";
    case Format::Unknown:
      break;
  }
  return "unknown";
}

}  // namespace trioxide::eval_file
