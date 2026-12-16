#include "trioxide/version.hpp"

namespace trioxide::util {

std::string_view version() noexcept {
  return kVersion;
}

std::string_view name() noexcept {
  return kName;
}

}  // namespace trioxide::util
