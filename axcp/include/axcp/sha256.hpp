#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace axcp {

using Sha256Digest = std::array<std::uint8_t, 32>;

Sha256Digest sha256(std::span<const std::uint8_t> bytes);

bool sha256_file(const std::string& path, Sha256Digest& digest,
                 std::string& error);

}  // namespace axcp
