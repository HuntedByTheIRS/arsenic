#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "arsp/model.hpp"
#include "arsp/record.hpp"

namespace arsp {

struct EncodedFrame {
  std::vector<std::uint8_t> bytes;
  std::uint32_t record_count = 0;
};

bool encode_frame(std::span<const Record> records, const Model& model,
                  EncodedFrame& output, std::string& error);

bool decode_frame(std::span<const std::uint8_t> bytes, const Model& model,
                  std::vector<Record>& records, std::string& error);

}  // namespace arsp
