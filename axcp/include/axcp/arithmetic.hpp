#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace axcp {

class ArithmeticEncoder {
 public:
  void encode(std::uint32_t cumulative_low, std::uint32_t cumulative_high,
              std::uint32_t total);
  void encode_bits(std::uint64_t value, int count);
  std::vector<std::uint8_t> finish();

 private:
  void emit_with_pending(bool bit);
  void renormalize();

  std::uint32_t low_ = 0;
  std::uint32_t high_ = 0xFFFFFFFFu;
  std::uint64_t pending_ = 0;
  bool wrote_symbol_ = false;
  std::vector<std::uint8_t> bytes_;
  std::uint8_t current_byte_ = 0;
  int bit_count_ = 0;
};

class ArithmeticDecoder {
 public:
  explicit ArithmeticDecoder(std::span<const std::uint8_t> bytes);

  std::uint32_t decode_target(std::uint32_t total);
  void consume(std::uint32_t cumulative_low, std::uint32_t cumulative_high,
               std::uint32_t total);
  std::uint64_t decode_bits(int count);

 private:
  bool read_bit();
  void renormalize();

  std::span<const std::uint8_t> bytes_;
  std::size_t byte_index_ = 0;
  int bit_index_ = 0;
  std::uint32_t low_ = 0;
  std::uint32_t high_ = 0xFFFFFFFFu;
  std::uint32_t code_ = 0;
};

}  // namespace axcp
