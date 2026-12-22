#include "arsp/arithmetic.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace arsp {

namespace {

constexpr std::uint32_t kHalf = 0x80000000u;
constexpr std::uint32_t kQuarter = 0x40000000u;
constexpr std::uint32_t kThreeQuarters = 0xC0000000u;

}  // namespace

void ArithmeticEncoder::emit_with_pending(bool bit) {
  const auto push_bit = [this](bool value) {
    current_byte_ = static_cast<std::uint8_t>(
        current_byte_ | (value ? (1u << (7 - bit_count_)) : 0u));
    ++bit_count_;
    if (bit_count_ == 8) {
      bytes_.push_back(current_byte_);
      current_byte_ = 0;
      bit_count_ = 0;
    }
  };
  push_bit(bit);
  while (pending_ > 0) {
    push_bit(!bit);
    --pending_;
  }
}

void ArithmeticEncoder::renormalize() {
  while (true) {
    if (high_ < kHalf) {
      emit_with_pending(false);
      low_ <<= 1;
      high_ = (high_ << 1) | 1u;
    } else if (low_ >= kHalf) {
      emit_with_pending(true);
      low_ = (low_ - kHalf) << 1;
      high_ = ((high_ - kHalf) << 1) | 1u;
    } else if (low_ >= kQuarter && high_ < kThreeQuarters) {
      ++pending_;
      low_ = (low_ - kQuarter) << 1;
      high_ = ((high_ - kQuarter) << 1) | 1u;
    } else {
      break;
    }
  }
}

void ArithmeticEncoder::encode(std::uint32_t cumulative_low,
                               std::uint32_t cumulative_high,
                               std::uint32_t total) {
  const std::uint64_t range =
      static_cast<std::uint64_t>(high_) - static_cast<std::uint64_t>(low_) + 1u;
  high_ = static_cast<std::uint32_t>(
      static_cast<std::uint64_t>(low_) +
      range * cumulative_high / total - 1u);
  low_ = static_cast<std::uint32_t>(
      static_cast<std::uint64_t>(low_) + range * cumulative_low / total);
  wrote_symbol_ = true;
  renormalize();
}

void ArithmeticEncoder::encode_bits(std::uint64_t value, int count) {
  for (int index = count - 1; index >= 0; --index) {
    const std::uint32_t bit = static_cast<std::uint32_t>((value >> index) & 1u);
    encode(bit, bit + 1u, 2u);
  }
}

std::vector<std::uint8_t> ArithmeticEncoder::finish() {
  if (!wrote_symbol_) {
    return {};
  }
  ++pending_;
  if (low_ < kQuarter) {
    emit_with_pending(false);
  } else {
    emit_with_pending(true);
  }
  if (bit_count_ > 0) {
    bytes_.push_back(current_byte_);
    current_byte_ = 0;
    bit_count_ = 0;
  }
  return bytes_;
}

ArithmeticDecoder::ArithmeticDecoder(std::span<const std::uint8_t> bytes)
    : bytes_(bytes) {
  for (int index = 0; index < 32; ++index) {
    code_ = (code_ << 1) | (read_bit() ? 1u : 0u);
  }
}

bool ArithmeticDecoder::read_bit() {
  if (byte_index_ >= bytes_.size()) {
    return false;
  }
  const bool bit = ((bytes_[byte_index_] >> (7 - bit_index_)) & 1u) != 0;
  ++bit_index_;
  if (bit_index_ == 8) {
    bit_index_ = 0;
    ++byte_index_;
  }
  return bit;
}

void ArithmeticDecoder::renormalize() {
  while (true) {
    if (high_ < kHalf) {
      low_ <<= 1;
      high_ = (high_ << 1) | 1u;
      code_ = (code_ << 1) | (read_bit() ? 1u : 0u);
    } else if (low_ >= kHalf) {
      low_ = (low_ - kHalf) << 1;
      high_ = ((high_ - kHalf) << 1) | 1u;
      code_ = ((code_ - kHalf) << 1) | (read_bit() ? 1u : 0u);
    } else if (low_ >= kQuarter && high_ < kThreeQuarters) {
      low_ = (low_ - kQuarter) << 1;
      high_ = ((high_ - kQuarter) << 1) | 1u;
      code_ = ((code_ - kQuarter) << 1) | (read_bit() ? 1u : 0u);
    } else {
      break;
    }
  }
}

std::uint32_t ArithmeticDecoder::decode_target(std::uint32_t total) {
  const std::uint64_t range =
      static_cast<std::uint64_t>(high_) - static_cast<std::uint64_t>(low_) + 1u;
  const std::uint64_t numerator =
      (static_cast<std::uint64_t>(code_ - low_) + 1u) * total - 1u;
  return static_cast<std::uint32_t>(numerator / range);
}

void ArithmeticDecoder::consume(std::uint32_t cumulative_low,
                                std::uint32_t cumulative_high,
                                std::uint32_t total) {
  const std::uint64_t range =
      static_cast<std::uint64_t>(high_) - static_cast<std::uint64_t>(low_) + 1u;
  high_ = static_cast<std::uint32_t>(
      static_cast<std::uint64_t>(low_) +
      range * cumulative_high / total - 1u);
  low_ = static_cast<std::uint32_t>(
      static_cast<std::uint64_t>(low_) + range * cumulative_low / total);
  renormalize();
}

std::uint64_t ArithmeticDecoder::decode_bits(int count) {
  std::uint64_t value = 0;
  for (int index = 0; index < count; ++index) {
    const std::uint32_t bit = decode_target(2u);
    consume(bit, bit + 1u, 2u);
    value = (value << 1) | bit;
  }
  return value;
}

}  // namespace arsp
