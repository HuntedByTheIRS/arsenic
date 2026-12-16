#pragma once

#include <cstdint>

#include "trioxide/types.hpp"

namespace trioxide::move {

enum class MoveFlags : std::uint8_t {
  None = 0,
  Capture = 1 << 0,
  EnPassant = 1 << 1,
  Castle = 1 << 2,
  DoublePush = 1 << 3,
};

constexpr MoveFlags operator|(MoveFlags a, MoveFlags b) noexcept {
  return static_cast<MoveFlags>(static_cast<std::uint8_t>(a) | static_cast<std::uint8_t>(b));
}

constexpr MoveFlags operator&(MoveFlags a, MoveFlags b) noexcept {
  return static_cast<MoveFlags>(static_cast<std::uint8_t>(a) & static_cast<std::uint8_t>(b));
}

constexpr bool has_flag(MoveFlags flags, MoveFlags flag) noexcept {
  return (static_cast<std::uint8_t>(flags) & static_cast<std::uint8_t>(flag)) != 0;
}

class Move {
 public:
  constexpr Move() noexcept = default;

  constexpr Move(types::Square from, types::Square to,
                 types::PieceType promotion = types::PieceType::None,
                 MoveFlags flags = MoveFlags::None) noexcept
      : data_(encode(from, to, promotion, flags)) {}

  static constexpr Move none() noexcept {
    return Move{};
  }

  constexpr types::Square from() const noexcept {
    return static_cast<types::Square>(data_ & 0x3F);
  }

  constexpr types::Square to() const noexcept {
    return static_cast<types::Square>((data_ >> 6) & 0x3F);
  }

  constexpr types::PieceType promotion() const noexcept {
    switch ((data_ >> 12) & 0x07) {
      case 1: return types::PieceType::Knight;
      case 2: return types::PieceType::Bishop;
      case 3: return types::PieceType::Rook;
      case 4: return types::PieceType::Queen;
      default: return types::PieceType::None;
    }
  }

  constexpr MoveFlags flags() const noexcept {
    return static_cast<MoveFlags>((data_ >> 16) & 0xFF);
  }

  constexpr bool is_null() const noexcept {
    return data_ == 0;
  }

  constexpr bool is_promotion() const noexcept {
    return promotion() != types::PieceType::None;
  }

  constexpr bool is_capture() const noexcept {
    return has_flag(flags(), MoveFlags::Capture);
  }

  constexpr bool is_en_passant() const noexcept {
    return has_flag(flags(), MoveFlags::EnPassant);
  }

  constexpr bool is_castle() const noexcept {
    return has_flag(flags(), MoveFlags::Castle);
  }

  constexpr bool is_double_push() const noexcept {
    return has_flag(flags(), MoveFlags::DoublePush);
  }

  constexpr std::uint32_t raw() const noexcept {
    return data_;
  }

  constexpr bool operator==(const Move& other) const noexcept = default;

 private:
  static constexpr std::uint32_t promotion_code(types::PieceType promotion) noexcept {
    switch (promotion) {
      case types::PieceType::Knight: return 1;
      case types::PieceType::Bishop: return 2;
      case types::PieceType::Rook: return 3;
      case types::PieceType::Queen: return 4;
      default: return 0;
    }
  }

  static constexpr std::uint32_t encode(types::Square from, types::Square to,
                                        types::PieceType promotion, MoveFlags flags) noexcept {
    const auto from_bits = static_cast<std::uint32_t>(from) & 0x3F;
    const auto to_bits = static_cast<std::uint32_t>(to) & 0x3F;
    const auto promotion_bits = promotion_code(promotion) & 0x07;
    const auto flag_bits = static_cast<std::uint32_t>(flags) & 0xFF;
    return from_bits | (to_bits << 6) | (promotion_bits << 12) | (flag_bits << 16);
  }

  std::uint32_t data_ = 0;
};

}  // namespace trioxide::move
