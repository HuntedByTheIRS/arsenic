#pragma once

#include <cstdint>

#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::zobrist {

using Key = types::Key;

Key piece_key(types::Piece piece, types::Square square) noexcept;
Key castling_key(types::CastlingRight rights) noexcept;
Key ep_key(types::Square square) noexcept;
Key side_key() noexcept;
Key compute_key(const position::Position& position) noexcept;

}  // namespace trioxide::zobrist
