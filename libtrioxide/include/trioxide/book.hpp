#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "trioxide/move.hpp"
#include "trioxide/position.hpp"
#include "trioxide/types.hpp"

namespace trioxide::book {

inline constexpr std::size_t kEntrySize = 16;

struct Entry {
  types::Key key = 0;
  std::uint16_t move = 0;
  std::uint16_t weight = 0;
  std::uint32_t learn = 0;
};

struct Book {
  std::string path;
  std::size_t entry_count = 0;
};

// Standard Polyglot Zobrist hash of a position.
types::Key polyglot_key(const position::Position& position) noexcept;

// Encode a move in the 16-bit Polyglot move format.
std::uint16_t encode_move(const move::Move& move) noexcept;

// Decode a Polyglot move and return the matching legal move, if any.
std::optional<move::Move> decode_move(const position::Position& position,
                                      std::uint16_t raw_move) noexcept;

// Open a book file. Files whose size is not a multiple of kEntrySize fail.
std::optional<Book> open_book(std::string_view path);

// Entries whose key matches, in file order.
std::vector<Entry> find_entries(const Book& book, types::Key key);

// Legal book moves for a position, keeping one move per entry.
std::vector<move::Move> find_legal_moves(const Book& book,
                                         const position::Position& position);

// Heaviest legal move; ties pick the first entry in the file.
std::optional<move::Move> best_move(const Book& book,
                                    const position::Position& position);

// Weighted legal choice from a seed. The same seed, book, and position give the
// same move.
std::optional<move::Move> choose_move(const Book& book,
                                      const position::Position& position,
                                      std::uint64_t seed);

}  // namespace trioxide::book
