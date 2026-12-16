# Style guide

Short version: follow the code already in `libtrioxide/`. The rules below exist so a reader can find things without hunting.

## Layout

- Public headers live under `include/<namespace>/`: `libtrioxide/include/trioxide/`, `engines/arsenic/include/arsenic/`, `engines/ratsbane/include/ratsbane/`.
- Source files live in the topic directory they belong to (`bitboard/`, `movegen/`, `search/`, and so on). One subject per file.
- Tests are `tests/<module>_test.cpp` and have a `main` that returns non-zero on failure.
- Include headers as `"trioxide/bitboard.hpp"` or `"arsenic/search.hpp"`, never with relative `../` paths.

## Naming

- Types: `UpperCamelCase` (`Bitboard`, `Position`, `Move`).
- Variables and parameters: `snake_case`.
- Constants: `k` followed by `UpperCamelCase` (`kFileA`, `kAllSquares`, `kVersion`).
- File names: lowercase `snake_case`; headers are always `.hpp`, sources always `.cpp`.
- Avoid macros for constants. Use `inline constexpr`.

### Functions

- Use `snake_case` and start with a verb (`make_move`, `clear`, `generate_legal`).
- Accessors end in `_of` or read as a noun phrase (`file_of`, `rank_of`, `popcount`).
- Predicates start with `is_`, `has_`, or `can_` (`is_in_check`, `has_king`, `can_castle`).
- Mutators say what changes (`apply_move`, `clear_square`, `set_ep_square`).
- Conversions use `to_` or `make_` (`to_string`, `make_square`).
- Free functions make up most of the API. Member functions use the same rules.

```cpp
constexpr int file_of(Square sq) noexcept;
constexpr Square make_square(int file, int rank) noexcept;
bool is_attacked(Square sq, Color by, const Position& pos);
Bitboard attackers_to(Square sq, Bitboard occupied) const noexcept;
void do_move(Move move);
```

### Structs and classes

- Use `UpperCamelCase` (`Move`, `Position`, `SearchStack`).
- Plain data structs have public `snake_case` members, no trailing underscore, and support aggregate initialization.
- Classes that maintain an invariant keep members private with a trailing underscore. Constructors establish the invariant, and public methods change state.
- Static class constants follow the `k` rule (`Position::kMaxMoves`). Static mutable state is not allowed.
- Prefer free functions over classes. Use inheritance only for small interfaces; follow the rule of zero.
- Do not write trivial getter and setter pairs. Expose the data or a single operation that does the work.

```cpp
struct Move {
  Square from;
  Square to;
  PieceType promotion;
};

class Position {
 public:
  explicit Position(std::string_view fen);

  Color side_to_move() const noexcept;
  bool is_in_check() const noexcept;
  void apply_move(Move move) noexcept;

 private:
  Bitboard pieces_[2][6];
  Color side_to_move_ = Color::White;
};
```

### Enums

- Use `enum class` with an `UpperCamelCase` type name. Do not add unscoped enums.
- Enumerators are `UpperCamelCase` (`Square::E4`, `PieceType::Pawn`).
- Give the underlying type explicitly as `std::uint8_t` for small value enums so structs stay compact.
- Put a `None` sentinel last when one is needed.

```cpp
enum class PieceType : std::uint8_t {
  Pawn,
  Knight,
  Bishop,
  Rook,
  Queen,
  King,
  None,
};

enum class Square : std::uint8_t {
  A1, B1, /* ... */ H8 = 63,
  None = 64,
};
```

### Namespaces

- Use one namespace per subsystem: `trioxide::types`, `trioxide::bitboard`, `trioxide::position`, `trioxide::fen`, `trioxide::move`, `trioxide::zobrist`, `trioxide::util`. Engine code follows the same shape (`arsenic::eval::...`, `ratsbane::time::...`).
- Shared core types live in `trioxide::types`.
- Generic helpers that are not chess-specific go in `trioxide::util`.
- Nest with the joined form (`namespace trioxide::zobrist {`).
- No `using namespace` in headers. In `.cpp` files it is acceptable inside an anonymous namespace or a function. Use-declarations (`using trioxide::types::Square;`) are fine in headers.
- Keep implementation details in `namespace` blocks in the `.cpp` file, not in headers.
- Give each subsystem its own header. Generic shared helpers go in `util.hpp`; do not add catch-all headers like `misc.hpp`.

```cpp
namespace trioxide::bitboard {

// Public declarations.

}  // namespace trioxide::bitboard

namespace trioxide::fen {

namespace {

// File-local helpers in .cpp files.

}  // namespace

}  // namespace trioxide::fen
```

## Files

- Use `#pragma once` at the top of every header.
- Include order: the matching header, then C++ standard library headers, then project headers, each group sorted.
- Keep headers self-contained; every header must compile on its own.
- Put definitions in headers as `inline constexpr` when they are small; move anything larger into a `.cpp` with a matching name.

## Formatting

- Two-space indentation, no tabs.
- Braces on the same line for functions, namespaces, classes, and control flow.
- Keep lines under 100 columns where practical.
- Always brace single-line `if`, `for`, and `while` bodies.
- Use `nullptr`, `constexpr`, `enum class`, and fixed-width integer types from `<cstdint>`.

## Functions and data

- Prefer free functions over deep class hierarchies; engine data is mostly plain structs passed by value or const reference.
- Pass small types (`Bitboard`, `Square`, `Score`) by value; pass structs and containers by `const&`.
- Mark getters and small utilities `noexcept` and `constexpr` when they qualify.
- Return sentinels (`Square::None`, `0`) rather than throwing. Chess code runs on the hot path and should not use exceptions for control flow.
- Keep hot-path functions free of allocation and logging.

## Comments

- Comment why, not what. A loop that clears the lowest set bit does not need a comment saying so.
- Use comments for preconditions, bit layouts, and non-obvious invariants (for example, square numbering is rank-major, A1 = 0, H8 = 63).
- Delete stale comments when the code changes.

## Tests

- One test executable per module, named after it.
- Check behavior through the public header, not private helpers.
- Include boundary cases (empty bitboard, `Square::None`, both colors).
