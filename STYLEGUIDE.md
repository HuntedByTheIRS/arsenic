# Style guide

Short version: follow the code already in `libtrioxide/`. The rules below exist so a reader can find things without hunting.

## Layout

- Public headers live under `include/<namespace>/`: `libtrioxide/include/trioxide/`, `engines/arsenic/include/arsenic/`, `engines/ratsbane/include/ratsbane/`.
- Source files live in the topic directory they belong to (`bitboard/`, `movegen/`, `search/`, and so on). One subject per file.
- Tests are `tests/<module>_test.cpp` and have a `main` that returns non-zero on failure.
- Include headers as `"trioxide/bitboard.hpp"` or `"arsenic/search.hpp"`, never with relative `../` paths.

## Naming

- Types and scoped enum types: `PascalCase` (`Bitboard`, `PieceType`, `Square`).
- Scoped enum values: `PascalCase` (`Square::E4`, `PieceType::Pawn`).
- Functions: `snake_case`, with `_of` for accessors (`file_of`, `rank_of`, `popcount`).
- Variables and parameters: `snake_case`.
- Constants: `k` followed by `PascalCase` (`kFileA`, `kAllSquares`, `kVersion`).
- Namespaces: lowercase (`trioxide`, `arsenic`, `ratsbane`).
- Private member variables end with `_`.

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

## Namespaces and names

- No `using namespace` in headers. In `.cpp` files it is acceptable inside an anonymous namespace or a function.
- Keep implementation details in `namespace` blocks in the `.cpp` file, not in headers.
- Do not add catch-all headers like `util.hpp` or `misc.hpp`. Give each concept its own header.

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
