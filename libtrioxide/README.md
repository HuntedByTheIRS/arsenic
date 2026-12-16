# libtrioxide

Shared C++23 library for the Arsenic and Ratsbane chess engines. Both engines link against it and supply their own evaluation weights, search limits, and timing behavior.

libtrioxide owns the parts that should behave the same everywhere: board representation, FEN parsing, move generation, perft, attack lookups, transposition tables, zobrist hashing, evaluation plumbing, search, and the UCI loop. Engine directories hold the values passed into those pieces.

## Status

The build rules, core types, bitboard helpers, position state, and FEN parsing exist. The rest of the topic directories are placeholders waiting for implementation.

Current headers:

- `include/trioxide/types.hpp`: `Bitboard`, `Key`, `Score`, `Depth`, `Color`, `PieceType`, `Piece`, `CastlingRight`, `Square`, and square and piece helpers.
- `include/trioxide/bitboard.hpp`: file and rank masks, `square_bb`, `test`, `set`, `clear`, `toggle`, `empty`, `popcount`, `lsb`, `msb`, `pop_lsb`, `pop_msb`, `more_than_one`, `is_single`.
- `include/trioxide/position.hpp`: `Position` with piece bitboards, occupancy, side to move, castling rights, en passant square, and move clocks.
- `include/trioxide/fen.hpp`: `kStartFen`, `parse_fen`, and `to_fen`.
- `include/trioxide/version.hpp`: library name and version.

## Usage

```cpp
#include "trioxide/bitboard.hpp"

using namespace trioxide;

Bitboard occupied = square_bb(Square::E4) | square_bb(Square::D4);
while (occupied != 0) {
  const Square sq = pop_lsb(occupied);
  // use sq
}
```

Headers are included as `"trioxide/...hpp"` and live under `include/trioxide/`. Place new code in the topic directory that matches its job. Do not add catch-all files.

## Directories

```
aggression/    attack intent and pressure terms
attack/        attack maps and check detection
bitboard/      bitboard operations
evaluation/    evaluation framework and terms
fen/           FEN parsing and writing
move/          move encoding and ordering
movegen/       legal and pseudo-legal move generation
nnue/          neural network evaluation support
perft/         move generation verification
plan/          search plans and depth scheduling
position/      board state
search/        search and its values
tests/         unit tests
tt/            transposition table
uci/           UCI protocol
util/          small shared helpers
zobrist/       zobrist keys
```

## Build and tests

Build from the repository root:

```bash
./build.sh --check test   # warning check plus tests
./build.sh test           # build and run tests
./build.sh                # debug build
./build.sh --release      # release build
```

Style and naming rules are in [STYLEGUIDE.md](../STYLEGUIDE.md).
