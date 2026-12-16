# Roadmap

Goals for the first two milestones:

- **0.1**: a basic functioning, usable chess engine.
- **0.2**: beat Stockfish at depth 2.

Milestones are the minor version. Work inside a milestone is split into mini-goals, and each mini-goal bumps the patch number once: 0.1.1, 0.1.2, and so on. A milestone closes when its last mini-goal lands.

Current state: 0.2.7 complete (milestone 0.2 verified). Next up is planning milestone 0.3.

## 0.1 — Basic functioning usable engine

The engine must accept a game over UCI, make legal moves, manage its clock, and finish without crashing.

- 0.1.1 Position and FEN: board state, piece placement, castling rights, en passant, side to move, with FEN parse and write tests.
- 0.1.2 Zobrist hashing and basic move encoding.
- 0.1.3 Move generation with perft validation against known counts for several positions.
- 0.1.4 UCI loop: `uci`, `isready`, `position`, `go`, `stop`, `quit`, and a legal `bestmove` reply.
- 0.1.5 Basic search: alpha-beta with quiescence and iterative deepening, no advanced pruning yet.
- 0.1.6 Basic evaluation: material and piece-square tables, enough to avoid hanging pieces.
- 0.1.7 Clock handling: move time and remaining-time budgets, plus `wtime`/`btime`/`movestogo` support.
- 0.1.8 Usable releases: Arsenic and Ratsbane both build, pass tests, and play complete games under a GUI or match runner.

## 0.2 — Beat depth 2 Stockfish

Arsenic must score a clear match win against Stockfish limited to depth 2. Ratsbane should also win or draw at practical blitz clocks.

- 0.2.1 Move ordering: hash move, MVV-LVA captures, kilter and history heuristics.
- 0.2.2 Transposition table with bound flags and replacement policy.
- 0.2.3 Search improvements: aspiration windows, null-move pruning, late move reductions, check extensions.
- 0.2.4 Stronger evaluation: pawn structure, king safety, mobility, and tapered middlegame/endgame scores.
- 0.2.5 Time management tailored per engine: stable allocation for Arsenic, fast decisions for Ratsbane.
- 0.2.6 Match harness and benchmark script that runs games against Stockfish at fixed depth and records Elo or score.
- 0.2.7 Release 0.2: pass tests and sanitizers, verify the depth-2 match win, and tag the milestone.

Milestone 0.2 verification: all tests pass in debug and sanitizer builds, and Arsenic scored 9 wins, 10 draws, 1 loss (70%, +147 Elo) in 20 games at 200 ms per move against Stockfish 19 limited to depth 2.
