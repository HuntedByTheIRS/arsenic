# Roadmap

Goals for the first three milestones:

- **0.1**: a basic functioning, usable chess engine.
- **0.2**: beat Stockfish at depth 2.
- **0.3**: a deeper, faster engine with serious measurement tooling.

Milestones are the minor version. Work inside a milestone is split into mini-goals, and each mini-goal bumps the patch number once: 0.1.1, 0.1.2, and so on. A milestone closes when its last mini-goal lands.

Current state: 0.4.0 and 0.4.1 complete. Milestone 0.4 covers tablebases, evaluation speed, and clock safety. The 0.4.2 through 0.4.6 work added shared NNUE inference in libtrioxide, Arsenic's `EvalFile` option, TROXNNUE v4 dual-perspective SCReLU networks with material output buckets, TROXNNUE v5 mirrored king buckets with Finny accumulator caches, search-aligned accumulator stacks, the Lizard SCReLU output kernel, a guarded 16-bit accumulator path, hidden sizes up to 1024, the Bullet trainer in `tools/nnue/bullet`, native NNUE datagen, search telemetry and `benchstats`, structural and continuation correction history, pawn-conditioned history, multi-ply extensions, fractional LMR reductions, plan-conditioned search experiments, Trioxide Test testing enhancements, the 512/768/1024 hidden-size benchmark, and NNUE training tuning tooling and measurements on pools from 18,820 to 1,145,248 positions. Unreleased 0.4.7 work adds faster native self-play datagen with byte-identical output and hardened distributed self-play validation, publishing, claims, worker lifecycle, and contributor experience in Trioxide Test. Unreleased 0.4.8 work adds controlled self-play move randomness and a 4096-line openings suite to counter position saturation. Unreleased 0.4.9 work adds the `python3 build.py net` public dataset download directive and moves the Trioxide Test NNUE workflow to the monolithic public dataset.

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

- 0.2.1 Move ordering: hash move, MVV-LVA captures, killer and history heuristics.
- 0.2.2 Transposition table with bound flags and replacement policy.
- 0.2.3 Search improvements: aspiration windows, null-move pruning, late move reductions, check extensions.
- 0.2.4 Stronger evaluation: pawn structure, king safety, mobility, and tapered middlegame/endgame scores.
- 0.2.5 Time management tailored per engine: stable allocation for Arsenic, fast decisions for Ratsbane.
- 0.2.6 Match harness and benchmark script that runs games against Stockfish at fixed depth and records Elo or score.
- 0.2.7 Release 0.2: pass tests and sanitizers, verify the depth-2 match win, and tag the milestone.

Milestone 0.2 verification: all tests pass in debug and sanitizer builds, and Arsenic scored 8 wins, 12 draws, 0 losses (70%, +147 Elo) in 20 games at depth 7 against Stockfish 19 limited to depth 2.

## 0.3 — Stronger engine and measurement

Build on the 0.2 milestone with more search depth, a sharper evaluation, and tooling that makes strength claims measurable.

- 0.3.1 Speed and core state: incremental Zobrist key in Position and check and pin aware legal move generation.
- 0.3.2 Search quality and speed: allocation-free search buffers, static exchange evaluation, countermove ordering, packed transposition table, tuned late move reductions, and 50-move and insufficient-material draws.
- 0.3.3 Evaluation depth: pawn-safe mobility, rook files, knight outposts, king attack stacking, passed pawn king support, tempo tuning, and engine-specific weights.
- 0.3.4 UCI and measurement: `go mate`, `bench`, `go searchmoves`, `go perft`, richer `info` lines, parallel match harness, confidence intervals, SPRT, random opening generator and suite, tactics checker, A/B helper, and CI workflow.
- 0.3.5 Parallel search and tuning: thread-safe transposition table, Lazy SMP workers with a `Threads` option, faster bitboard, attack, and move generation paths, further evaluation tuning for Arsenic and Ratsbane, and extended legality and perft tests.
- 0.3.6 Search upgrades and tooling: ProbCut, singular extensions, improving and declining pruning, staged move picking, TT eval, age, and PV fields, inline board and attack lookups with a BMI2 PEXT path, fastchess and SPSA tools, and Arsenic evaluation refinements.
- 0.3.7 Time management and speed: soft and hard time budgets with stability factors, `UCI_ShowWDL` output, aggregated SMP node counts, inline Zobrist access, count-only legal move generation for perft, a `--pgo` build option, and an NNUE feasibility spike that kept the handcrafted evaluation as default.
- 0.3.8 Bullet feedback and release polish: mate depth completion, short-increment time allocation, optional Polyglot opening book support through `OwnBook` and `BookFile`, and screening of candidate search and evaluation changes at real clocks. The quiet-check search experiments and stronger king-danger evaluation gained at fixed depth but did not hold up at time controls, so they were left out.
- 0.3.9 Research lab and screening: deepen LMR by one ply on non-improving nodes, add trapped piece penalties with shared zero-default parameters, add the compact Polyglot book generator, and start the Ratsbane option-space planner and Search Prophet experiments. Under real clocks the LMR and trapped-piece changes held up; the plan ordering, plan extension, and Search Prophet time modes did not yet show a reliable clock gain.

## 0.4 — Endgames, speed, and clock safety

- 0.4.0 Endgame tablebases and search speed: add Lichess tablebase probing through `UseTablebase`, `TablebaseURL`, `TablebaseMaxPieces`, and `TablebaseTimeout`; share evaluation attack context and cache static evaluation; raise the default clock horizon to 50 moves on Arsenic and Ratsbane; enable tablebase probing in the Lichess bot setup.
- 0.4.1 Endgame knowledge and deployment fixes: add an exact king-and-pawn-versus-king lookup table, cache pawn terms and tapered piece-square tables, promote the attacker-count king danger scale to Arsenic, expose runtime search and time knobs on Ratsbane, regenerate a deeper opening book, and fix the Lichess wrapper's clock reserve and pondering defaults.
- 0.4.2 NNUE and search foundation: add search telemetry and `benchstats`, native NNUE datagen, a guarded 16-bit NNUE accumulator path with 32-bit fallback, structural correction history, and default-off experimental search reductions.
- 0.4.3 Search policy experiments: add continuation correction history, pawn-conditioned history, bounded multi-ply extensions, fixed-point fractional LMR, and plan-conditioned reductions, all default-off with Ratsbane controls, tests, and documentation.
- 0.4.4 Testing infrastructure: add Trioxide Test pentanomial statistics, network lineage, telemetry comparison, ordered STC and LTC stages, automatic regression bisection, Elo progression output, hardware-normalized metrics, and automatic NNUE tournaments, and write the 0.5 roadmap.
- 0.4.5 NNUE width benchmark: train 512, 768, and 1024 hidden v4 networks on the same 1,039,874 self-play positions and compare them in depth and clock matches. No wider hidden size showed a reliable gain, so keep the 1024 cap and direct further work to training data and network quality.
- 0.4.6 NNUE training tuning: add datagen deep label search and external network loading, trainer shuffle and step schedule, and quantization-exact validation tooling; tune data volume, label depth, width, king buckets, WDL, eval scale, learning rate, batch size, shuffle, and training length on HCE self-play pools from 18,820 to 1,145,248 positions. Data volume dominated strength, depth 6 labels were the best cost and quality tradeoff, WDL 0.0 with eval scale 400 and v4 512 hidden won, and wider layers and v5 king buckets stayed worse at this scale.
- 0.4.7 Self-play throughput and hardening: cache datagen handcrafted evaluations and schedule depth-6 label searches as shared tasks with byte-identical deterministic output, and harden Trioxide Test self-play validation, atomic publishing, claim leases, provenance, worker lifecycle, and contributor experience.
- 0.4.8 Self-play position diversity: add controlled move randomness and expand the random opening suite to 4096 lines, keeping default datagen output byte-identical and updating the distributed self-play recipe and worker to pass the new settings.
- 0.4.9 Public dataset workflow: add `python3 build.py net` to download the monolithic public self-play positions with manifest and state files, and make the Trioxide Test NNUE workflow and contributor docs train directly from that dataset.

## 0.5 — Competitive strength

Arsenic targets measurable strength against top engines at long time controls. Every promotion needs match evidence and a passing regression gate.

- 0.5.0 Network strength and data: scale native datagen and self-play to hundreds of millions of quiet positions with HCE or the strongest validated network through `--net`, using the 0.4.6 tuning recipe (shallow play with depth 6 labels, deduplicated and shuffled pools, WDL 0.0 for self-play scores, eval scale 400, v4 512 hidden, and 10M to 20M training positions per run). Revisit TROXNNUE v5 king buckets and wider layers only once datasets grow far past the 1.2M positions measured so far, and embed the strongest validated network through the offline submission workflow.
- 0.5.1 Measured search promotion: use `benchstats` telemetry, SPSA, and SPRT or Ratsbane matches to screen the default-off correction, history, extension, fractional LMR, plan-conditioned, and low-risk reduction options; promote only measured winners to Arsenic.
- 0.5.2 Testing and release gates: add Trioxide Test validation and lineage support for v5 submissions, then run pentanomial, STC and LTC, bisection, hardware-normalized, telemetry-comparison, and NNUE tournament gates before each release.
