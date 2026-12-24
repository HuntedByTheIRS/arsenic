# Ratsbane

Ratsbane is the experimental research engine. It starts from Arsenic's current evaluation profile and layers candidate changes on top, so an idea can be measured before Arsenic adopts it. It keeps Arsenic's clock policy for fair comparisons. Blitz and bullet play belongs to Arsenic on Lichess.

It links against [libtrioxide](../../libtrioxide/README.md) for board state, move generation, search, and UCI. Its own code holds the baseline profile and the experimental knobs:

```
include/ratsbane/   engine headers, included as "ratsbane/...hpp"
src/eval/           experimental evaluation profile and runtime scales
src/planning/       option-space root guidance, plan-conditioned search context, and Search Prophet time scaling
src/tuning/         runtime search policy options
src/main.cpp        entry point, experiment options, and time values
tests/              engine tests
experiments.json    SPSA configuration for the experimental options
```

## Status

Ratsbane searches with the same libtrioxide search as Arsenic: principal variation search, aspiration windows, a transposition table with static eval and age, null-move pruning, late move reductions and pruning, improving and declining pruning, ProbCut, singular extensions, staged move picking, check extensions, mate depth completion, static exchange ordering, and check and pin aware move generation. It supports Lazy SMP through `Threads` and optional Polyglot books through `OwnBook` and `BookFile`.

The default evaluation starts from Arsenic's material, placement, mobility, pawn, king, and threat values. Experimental scales are then applied and exposed as UCI spin options, so matches and SPSA runs can sweep them without rebuilding. The defaults are a bold candidate, not a settled profile. Setting the six original scales to 100, `Tempo Bonus` to 12, and `King Count Scale` to 50 recovers the Arsenic baseline.

Ratsbane can also load SCENT networks through `EvalFile`, defaulting to `<empty>` so the handcrafted profile runs unless a file is named. A SCENT file replaces the active experiment profile during evaluation. `EvalConceptMask` disables named SCENT concepts and rejects unknown concept names, and `eval trace` prints the SCENT ledger or the handcrafted concept anchors.

| Option                     | Default | Range   | Effect                                        |
| -------------------------- | ------- | ------- | --------------------------------------------- |
| `King Attack Scale`        | 150     | 25-300  | Percent scaling of enemy attacks on the king  |
| `King Attack Stack Scale`  | 200     | 0-400   | Percent scaling of stacked king attackers     |
| `Mobility Scale`           | 125     | 0-250   | Percent scaling of pawn-safe mobility         |
| `Passed Pawn Scale`        | 150     | 0-300   | Percent scaling of passed pawn bonuses        |
| `Hanging Piece Scale`      | 150     | 0-300   | Percent scaling of undefended piece penalties |
| `Tempo Bonus`              | 14      | -50-100 | Flat side-to-move bonus in centipawns         |
| `Plan Bonus`               | 0       | 0-200000 | Root ordering bonus for plan-advancing moves  |
| `Plan Extension`           | 0       | 0-1     | Search plan-advancing root moves one ply deeper |
| `Plan LMR Matched Delta`   | 0       | 0-3     | LMR plies removed for plan-matched moves      |
| `Plan LMR Low Confidence Extra` | 0  | 0-2     | Extra LMR plies when plan confidence is low   |
| `Plan Confidence Threshold` | 500    | 0-1000  | Plan confidence permille for low-confidence LMR |
| `Plan Order Bonus`         | 0       | 0-100000 | Move ordering bonus for plan moves           |
| `Plan Count`               | 2       | 0-8     | Number of top plan options to guide the root  |
| `Prophet Extra Percent`    | 0       | 0-300   | Extra time on positions above the criticality threshold |
| `Prophet Threshold`        | 150     | 0-1000  | Predicted score gap in centipawns that counts as critical |
| `Plan Gain Only`           | 0       | 0-1     | Restrict plan moves to those that shorten the route |
| `Eval Profile`             | 0       | 0-1     | Use the experimental tuned linear profile       |
| `Overload Penalty`         | 0       | 0-100   | Penalty for one defender holding two attacked pieces |
| `King Count Scale`         | 50      | 0-300   | Percent scaling of the attacker-count king penalty table |
| `King Escape Scale`        | 0       | 0-300   | Percent scaling of open king escape squares     |
| `Tapered PST`              | 0       | 0-1     | Use the endgame piece-square table views        |
| `Time Default Moves`       | 50      | 5-200   | Remaining-clock horizon without a small increment |
| `Time Increment Percent`   | 75      | 0-100   | Percent of the increment credited per move      |
| `Time Increment Moves`     | 25      | 1-200   | Remaining-clock horizon with a small increment  |
| `Time Safety Margin`       | 50      | 0-5000  | Milliseconds kept back from the clock cap       |
| `Time Move Overhead`       | 30      | 0-2000  | Milliseconds reserved for communication latency |

Setting an option stops any active search before updating the parameters. Invalid values are ignored.

The search policy options mirror the `search::Tuning` fields in libtrioxide. Their defaults reproduce the shared search behavior, so an experiment can vary one knob without rebuilding. `Correction History` adds a per-side structural correction to static evaluation and quiescence stand pat. Its table is keyed by pawn and piece placement and updated from search score minus raw static evaluation; zero disables the correction.

`Continuation Correction` adds a second correction table keyed by side to move, structural evaluation bucket, and the previous move piece and from/to squares. It applies to static evaluation and quiescence stand pat, updates from search score minus raw static evaluation with the same depth-scaled rate and 256 centipawn clamp as structural correction, and uses the same 0 to 128 strength scale where 64 applies the stored value at full strength. Zero disables it.

Three default-off experiments adjust search reductions. `IIR Min Depth` reduces a node by one ply when it has no transposition move and no check and its depth reaches the threshold; zero disables it. `Null Adaptive Margin` adds one ply of null-move reduction for each full multiple of the margin by which static evaluation exceeds beta, capped at two plies and at the remaining depth; zero disables it. `TT LMR Weight` adjusts late quiet reductions when a transposition entry at depth at least one less than the current depth holds a move, adding the weight for exact or lower bounds and subtracting it for upper bounds; zero disables it.

Two default-off experiments add pawn-conditioned history and bounded multi-ply extensions. `Pawn History` keeps an int16 quiet history table indexed by pawn structure. The structure hash mixes the white and black pawn bitboards with the correction-history mixer, keeps the low 8 bits as one of 256 buckets, and indexes `((bucket * 2 + side) * 64 + from) * 64 + to`; quiet ordering adds `stored * weight / 64`, and quiet cutoffs or history malus add or subtract `depth * depth`, clamped to +/-16384. The table is allocated only when the weight is nonzero and holds 2,097,152 entries, 4 MiB per searcher. `Multi Extension Cap` and `Multi Extension Budget` extend forcing moves by up to the cap and by at most the remaining budget on a per-ply extension stack. The forcing count is one each for being in check, giving check, having a single legal move at the node, and matching a singular transposition move. A cap of 2 allows double extensions and 3 allows triple extensions; both options must be positive, and zero disables the experiment.

`LMR Fractional Weight` keeps the unused hundredths of a ply from the LMR schedule as a fixed-point fraction. For each late quiet move that receives a reduction, the fraction is scaled by the weight, divided by 64, and added to an accumulator carried along the search path. Each full hundred in the accumulator adds one extra ply of reduction to that move, and the remainder stays on the path for the child. The result obeys the normal maximum reduction. Each root move starts with a zero accumulator, so the behavior is deterministic for a given node and path. Zero disables it, 64 uses the full schedule remainder, and 128 doubles it.

| Option                     | Default | Range   | Effect                                        |
| -------------------------- | ------- | ------- | --------------------------------------------- |
| `LMR Scale`                | 30      | 0-100   | Late move reduction table scale               |
| `RFP Margin`               | 100     | 0-300   | Reverse futility base margin                  |
| `RFP Improving Margin`     | 75      | 0-300   | Reverse futility margin when improving        |
| `RFP Declining Bonus`      | 15      | 0-100   | Reverse futility bonus from opponent decline  |
| `RFP Max Depth`            | 6       | 0-12    | Maximum depth for reverse futility            |
| `Futility Margin`          | 100     | 0-300   | Futility pruning margin per depth              |
| `Futility Max Depth`       | 4       | 0-10    | Maximum depth for futility pruning            |
| `LMP Base`                 | 4       | 0-20    | Late move pruning base count                  |
| `LMP Improving Percent`    | 150     | 50-300  | Late move pruning limit when improving        |
| `LMP Max Depth`            | 4       | 0-12    | Maximum depth for late move pruning           |
| `Late Move Margin`         | 50      | 0-300   | Static eval margin for late move pruning      |
| `Null Reduction`           | 2       | 0-5     | Null move reduction base                      |
| `Null Extra Depth`         | 6       | 2-16    | Depth where null move adds one reduction      |
| `Null Non Improving Margin`| 50      | 0-300   | Null move margin when not improving           |
| `ProbCut Depth`            | 5       | 2-12    | Minimum depth for ProbCut                     |
| `ProbCut Margin`           | 185     | 50-400  | ProbCut score margin                          |
| `Singular Depth`           | 5       | 2-12    | Minimum depth for singular extensions         |
| `Singular Margin`          | 2       | 1-10    | Singular extension margin per depth           |
| `Aspiration Delta`         | 50      | 10-500  | Initial aspiration window size                |
| `Root Ordering`            | 0       | 0-1     | Order root moves by previous iteration scores |
| `Continuation History`     | 0       | 0-128   | Continuation history weight for quiet moves   |
| `Correction History`       | 0       | 0-128   | Structural eval correction weight; 64 full    |
| `Continuation Correction`  | 0       | 0-128   | Continuation-keyed eval correction; 64 full   |
| `IIR Min Depth`            | 0       | 0-12    | Minimum depth for one-ply iterative reduction |
| `Null Adaptive Margin`     | 0       | 0-400   | Eval margin over beta for extra null reduction |
| `TT LMR Weight`            | 0       | 0-2     | TT-informed late quiet LMR shift              |
| `Pawn History`             | 0       | 0-128   | Pawn-conditioned quiet history weight; 64 full |
| `Multi Extension Cap`      | 0       | 0-3     | Maximum extension plies for one forcing move  |
| `Multi Extension Budget`   | 0       | 0-24    | Total extension plies along one path          |
| `LMR Fractional Weight`    | 0       | 0-128   | Fixed-point LMR fractional reduction; 64 full |
| `See Prune Depth`          | 0       | 0-10    | Maximum depth for SEE capture pruning         |
| `See Prune Margin`         | 0       | 0-500   | SEE pruning margin per depth                  |
| `History Malus`            | 0       | 0-1     | Penalize quiets that failed to cause a cutoff |
| `Defensive Pruning`        | 1000    | 300-1500| Pruning margin percent at opponent nodes      |
| `Defensive LMR Delta`      | 0       | 0-3     | LMR reduction delta at opponent nodes         |
| `Eval Gap Gate`            | 0       | 0-800   | Skeleton/full eval gap threshold in centipawns |
| `Eval Gap LMR Delta`       | 1       | 0-3     | LMR reduction relief when the gap is high     |
| `Eval Gap Prune`           | 1       | 0-1     | Disable RFP, futility, and LMP on a high gap  |
| `Eval Gap Extra Reduction` | 0       | 0-2     | Extra LMR reduction when the gap is low       |

## Option-space planning and Search Prophet

The planner in `libtrioxide::plan` collects outpost, open-file, passed-pawn, and king-ring options for the side to move. Each option carries a shortest route over piece move geometry and any blockers on the direct line. `Plan Count` selects how many top options guide the root. Plan-advancing moves are legal moves that shorten an option's route or clear a blocker. `Plan Bonus` gives those moves a root ordering bonus, and `Plan Extension` searches them one ply deeper at the root. `Plan Gain Only` drops blocker-clearing moves and keeps only moves that shorten the option route.

Plan-conditioned search is default off. When `Plan LMR Matched Delta`, `Plan LMR Low Confidence Extra`, or `Plan Order Bonus` is nonzero, the planner fills a bounded `trioxide::search::PlanContext` with up to 16 plan-advancing moves from the top `Plan Count` options. The context records the top option value as `plan_score` and `confidence = clamp(plan_score * 1000 / 200, 0, 1000)` permille. For late quiet moves (depth at least 3, move index above zero, not in check, non-PV), the search subtracts `Plan LMR Matched Delta` from the reduction when the move matches a context move (clamped at zero). When the move does not match and the context is nonempty with confidence at or below `Plan Confidence Threshold`, it adds `Plan LMR Low Confidence Extra` plies. `Plan Order Bonus` adds to the move ordering score of every context move at every ply. With an empty context or every weight zero, the search behaves exactly as the default policy. The reductions are applied after the other LMR adjustments and before the remaining-depth cap.

The optional Search Prophet hook loads a `.sprp` model from `RATSBANE_PROPHET_MODEL` and computes its 30 side-to-move features at the root. When the predicted score gap reaches `Prophet Threshold`, `Prophet Extra Percent` scales the soft and hard time budgets. The model is a small criticality predictor, not an evaluation function; Ratsbane does not wire up the shared NNUE evaluation yet.

The first fixed-depth measurements of `Plan Extension=1` against the same Ratsbane binary with the option off came out at +28.7 +/- 26.5 Elo for `Plan Count=1` and +37.9 +/- 20.4 Elo for `Plan Count=2` on 800 games at depth 5. At 1+0.01 the point estimates were +10.4 +/- 24.6 and -7.0 +/- 24.9 Elo respectively, and at 3+0.03 they were -5.2 +/- 25.5 and -18.3 +/- 24.5, so the fixed-depth edge did not hold under clock pressure. `Plan Bonus` alone was neutral to slightly negative in the screening runs.

Search Prophet was tested as a time allocator at 1+0.01 with `Prophet Extra Percent=50` and `Prophet Threshold=35`, which triggered on about 16 percent of the collected positions. It scored -2.61 +/- 26.15 Elo over 400 games against the same binary with the option off, so the current weak criticality model does not pay for itself yet.

Restricting plan moves to route-shortening moves with `Plan Gain Only=1` kept the fixed-depth edge (+35.7 +/- 29.1 Elo over 400 games at depth 5 for `Plan Count=2`) but was still neutral at 1+0.01 (-4.3 +/- 25.7 Elo over 400 games).

In a 200-game exhibition against Stockfish 19 at depth 2 with Ratsbane at depth 5, `Plan Extension=1` scored 68.50% and the default scored 68.25%, so the mode did not change the result against the NNUE opponent.

The defaults are about 55 Elo below Arsenic at depth 5 on the 400-opening suite. Treat that as the cost of the unproven candidate, not as a target. Use it as a starting point for experiments and compare every candidate against Arsenic at the same clock and thread count.

## Screening notes

A scale sweep against an Arsenic-equivalent baseline (all six scales at 100, `Tempo Bonus=12`, and `King Count Scale=50`) found that the attacker-count table at scale 50 held up in a 800-game depth-5 self-play screen (+11.30 +/- 10.02 Elo) and in a 800-game 1+0.01 clock screen (+3.91 +/- 17.06 Elo), so Arsenic adopted it. Lower king attack scales and lower passed-pawn, mobility, and hanging-piece scales were within noise or negative on the larger clock pool. Enabling the shared pawn threat, connected pawn, king open file, rook seventh, and king exposure terms was neutral or negative at depth 5. Search razoring, capture history, and an uncastled-king center penalty were also rejected at fixed depth or clock time. The tuned linear profile and overload penalty stayed below baseline at 1+0.01 in clock screens despite fixed-depth gains.

The opening book was positive on Ratsbane at 1+0.01: +19.13 +/- 22.27 Elo and +28.73 +/- 26.80 Elo over 400 games each on seeds 11 and 12, about +24 Elo over the 800-game pool. The deeper book then scored 54.12% (+28.73 +/- 26.80 Elo) on seed 11 and 50.38% (+2.61 +/- 26.37 Elo) on seed 23 against the previous book, about +15 +/- 19 Elo pooled over 800 games. The Lichess setup for Arsenic enables the book by default and now uses a 200 ms clock reserve with ponder enabled.

## Experiments

Run a quick SPSA sweep against Arsenic with the bundled config:

```bash
tools/spsa.py --config engines/ratsbane/experiments.json \
  --engine build/ratsbane/ratsbane --baseline build/arsenic/arsenic \
  --runner fastchess --tc 3+0.03 --rounds 50
```

Pass the parameters directly in a UCI session:

```
setoption name King Attack Scale value 165
setoption name King Attack Stack Scale value 250
position startpos
go movetime 1000
```

New ideas should be tried here first, measured against Arsenic with paired openings at the same Hash, Threads, and clock, then promoted to Arsenic only when the result holds at real clocks.

## Build and run

From the repository root:

```bash
python3 build.py ratsbane
./build/ratsbane/ratsbane
```

Use `python3 build.py --release --native ratsbane` for strength measurements. `python3 build.py test` builds and runs the tests.
