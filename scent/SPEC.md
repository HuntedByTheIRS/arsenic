# SCENT: a sum-of-concepts evaluator

SCENT (Sum of Concepts, Exactly Named and Traced) is a proposed eval architecture for Arsenic. It keeps the parts that make NNUE fast, incremental integer accumulators over sparse chess features, dual perspectives, SCReLU, quantized weights, material output buckets. It replaces the single dense hidden layer that mixes every feature into every unit with a fixed set of named concept blocks and an explicit residual ledger.

This document is a design spec, not a report of implemented behavior. It covers v1 and v2. The measurement numbers quoted below come from the existing NNUE work in `tools/nnue/README.md` and `CHANGELOG.md`.

## Why NNUE stalls here

The current TROXNNUE pipeline has five concrete problems, all visible in past measurements.

Poor interpretability. A network produces one scalar from 512 or 1024 hidden units. Nothing in the score is addressable. The only way to ask "why is this +80 cp" is to probe weights or ablate terms that do not exist as terms.

Training data dependency. Width from 128 to 1024 hidden stayed flat on both cp MAE and match Elo. Data volume dominated instead: 18,820 positions scored 211 cp MAE, 1.1M scored 98, and public training runs needed about 330M positions to flatten. The trainer spends its effort fitting data that, in a different form, the handcrafted evaluator already encodes.

Teacher bias. A student trained on HCE labels inherits HCE's omissions. A student trained on another network inherits that network's blind spots. The old embedded net labeled a side up a queen as about +440 cp. The 2M teacher-labeled set matched 42M HCE positions, which shows the effect is strong and real. The teacher loop then gates candidates by beating the same teacher, so the bias is rewarded. The tactics gate exists because a student can improve validation loss and still fail basic chess.

Difficult debugging. Validation loss is not comparable across datasets. A network with lower loss can fail 21 of 28 tactics positions. Quantization limits, output weight clamps at +-127, accumulator overflow bounds, and feature indexing all have to be checked with separate tools, and when a check fails it does not say which part of the function moved.

Diminishing returns. The width sweep, king bucket experiments on small data, and larger layer counts all returned small or negative gains once the easy signal was fit. More dense units add capacity with no new chess idea behind them. Every new unit shares the same global weights and the same training loss, so there is no way to say what a new parameter was supposed to learn or whether it learned it.

## The evaluation ledger

SCENT treats the evaluation as a list of terms that add up.

```
E(P) = sum_c ( anchor_c(P) + clamp(residual_c(P), -R_c, +R_c) )
     + sum_i interaction_i(P)
```

`C` is a fixed ordered list of concepts. Each concept has a name, a declared set of input features it owns, and an anchor value computed by a named group of handcrafted terms. It also has a learned residual with a small hidden block and a hard bound in centipawns. `I` is a short explicit list of interaction terms between pairs of concepts.

A concept is the unit of ownership. Every input feature belongs to exactly one concept. Hidden units in concept `c` read only the features owned by `c`. Nothing crosses a block boundary inside the hidden layer. If a position changes a pawn structure feature, only the block that owns pawn features sees the change. The score change lands in a named term.

The residual part keeps the NNUE shape inside each block:

```
a_{c,p} = SCReLU(W_c x_{c,p} + b_c)              p in {stm, ntm}
residual_c(P) = head_c[bucket(P)] . [a_{c,stm}; a_{c,ntm}] / scale + bias_c[bucket(P)]
```

Weights are `int16` in the same scales as TROXNNUE, activations are SCReLU, and material buckets select each concept's output head. Each block keeps its own accumulator per perspective. A move updates only the blocks whose features changed. The Finny cache and the int16 guarded path work per block, so the engine-side machinery carries over. The eval cost at equal total hidden is close to v4, and the incremental update cost is lower when a move touches few blocks.

Anchors make initialization exact. Each handcrafted term in `trioxide::evaluation` is assigned to one concept. `anchor_c(P)` is the sum of that concept's assigned terms. At initialization the learned residual weights are zero, so `E(P)` equals the handcrafted evaluation for every position. The concept decomposition of the handcrafted evaluator is a single new function:

```
std::array<Score, kConceptCount> evaluate_breakdown(const Position&, const Parameters&);
```

A unit test sums the breakdown and checks equality against `trioxide::evaluation::evaluate` over a large position set. The anchors are serialized in the SCENT file as a parameter snapshot, so a network evaluates the same way after Arsenic's engine-side handcrafted parameters change.

Residual bounds are policy. `R_c` is stored in the file manifest and shown in traces. A bound of 100 cp on material means a teacher can move material scoring by at most 100 cp away from the stored material anchor. The old +440 cp queen compression becomes impossible by construction rather than by hoping the loss fixes it. Bounds start from measured anchor error per concept on a validation set and are tightened when a concept needs less correction.

Interactions are explicit and few. An interaction term owns two small projections of the two concepts' hidden activations and a bounded scalar:

```
u_c = V_c a_c        (rank r, default 4)
m_{cd}(P) = clamp(sum_{j=1..r} u_{c,j,stm} u_{d,j,stm} + the ntm pair, -M_{cd}, +M_{cd})
```

It exists in the file only if named in the manifest. v1 ships with no interactions unless the strength gate in the next section fails.

## Interpretability by construction

The trace is not an explanation computed after the fact. It is the evaluation. Running `eval trace` prints the same terms the engine summed:

```
SCENT trace: stm=white bucket=5/8
concept      anchor  residual  bound  term
material        +35        +4   ±100   +39
pawns           -12        +6    ±60    -6
minors          +18        -3    ±80   +15
heavies          +9        +2    ±80   +11
king             -4        -9   ±120   -13
activity        +22       -11   ±120   +11
tempo           +12         0    ±20   +12
interactions      0         0
total                                        +69
```

The numbers above are an illustration of the output shape, not a measured position. The invariant is that the printed terms sum to the integer the search received, on every position, and a test enforces it.

Feature ownership is declared in the file manifest. A reader can see which piece-square rows or motif features feed each block. A concept can be switched off at runtime (`EvalConceptMask`) to measure exactly what it contributes on a position or in a match, and no other concept changes its output when a concept is masked.

## Debugging

Concept invariants are tests that live next to the architecture. Some are hard constraints checked at export and promotion time, and others are regression tests. Examples:

- material: capturing a free queen increases the score by at least the anchor value minus the residual bound.
- symmetry: horizontal mirroring of a position leaves the score within a tiny tolerance on v4-style features.
- kings: removing every pawn shield on a castled king cannot improve the king concept more than its bound.
- pawns: a passed pawn's concept term is monotone in rank when nothing blocks it.
- tempo: the tempo term stays inside its declared bound.

Every quantization check gets a concept attribution. Output weight clamps, int16 accumulator fit, and the per-block float-to-integer error report list the offending block by name. `validate.py` reports loss and cp error per concept, not only overall.

The diff tools work at concept level. `eval diff <net-a> <net-b> --data val.txt` prints per-concept mean and variance of the score delta and the positions with the largest change. `scent audit <net>` runs the invariant suite and prints pass or fail per concept. If a candidate regresses, the concept diff says which term moved before a match is spent; if the move looks wrong in a single position, `eval trace` says which term moved there. Existing regression bisection can bisect by concept mask as well as by commit.

## Training data dependency

Zero-residual initialization starts at the current handcrafted strength with zero labels. Every label teaches a bounded correction to a named term instead of teaching piece values from random noise. On small pools this changes the question from "how many positions to rediscover chess" to "how many positions to fix the handcrafted terms' errors."

The structure also lowers the parameter count needed per function. A 512-total-hidden SCENT network is several small heads with disjoint feature views, not one 512-unit layer that must represent every term through shared weights. The trainer logs each concept's residual distribution and error, so a concept whose residuals are already near zero stops receiving capacity and labels.

Label-free signals reduce the label budget further:

- tactical hinge loss: on tactical positions with a known winning move, require the eval margin between the best move and the runner-up to exceed a margin. This trains the same property the tactics gate checks and needs no teacher score.
- search consistency: on quiet positions, the eval should agree with a shallow search value within a tolerance, with the search run by the engine itself.
- outcome anchoring and calibration, described under teacher bias.
- invariant losses for monotone and symmetric concepts.

Data collection becomes a query. Positions where the residual on a concept is large, or where the current model and a stronger search disagree, are more useful than another quiet position from a game that the model already scores well. The datagen interface can accept an acquisition score and keep sampled positions above a threshold.

The acceptance test for this section is a curve, not a claim: compare SCENT v1 and a v4 control on matched label budgets (100k, 1M, 10M positions from the same pool) with cp MAE on the frozen validation set and a match at matched nodes.

## Teacher bias

Teacher labels are one signal in SCENT, not the target function.

Anchors bound what a teacher can change. Known terms are stored in the file, and the learned residual on each one has a hard cp bound. A teacher that compresses material values can only spend the material residual budget. A teacher that ignores king safety can only move the king term inside its bound.

Outcomes anchor the scale. AXCP records already carry the game result. Fit a monotone calibration map from score to expected game score per material bucket on held-out games, and store it with the network. The teacher supplies ordering inside a position; outcomes fix the scale and the extremes. A side up a queen has to map near a win probability, and the calibration error is reported as a number. This catches systematic compression without blending noisy results into the training loss, which the 2026-12-21 study showed hurts held-out error.

Teacher disagreement is a data-quality signal. Label positions with two budgets or two sources (for example, depths 6 and 8, or HCE and the current network). Train on positions where the two labels agree within a tolerance. Positions where they disagree go to an audit queue and get a third, deeper label or a tablebase result before training. The abstention rate is reported per batch. A self-distillation loop with no disagreement audit is how a teacher's blind spot becomes the student's weights.

Truth sets produce a bias profile. Tablebase positions up to seven men, the tactics suite, forced mates, and elementary endgames have known answers. For each candidate network, compute signed error per concept and per phase on those sets and store the profile beside the network. Promotion rejects a candidate whose concept error on a truth set exceeds its bound, regardless of match Elo. The teacher loop checks the candidate against truth before it checks it against the teacher, so a candidate cannot win by copying more of the teacher's bias.

## Diminishing returns

SCENT scales by adding concepts and features that correspond to chess ideas, not by widening a dense layer.

A residual analyzer runs the current network over a held-out pool and clusters the remaining error by interpretable predicates: piece count, phase, castling state, pawn structure flags, open files, king zone attackers, material imbalance. It ranks clusters by mean signed residual and by how much error a new feature group could remove. The report names candidate concepts, for example "rook on open file with no opposing rook" or "minor piece trapped behind own pawns". A person picks one, adds a named feature group and block, and trains it.

A new concept enters the network only through a gate. It has to reduce cp error on its target cluster, pass its invariant suite, pass the tactics gate, and win a match against the parent network at fixed nodes and at short time control. The result, pass or fail, is recorded in a concept ledger next to the network. The ledger is the scaling curve: each row is one chess idea tried, with its measured effect. Widening an existing block is allowed under the same gate, and a block whose residual is near zero can be pruned to zero cost.

Because blocks are sparse and owned, the cost of adding a concept is its own small block, and the analyzer can point at the cluster that pays for it. Capacity growth stops being a global width knob and becomes a list of measured hypotheses.

## v1 scope

v1 carries interpretability, debugging, and the anchored initialization, with endgame health as a minor goal. It uses only the feature kinds the current accumulators already handle.

Concepts and owned features:

| concept | v1 features | anchor terms |
| --- | --- | --- |
| material | piece-count one-hots per type and side | material values |
| pawns | pawn piece-square rows | pawn PS, doubled, isolated, backward, connected, islands, central, storm, passed, blockade, pawn threats |
| minors | knight and bishop piece-square rows | minor PS, bishop pair, outposts, trapped, hanging |
| heavies | rook and queen piece-square rows | heavy PS, open and semi-open files, seventh rank, rook behind passed pawn |
| king | king piece-square rows | king PS and endgame table, shield, attack weights, attacker counts, escape, exposure, front pawn, open file |
| activity | none in v1 | mobility, safe mobility, overloaded defender |
| tempo | side-to-move constant | tempo bonus |

Every handcrafted term is assigned to exactly one concept. The default total hidden stays around 512, split across the blocks by the manifest. The `activity` block has zero width in v1 because its features are not in the 768 piece-square layout; it still appears in the trace through its anchor. The manifest allows any widths and any number of concepts, so v2 changes the split without a format change.

v1 work: the `SCENT` file format, the block-diagonal accumulator and eval path in libtrioxide, the breakdown function in the handcrafted evaluator, export and trace tooling, per-concept validation, and the invariant suite. The trainer gains block masks, bounded residual heads, zero initialization, and per-concept logging. The first comparison is against a v4 512 network at equal labels and against the embedded v5 network.

The v1 endgame minor goal is measurement and visibility, not a new endgame model. Endgame anchors, especially the king endgame table and the exact king-and-pawn lookup, are assigned and traced like every other term. Per-concept validation is split by game phase, so middlegame and endgame errors are reported separately from the first checkpoint. The validation set includes an endgame slice built from tablebase positions and low-material games, and the invariant suite includes endgame positions for material, passed pawns, and king proximity. v1 reports endgame error per concept and keeps it from regressing; the dedicated endgame work is in v2.

v1 gates:

- anchor identity exact over 100k mixed positions and the curated suites;
- trace terms sum to the engine score on every evaluated test position;
- invariant suite passes;
- `bench 8` NPS at least 90 percent of the v4 512 control;
- holdout cp MAE within 1.5 cp of the v4 control and a match result that keeps the embedded network's strength within its confidence interval;
- tactics gate passes;
- endgame slice error is reported per concept by phase and does not regress against the v4 control.

If block separation costs more than about 30 Elo over 400 games, add named interaction pairs before starting v2. The loss of expressiveness is the price of exact attribution, and it must be measured and paid for explicitly.

## v2 scope

v2 adds the motif feature bank, teacher-bias controls, active labeling, gated concept growth, and an endgame weakness target.

New feature groups, extracted by the same bitboard logic the handcrafted evaluator already runs: pawn structure flags per pawn, king zone attacker counts and shield files, safe mobility histograms per piece type, outpost and trapped piece flags, hanging and overloaded defender flags, space counts, and central pawn structure. Each group is assigned to one concept and written in the manifest. New candidate concepts such as `threats` or `space` are added only after the residual analyzer ranks a cluster that needs them. The `activity` concept gets a real block at this point.

Endgame weakness gets dedicated treatment in v2 because it is where the teacher chain is weakest and where the concept ledger pays off most. Three mechanisms carry it:

- Endgame features and concepts. The feature bank adds passed pawn race features (king distance to the promotion square, control of the promotion path, rook behind the passed pawn, blockade), king proximity and opposition, tempo and zugzwang markers, fortress and draw tendencies, underpromotion, and the minor-piece mating patterns. Residual bounds become per output bucket, so endgame buckets can tighten or loosen a concept independently of middlegame buckets. A wide endgame bucket can carry a larger residual block without widening the middlegame path.
- Tablebase truth. Tablebase positions up to seven men supply exact win, draw, and loss labels instead of teacher centipawn labels. They train the endgame buckets directly, and the endgame truth-set gate measures signed error per concept and conversion rate on won positions, not cp MAE alone. `tablebase conversion` and `endgame result error` join the promotion record.
- Endgame residual analysis. The residual analyzer reports low-material clusters separately, ranks endgame feature candidates, and gates them with an endgame match suite built from tablebase positions and low-material openings. A concept added for the endgame must cut endgame truth error and win its endgame match before it enters the network.

Training and data changes: outcome-calibrated scale stored in the manifest, dual-teacher disagreement abstention with an audit queue, truth-set bias profiles with promotion limits, tactical hinge loss, and active acquisition in datagen. The teacher loop gates candidates on the truth profile before the teacher match. In endgames the truth profile uses tablebase results, so a teacher's endgame blind spot cannot pass to the student.

Tooling: `scent residual` analyzer, `scent ledger` and concept experiment records, `eval diff`, `scent audit`, and per-concept errors in `validate.py`. Per-concept reports split by phase and include tablebase truth slices. Concept widths, bound adjustments, and interaction additions each pass the same promotion gate.

v2 acceptance is a data-efficiency curve against v4 at matched labels, a lower signed error on the truth sets than the teacher that labeled the data, lower per-concept endgame error and higher tablebase conversion than the v4 control, a calibration report, and a ledger of concept experiments where every accepted concept has measured cluster error reduction and match evidence.

## File format sketch

A SCENT file is little-endian and self-contained. Suggested magic is `SCENTNN1`, followed by a header, an ordered concept table, an interaction table, the weight blocks, and a trailing FNV-1a checksum over everything before it like TROXNNUE.

Header fields: `format_version`, `eval_scale_q8`, `output_buckets`, `concept_count`, `interaction_count`, `flags` (anchors on or off, mirror augmentation), and a serialized anchor parameter snapshot.

Concept record: `name[16]`, `feature_group` or feature row range, `hidden`, `residual_bound_cp` per output bucket (one entry, or a flat table for every bucket), `anchor_mask`, `invariant_mask`, and the block's output weights in `[output_buckets][2 * hidden]` order plus per-bucket biases. Feature weights follow the existing `int16` scale layout, `[feature_rows][hidden]`.

Interaction record: `concept_a`, `concept_b`, `rank`, `bound_cp`, projection weights, scalar weights. The loader validates that concept indices are in range, bounds are positive, hidden sizes stay within the existing cap, and every interaction names distinct concepts.

## Implementation order

1. Breakdown function, anchor assignment test, and the concept table constants in libtrioxide.
2. SCENT format read and write, inspect, and anchor-only eval that reproduces the handcrafted score. Trace output works before any weights exist.
3. Block-diagonal accumulator path reusing the existing kernels, int16 guard, and Finny cache per block.
4. Trainer support for block masks, bounded residual heads, zero init, and per-concept validation.
5. v1 gates, then the interaction decision.
6. v2 motif feature extraction, residual analyzer, and the teacher-bias and calibration tools.

## Risks

Block separation limits expressiveness. A sum of per-concept heads with material buckets and a few pair terms is smaller than a dense 512-unit layer. The v1 gate measures the gap, and interaction terms are the designed escape hatch. If interactions have to carry much of the score, attribution stays exact but the ledger gets longer.

Anchors keep Arsenic tied to handcrafted parameters in v1. The exact handcrafted baseline is also what makes zero-residual init and bounded teacher influence work. A standalone mode with anchors off is possible once the blocks have learned enough, and it should be evaluated as a separate candidate rather than assumed.

Interpretability has a speed and effort cost. Trace, masks, and invariants add code and tests that dense NNUE does not need. The design keeps them off the hot path by default, and the NPS gate bounds the evaluation cost.
