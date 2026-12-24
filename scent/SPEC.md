# SCENT: a sum-of-concepts evaluator

SCENT (Sum of Concepts, Exactly Named and Traced) is a proposed eval architecture for Arsenic. It keeps the parts that make NNUE fast: incremental integer accumulators over sparse chess features, dual perspectives, SCReLU activations, quantized weights, and material output buckets. It replaces the single dense hidden layer that mixes every feature into every unit with a fixed set of named concept blocks and an explicit residual ledger.

This document is a design spec, not a report of implemented behavior. It covers v1 and v2. Measurements quoted below come from `tools/nnue/README.md`, `CHANGELOG.md`, and `build/nnue/rudim-candidate/report.json`.

## Why NNUE stalls here

Poor interpretability. A network produces one scalar from 512 or 1024 hidden units. Nothing in the score is addressable. The only way to ask "why is this +80 cp" is to probe weights or ablate terms that do not exist as terms.

Training data dependency. Width from 128 to 1024 hidden stayed flat on cp MAE up to 1.2M positions, and at 1.04M positions the 1024 network scored -12.2 Elo against 512 and -30.5 against 768 at depth 7 over 400 games, with 95 percent confidence intervals crossing zero. Data volume dominated instead: 18,820 positions scored 211.4 cp MAE, 1.1M scored 98.3, and public training runs needed about 330M positions to flatten. The trainer spends its effort fitting data that, in a different form, the handcrafted evaluator already encodes.

Teacher bias. A student trained on HCE labels inherits HCE's omissions. A student trained on another network inherits that network's blind spots. A 2M-position teacher-labeled set matched the depth-8 strength of 42M HCE positions after v4-initialised training (+0.0 Elo, 95% CI -34.0 to +34.0), while a 2M HCE control scored -116.2 Elo (CI -152.1 to -80.3), so teacher labels carried far more strength per position than HCE labels and the student moves toward the teacher. The teacher loop then gates candidates by beating the same teacher, so the bias is rewarded. The tactics gate exists because a candidate can improve its training metrics and still fail basic chess: the rejected Rudim candidate passed 21 of 28 tactics positions and failed 7, including 12...c5, while losing 200 depth-6 games to the embedded network by -541 Elo, and label RMSE was not used in that decision.

Difficult debugging. Validation loss is not comparable across datasets, and the Rudim candidate shows that a training run can pass its own loss checks while failing 7 of 28 tactics positions. Quantization limits, output weight clamps at +-127, accumulator overflow bounds, and feature indexing all have to be checked with separate tools, and when a check fails it does not say which part of the function moved.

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
residual_c(P) = clamp(head_c[bucket(P)] . [a_{c,stm}; a_{c,ntm}] / scale + bias_c[bucket(P)], -R_c, +R_c)
```

Weights are `int16` in the same scales as TROXNNUE, activations are SCReLU, material buckets select each concept's output head. Each block keeps an int32 accumulator per perspective, and a move updates only the blocks whose features changed. The prototype uses a lazy int16 accumulator stack with an automatic int32 fallback when worst-case column sums exceed int16. Stack nodes store their board and validity; if a supplied position does not match the top node, or a child differs in more than eight squares, evaluation falls back to a stateless rebuild instead of returning a stale score.

Cost has two parts. At equal total hidden, the residual blocks cost about the same as v4 plus per-block head and bias overhead, and incremental updates are cheaper when a move touches few blocks. The anchors are on the hot path: computing `anchor_c` for every concept is essentially the handcrafted evaluation, including pawn structure, mobility, king safety, and the cached pawn terms. A v1 leaf therefore costs roughly HCE plus the residual blocks unless anchors are cached or maintained incrementally. Measure that cost before setting an NPS gate. v5's Finny cache belongs to king buckets, which v1 does not use.

Anchors make initialization exact. Each handcrafted term in `trioxide::evaluation` is assigned to one concept, and `anchor_c(P)` is the sum of that concept's assigned terms from a single new function:

```
struct ConceptBreakdown {
  std::array<Score, kConceptCount> values{};
  bool endgame_override = false;
};
ConceptBreakdown evaluate_breakdown(const Position&, const Parameters&);
```

`endgame_override` marks a resolved KPK position, including a drawn lookup with value zero, so a caller can skip residuals and scaling without inferring the override from the score.

The breakdown follows the handcrafted evaluator's control flow:

- On resolved KPK positions, the endgame anchor holds the `probe_kpk` value, every other anchor is zero, and the evaluation returns that anchor directly before residuals, tempo, and `eval_scale_permille`. The handcrafted evaluator returns `probe_kpk` at the same point.
- Otherwise the breakdown anchors are side-to-move relative and exclude the global `eval_scale_permille`. `scent anchors` converts each breakdown value to white-relative by multiplying by the side-to-move sign, and the trainer and validator multiply back by their stored sign. The final score applies `eval_scale_permille` once to the sum of anchors, residuals, and interactions, matching the handcrafted evaluator's final multiply.
- With zero output weights, zero output biases, zero interaction weights, and the KPK rule above, `E(P)` equals `trioxide::evaluation::evaluate(P, parameters)` exactly.

The anchor terms, their assignment, and the anchor parameter snapshot (including `eval_scale_permille` and `enable_kpk_bitbase`) are serialized in the SCENT file, so a network evaluates the same way after Arsenic's engine-side handcrafted parameters change. An anchor identity test covers mixed positions, KPK positions, castling, en passant, and promoted material.

Residual bounds are policy. `R_c` is stored per output bucket in the file manifest and shown in traces. A bound sets how far the learned residual can move a concept term away from its anchor. With a material bound of 100 cp, a teacher can change the material term by at most 100 cp in either direction. The sum of downward bounds still limits how much the whole score can move, so keeping large material edges safe is a policy check on the bound table, not a free guarantee.

Interactions are explicit and few. An interaction term owns two small projections of the two concepts' hidden activations and a bounded scalar:

```
u_c = V_c a_c        (rank r, default 4)
m_{cd}(P) = clamp(sum_{j=1..r} u_{c,j,stm} u_{d,j,stm} + the ntm pair, -M_{cd}, +M_{cd})
```

It exists in the file only if named in the manifest. v1 ships with no interactions unless the strength gate at the end of the v1 scope fails.

## Interpretability by construction

The trace is not an explanation computed after the fact. It is the evaluation. Running `eval trace` prints the same terms the engine summed:

```
SCENT trace: bucket=5/8
concept      anchor  residual  bound   term
material         35         4    100     39
pawns           -12         6     60     -6
minors           18        -3     80     15
heavies           9         2     80     11
king             -4        -9    120    -13
activity         22       -11    120     11
tempo            12         0     20     12
endgame           0         0      0      0
pre_scale_total 69
score 69
```

The numbers above are an illustration of the output shape, not a measured position. The implementation prints the bucket, the concept rows, `pre_scale_total`, and `score`, with optional `kpk_override` and `disabled_mask` markers on the header. The invariant is that the printed pre-scale terms sum to the pre-scale total and the printed score equals that total after `eval_scale_permille` and the KPK override, on every position. A test enforces it.

Feature ownership is declared in the file manifest. A reader can see which piece-square rows, count features, or motif features feed each block. A concept can be switched off at runtime with `EvalConceptMask` to measure what it contributes on a position or in a match, and no other concept changes its output when a concept is masked.

## Concept metrics

A scalar label has no concept decomposition, so per-concept error needs defined metrics. SCENT uses three.

- Residual statistics. For each concept on a held-out set, report mean, standard deviation, and maximum of `residual_c`, the mean absolute residual as a fraction of `R_c`, and the same split by phase and material bucket. This shows whether a concept's correction is quiet, saturated at its bound, or biased in sign.
- Ablation delta. Runtime masking removes a concept's whole term; `validate.py` ablates residuals and whole terms separately. Measure the change in a report metric. On cp-labeled data this is `dMAE_c = MAE(concept c masked) - MAE(all)` and the same for sigmoid loss. On tactics or tablebase truth sets it is the change in passed tactics count, tablebase WDL log-loss, sign agreement, or conversion rate on won positions. A positive `dMAE_c` means masking the concept made the metric worse, so the concept helped; a negative value means keeping it hurt.
- Truth profile. On truth sets, report those ablation metrics plus the signed residual distribution on won, drawn, and lost positions. Tablebase WDL, tactics moves, and mate distance have no centipawn labels, so they are never scored as per-concept centipawn error.

## Debugging

Concept invariants are checked by `scent audit`, which runs the material, symmetry, king shield, passed-pawn, tempo, and KPK invariants and prints pass, fail, or skipped per concept. Invariants that depend on anchors or the KPK override are reported as skipped when a network disables those flags. Every v1 invariant is enforced structurally: the per-concept clamp gives the bound, the anchor snapshot gives the material, king, tempo, and KPK baselines, and the trainer projection gives exact symmetry. A separate differentiable loss is not needed for invariants the clamp already enforces. Concept terms are compared in a fixed white-relative convention with the side to move accounted for.

- material: capturing a free queen raises the material concept term by at least the anchor material gain minus `2 R_material`. Other concepts can change the total score and are out of this check.
- symmetry: each learned residual term mirrors horizontally at integer precision. The trainer projects mirrored feature rows after every step and the exporter keeps the tied rows, so every trained v1 network passes this audit at tolerance zero. The anchors are exempt in v1 because the handcrafted tables are not mirror symmetric: `kQueenView` differs by 5 cp across some mirror pairs.
- kings: removing the pawn shield around a castled king does not raise the king concept term by more than `2 R_king`.
- passed pawns: each passed-pawn anchor bonus table is nondecreasing across ranks 1 through 6 at fixed phase. The whole pawns concept term is not claimed monotone, because pawn piece-square values move in the opposite direction on some ranks.
- tempo: the tempo residual stays inside `[-R_tempo, +R_tempo]`. The tempo anchor is a stored parameter that is printed, not bounded.
- endgame: on a resolved KPK position the trace shows only the endgame anchor, the score equals that anchor, and all residual terms are zero.

The prototype trainer reports per-concept and per-bucket float-to-quantized residual drift on a validation sample and can reject an export through `--drift-gate` thresholds. Output weight clamp reporting, int32 accumulator fit checks, and a named per-block error report are still to build. Reducing quantization error further with per-concept scales, quantization-aware training, and export compensation remains a v2 goal. `validate.py` reports concept residual statistics, residual and term ablation deltas, phase slices, and an endgame slice; truth-set slices remain planned.

The concept diff tools are implemented: `scent diff --net-a FILE --net-b FILE --data FILE` prints per-concept residual and term deltas and the positions with the largest score change, and `scent audit --net FILE` runs the invariant suite and prints pass or fail per concept. Concept masking through `EvalConceptMask` is also implemented. Commit-level bisection remains planned.

## Training data dependency

Zero-residual initialization starts at the current handcrafted strength with zero labels. Every label teaches a bounded correction to a named term instead of teaching piece values from random noise. On small pools this changes the question from "how many positions to rediscover chess" to "how many positions to fix the handcrafted terms' errors."

The structure also lowers the parameter count needed per function. A 512-total-hidden SCENT network is several small heads with disjoint feature views, not one 512-unit layer that must represent every term through shared weights. The trainer logs each concept's residual statistics and ablation delta, so a concept whose residuals are already near zero stops receiving capacity and labels.

Label-free signals reduce the label budget further:

- tactical hinge loss: on tactical positions with a known winning move, require the eval margin between the best move and the runner-up to exceed a margin. This trains the same property the tactics gate checks and needs no teacher score.
- search consistency: on quiet positions, compare the eval with a shallow search run by the frozen anchor evaluator or by an audited teacher. Disagreement becomes an audit or re-labeling priority instead of training the student on its own output.
- outcome anchoring and calibration, described under teacher bias.
- invariant losses for monotone and symmetric concepts that are not already enforced by a hard clamp, anchor baseline, or trainer projection. The v1 invariants are all enforced structurally.

Data collection becomes a query. Positions where a concept residual is large or saturated, or where the model and a stronger search disagree, are more useful than another quiet position from a game the model already scores well. The datagen interface can accept an acquisition score and keep sampled positions above a threshold.

The acceptance test for this section is a curve, not a claim: compare SCENT v1 and a v4 control on matched label budgets (100k, 1M, 10M positions from the same pool) with cp MAE on the frozen validation set and a match at matched nodes.

## Teacher bias

Teacher labels are one signal in SCENT, not the target function.

Anchors bound what a teacher can change. Known terms are stored in the file, and the learned residual on each one has a hard cp bound. A teacher that compresses material values can only spend the material residual budget. A teacher that ignores king safety can only move the king term inside its bound.

Outcomes anchor the scale. AXCP records already carry the game result. Fit a monotone calibration map from score to expected game score per material bucket on held-out games, and store it in the file header with a schema version. The teacher supplies ordering inside a position; outcomes fix the scale and the extremes. A side up a queen has to map near a win probability, and the calibration error is reported as a number. This catches systematic compression without blending noisy results into the training loss, which the 2026-12-21 study showed hurts held-out error.

Teacher disagreement is a data-quality signal. Label positions with two budgets or two sources (for example, depths 6 and 8, or HCE and the current network). Train on positions where the two labels agree within a tolerance. Positions where they disagree go to an audit queue and get a third, deeper label or a tablebase result before training. The abstention rate is reported per batch. A self-distillation loop with no disagreement audit is how a teacher's blind spot becomes the student's weights.

Truth sets produce the bias profile. Tablebase positions up to seven men, the tactics suite, forced mates, and elementary endgames have known answers. For each candidate network, compute the truth profile metrics defined above per concept, by phase and material bucket, and store the profile beside the network. Promotion rejects a candidate whose ablation on a truth set is negative for a concept beyond its threshold, regardless of match Elo. The teacher loop checks the candidate against truth before it checks it against the teacher, so a candidate cannot win by copying more of the teacher's bias.

## Diminishing returns

SCENT scales by adding concepts and features that correspond to chess ideas, not by widening a dense layer.

A residual analyzer runs the current network over a held-out pool and clusters the remaining error by interpretable predicates: piece count, phase, castling state, pawn structure flags, open files, king zone attackers, material imbalance. It ranks clusters by mean signed residual and by how much error a new feature group could remove. The report names candidate concepts, for example "rook on open file with no opposing rook" or "minor piece trapped behind own pawns". A person picks one, adds a named feature group and block, and trains it.

A new concept enters the network only through a gate. It has to reduce cp error on its target cluster according to the ablation metric, pass its invariant suite, pass the tactics gate, and win a match against the parent network at fixed nodes and at short time control. The result, pass or fail, is recorded in a concept ledger next to the network. The ledger is the scaling curve: each row is one chess idea tried, with its measured effect. Widening an existing block is allowed under the same gate, and a block whose residual is near zero can be pruned to zero cost.

Because blocks are sparse and owned, the cost of adding a concept is its own small block, and the analyzer can point at the cluster that pays for it. Capacity growth stops being a global width knob and becomes a list of measured hypotheses.

## v1 scope

v1 carries interpretability, debugging, and the anchored initialization, with endgame health as a minor goal. From here v1 focuses on a solid foundational structure and refining it for this version and the improvements to come. NPS parity and short-time-control performance are v2 goals. It uses piece-square rows, piece-count one-hots, and a side-to-move constant, each declared as a feature group.

Concepts and owned features:

| concept | v1 feature group | anchor terms |
| --- | --- | --- |
| material | piece-count one-hots per type and side | material values |
| pawns | pawn piece-square rows | pawn PS and endgame PS, doubled, isolated, backward, connected, islands, central, storm, passed bonuses and blockades, pawn threat penalties |
| minors | knight and bishop piece-square rows | minor PS and endgame PS, bishop pair, minor outposts, trapped and hanging penalties for knights and bishops |
| heavies | rook and queen piece-square rows | heavy PS and endgame PS, trapped and hanging penalties for rooks and queens, open and semi-open files, seventh rank, rook behind passed pawn |
| king | king piece-square rows | king PS and king endgame PS, shield, attack weights, attacker counts, escape, exposure, front pawn, open file |
| activity | none in v1 | mobility, safe mobility, overloaded defender |
| tempo | side-to-move constant | tempo bonus and tapered tempo bonus |
| endgame | none in v1 | KPK lookup override |

Every handcrafted term is assigned to exactly one concept. The v1 feature groups are `ps768` (the 768 piece-square rows), `piece_count` (12 piece types times 11 count buckets, count 0 through 10, one-hot), and `side_to_move` (one constant row). The total input row count is declared in the header along with a feature group table, so the loader checks that concept row ranges form a complete disjoint cover. The `activity` and `endgame` blocks have zero width in v1 because they have no owned feature group yet; they still appear in the trace through their anchors. The default v1 total hidden is 512, split across blocks by the manifest. A v2 template adds feature group `activity_motifs` (extractor 4, version 1) over rows 901 to 908: own and enemy semi-open file counts bucketed 0, 1, and 2 or more, plus one flag per side for a rook on a semi-open file. Its `activity` concept owns those eight rows with 64 hidden units, so the v2 default template has 909 input rows and 576 hidden units. `scent init --layout v2` builds that template; the v1 default stays unchanged.

The implemented v1 feature row layout groups piece-square rows by concept rather than by TROXNNUE's piece index order: rows 0 to 127 are own and enemy pawns, 128 to 383 are own and enemy knights and bishops, 384 to 639 are own and enemy rooks and queens, 640 to 767 are own and enemy kings, 768 to 899 are the twelve relative piece-count one-hots times 11 count buckets, and 900 is the side-to-move constant. Rows are indexed from each perspective with ranks mirrored for Black, matching the color-relative convention in TROXNNUE.

v1 work: the `SCENT` file format version 2 with snapshot metadata, the block-diagonal accumulator and eval path in `scent/`, stack mismatch guards with stateless fallback, the breakdown function with the KPK rule, export, trace, audit, and diff tooling, `EvalConceptMask`, runtime SIMD kernels, the `scent anchors` dataset helper with a versioned template-identity header, a shared C++/Python layout schema with a parity fixture, the prototype PyTorch trainer (block masks, bounded residual heads, zero output initialization, zero output biases, anchor `eval_scale_permille`, mirror symmetrization, per-concept quantization drift reporting, template flag gating for anchorless experiments, optional tactical hinge loss through `--tactics`, and gate-aligned checkpoint selection with `--checkpoint-metric`), scaled-width template init for width sweeps, an anchor provider with a 1024-entry internal fallback and a 16384-entry per-search-thread cache keyed on two state signatures and the parameter tag, and `validate.py` concept metrics with phase and endgame slices. Still to build: Trioxide Test SCENT validation and promotion support. Shared eval-file detection lives in `trioxide::eval_file`; datagen now loads SCENT networks as well. A 16-bit lazy accumulator stack with int16 row and output kernels landed in place of batched row accumulation and cut the search-path leaf cost by roughly a quarter.

v1 gates:

- anchor identity exact over mixed positions, KPK positions, castling, en passant, promotions, and the curated suites;
- trace terms sum to the score on every evaluated test position, including KPK overrides and nonzero `eval_scale_permille`;
- invariant suite passes from zero init and after training;
- leaf cost measured first: report ns for the HCE breakdown plus residuals; the residual NPS parity gate and short-time-control performance gate move to v2 while v1 focuses on foundational structure and refinement;
- holdout cp MAE within 1.5 cp of the v4 512 control at equal labels;
- match result against the v4 512 control at matched nodes; the embedded v5 network is a separate benchmark, not a v1 gate;
- tactics gate passes;
- endgame slice metrics reported per concept by phase and not worse than the v4 control;

If a matched match at 1600 games or an SPRT against the v4 control shows a loss with a 95 percent confidence interval excluding zero, add named interaction pairs before starting v2. The loss of expressiveness is the price of exact attribution, and it must be measured and paid for explicitly.

## v2 scope

v2 adds the motif feature bank, teacher-bias controls, active labeling, gated concept growth, an endgame weakness target, quantization-error control, and NPS and short-time-control performance work. v2 owns the anchored NPS parity gate, the short-time-control match gate, and reducing the unique-position anchor breakdown cost; v1 keeps leaf timing reports as baselines.

New feature groups, extracted by the same bitboard logic the handcrafted evaluator already runs: pawn structure flags per pawn, king zone attacker counts and shield files, safe mobility histograms per piece type, outpost and trapped piece flags, hanging and overloaded defender flags, space counts, and central pawn structure. Each group gets an extractor ID and a version in the feature group table, and is assigned to one concept. New candidate concepts such as `threats` or `space` are added only after the residual analyzer ranks a cluster that needs them. The format extension is in place: the loader validates feature groups and concept ranges against shared layout registries, `scent schema` prints both v1 and v2 layouts, and the C++ and Python extractors agree. The first v2 group is `activity_motifs`, which gives the `activity` concept 64 hidden units over eight semi-open file and rook activity rows. Networks with motif features use stateless evaluation for now, so incremental accumulation stays exact until motif rows get incremental updates.

Endgame weakness gets dedicated treatment in v2 because it is where the teacher chain is weakest and where the concept ledger pays off most. Three mechanisms carry it:

- Endgame features and concepts. The feature bank adds passed pawn race features (king distance to the promotion square, control of the promotion path, rook behind the passed pawn, blockade), king proximity and opposition, tempo and zugzwang markers, fortress and draw tendencies, underpromotion, and minor-piece mating patterns. Concept records carry a per-bucket `active_buckets` mask, so an endgame-only concept can have its own hidden width and feature block while active only in endgame buckets. The engine builds an inactive block lazily when its bucket becomes active and skips it otherwise. Bounds stay per output bucket.
- Tablebase truth. Tablebase positions up to seven men supply exact win, draw, and loss labels instead of teacher centipawn labels. They train the endgame buckets directly. The truth profile uses the metrics defined above: ablated tablebase WDL log-loss, conversion rate on won positions, and sign agreement, per concept and phase. Local endgame tablebases are the preferred data source; using the online Lichess API for volume needs a rate-limit and caching decision. The WDL-to-target mapping and any DTZ tie-break are specified before training starts.
- Endgame residual analysis. The residual analyzer reports low-material clusters separately, ranks endgame feature candidates, and gates them with an endgame match suite built from tablebase positions and low-material openings. A concept added for the endgame must cut endgame truth metrics and win its endgame match before it enters the network.

Quantization error is a v2 goal. The v1 prototype shares QA 255, QB 64, and eval scale 400 across concepts, and its only bound on float-to-integer drift is the residual clamp. v2 measures that drift directly. For each concept on a fixed calibration set, compare the float residual with the quantized integer residual and report signed mean drift, maximum absolute error, and boundary saturation rate. The trainer now reports those statistics per concept and per output bucket and refuses export when `--drift-gate` thresholds fail. Still to build: quantization-aware training or export-time error compensation, per-concept or per-bucket quantization scales stored in the concept record, and trace output that prints the quantized residual next to the float reference.

The first NPS step is a reusable `AnchorProvider` cache for handcrafted breakdowns. Search worker threads own one provider each and keep it across searches, keyed on two full state signatures and the anchor parameter tag, with configurable capacity, clear, and hit and miss counters. `IncrementalEvaluator` accepts an external provider, and both engines bind a 16384-entry provider per worker thread. The release `--native` `bench 8` run with `default.scent` measured 4,046,878 NPS. Remaining NPS work is incremental anchor maintenance and cutting the unique-position breakdown cost.

Training and data changes: outcome-calibrated scale stored in the file header, dual-teacher disagreement abstention with an audit queue, truth-set bias profiles with promotion limits, active acquisition in datagen, and quantization-aware training or export compensation. Tactical hinge loss and standalone template training landed in the prototype trainer. The teacher loop gates candidates on the truth profile before the teacher match. In endgames the truth profile uses tablebase results, so a teacher's endgame blind spot cannot pass to the student.

Tooling: `scent audit`, `scent diff`, the `scent residual` error-cluster analyzer, and `scent ledger` concept experiment records are in place, as are `validate.py` concept metrics split by phase and an endgame slice. `scent/ledger.tsv` records the initial v2 motif candidates from the residual analyzer. Remaining v2 tooling is truth-slice metrics and Trioxide Test validation, submission, and promotion support for SCENT files. Concept widths, bound adjustments, and interaction additions each pass the same promotion gate.

v2 acceptance is a data-efficiency curve against v4 at matched labels, a better truth profile than the teacher that labeled the data, better per-concept endgame truth metrics and tablebase conversion than the v4 control, a calibration report, a per-concept quantization drift report within threshold, an anchored NPS gate and short-time-control gate passed, and a ledger of concept experiments where every accepted concept has measured cluster error reduction and match evidence.

## v3 scope

v3 tests whether a named global residual concept closes the scaling gap to a matched-label NNUE while keeping anchors, trace, bounds, and invariants. `make_v3_global_network` keeps the eight anchor concepts at zero hidden width and appends a trailing `global` concept that owns all 901 feature rows with 512 hidden units (`--hidden-percent` scales it up to the 1024 cap), residual bound 4000, and no anchor mask. The global block is an explicit context term: the trace shows the eight anchors, the bounded global residual, and the sum. Incremental evaluation updates piece-square rows and applies count-row deltas through the row owner, so a global block covering board and count rows stays on the accumulator stack; format tests cover the weighted v3 layout through captures and promotions.

The trainer adds cosine decay with a final learning rate, configurable weight decay, random mirror augmentation, optional output bias training, piece-square-only input filtering, and paired symmetric export. Paired export folds each hidden unit and its horizontal mirror copy into two units in a doubled-hidden global concept. Both units share one quantized output weight, so the exported network is mirror symmetric at integer precision and passes the symmetry audit. On 1M handcrafted depth-6 labels, a 512-hidden candidate trained with mirror augmentation, piece-square-only rows, cosine decay, and weight decay 0.5 was folded into a symmetric 1024-hidden network. Its fresh nonmate cp MAE is 68.18 against 70.69 for the matched-label TROXNNUE v4 control, and `scent audit` passes with a zero mirror delta. It scored +50.7 Elo over 400 depth-6 games against that control (95% CI +16.4 to +85.1), and +7.5 Elo over 1200 depth-8 games (95% CI -12.1 to +27.2). The higher-depth win is not yet significant; the candidate is recorded as PENDING in `scent/ledger.tsv`.

King buckets remain outside v3. The embedded v5 network has four king buckets and a much larger teacher set, and it is still far ahead in fixed-depth matches.

## File format

A SCENT file is little-endian and self-contained. `scent/src/format.cpp` is the authoritative layout; this section describes the current format version 2 bytes. The magic is the eight bytes `SCENTNN` followed by a NUL byte. The header is ten `u32` fields in this order: `format_version`, `flags`, `eval_scale_q8`, `output_buckets`, `input_count`, `anchor_schema_version`, `calibration_count`, `feature_group_count`, `concept_count`, and `interaction_count`.

Next come `feature_group_count` records of four `u32` fields: `extractor_id`, `extractor_version`, `row_offset`, `row_count`. The loader checks that group ranges form a complete disjoint cover of `[0, input_count)` and that every extractor is a known ID, version, offset, and row count in the shared v1 or v2 layout registry.

Next come `concept_count` records, each in this exact order: `name[16]`; six `u32` fields `hidden`, `feature_row_offset`, `feature_row_count`, `active_buckets`, `anchor_mask`, and `invariant_mask`; `residual_bound_cp[output_buckets]` as `i32`; `output_bias[output_buckets]` as `i32`; `feature_bias[hidden]` as `i16`; `feature_weights[feature_row_count][hidden]` as `i16` row-major; and `output_weights[output_buckets][2][hidden]` as `i16`. The anchor parameter snapshot follows inline using the `write_parameters` field order in `scent/src/format.cpp`. Format version 2 writes two `u32` metadata fields after the snapshot, `eval_scale_permille_offset` relative to the snapshot start and `anchor_snapshot_size`, then a `u32` FNV-1a checksum over every byte before it. The loader verifies the snapshot size, that the scale offset points inside the snapshot, and that the stored scale matches the parameter snapshot. v1 wrote no interaction or calibration records, requires `interaction_count` and `calibration_count` to be zero, and rejects trailing bytes.

The v1 concept feature ranges are `[0,128)`, `[128,384)`, `[384,640)`, `[640,768)`, `[768,900)`, and `[900,901)`, and a zero-width block has range `[0,0)`. The v2 layout adds `[901,909)` for the activity concept. `validate()` rejects any other range so row extraction and material recompute cannot silently disagree with the manifest.

Residual arithmetic reuses the v4 dual-perspective integer path per block: SCReLU activations at 0 through 255, `int16` output weights at scale 64, biases pre-scaled like TROXNNUE, dot product truncated toward zero, converted to centipawns with `eval_scale_q8`, then clamped to `[-R_c, +R_c]` for the selected bucket. Clamping happens in pre-scale centipawns, and the anchor snapshot's `eval_scale_permille` applies once to the final sum. The integer path is authoritative; validation tooling must reproduce it bit for bit, and trace output prints pre-scale terms plus the final scaled score.

The prototype writes `interaction_count = 0` and `calibration_count = 0`; interaction records and calibration maps stay reserved until their fixed layouts are specified.

The anchor snapshot stores the assigned parameter subset, the term assignment mask, `eval_scale_permille`, and `enable_kpk_bitbase`, with its own schema version. Each concept's `anchor_mask` is zero for an anchorless concept or a single bit selecting one of the eight `evaluation::Concept` slots. `validate()` requires those slots to be unique and, when anchors are enabled, to cover all eight anchors.

Loader validation also checks: nonnegative per-bucket bounds (positive when the concept has nonzero hidden width), nonzero `active_buckets`, nonzero feature row counts for nonzero hidden concepts, hidden widths within the cap (zero allowed only for anchor-only concepts), total hidden within the cap, `input_count` within the cap, `eval_scale_q8` between 1 and 1,000,000, concept feature ranges against a known layout, `invariant_mask` bits within the concept count, anchor snapshot schema and size, and KPK override consistency with the anchor snapshot. The loader checks remaining bytes before resizing weight arrays and rejects oversized counts.

The C++ layout and quantization constants live in `scent/include/scent/schema.hpp`; Python tools load the mirrored `scent/scent_schema.py`, `scent schema` prints the C++ schema as JSON, and `scent/tests/schema_parity.py` checks that both agree in the test workflow.

`scent anchors` prepends a comment header `# SCENT_ANCHORS 1 template=<fnv1a> flags=<flags> anchor_schema=<version>` before the anchored lines. The template hash is the FNV-1a hash of the SCENT file bytes. When re-anchoring, an existing `# SCENT_ANCHORS` line is replaced rather than copied. The trainer rejects a dataset whose template hash, flags, or anchor schema differs from its template; `validate.py` rejects a header that differs from its network. Headerless legacy datasets are still accepted.

## Implementation order

1. Breakdown function with the KPK rule, anchor assignment test (sum equals `evaluate` on mixed, KPK, castling, en passant, promotion positions), and concept table constants in libtrioxide.
2. Leaf cost prototype: measure HCE breakdown plus a zero-residual block against the current NNUE leaf speed, and record the numbers that set the NPS gate.
3. SCENT format read and write, inspect, and anchor-only eval that reproduces the handcrafted score. Trace output works before any weights exist.
4. Block-diagonal accumulator path with runtime-dispatched scalar, SSE4.1, AVX2, and NEON kernels for dual output and row updates. The int8 output-weight fast paths are capped at hidden widths that keep 32-bit lane sums safe; larger blocks use the int64 path.
5. Trainer support for block masks, bounded residual heads, zero output initialization, concept metrics, and invariant regularizers. The prototype in `scent/scent_train.py` covers the first three, fixes per-concept output biases at zero, reports per-concept quantization drift, and supplies concept validation metrics through `validate.py`; v1 invariants are enforced structurally by clamps, anchors, and symmetrization. `scent anchors` supplies the anchor column.
6. `EvalFile` magic detection, `EvalConceptMask`, `eval trace`, and `scent` CLI tooling, followed by Trioxide Test validation, submission, and promotion changes.
7. v1 gates, then the interaction decision.
8. v2 motif feature extraction, residual analyzer, endgame tablebase pipeline, and the teacher-bias and calibration tools. The feature group registry, activity motif extractor, and `activity` block are in place; the remaining motif groups, truth slices, and endgame pipeline are next.

## Risks

Block separation limits expressiveness. A sum of per-concept heads with material buckets and a few pair terms is smaller than a dense 512-unit layer. The v1 gate measures the gap, and interaction terms are the designed escape hatch. If interactions have to carry much of the score, attribution stays exact but the ledger gets longer.

Anchors keep Arsenic tied to handcrafted parameters and put the handcrafted evaluation on the leaf hot path. The exact handcrafted baseline is also what makes zero-residual init and bounded teacher influence work. A standalone mode with anchors off is possible once the blocks have learned enough, and incremental anchor updates or caching are the obvious speed work. Either should be evaluated as a separate candidate rather than assumed.

King buckets are not part of v1. The embedded v5 network uses four king buckets, and matching it is a later benchmark or v2 format extension.

Interpretability has a speed and effort cost. Trace, masks, invariants, and concept metrics add code and tests that dense NNUE does not need. The design keeps trace and masks off the hot path by default, and the measured demo cost of anchors bounds the rest.
