# TACT evaluator specification

## Status

TACT v1 is a scalar reference evaluator library, CLI, and binary format. This document describes the v1 format and the reference evaluator that the `tact` CLI and tests implement. A reference PyTorch exporter and training harness live under `tact/experiments/`; SIMD kernels, engine integration, additional feature extractors, truth heads, and regime experts are planned and are not part of the v1 file format yet. The scalar reference is not a leaf benchmark and does not claim dense NNUE node rate.

`tact/trace_schema.py` mirrors the C++ schema constants. `tact/tests/schema_parity.py` checks the JSON printed by `tact schema` against that module, and the C++ tests cover the codec, validation, evaluation, trace, incremental update, calibration, and CLI paths.

## Design

TACT is a dense shared-trunk evaluator with named additive readout heads and versioned feature groups. The trunk is a dual-perspective sparse integer accumulator with SCReLU activation and material output buckets. Feature groups own row ranges, not hidden units. Concrete concepts are linear readout heads over the shared hidden activation. The score is the sum of head terms.

The runtime folds all head output weights and biases into one output head. Integer addition distributes over multiplication, so the folded output raw sum equals the sum of the per-head raw values exactly. Trace mode reads the individual heads from the same file and reports each raw term plus the sum. The evaluator does not need an anchor snapshot, a residual clamp, or a handcrafted breakdown on the leaf path.

HCE concept terms are a training signal. Concept pretraining fits the head terms to a handcrafted breakdown, and a score fine-tune adapts the trunk to search labels. The file stores only trained weights, head names, feature group metadata, and an optional calibration table.

## Conventions

- All integers are little-endian.
- Centipawn scores are from the side-to-move perspective. To get a white-relative score, multiply by `1` when white is to move and by `-1` when black is to move.
- A white perspective treats white pieces as own and keeps square indices. A black perspective treats black pieces as own and flips the rank with `square ^ 56`.
- Square numbering is rank-major with A1 = 0 and H8 = 63.
- `perspective 0` in output weights is the side-to-move accumulator. `perspective 1` is the opponent accumulator.

## Quantization and integer evaluation

Constants:

| name | value |
| --- | --- |
| `kQuantActivation` | 255 |
| `kQuantOutput` | 64 |
| `kScoreDenominator` | 255 * 255 * 64 * 256 = 1,065,369,600 |
| default `eval_scale_q8` | 400 * 256 = 102,400 |
| maximum score | 28,000 cp absolute |

Given a position and a validated network:

1. Extract the active feature rows for the white perspective and the black perspective.
2. For each perspective, build an accumulator `acc_i = feature_bias[i] + sum(row weight[i] over active rows of that perspective)`. The reference uses 32-bit accumulators. A bounded int16 stack is allowed when the implementation proves the sum fits.
3. Activate each hidden unit: `a_i = clamp(acc_i, 0, 255)^2`. Activation values are in `[0, 65025]`.
4. Select the side-to-move accumulator as `stm` and the other as `ntm`.
5. Choose the output bucket from the total piece count.
6. For each head `h` in `0 .. head_count - 1`:

   `raw_h = output_bias[h, bucket] + sum_i(a_stm[i] * W[h, bucket, 0, i]) + sum_i(a_ntm[i] * W[h, bucket, 1, i])`

   All products and sums are exact integers. `output_bias` is stored in raw units.
7. `raw_total = sum_h raw_h`.
8. `score = clamp(trunc_toward_zero(raw_total * eval_scale_q8 / kScoreDenominator), -28000, 28000)`.

The default scale gives `score = raw_total / 10404` before clamping. `output_bias` is stored in raw units: a 1 cp contribution at the default scale is 10,404 raw units.

The reference computes step 8 without overflow as `q * scale + (r * scale) / kScoreDenominator`, where `q = raw_total / kScoreDenominator` and `r = raw_total % kScoreDenominator` with truncation toward zero. This is identical to the single division above.

### Quantization contract

This section defines the conversion from the float trainer convention to stored integers. Float convention: `acc_float = bias_float + sum(active row weights_float)`, `activation_float = clamp(acc_float, 0, 1)^2`, and `score_float = (eval_scale_q8 / 256) * sum_head(dot(activation_float, output_float[perspective]) + output_bias_float)`. Rounding is to nearest integer with ties away from zero. Each result saturates to the storage type instead of wrapping.

| stored field | conversion | storage |
| --- | --- | --- |
| `feature_weights` | `round(weight_float * 255)` | int16 |
| `feature_bias` | `round(bias_float * 255)` | int16 |
| `output_weights` | `round(output_float * 64)` | int16 |
| `output_bias` | `round(output_bias_float * 255 * 255 * 64)` | int32 |

These scales follow from `kQuantActivation = 255` and `kQuantOutput = 64`: `255 * acc_float` reproduces the integer accumulator, the square reproduces the activation scale, and the stated scale factors reproduce `raw_total` and `score`. The reference exporter in `tact/experiments/tact_export.py` implements this mapping and measures raw-weight and snapped-grid drift; a fixed drift threshold is not decided yet.

### Folding and trace exactness

For a bucket `b`, the folded output weight is `sum_h W[h, b, p, i]` in a wider integer type and the folded output bias is `sum_h output_bias[h, b]`. Evaluating the folded head gives `raw_total` directly. The per-head values `raw_h` sum to the same `raw_total` because integer multiplication distributes over integer addition. The trace reports every `raw_h`, `raw_total`, and `score`, and the tests verify that the per-head values sum to the total, that an isolated single-head network reproduces each head term, and that the folded evaluation equals the trace score.

## Feature groups

Feature groups are versioned extractors placed by the feature group table. Groups must be contiguous, start at row 0, and cover `input_rows` exactly. The table supplies each group's offset, so group order is free as long as validation rules pass; the default layouts use the order below. Active row ids within one perspective must be unique. Supported extractor versions in v1:

| id | name | version | local rows | notes |
| --- | --- | --- | --- | --- |
| 1 | piece-square | 1 | 768 | 12 color-relative 64-square blocks |
| 2 | piece-count | 1 | 132 | 12 relative piece types times counts 0..10 |
| 3 | side-to-move | 1 | 1 | moving-perspective tempo row |
| 4 | activity-motifs | 1 | 8 | semi-open file and rook semi-open rows |

Every valid layout for v1 contains exactly one piece-square group, one piece-count group, and one side-to-move group, and may contain the activity-motifs group, so the only valid v1 row counts are 901 and 909 even though the header field range is wider. A future extractor gets a new id and version in the group table. An old loader that does not know the id must reject the network with an unsupported extractor error. Adding an extractor also requires updating the C++ extractor dispatch, validation registry, schema JSON, and Python schema constants; it is versioned rather than hot-pluggable.

### Piece-square rows

Each 64-square block is offset by piece type and ownership for the selected perspective:

| block | local rows |
| --- | --- |
| own pawn | 0..63 |
| enemy pawn | 64..127 |
| own knight | 128..191 |
| enemy knight | 192..255 |
| own bishop | 256..319 |
| enemy bishop | 320..383 |
| own rook | 384..447 |
| enemy rook | 448..511 |
| own queen | 512..575 |
| enemy queen | 576..639 |
| own king | 640..703 |
| enemy king | 704..767 |

The row is `block_base + relative_square` for every occupied square. Up to 32 rows are active.

### Piece-count rows

For each of 12 relative types (own pawn, own knight, own bishop, own rook, own queen, own king, then the six enemy types), the extractor emits one row `local = relative_type * 11 + min(count, 10)`. All 12 rows are active, including count zero. The base group places this group at row offset 768, so local rows 0..131 occupy rows 768..899.

### Side-to-move rows

One row at the group offset is active only in the perspective whose color is to move. When white is to move, the white perspective includes the row and the black perspective does not; when black is to move, the reverse holds. The default offset is 900. This gives the stride a real tempo meaning instead of duplicating the feature bias.

### Activity motif rows

For the own side and then the enemy side, count files with no pawn of that color. This includes fully open files; open and semi-open files are not distinguished. Let `bucket = min(semi_open_files, 2)`. Emit `local = side * 3 + bucket`. If that color has a rook on a semi-open file, emit `local = 6 + side`. The default offset is 901, so the group occupies rows 901..908. At most four rows are active from this group.

The maximum active row count for one perspective across the v1 groups is 32 piece rows + 12 count rows + 1 side-to-move row + 4 activity rows = 49, below the fixed `kMaxActiveRows = 64`. A future extractor that can exceed the cap must be added with a new format version or an explicit budget change.

### Default layouts

- v1 layout: piece-square at 0..767, piece-count at 768..899, side-to-move at 900. `input_rows = 901`.
- v2 prototype layout: v1 plus activity-motifs at 901..908. `input_rows = 909`.

`make_default_network(hidden, with_activity, head_count)` creates a zero-weight network with one of these two layouts.

## Output buckets

The bucket depends only on the total piece count `pieces = popcount(occupancy)`.

| `output_buckets` | divisor |
| --- | --- |
| 1 | bucket is always 0 |
| 2 | 16 |
| 3 | 11 |
| 4 | 8 |
| 5 | 7 |
| 6 | 6 |
| 7 | 5 |
| 8 | 4 |
| other | `ceil(32 / output_buckets)` |

`bucket = clamp((pieces - 2) / divisor, 0, output_buckets - 1)` with integer division. The v1 limits allow 1..8 output buckets. The default is 8. The header `bucket_rule` field names this rule: rule 1 is the piece-count divisor table above. A future bucket rule must use a new rule id so old files keep their meaning.

## Head metadata

Each head has a 16-byte NUL-padded name, a 32-bit flags field, and a 32-bit reserved field. In v1 the flags and reserved fields must be zero. Names must be nonempty printable ASCII, NUL-terminated, zero-padded after the terminator, and unique. Head order in the table matches head order in output weights and bias. The score is the sum over all heads; there is no separate output head in the file.

## Calibration table

The calibration table is optional and is present when `calibration_count` is nonzero. It holds at least two and at most 1024 points. Each point is `(score_cp int32, win_permille uint16, reserved uint16)`. Validation requires strictly increasing `score_cp`, nondecreasing `win_permille` in `[0, 1000]`, and zero reserved fields. A zero count means no calibration table.

Given `score`:

- If `score <= first.score_cp`, return `first.win_permille`.
- If `score >= last.score_cp`, return `last.win_permille`.
- Otherwise find the adjacent pair with `left.score_cp <= score <= right.score_cp` and return
  `left.win_permille + round((score - left.score_cp) * (right.win_permille - left.win_permille) / (right.score_cp - left.score_cp))`
  with nearest rounding, half up.

The table maps centipawn scores to win probability in permille. It is fitted on held-out game outcomes and is not part of the raw score calculation. A zero calibration count means no table.

## Binary file format v1

All fields are little-endian. The file consists of a fixed 64-byte header, variable metadata tables, weight arrays, and a 4-byte checksum footer. The total file length must equal the computed size.

### Header (64 bytes)

| offset | size | field | value |
| --- | --- | --- | --- |
| 0 | 8 | magic | `"TACTNET\0"` (`54 41 43 54 4E 45 54 00`) |
| 8 | 4 | format_version | 1 |
| 12 | 4 | flags | must be 0 in v1 |
| 16 | 4 | eval_scale_q8 | 1..1,000,000, default 102,400 |
| 20 | 4 | output_buckets | 1..8 |
| 24 | 4 | hidden | 1..1024 |
| 28 | 4 | input_rows | 1..4096 |
| 32 | 4 | feature_group_count | 1..64 |
| 36 | 4 | head_count | 1..32 |
| 40 | 4 | calibration_count | 0, or 2..1024 |
| 44 | 4 | bucket_rule | 1 for the piece-count rule |
| 48 | 16 | reserved | four zero u32 values |
| 64 | ... | payload | tables and weights |

### Feature group table

`feature_group_count` entries of 16 bytes:

| offset | size | field |
| --- | --- | --- |
| 0 | 4 | extractor_id |
| 4 | 4 | extractor_version |
| 8 | 4 | row_offset |
| 12 | 4 | row_count |

Validation requires a nonzero row_count equal to the extractor's fixed row count, a supported extractor id and version, contiguous offsets starting at 0, final coverage equal to `input_rows`, exactly one piece-square group, one piece-count group, and one side-to-move group, and at most one activity-motifs group.

### Head table

`head_count` entries of 24 bytes:

| offset | size | field |
| --- | --- | --- |
| 0 | 16 | name, ASCII NUL-padded |
| 16 | 4 | flags, must be 0 in v1 |
| 20 | 4 | reserved, must be 0 |

### Calibration table

`calibration_count` entries of 8 bytes:

| offset | size | field |
| --- | --- | --- |
| 0 | 4 | score_cp, signed int32 |
| 4 | 2 | win_permille, uint16 |
| 6 | 2 | reserved, must be 0 |

### Weight arrays

Arrays follow in this order with no padding:

| array | element | count | order |
| --- | --- | --- | --- |
| feature_weights | int16 | `input_rows * hidden` | row-major `[row * hidden + unit]` |
| feature_bias | int16 | `hidden` | unit |
| output_weights | int16 | `head_count * output_buckets * 2 * hidden` | `[head][bucket][perspective][unit]` |
| output_bias | int32 | `head_count * output_buckets` | `[head][bucket]`, raw units |

### Checksum footer

The final 4 bytes are the FNV-1a 32-bit checksum of every preceding byte. Offset basis is `2166136261`, prime is `16777619`. The loader verifies the checksum before returning a network.

The expected file size is:

`64 + 16 * feature_group_count + 24 * head_count + 8 * calibration_count + 2 * input_rows * hidden + 2 * hidden + 2 * head_count * output_buckets * 2 * hidden + 4 * head_count * output_buckets + 4`

### Errors and validation

`serialize` returns an empty vector if `validate` fails. `save` returns false on validation or write failure. `deserialize` rejects bad magic, unsupported format version, nonzero header flags or reserved fields, unsupported bucket rules, out-of-range counts or dimensions, non-contiguous or uncovered feature groups, unsupported extractors, invalid/extractor-mismatched rows or group sets, invalid or duplicate head names, calibration invariants, wrong vector sizes, size mismatches including truncation or trailing bytes, files above `kMaxFileBytes`, and checksum mismatches. `load` checks the file size before reading and returns nullopt with an error string on any of these failures.

### Extension policy

The v1 header reserves bytes 48..63 and requires `flags` to be zero. Adding a head, output bucket, or calibration point within the v1 limits needs no format version bump. Adding a feature group means adding a new extractor id or version in the group table, updating the v1 validation registry, and raising the input-row and active-row budgets if needed; readers that do not support the new extractor reject the file cleanly. Optional semantics that are not in v1, including head flags, truth or WDL heads, regime experts, and soft gates, require a format version bump. TACT v1 cannot encode king-bucket input conditioning or the embedded v5 NNUE layout; that requires a later format version and new extractors.

## Evaluator API

`tact/format.hpp` owns the `Network` struct, validation, serialization, and file IO. `tact/features.hpp` exposes `ActiveRows` and `extract_active_rows` for one perspective. `tact/eval.hpp` owns `IncrementalEvaluator`, `evaluate`, `evaluate_trace`, `format_trace`, and `calibrate`.

`IncrementalEvaluator` binds a network, caches folded output weights and biases, and maintains a stack of position frames with per-perspective active rows and accumulators.

- `bind` validates the network, builds the folded head, clears the stack, and records the validation error on failure.
- `valid` reports whether the last bound network passed validation, and `error` holds the last validation or extraction error.
- Evaluator calls compute a content fingerprint and rebind when the network pointer or contents change; a rebind clears the stack, so in-place mutation is detected instead of using stale folded weights.
- `push_root` clears the stack and appends a frame built from scratch.
- `push_child` copies the top frame and applies row additions and removals for the changed position. It does not need a move and handles captures, promotions, castling, and en passant. It is a reference row-diff update with frame copies and board rescans, not a move-delta accumulator for search speed.
- `pop` removes the top frame.
- `evaluate` and `trace` use the top frame when its stored position matches the supplied board, side to move, castling rights, and en passant square, and otherwise fall back to a stateless evaluation. They do not mutate the stack. Halfmove and fullmove clocks are not compared because evaluation does not read them.
- `reset` clears the stack.

The free functions validate the network first and return 0 or an empty trace when invalid. `IncrementalEvaluator::evaluate` and `trace` return 0 or an empty trace when binding failed; callers check `valid` and `error` for diagnostics. A zero from an invalid network is a failure signal, not a draw score.

One evaluator is not thread-safe. Keep one per search thread. The stateless free functions allocate a temporary accumulator and do not use the stack.

`output_bucket` implements the piece-count bucket rule. `format_trace` prints the bucket, each head name and raw value, the raw total, and the score. `calibrate` returns `std::optional<std::int32_t>` in permille.

## CLI

`build/tact/tact` supports:

- `init --out FILE [--hidden N] [--heads N] [--layout v1|v2] [--calibration LIST]`: write a zero network with the default layout, optional head count, and optional `score:permille` calibration points.
- `inspect --net FILE`: print header fields, feature groups, heads, calibration points, and weight counts.
- `trace --net FILE FEN`: print the additive head trace and, when present, the calibrated win probability.
- `eval --net FILE FEN`: print the side-to-move score in centipawns.
- `calibrate --net FILE --score N`: print the calibrated win probability in permille.
- `schema`: print the v1 schema as JSON for Python parity checks.

## Reference trainer notes

The first experiments behind this design used the public AXCP selfplay dataset with depth-6 handcrafted search labels and the 901-row SCENT feature layout. Dense weight decay 0.5, cosine learning-rate decay, batch size 4096, and validation checkpoint selection were strong defaults. HCE concept pretraining followed by score fine-tuning recovered the low-label advantage of runtime anchors without putting anchors on the leaf path. Disjoint feature ownership, runtime anchors, and residual clamps are not part of TACT. Those first SCENT-layout experiments predate the TACT side-to-move change; TACT v1 and v2 layout runs are recorded in `tact/experiments/TACT_RESULTS.md`.

The reference exporter in `tact/experiments/tact_export.py` maps a trained dense trunk and linear concept heads into this format using the quantization contract above and writes head names for the trace. Calibration-table export is not wired into that script yet. The experiment scripts and result summary are kept under `tact/experiments/`; raw data and intermediate numpy files are not committed.

## Planned work

- Reproducible export workflow with a decided quantization-drift threshold; a reference exporter already lives in `tact/experiments/tact_export.py`.
- SIMD row update and dual-output kernels with scalar parity tests and a leaf benchmark.
- Additional feature extractors for pawn structure, king safety, threats, and mobility.
- Optional truth or endgame heads and regime experts as a later format version.
- Engine integration in libtrioxide and UCI options for network file and trace.
- Matched time-control matches against TACT's dense NNUE control before any default changes.
