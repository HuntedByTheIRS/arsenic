# Changelog

All notable changes to Arsenic are recorded here. Entries follow the version at the top of `build.py` and include the commit that made the change.

## 0.6.3

### Fixed

- macOS Apple Silicon support (`a4f9f67`): removed unused constants and functions flagged by Apple clang `--check` builds, moved search state from the stack to the heap so worker threads with the 512 KiB default macOS stack no longer overflow, and updated clang PGO builds to merge `.profraw` profiles with `llvm-profdata` while dropping GCC-only profile flags. Verified debug check and test builds, ASan/UBSan tests, release `--native` builds, and release `--native --pgo` builds on macOS 27.2 arm64.

### Added

- TACT initial experiment harness (`2311c09`): `tact/experiments/prep_tact.py` builds TACT v1/v2 feature arrays aligned with the legacy deterministic subsets; `tact_exp.py` trains dense and multi-head networks with optional straight-through quantization-aware training (QAT); `tact_export.py` writes TACTNET v1 files using the SPEC quantization contract; `eval_tactnet.py`, `check_tactnet.py`, and `quant_scale.py` evaluate exported files, verify exact C++/Python parity on sample positions, and test export weight rescaling. Initial results are recorded in `tact/experiments/TACT_RESULTS.md` with 17 selected run JSONs in `tact/experiments/tact_runs/`: QAT cut deployed integer validation MAE by about 2.7 cp at 100k and 250k labels versus naive export, TACT v1 was about 0.6 cp better than v2 at 100k and 0.3 cp better at 250k, and eight concept heads with from-start auxiliary loss cost about 5.4 cp against the three-seed single-head mean at 100k. Exported v1, v2, and eight-head networks loaded in `tact` and matched the independent Python integer simulation exactly.

## 0.6.2

### Fixed

- TACT v1 hardening (`9e0c984`): replaced pointer-identity caching with a content fingerprint that rebinds on network mutation and clears the stack; `calibrate` now validates the network and returns nullopt for invalid tables; `deserialize` validates header fields and metadata before allocating weight arrays; `kMaxFileBytes` now matches the actual maximum v1 layout size (2,923,332 bytes); score clamp lowered to 28,000 cp so evaluation cannot collide with the UCI mate threshold at 29,000; `init --heads` writes multi-head networks; extraction failures report an error instead of only returning zero. Added FNV-1a known-vector checks, an independent golden-byte test for v1 and v2 layouts, a `load` oversize test, active-row overflow and reordered-layout evaluation tests, mutation-rebind tests, calibration validation and rounding tests, a tracked calibration script, and corrected the experiment result caveats and calibration numbers.

## 0.6.1

### Fixed

- TACT v1 review fixes (`74f278a`): fixed the seven-bucket divisor so bucket 6 is reachable, made the side-to-move row active only in the moving perspective instead of duplicating the feature bias, added a header bucket rule field, removed the redundant calibration flag, added a file size cap before loading, and expanded format and evaluation validation. Added the float-to-integer quantization contract, exact row-diff and feature extractor coverage, parser rejection tests for header, group, head, and calibration mutations, maximum-dimension round trips, capture, promotion, castling, and en-passant incremental cases, invalid-network error reporting, CLI tests, and tracked experiment scripts with run JSON evidence under `tact/experiments/`.

## 0.6.0

### Added

- TACT evaluator prototype (`9898118`): a new top-level `tact/` component with a dense shared-trunk dual-perspective evaluator, four v1 feature extractors (piece-square, piece-count, side-to-move, activity motifs), linear readout heads folded into one runtime head, exact additive head trace, an incremental accumulator stack, and an optional monotone calibration table. The `TACTNET` v1 binary format has a 64-byte header, structural validation with checksum, contiguous feature group tables, named heads, and no anchors, residual clamps, or handcrafted snapshot on the eval path. The `tact` CLI implements `init`, `inspect`, `trace`, `eval`, `calibrate`, and `schema`; `python3 build.py tact` builds it, and `python3 build.py test` runs codec, evaluation, incremental, trace, calibration, and C++/Python schema parity tests. Engine integration, trainer export, and SIMD kernels remain planned. Documentation and release version landed in `04f983d`, and contributor docs in `2444cb4`.

## 0.5.13

### Added

- SCENT v3 global concept layout (`7b8d578`): `scent init --layout v3` adds a trailing `global` concept that owns all 901 piece-square and count rows with 512 hidden units (up to 1024 with `--hidden-percent`) and a 4000 cp residual bound, while the eight anchor concepts keep zero hidden width. The incremental evaluator now updates count rows by owner delta instead of rebuilding the material block, so a global block mixing board and count rows stays on the accumulator stack. Format tests cover the weighted v3 layout through captures and promotions, and the schema test checks the nine-concept layout.
- SCENT trainer scaling controls and paired symmetric export (`ce492e0`): cosine learning-rate decay with `--final-lr`, `--weight-decay`, `--mirror-augment`, `--train-output-bias`, `--piece-square-only`, `--no-symmetrize`, and `--paired-template`/`--paired-out`. Paired export copies each hidden unit with mirror-flipped feature rows into a doubled-hidden global concept and shares one quantized output weight per pair, so the folded network is mirror symmetric at integer precision.

### Measured

- On 1M handcrafted depth-6 labels, the v3 512-hidden global candidate reached 75.02 nonmate cp MAE against 70.69 for the equal-label v4 NNUE control and lost 100 depth-6 games by -81.4 Elo. Mirror augmentation, weight decay 0.5, and paired symmetric export into 1024 hidden units reached 68.18 cp MAE with `scent audit` passing at zero mirror delta. That folded candidate scored +50.7 Elo over 400 depth-6 games (95% CI +16.4 to +85.1) and +7.5 Elo over 1200 depth-8 games (95% CI -12.1 to +27.2) against the v4 control. The depth-8 result is not significant, so the ledger rows record the earlier run as FAIL and the folded candidate as PENDING. A 64-epoch candidate that kept count and tempo rows lowered cp MAE to 67.89 but did not improve fixed-depth match results. At 2+0.02 the folded 1024-hidden candidate lost 100 games by -200.2 Elo (95% CI -279.3 to -121.2), so the NPS and short-time-control goal remains open.

## 0.5.12

### Measured

- SCENT beats the equal-label TROXNNUE v4 control at low data. On 108k handcrafted self-play labels, SCENT W25 with 4x residual bounds (`scent_w25_b4_small.scent`) scored nonmate cp MAE 106.38 against 124.16 for `v4_control_108k.nnue`, passed 23 of 28 tactics against 22 of 28, won 200 depth-6 games by +161.9 Elo (95% CI +108.7 to +215.2), and won 100 games at 2+0.02 by +88.7 Elo (95% CI +18.9 to +158.6). On 250k handcrafted labels the same recipe reached 79.09 cp MAE against 89.41 and +74.1 Elo over 400 depth-6 games (95% CI +39.3 to +108.8), while the 100-game 2+0.02 result was -31.4 Elo (95% CI -99.3 to +36.6). At 500k labels the equal-label v4 control overtook SCENT: -143.1 Elo at depth 6 and -209.9 Elo at 2+0.02, with cp MAE 75.74 against 78.95. The official v5 network trained on 32M teacher labels remains far ahead: on 500k v5-selfplay labels SCENT scored 229.83 cp MAE against 145.14 for v5 and lost 100 depth-6 games by -354.5 Elo. All four results are recorded in `scent/ledger.tsv`; engine defaults are unchanged.

## 0.5.11

### Added

- The SCENT anchor provider (`70c88df`) moves handcrafted anchor breakdown caching into a reusable `AnchorProvider` keyed on two full state signatures and the anchor parameter tag. The provider supports configurable power-of-two capacity, clear, stats, and parameter invalidation; `IncrementalEvaluator` accepts an external provider, and Arsenic and Ratsbane keep a 16384-entry provider per search worker thread across searches. `scent/tests/anchor_provider_test.cpp` covers misses, hits, clear, parameter-tag invalidation, and evaluator integration. A release `--native` `bench 8` run with `default.scent` measured 4,046,878 NPS.

## 0.5.10

### Added

- SCENT v2 format extension (`7a2ce71`): the feature group table validates against shared v1 and v2 layout registries, and extractor 4 version 1 adds eight `activity_motifs` rows over semi-open file counts and rook activity flags. `scent init --layout v2` builds a 909-row, 576-hidden template whose `activity` concept owns those rows with 64 hidden units, while the v1 default stays at 901 rows and 512 hidden. The C++ evaluator and Python trainer and validator extract the same rows, `scent schema` prints both layouts and `schema_parity.py` checks both, and motif networks fall back to stateless evaluation so accumulator updates stay exact. Format tests cover the v2 layout, round trip, handcrafted parity, and active motif scoring; a one-epoch trainer smoke run and `validate.py` run on the v2 template both completed.

## 0.5.9

### Added

- The SCENT residual analyzer starts v2 tooling (`7e3ece8`): `scent residual --net FILE --data FILE` clusters signed evaluation error by phase, piece count, castling, doubled, isolated, and passed pawn flags, open files, material balance, and king zone attackers. Clusters are ranked by potential MAE reduction and mapped to candidate v2 feature groups, with `--min-count` and `--top` controls and a `residual_test` in the test workflow.
- The SCENT concept experiment ledger (`d52259b`) adds `scent ledger --file FILE` with `--add` fields for date, concept, feature group, parent, cp error, tactics, Elo, verdict, and notes, plus list mode with header validation. `scent/tests/ledger_test.cpp` covers append, read, and rejection of invalid records. The checked-in `scent/ledger.tsv` records the first v2 motif candidates from the residual analyzer run on `val_fresh`: material and phase motifs, pawn structure motifs, king safety motifs, and activity motifs, each marked PROPOSED with the measured cluster counts, signed error, mean absolute error, and potential MAE reduction.
- The SCENT trainer adds v2 quantization drift controls (`52294fa`): per-concept drift now includes per-output-bucket breakdowns, `--drift-gate` refuses export when mean, maximum, or saturated drift exceeds configurable thresholds, gate results are written to metrics, drift gate checks live in `scent/scent_drift.py`, and `drift_gate_test.py` runs in the test workflow.

### Changed

- SCENT v2 work begins with quantization drift control, the residual analyzer, and the activity motif feature group; the remaining motif feature bank rows, dynamic feature records, anchor provider, and endgame pipeline remain next.

## 0.5.8

### Added

- SCENT file format version 2 writes verified anchor snapshot metadata and rejects truncated or oversized arrays before allocation; the loader checks nonzero feature rows for nonzero hidden concepts and validates `invariant_mask` and `input_count` (`f6ac8cd`). Stack evaluation checks supplied position identity and detects children with more than eight changed squares, falling back to stateless evaluation instead of returning a stale score. The anchor cache allocates lazily, keys on two full-state signatures instead of a single Zobrist key, and documents one evaluator per thread. `scent audit` now reports anchor-dependent invariants as skipped when the kernel overrides and flags are disabled. The layout and quantization constants live in `scent/include/scent/schema.hpp`, `scent schema` prints them as JSON, and `scent/schema_test.cpp` verifies the default network matches.
- SCENT tooling alignment (`31df1bb`): anchor datasets carry a versioned `# SCENT_ANCHORS` header with template hash, flags, and anchor schema that the trainer and validator enforce; the validator reads snapshot metadata instead of a fixed offset and gates KPK residuals and scaling on template flags; the trainer validates tactical pair sides and supports `--checkpoint-metric` with validation hinge logging; the Python tools share `scent/scent_schema.py`, and the test workflow runs `scent/tests/schema_parity.py`.

### Changed

- SCENT v1 scope now focuses on a solid foundational structure and refining it for the current version and future improvements. Anchored NPS parity and short-time-control performance gates move to v2; v1 keeps leaf timing and the 2+0.02 match as baselines.
- Renamed the format, CLI, directory, extensions, magic bytes, TTest manifest fields and routes, helper flags, documentation, and tests to AXCP: `axcp/`, `axcp` binary, `.axcp` shards, `.axcpm` models, `AXCP`/`AXCM`/`AXCPEND` magic, `axcp_*` manifest fields, and `/selfplay/axcp/` routes. Schema 4 and schemas 1 to 3 keep their layouts; old pre-AXCP files and paths are no longer read (`b4b9bdb`).

## 0.5.7

### Added

- The SCENT prototype starts with `trioxide::evaluation::evaluate_breakdown`, which attributes every handcrafted term to one of eight concept buckets, reports the exact KPK override, and sums to the pre-scale handcrafted score; tests cover mixed, castling, en passant, promotion, and KPK positions (`9cce62d`). `scent/` adds the v1 SCENT file format with feature-group table, serialized anchor snapshot, FNV-1a checksum, and strict validation; block-diagonal integer residual evaluation with per-bucket bounds and active-bucket masks; exact ledger traces and concept masking; the `scent init`, `scent inspect`, and `scent trace` commands; `scent` build targets; and library tests (`021f18f`). The block incremental accumulator stack adds `push_root`, `push_child`, and `pop`, rebuilds material count features only when counts change, and matches stateless evaluation through captures, castling, and promotion (`d94a879`). Both engines now load SCENT files through `EvalFile` by magic bytes, expose `EvalConceptMask` and the `eval trace` command, and keep one SCENT accumulator stack per search thread; Arsenic keeps TROXNNUE loading and embedded default, while Ratsbane gains the same SCENT path (`2637fd7`). SCENT gains runtime SIMD kernels in `scent/src/kernels.cpp` for dual output and row add/subtract with scalar, SSE4.1, AVX2, and NEON dispatch, an int8 output-weight fast path using the Lizard multiply form, and parity tests for every ISA including NEON under qemu (`4b00bc9`). `scent anchors` appends white-relative per-concept anchor values and the KPK override flag to a FEN dataset (`c03a6dc`), and `scent/scent_train.py` is a prototype PyTorch trainer that keeps the template anchors and block bounds, trains the bounded residual blocks, exports a quantized SCENT network, and reports per-concept float-to-quantized drift (`447341f`).
- AXCP (Arithmetic eXtended Continuation Pack) adds the schema 4 single-stream arithmetic codec where each frame starts with an anchor position and later records encode legal-move links of one to four canonical plies, predicted score residuals, chained results, and adaptive mode models. It beats Stockfish binpack on the same data at 1.06M sequential positions (1.494 against 2.386 bytes per position), quiet-filtered and deduplicated positions (2.31 against 11.46), shuffled positions (11.32 against 34.00), and a half-sequential half-shuffled mix (6.40 against 18.09), and holds 1.494 bytes per position with 30 to 38 MB peak RSS on a 5.32M position stream. `axcp/models/default-v4.axcpm` is 96,598 bytes, schema 4 becomes the default for new datasets and datagen output, and frame decoding stays independent (`a0a7f9b`).
- `arsenic-bullet` decodes schema 4 AXCP datasets directly through its native loader, including castling, en passant, promotions, and legal-move links. Its output matches `axcp bullet` on sequential, filtered, shuffled, and legacy datasets, and schema 1 to 3 decoding is unchanged (`9423e9d`).
- `tools/tactics.py` is a loss-derived NNUE regression gate. It adds the three Rudim head-to-head loss positions and six Stockfish-vs-Arsenic evaluation-disagreement positions with allowed and forbidden move sets, supports `--option NAME=VALUE` and `--eval-file PATH`, prints a `Gate: PASS/FAIL` summary with exit codes 0, 1, and 2, and documents and tests the gate for network promotion (`f42462a`).
- NNUE network promotion requires the tactics gate alongside match evidence. `tools/nnue/teacher_loop.py` runs `tools/tactics.py --eval-file` before the match gate and records the command, log, verdict, and failed positions in `iteration.json`; Trioxide Test's admin promotion form and service require separate match and tactics confirmations and record both in the manifest and audit log (`ec59777`).
- The `axcp` Rust crate wraps the AXCP library with safe high-level dataset and model operations and performance-oriented low-level frame, shard, model, and record operations. The crate compiles the C++ sources from its package, embeds the four default models, and is published on crates.io as `axcp` 0.1.0 (`55de76b`).
- SCENT now mirror-symmetrizes feature rows after each trainer step, so trained networks pass the symmetry audit with a zero mirror delta (`b4d6c00`), builds scaled-width zero-residual templates through `scent init --hidden-percent` (`36f7e0e`), and uses a 16-bit lazy accumulator stack with int16 row, dual-output, and copy-add kernels, an automatic int32 fallback for networks whose worst-case accumulator exceeds int16, and cached kernel pointers (`7c27fe7`, `a37d121`, `b0b1952`). The incremental evaluator memoizes handcrafted anchor breakdowns in a 4096-entry direct-mapped cache keyed by position key and cleared on network bind (`2bfc9a3`). The trainer accepts optional Stockfish top-two tactical pair files through `--tactics` with a weighted hinge loss over child eval margins, and respects template flags so anchorless standalone experiments skip anchors and the KPK mask (`483493c`).
- `trioxide::eval_file::detect` centralizes TROXNNUE and SCENT magic detection in libtrioxide; both engines use it, and datagen now loads SCENT networks for `--eval nnue --net FILE` (`d244280`). `scent audit` runs the material, symmetry, king shield, passed-pawn, tempo, and KPK invariants per concept, and `scent diff` reports per-concept residual and term deltas plus the positions with the largest score change (`d089ac4`). `scent_train.py` reads and applies the anchor snapshot's `eval_scale_permille` (`0d6144e`). `tools/nnue/validate.py` detects SCENT files, reproduces integer inference with anchors from the `scent` CLI, and reports per-concept residual statistics, residual and term ablation deltas, phase slices, and endgame slice cp MAE and loss (`2cfa66a`, `8a0e5b8`).

### Fixed

- SCENT SIMD output kernels: the SSE4.1 int8 fast path overflowed its 32-bit lanes above hidden 256 and AVX2 left under 2 percent margin at hidden 1024. Both fast paths are now capped at safe hidden widths (SSE4.1 256, AVX2 512) and fall back to the int64 path above that; `kernel_test` runs scalar, SSE4.1, AVX2, and NEON in one process and adds saturated plus-127 weight cases up to hidden 1024 (`2a11157`).
- SCENT format validation now pins the v1 concept feature ranges, requires anchor mask slots to be unique and, with anchors enabled, complete, and caps `eval_scale_q8` at 1,000,000. Format tests cover duplicate and missing anchor slots, non-manifest ranges, and oversized scale (`d581bed`).
- Unknown names in `EvalConceptMask` are rejected instead of silently ignored: loading a SCENT file with an invalid mask fails, and changing the option keeps the previous mask and prints the error (`ec96698`).
- The SCENT prototype trainer fixes per-concept output biases at zero so residuals stay attributable, applies active-bucket masks and export clipping in the quantization drift report, requires integer centipawn scores, and reads back the exported file to verify every weight array (`a80b2eb`).

### Changed

- Renamed the format, CLI, directory, extensions, magic bytes, TTest manifest fields and routes, helper flags, documentation, and tests to AXCP: `axcp/`, `axcp` binary, `.axcp` shards, `.axcpm` models, `AXCP`/`AXCM`/`AXCPEND` magic, `axcp_*` manifest fields, and `/selfplay/axcp/` routes. Schema 4 and schemas 1 to 3 keep their layouts; old pre-AXCP files and paths are no longer read (`b4b9bdb`).
- Trioxide Test reuses the model already published in `axcp/manifest.json` when it appends self-play shards, so an existing schema 2 dataset keeps accepting batches while new datasets start on schema 4 (`43e14bd`).
- Rebuilt `tools/arsenic_book.bin` from the curated opening tree at Stockfish depth 18 with a 10 cp margin: 1687 entries in 26992 bytes, top-weight mean loss 1.34 cp and worst offered move 23 cp over the 59-line sample, against 14657 entries and 110 moves at or above 50 cp loss in the old Komodo book. `tools/gen_book.py` adds `--openings-limit`, uses the stronger defaults, and makes `--verify` reject banned trap entries (`e808862`).

### Measured

- SCENT SIMD kernels on a release `--native` build: `scent/src/kernels.cpp` dispatches scalar, SSE4.1, AVX2, and NEON for the dual output layer and row updates, with an int8 output-weight fast path. A 128-hidden dual output call takes 39.8 ns scalar, 19.8 ns SSE4.1, and 24.8 ns AVX2; parity tests pass for scalar, SSE4.1, AVX2, and NEON under qemu-aarch64, and `TRIOXIDE_SIMD_ISA` forces each ISA. Whole-eval timing on the default zero-residual network stayed around 837 ns stateless and 490 to 525 ns with `push_child` because accumulator setup and row updates dominate; Arsenic `bench 6` with SCENT rose from 1.77M to 2.13M NPS (against 4.77M for embedded TROXNNUE and 4.40M for handcrafted). Batched row accumulation and faster setup are the next speed steps before a leaf-cost gate.
- SCENT prototype trainer on 18,817 self-play positions (600 handcrafted depth-4 games, depth-6 labels, 685 mate labels skipped; 16,319 train and 1,813 validation positions): anchor-only validation sigmoid L1 loss 0.035489 with cp MAE 93.61; after 12 epochs the bounded residual blocks reached loss 0.029316 with cp MAE 75.17. Quantized drift over 512 validation positions was largest on pawns (mean +0.64 cp, max 13.25 cp), material (mean +0.67 cp, max 11.27 cp), and heavies (mean -0.95 cp, max 11.15 cp); tempo drift stayed within 0.002 cp after output biases were fixed at zero. The exported network loads in Arsenic, and the trainer read-back check verified every exported array. This is a small pipeline run, not a strength claim.
- SCENT first v1 gate run on the 18,817-position pool (1,813 validation positions): holdout cp MAE was 75.31 after quantization against 100.97 for the v4 512 control and 104.12 for embedded v5, and the endgame slice (311 positions) was 96.08 against 112.74 and 162.12. Warm release `--native` leaf cost over 6 positions was 88.2 ns handcrafted, 75.4 ns breakdown, 716.0 ns SCENT zero-residual, 712.4 ns SCENT trained, 623.4 ns SCENT without anchors, 716.7 ns v5, and 968.7 ns v4 512. The NPS gate failed at 2.04M NPS (`bench 6`) against 4.60M for v4 512, the tactics gate failed at 20 of 28 for the trained network and 21 of 28 for anchor-only, and `scent audit` passed the zero-residual network but failed symmetry on the trained network with a 75 cp maximum mirrored residual delta. Per-concept validation on the holdout showed residual ablation gains of 9.55 cp MAE for material, 3.86 for pawns, 1.82 for minors, and 2.11 for heavies; king residual was -0.31 cp. These are small-sample results and do not pass the full v1 gate set.
- SCENT second v1 gate run on two depth-4 handcrafted pools with depth-6 labels (pool A: 125,329 positions, 108,795 train; pool B: 250,615 positions, 217,692 train) and a fresh 600-game validation pool C (18,740 positions, 18,055 nonmate). Nonmate cp MAE on C: anchor-only 94.00, SCENT A 82.99, SCENT B 81.01, v4 512 control A 102.80, v4 512 control B 88.46. Endgame slice on C: SCENT B 119.00 against v4 B 122.07. `scent audit` passes both trained SCENT networks with zero mirror delta. Width sweep on pool A at 16 epochs: 128 hidden 80.31, 256 80.03, 384 79.56, 512 79.27, 768 79.13, 1024 78.80 cp MAE. Matches: SCENT A beat v4 A 63.2% over 200 depth-4 games (+94.3 Elo, CI +44.6 to +144.1) and 63.5% over 100 depth-6 games (+96.2 Elo, CI +25.9 to +166.4); SCENT B beat v4 B 59.0% over 200 depth-4 games (+63.2 Elo), 55.5% over 100 depth-6 games (+38.4 Elo), and lost 41.8% over 200 2+0.02 games (-57.9 Elo, CI -106.5 to -9.2). Tactics at depth 8: SCENT A and B 22 of 28, v4 controls 22 and 23, 1024-hidden SCENT 24; gate still fails. Leaf timing on release `--native` over six positions: handcrafted 101.6 ns, breakdown 72.2 ns, SCENT zero 677.1, SCENT trained 674.6, SCENT without anchors 622.8, v4 512 control 975.1, v5 724.6; residual leaf parity passes at 0.64 times v4. Sequential 20-ply stack leaf: SCENT full 236.4 ns, no anchors 146.6, stack-only 42.3, v4 102.5, v5 93.2. Arsenic `bench 6` NPS: SCENT anchor-only 2.99M, SCENT B 3.05M, up from 2.04M, against v4 4.77M and v5 4.32M; the older 90 percent NPS bar remains unmet. Quantization drift on SCENT B validation: material mean +0.945 cp, max 9.005 cp, 4.9% saturated; pawns mean +0.031 cp, max 7.363 cp; tempo zero.
- SCENT third gate follow-up with the anchor cache and tactical trainer changes (`2bfc9a3`, `483493c`). The six-position leaf measured 607.1 ns for trained SCENT and 603.7 ns without anchors, so repeated positions pay about 3 ns for anchors; a profile over 18,740 varied positions measured 211 ns per breakdown, and `bench 8` stayed at 2.87M to 2.97M NPS for anchored SCENT B against 4.35M to 4.60M for v4 512, while anchorless SCENT blocks reached 4.56M. A standalone 128-hidden SCENT with anchors disabled reached 89.52 cp MAE on pool C, 4.41M NPS on `bench 8`, 21 of 28 tactics, and failed the endgame audit invariant. Training 128-hidden and 62-hidden anchored templates on pool B reached 80.08 and 79.58 cp MAE on pool C. A tactical hinge run on 2394 Stockfish top-two pairs lowered the hinge from 52 to 20 cp but kept the tactics gate at 22 of 28; a Stockfish static-eval student scored 22 of 28 and got stuck avoiding promotion because the KPK override at 972 outscores its compressed KQK eval near 700; Superfish depth-8 labels scored 20 to 21 of 28. The Stockfish static-eval student also shows bounded teacher bias: on pool C its cp MAE is 170.33 and its material residual averages 22.54 cp with 1.71 percent of positions saturated at the 400 cp bound, while `scent audit` still passes all six invariants.
- A bounded 100-game 30+0.3 LTC check-extension A/B scored 54.5% for the no-check-extension build (+31.4 Elo, 95% CI -17.4 to +81.4, LOS 91.4%), below the clear-win bar, so check extensions stay unchanged and singular extensions remain in place after the prior +79.5 Elo result.
- An outcome-blended deeper-label candidate (2600 HCE self-play games, depth 8 labels, 74,901 curated positions, v4 512 hidden, WDL 0.1) passed 21 of 28 tactics positions and failed 7, including 12...c5, and lost 200 fixed-depth-6 games to the embedded v5 network by -541.1 Elo (95% CI -658.2 to -424.0). No label RMSE was computed or used for the decision; it was rejected on the tactics and match gates and artifacts stay under `build/nnue/rudim-candidate/`.

## 0.5.6

### Added

- TROXNNUE v5 training accepts custom 32-entry king bucket layouts with `--king-bucket-layout` and initial float weights with `--init-weights`. `tools/nnue/make_v5_init.py` builds a v5 initialisation file from a v4 network by symmetrising feature rows across files and copying them into each king bucket, and tests cover the symmetrisation, transpose, and validation paths (`94c94de`).
- Version 5 inference materialises pending 16-bit accumulators lazily at evaluate and inlines mirrored feature row addressing in `apply_feature_changes16`, keeping bench nodes and scores identical while lifting v5 `bench 12` NPS about 4.5 percent (`6ce8c2e`, `152c18b`).

### Measured

- A TROXNNUE v5 512-hidden network with four king buckets and the mirrored layout `0,0,1,1,0,0,1,1,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3,2,2,3,3` fine-tuned from the 42M-position v5 base on 9.3M curated teacher positions labeled by embedded v4 depth-6 search for about 8.5 passes at learning rate 0.0005 beat the embedded v4 network by +132.9 Elo (95% CI +96.4 to +169.4) over 400 depth-8 games, +136.0 Elo (CI +118.7 to +153.8) over 800 games at 10+0.1 STC (68.6%, 426 wins, 246 draws, 128 losses, SPRT accept), and +168.4 Elo (CI +121.9 to +221.3) over 100 games at 60+0.6 LTC (72.5%, 57 wins, 31 draws, 12 losses). Teacher labels carried far more strength per position than HCE labels: a 2M-position teacher set scored +0.0 Elo at depth 8 from a v4 initialisation against -116.2 Elo for a 2M HCE control. The candidate is `build/nnue/exp/v5_4b_ft_t10m_e8/v5_4b_ft_t10m_e8.nnue` with gate reports beside it. Trioxide Test promoted it as submission #6 (SHA-256 `b6fe7da1...`), so it replaces snapshot 811 as the official embedded network; `manifest.json` reports format_version 5, four king buckets, and the mirrored layout.

## 0.5.5

### Changed

- Search reuses a process-lifetime SMP worker pool across searches, with a fresh-thread fallback when a second search runs concurrently. On a 7-run alternating `bench 8` median, 1-to-8 scaling rose from 2.07x to 2.54x (164 ms to 134 ms at 8 threads) and 8-thread NPS rose from 26.1M to 32.1M, with the single-thread node count unchanged at 1,530,650. The single standalone `go depth 12` time-to-depth path is unchanged because it creates workers once, and the fix targets the repeated-search cost paid by benches and game moves (`63f936e`, `1cb3f47`).

### Measured

- The default-off search feature screen found no promotable change within the real-clock budget. `multi_extension` scored +137 Elo at depth 6 but -127.0 Elo (95% CI -222.1 to -47.4) over 40 STC games and was rejected; `tt_lmr` reached +34.9 Elo over 40 STC games with a CI spanning zero; the remaining features and the depth-6 SPSA profile (STC -43.7 Elo) stayed below the promotion gate. Defaults in `search.hpp` and Ratsbane remain unchanged, and the reports are in `build/search-tune/`.

## 0.5.4

### Added

- Trioxide Test validates and publishes TROXNNUE v5 submissions, checking the v5 header, king bucket count and layout, per-bucket weights, eval scale, and checksum, and recording the format version, king bucket count, and layout in submission and promotion metadata. Version 1, 2, and 4 behavior is unchanged, 42 server tests pass, and `ttest/README.md` and `tools/nnue/README.md` describe v5 support (`b67e7d2`, `736dd1c`).

### Measured

- A v5 512-hidden network with 8 mirrored king buckets trained on the 42,422,898-position v990 public dataset for 339M positions lowered held-out nonmate cp MAE from 75.35 to 68.49 against the embedded v4 network, yet scored 181/400 at 10+0.1 STC (-33.1 Elo, 95% CI -67.3 to +1.0) and was not promoted. The candidate and reports stay under `build/nnue/v5/`.

## 0.5.3

### Added

- `tools/nnue/teacher_loop.py` runs network-as-teacher self-play iterations end to end: shallow play with deep labels through datagen, curation, v4 512 training, export, held-out validation, and an STC SPRT gate against the teacher. The bounded pilot generated 188,515 positions at 380 positions per second in 22 minutes and the gate rejected its 178k-position candidate, so the teacher defaults remain. Nineteen fake-runner tests cover the command builders and promotion flow, and `tools/nnue/README.md` documents the recipe and the 100M-position scaling command (`4054d22`).

## 0.5.2

### Added

- `tools/gate.py` wraps `tools/match.py` with a reusable two-stage strength gate: STC `10+0.1` and LTC `60+0.6` presets, paired openings, pentanomial SPRT and Elo confidence intervals, `EvalFile` and option pass-through, JSON reports, and accept/reject/continue exit codes. `tools/ladder.json` names the previous-Arsenic baseline and Stockfish 19 strength-limited rungs, and missing engines are skipped. The tools suite covers presets, statistics, verdicts, and CLI errors (`578395b`, `aa83e3f`).

## 0.5.1

### Added

- `tools/nnue/check_overlap.py`, `tools/nnue/board_key.py`, and `tools/nnue/make_validation_set.py` compare validation rows with BulletFormat `.data` or AXCP datasets by side-to-move normalized NNUE board key, ignoring castling, en passant, and move counters. `tools/nnue/val_deep.json` records the frozen snapshot 811 recipe and the 16,864-position checksum, and `validate.py` adds `--mate-threshold` and `--bullet-labels` and reports `mate_threshold`, `mate_labels`, and `clipped_10000` so clipped mate labels do not skew centipawn error (`a2f3a2b`, `a0add9a`, `a61a287`).
- Trioxide Test self-play submissions also skip lines that share a normalized NNUE board key within a batch and record `board_duplicate_groups`, `board_duplicate_lines`, and `board_conflict_groups` in the database, submit response, and admin pages. AXCP shard entries in manifests and index pages carry `recipe_sha256`, `openings_sha256`, `worker_version`, `contributor`, and `created_at`, older version 2 pages rebuild once to add the fields, and the C++ manifest parser accepts fractional JSON timestamps (`1fdfb07`, `b4b8412`).
- Trioxide Test computes per-batch and aggregate self-play quality metrics for score distribution, result rates, Brier and log loss at eval scale 400, clip rate, piece and material histograms, and board duplicate rates. `manifest.json` includes a compact `quality` object with a `quality_url`, `GET /api/selfplay/quality` and `GET /selfplay/quality.json` return the aggregate with paginated batch summaries (`limit`, `before_id`), and the public and admin self-play pages show the metrics (`ce339c8`).
- Native datagen adds `--label-endgame-depth N` and `--label-endgame-pieces P` to use a deeper label search at or below a piece count, with the adaptive option off by default. The server recipe includes `label_nodes`, `label_endgame_depth`, and `label_endgame_pieces`, worker 1.8 forwards set fields to datagen, and tests cover the depth choice, label output, and argument mapping (`7810d9b`).
- `tools/nnue/recipe.py` and the Bullet trainer accept `--target-positions N` to compute `--batches-per-superbatch` and `--superbatches` from the AXCP manifest position count, with a default `--max-epochs 100` ceiling and rejection of explicit superbatch flags in combination. `bullet_export.py` and the trainer report maximum output weights and near-limit (`>= 120`), at-limit (`+/-127`), and above-limit counts, warn at each saved checkpoint, and tests cover the recipe and saturation checks (`07dc619`).
- `tools/nnue/bullet_data.py --curate` adds board-key deduplication, clipped mate-label filtering, optional horizontal mirror copies, deterministic shuffle, limits, and JSON statistics for 32-byte BulletFormat records. `recipe.py` adds `--profile low-data`, `validate.py` reports nonmate and clipped losses, `make_validation_set.py` adds `--mirror-disjoint`, and `train_big.py` curates decoded AXCP data by default with 512 hidden (`29949bf`, `5f2df64`, `5ebd23c`).
- The Bullet trainer adds `--seed`, `--buckets 2..8`, AdamW hyperparameter flags, `--loss-power`, `--score-clip`, `--init-scale`, and mirror augmentation flags, with the low-data recipe enabled by default. On a fixed 17,772-position validation set cp MAE fell from 91.76 to 80.39 at 500k positions, 81.63 to 72.57 at 4M, and 77.89 to 68.39 at 13.885M; a 200-game depth-6 match at 500k positions gave +72.2 Elo (95% CI +23.2 to +121.3) and at 13.885M gave +33.1 Elo (CI -15.1 to +81.3) (`cd920ec`).

### Changed

- Search and evaluation speed improved without changing bench nodes, scores, or best moves: paired `bench 10` runs on main went from 1159 ms to 976 ms median (4.00M to 4.76M NPS). The search lane added child TT bucket prefetch, a fast move-application path, fixed move buffers, hoisted pruning and LMR settings, and a vectorized legal-move membership check (`0ef99f7`, `fba541c`, `a3f53f6`, `3173660`, `0efbe58`, `2f1d988`). The NNUE lane replaced the board diff and bucket switch with SWAR and constant-divisor forms, added lazy materialization of 16-bit accumulators, and added a fast non-v5 feature update path (`51e7460`, `dc1fe22`, `dfe312e`).

- README strength results now report the promoted snapshot 811 network at depth 7: 95.8% (+541 Elo) against Stockfish 19 depth 2, 86.0% (+315 Elo) against depth 4, and 58.0% (+56 Elo) against depth 6 over 400 games, with the depth-6 match command added (`a34d21f`).
- The snapshot 811 TROXNNUE v4 network (`3e041af5...`, 512 hidden, 803,904 bytes, 32,438,586 training positions) is promoted as official version 4 with validation loss 0.002017 and +81.4 Elo over 200 depth-6 games against the previous network; README, CONTRIBUTING, tools/nnue/README.md, and the TTest NNUE page match the live manifest (`570cf45`).
- NNUE and tool documentation describes the target-position recipe, output weight warnings, board-key overlap checks, mate-label thresholds, self-play provenance, quality endpoints, and the AXCP-only public dataset download. Contributor and Trioxide Test training examples use `--target-positions 330000000` (`58ff2f6`, `e69d9e8`).

### Fixed

- Self-play quality summary merges keep zero score, piece, and material minima and maxima instead of dropping them as unset (`a28b9cf`).

## 0.5.0

### Added

- Trioxide Test now stores and serves self-play positions only as compressed AXCP shards. New batches write one AXCP shard and no text or binary shard copies, the top manifest uses `format_version` 3 without legacy shard lists or combined download URLs, and startup repacks any accepted batch missing an AXCP shard before removing legacy `shards/`, `index/legacy/`, and combined archive files. The dataset helper, `python3 build.py net`, TTest pages, and docs accept and describe AXCP as the only format (`4214934`).
- The AXCP migration clears accepted batches whose legacy text shard is missing or empty instead of keeping legacy files forever, skips zero-byte legacy shards during backfill, and the self-play page links a batch only when it has an AXCP shard (`3cfe7ef`, `a6b488f`).
- Trioxide Test no longer rebuilds the combined self-play text and binary gzip archives on every accepted batch or startup. The combined download routes stream the immutable shard files in order, and non-incremental text and BulletFormat downloads fetch the shard list directly, removing about 1.16 GB of rewrites per publish on the 811-shard dataset (`c249307`).
- Trioxide Test self-play manifests split their shard lists into immutable 128-shard pages. The top `manifest.json` and `axcp/manifest.json` stay a few kilobytes while the open page changes per batch, legacy entries drop derived URLs and provenance, contributor details move to `contributors.json`, and AXCP manifest version 2 pages are verified by the downloader and read by the C++ `axcp` library. Existing version 1 AXCP manifests migrate on service startup and incremental download states stay valid (`49be7a7`).
- AXCP (`axcp/`) stores NNUE training positions in compressed, append-only shards with a manifest and a shared model file. `axcp/SPEC.md` defines canonical evaluation keys, columnar frames, the static arithmetic codec, and dataset layout; `python3 build.py axcp` builds the `axcp` CLI with `pack`, `decode`, `inspect`, `verify`, and `model` commands, and the C++ library lives under `axcp/include` and `axcp/src`. Packing 200,000 shuffled positions from `build/nnue/big/merged.txt` with the committed default model produced 10.72 bytes per position in one shard, against about 24 bytes per position for gzipped text and 67 bytes for raw text; appending seals new shards without rewriting old ones (`c559856`, `89e46ac`, `fb32f63`).
- Native datagen writes AXCP datasets directly with `--format axcp --out DIR`, streaming records into frames and appending immutable shards through the new `axcp::DatasetWriter` library API. `--model`, `--frame-records`, `--shard-bytes`, and `--dedup none|frame|shard` configure the output, and worker output stays in game-index order so datasets are deterministic across worker counts. `train_big.py` now generates AXCP chunks, merges chunk shards into `merged.axcp` with hardlinks, and converts straight to shuffled BulletFormat via `axcp bullet`; legacy text chunks are packed on resume (`dac4d17`).
- Trioxide Test publishes each accepted self-play batch as an immutable AXCP shard under `axcp/` with a shared model and dataset manifest, backfills existing text shards on startup, and serves `/selfplay/axcp/manifest.json`, models, and shards in addition to the text and binary formats. `arsenic_nnue.py dataset --format axcp` and `NET_FORMAT=axcp python3 build.py net` download the compressed dataset directory incrementally into `build/nnue/public-selfplay.axcp` with SHA-256 verification and local state, avoiding decompressed mirrors; `axcp bullet` converts it straight to shuffled BulletFormat (`7e369dc`).
- AXCP `pack`, `decode`, and `verify` accept `--jobs N` for parallel frame workers and default to the hardware thread count. On a 200,000-line sample with `--jobs 8` on a 20-thread machine, pack changed from 2.45 s to 0.64 s, decode from 2.47 s to 0.44 s, and verify from 2.30 s to 0.41 s, with identical decoded output; `--dedup shard` remains single-threaded so shard boundaries and dedup scope match sequential packing (`c394526`).
- AXCP schema 3 adds an optional codec 2 original-FEN column, selected with `pack --preserve-fen`, that stores original side, raw castling rights, raw en passant square, halfmove clock, and fullmove number. Canonical records and duplicate keys stay unchanged, `decode` reproduces the original FEN and white-relative labels when metadata is present, schema 3 rejects metadata on older schemas, and `axcp/models/default-v3.axcpm` provides the schema 3 default model (`36e92e4`).
- `arsenic-bullet --axcp DIR` reads AXCP datasets natively in the trainer: worker threads decode frames asynchronously, bounded channels prefetch frame jobs and decoded frames, and a bounded shuffle buffer feeds Bullet without a decompressed file or separate shuffle pass. `--axcp-threads`, `--axcp-prefetch`, `--axcp-shuffle`, `--axcp-chunk`, and `--axcp-seed` tune the loader, and `axcp-export` writes the decoded BulletFormat records for parity checks. Decoded records matched `axcp bullet` byte for byte for schema 1, schema 2, schema 3, and missing-score records, and a release smoke run trained from the 19,399,771-position public AXCP v582 dataset (`0d6be68`).
- `python3 build.py net` and `arsenic_nnue.py dataset` now download AXCP by default into `build/nnue/public-selfplay.axcp`, with `NET_FORMAT=bullet` and `NET_FORMAT=text` kept as explicit legacy options; manifest validation uses the top-level `axcp_positions` count so canonical deduplication does not fail downloads. `train_big.py` trains directly from merged AXCP, and the contributor docs, `tools/nnue/README.md`, TTest pages, and tests lead with AXCP training (`0358980`, `4cf5708`).
- `tools/lichess.py --config PATH` runs lichess-bot with an existing config file instead of regenerating `tools/lichess-config.yml`, so edits to the file survive. `LICHESS_API_KEY` is only required with `--setup-bot` in that mode (`1ccd5a9`).
- Build and tooling scripts migrated from shell to Python for Windows, macOS, and Linux: `python3 build.py` replaces `build.sh`, `buildstd/*.py` replace the shell subsystems, `sub-build.py` scripts emit Ninja rules, and `tools/bench.py`, `tools/lichess.py`, and `tools/nnue/train_big.py` replace their shell versions. The NNUE download and hashing use the Python standard library instead of curl or wget, Ninja archive rules use a Python helper instead of `rm`, Windows binary names include `.exe`, and Trioxide Test builds run `python3 build.py` (`9a3d9f8`, `aeb4ef1`, `cff1d0c`).
- `./build.sh net` downloads the monolithic public self-play dataset into `build/nnue/public-selfplay.data` with manifest and incremental state files, using only the Python standard library. `NET_FORMAT=text`, `NET_SERVER`, `NET_OUT`, `NET_MANIFEST`, `NET_INCREMENTAL=0`, and `NET_ALLOW_EMPTY=1` override the defaults. The Trioxide Test NNUE and self-play pages and contributor docs now lead with the public dataset and train directly from the downloaded BulletFormat file; `arsenic_nnue.py` lazy-imports NumPy so dataset downloads work without the training virtualenv (`7a37607`, `36867fc`).
- Self-play position diversity controls: datagen `--random-move-permille N` replaces a searched play move with a uniformly random legal move with probability N/1000 while labels still use the deeper search; `--random-move-permille 0` keeps existing output byte-identical. The committed random openings suite grew from 400 to 4096 six-ply lines, and the Trioxide Test recipe now uses `--random-plies 8`, `--skip-plies 8`, and `--random-move-permille 20`; worker 1.3 passes those recipe fields. The overnight public dataset had reached 13,766,400 unique positions from 30,374,222 sampled, with late batches accepting only about 19 to 20 percent new positions (`35be413`, `979a2e4`).
- Native self-play datagen throughput improved by reusing per-piece attacks and phase-blended evaluation terms, tightening pawn and mobility scoring, caching handcrafted evaluations across searches, packing cache entries, streamlining quiet-move scoring and move buffers, and scheduling depth-6 label searches as shared tasks. Release `--native` medians on taskset cores: 16 games `--workers 1` 5.75 s to 4.54 s (110.8 sampled positions/s), 32 games `--workers 4` 3.10 s to 2.47 s, and 32 games `--workers 8` 1.76 s to 1.31 s (751.1 sampled positions/s), with byte-identical output across worker counts for seeds 12345, 777, and 99 (`8434bc0`, `2c88d16`, `673c5c8`; merged in `1d59b53`).
- Hardened distributed self-play against review findings: legal position validation with king/pawn/castling/en-passant/check rules, score and result bounds, canonical dedup keys, per-batch position caps, snapshot manifest reads, atomic combined artifact publication with real SHA-256 hashes and sizes, missing-shard refusal, retryable transient submit failures, claim leases and quotas, per-batch provenance, rate-limit/auth ordering, worker single-instance locking, preflight, env key passing, platform-specific datagen/stop handling, log rotation, progress heartbeats, and contributor UX fixes (`6172502`, `85b6c57`, `6c36a48`, `a551aca`, `f844769`, `5f453a7`).
- Self-play shards publish compact 32-byte BulletFormat binary copies under `shards/shard-NNNNNN.data.gz` alongside the text shards, with combined `/selfplay/arsenic-selfplay.data.gz` downloads and per-shard `.data.gz` routes; the manifest includes binary URLs, SHA-256 hashes, and raw byte counts. `arsenic_nnue.py dataset` adds `--incremental` for resumable per-shard downloads with a local state file and `--format bullet` for compact BulletFormat output (`eb7fb52`, `ea0e407`).
- The self-play worker runs unattended: `--background` detaches with a log and pid file, `--status` reports the pid/pending batch/log tail, `--stop` terminates it, and the loop retries network/datagen failures with backoff, builds datagen when missing, resumes pending generated batches, and defaults to half the CPU cores at POSIX nice 10 (`923c4f2`).
- Trioxide Test hosts a distributed self-play position dataset: `selfplay_worker.py` claims unique seeds with an account worker key, runs `datagen` locally, and uploads validated positions through `/api/selfplay/claim` and `/api/selfplay/submit`; the server deduplicates by FEN key, appends immutable gzip shards, and publishes `/selfplay`, `/selfplay/manifest.json`, `/selfplay/arsenic-selfplay.txt.gz`, per-shard downloads, `/admin/selfplay`, and account contribution history. Offline NNUE training can fetch the combined public dataset with `arsenic_nnue.py dataset`, which verifies the position count against the manifest. Shards, `manifest.json`, and `arsenic-selfplay.txt.gz` are published on the fileserver under `/mnt/storage/files/arsenic-dataset` (`TTEST_SELFPLAY_PUBLISH_DIR` / `TTEST_SELFPLAY_PUBLIC_URL`) and initialized on service startup (`fe09b47`, `b4725b1`, `829fed1`).
- Core engine hot-path optimizations split NNUE output accumulators for ILP, align accumulators and weight vectors, hoist update pointers, probe TT buckets without the write lock, and update position state and key directly; `bench 12` kept the 16,007,057 node count with exact per-position parity and median time dropped from 6739 ms to 5384 ms (`9b00cd2`, `792ab4e`, `942d6ad`, `31ebad4`, `605de38`), with README at-a-glance stats refreshed (`c0b8191`).
- Tooling optimizations run test binaries in parallel, reuse generated move lists and cache prepared openings in `tools/match.py`, and cut FEN parse/write and `parse_unsigned` allocations; incremental `./build.sh test` median fell from 1.22 s to 0.60 s, a 20-game depth-1 match from 2.13 s to 1.53 s with identical PGN, and 400k FEN parse/write pairs from 84 ms to 59 ms (`bf5adbd`, `c01bcd0`, `7d2fa46`).
- The 1024-hidden network trained on 4,875,677 HCE self-play positions was the embedded network before the 512-hidden public-dataset promotion, winning 64.2% (+101.8 Elo) at depth 6 and 66.0% (+115.2 Elo) at depth 7 over 200 games each against the previous 512-hidden network (`aa0e3d0`).
- `tools/nnue/train_big.sh` runs resumable chunked HCE self-play generation, conversion, shuffling, Bullet training, export, and inspection, defaulting to 160,000 games and a 1024-hidden four-epoch v4 network, with progress mirrored into `logs/train.log` from startup (`df90fb8`, `6085461`).
- Native NNUE datagen deep label search options `--label-depth`, `--label-nodes`, and `--label-interval` re-search sampled positions for labels while play keeps its cheaper budget, and `--net FILE` loads a TROXNNUE network for `--eval nnue`, with tests (`5a12d1d`).
- `arsenic-bullet shuffle` reorders BulletFormat records in memory with a fixed seed, and `--lr-schedule step --lr-gamma --lr-step` adds a step learning-rate schedule that prints its drops and refuses schedules whose last drop cannot apply (`214dff4`).
- `tools/nnue/validate.py` runs quantization-exact v4 and v5 inference and reports sigmoid loss, clipped loss, centipawn error, and correlation on white-relative text data (`3352c03`).

- Ratsbane plan-conditioned search options (`Plan LMR Matched Delta`, `Plan LMR Low Confidence Extra`, `Plan Confidence Threshold`, and `Plan Order Bonus`) backed by a bounded `search::PlanContext`, with default parity and option effect tests (`b060d8e`).
- Quantized TROXNNUE v1 network format, side-to-move feature extraction, incremental accumulator updates, checksummed load and save, and inference in libtrioxide (`ac9392b`).
- UCI string options on `EngineInfo` and `setoption` handling for engines that need path or text options (`62d1926`).
- Arsenic `EvalFile` option that loads a `.nnue` network for evaluation and returns to the handcrafted evaluation when cleared (`0e0638c`).
- `tools/nnue/train.py` trainer that reads FEN and result lines, trains on the GPU while a CPU thread prepares the next feature batch, supports an optional CPU gradient shard through `--cpu-fraction`, and exports the quantized network (`7a48445`).

- Trioxide Test distributed test server, cross-platform worker, admin CLI, SQLite storage, SPRT, GitHub webhook and auto-promotion path, and stdlib result tests (`7edc2fb`, `3800500`).
- Trioxide Test commit builds run in an optional Docker container with no network, only the worktree mounted, and a sanitized environment so PR build scripts cannot read server secrets (`0205377`).
- Trioxide Test replaced by a top-level `ttest/` Flask package with registration, scrypt passwords, CSRF-protected forms, account approval, per-user worker keys, worker approval, an admin panel for users, workers, tests, builds, and audits, browser build uploads, and the worker and CLI adapted to the new API (`038b166`).
- Trioxide Test account page supports password changes, and disabling an account revokes its worker keys and disables its existing workers (`5c1e05a`).
- Trioxide Test mobile layout contains wide tables and code blocks inside scrollable panels, and the header navigation fits at 390px without stretching the page (`9578821`).
- Trioxide Test coordinates remote NNUE training: `/nnue` page, `/admin/nnue` dataset and run controls, trainer approval, shard tasks, weighted weight averaging, TROXNNUE export, and publication of `arsenic.nnue`, versioned networks, float weights, and a manifest under `files.spectoria.dev/arsenic-nnue`; `ttest/nnue_worker.py` trains with GPU and CPU shards and `tools/nnue/train.py` exposes checkpoint and shard training helpers (`d73e793`).
- `tools/nnue/arsenic_nnue.py` is the single offline NNUE tool with `train`, `inspect`, and `submit` commands, JSON manifest sidecars, warm starts through `--init-net`, and GPU plus CPU training; `tools/nnue/train.py` remains a compatibility wrapper (`eb23325`).
- Arsenic embeds the pinned official NNUE network in the binary: `build.sh` downloads `arsenic.nnue`, verifies its SHA-256, links the bytes through libtrioxide, and defaults `EvalFile` to `<embedded>`, while `<empty>` still restores the handcrafted evaluation and external `.nnue` paths remain supported (`ef7c022`, `ee36de5`).
- Trioxide Test accepts offline NNUE network submissions at `POST /api/nnue/submit` with a worker key, publishes pending networks under `arsenic-nnue/potential/arsenic-<username>-<timestamp>.nnue`, stores them for download, accept, or reject review at `/admin/nnue`, and documents the offline tool workflow on `/nnue`; the `arsenic-nnue` root holds official releases, and distributed shard training is paused (`eb23325`, `986b6d8`, `cd92507`, `5e77788`, `36d99b3`).
- `tools/nnue/arsenic_nnue.py selfplay` generates FEN and result training lines from Arsenic self-play with randomized openings, position sampling, deduplication, and optional resign adjudication; `tools/nnue/requirements.txt` lists trainer dependencies (`614e4f8`).
- Trioxide Test normalizes submitted NNUE metadata, shows validation and quantized loss plus dataset and init network details, supports review notes and reopening, and promotes accepted networks to an official release with `arsenic.nnue`, `arsenic-v<N>.nnue`, float weights, and `manifest.json`; the legacy distributed UI and APIs are hidden unless `TTEST_NNUE_DISTRIBUTED=1`, and `/worker/nnue_requirements.txt` serves trainer dependencies (`9f36b07`).
- Public NNUE instructions use the self-play workflow, the build prerequisites name python3 and curl/wget (or `NNUE_FILE`), and `buildstd/nnue.sh` reports missing embedded-network tools together (`a06b54f`).
- Builds read the expected NNUE SHA-256 from the published `manifest.json`, so promoting a network no longer leaves a stale build pin, and Ratsbane-only builds skip the NNUE download; `NNUE_FILE`, `NNUE_SHA256`, and `NNUE_BASE_URL`/`NNUE_URL` still override the source (`e8524f2`).
- `selfplay` supports `--openings` and `--append`, `inspect` prints every manifest field, training warns when CUDA is unavailable, and `submit` accepts `--match-result` plus prints the account review URL; trainer requirements are bounded to NumPy and PyTorch major versions with tested versions noted (`10d5078`).
- Trioxide Test keeps pending and rejected NNUE submissions private until acceptance, returns a distinct 403 for pending accounts, lists a user's submissions with review status on `/account`, normalizes run configuration and match evidence, filters admin submissions by status, shows full metrics, requires a match-test confirmation to promote, and uses shared manifest and publish helpers that write weights and prune old versions for offline promotions; startup warns when `tools/nnue` assets are missing (`14bda92`).
- NNUE documentation now uses consistent checkout and standalone paths, labels the 20-game run as a smoke test, gives realistic data guidance, documents `tools/match.py` testing before submission, explains `NNUE_FILE` still needs python3, and adds `tools/` and `ttest/` to `CONTRIBUTING.md`, and fixes the stale Ratsbane description (`0c33f88`).
- The README now lists measured search speed, peak depth, estimated Elo, NNUE size and training positions, latest Elo gain, and multithreading results in an At a glance table near the top (`624278e`).
- Runtime SIMD dispatch for NNUE accumulator and output kernels with scalar, SSE4.1, AVX2, and NEON backends selected from detected CPU features, plus a `TRIOXIDE_SIMD_ISA` override (`30a2c57`).
- NNUE evaluation keeps two perspective accumulators warm across calls through `trioxide::nnue::IncrementalEvaluator`; Arsenic binds a per-thread evaluator to the active network and increments it through board diffs, roughly doubling default-NNUE bench speed with node-identical search (`5590872`).
- TROXNNUE v4 adds Bullet's dual-perspective SCReLU layout with eight material output buckets, scalar, SSE4.1, and AVX2 dual output kernels, incremental evaluation, and serialization and evaluation tests (`5df963d`).
- The pinned Bullet trainer crate in `tools/nnue/bullet`, `FEN | probability` data conversion, and quantised checkpoint export to TROXNNUE v4 train and package dual-perspective networks (`d287310`).
- Trioxide Test accepts and promotes TROXNNUE v4 submissions with output bucket and eval scale metadata, and `arsenic-bullet convert` builds BulletFormat data directly from `FEN | score | result` text (`0981635`, `5ecbfff`).
- NNUE documentation across the repository, including the Trioxide Test pages, now describes the Bullet v4 training workflow and offline-only submissions (`0981635`, `5ecbfff`).
- Search passes optional evaluator push/pop hooks so Arsenic keeps one NNUE accumulator state per ply, and the incremental update kernels fuse both perspectives into one source-to-destination SIMD pass. On `bench 8`, node count stays 23756098 while median time drops from 4323 ms to 3460 ms, with the AVX2 packed output kernel using `madd_epi16` for 16 hidden values per iteration (`e518000`).
- libtrioxide NNUE deserialization computes a conservative worst-case int16 bound for every hidden unit and enables a 16-bit accumulator fast path with scalar, SSE4.1, AVX2, and NEON kernels when it fits; the search stack uses the compact states for compatible networks and falls back to 32-bit accumulators otherwise, preserving exact integer scores. On `bench 8` the embedded network keeps node count 23756098 and median time drops from 3427 ms to 3062 ms (`85078e8`).
- TROXNNUE v4 supports hidden sizes up to 1024 and selects the Lizard SCReLU AVX2 output kernel when output weights fit signed int8. The Bullet trainer keeps eval scale 271.5856 and a constant WDL blend of 0.0 by default, with `--wdl-end` available for a linear taper when scored game outcomes are present. Self-play filters checks and tactical moves by default and can write `FEN | score | result` lines, and the exporter warns when output weights leave the int8 range (`7c114e0`, `a59a9bf`, `21cbeeb`).
- TROXNNUE v5 adds configurable mirrored king buckets, indexed per perspective over the 32-square horizontally mirrored half, with a per-bucket Finny accumulator cache for king bucket switches and v4 load compatibility (`418158c`).
- The Bullet trainer accepts `--format v5 --king-buckets N`, `bullet_export.py` writes the 64-byte v5 header and layout table, and `arsenic_nnue.py` inspects and reports v5 king bucket metadata (`272bcc9`).
- `bullet_data.py` accepts result tokens such as `1-0`, `0-1`, and `1/2-1/2` in three-column input and normalizes them for Bullet (`7c114e0`).
- Optional structural correction history in shared search, exposed as `Correction History` on Ratsbane (0 disables, 64 applies full strength), with tuning tests and an SPSA config entry (`348bcbf`).
- Optional search telemetry in `libtrioxide`: `search::Limits::stats` points at a `search::Stats` collector that counts nodes, quiescence nodes, table probes and hits, cutoffs, first move cutoffs, null move, reverse futility, ProbCut, late move pruning, futility, LMR, quiescence stand pat and delta prunes, and singular searches, while leaving ordinary searches untouched (`952c6ae`).
- UCI `benchstats [depth]` runs the bench positions with telemetry enabled and prints per-position and summary counters as stable `key value` pairs (`dbabf46`).
- Trioxide Test pentanomial statistics: chunk results accept five `pair_results` counts, the server stores pair totals, exposes pentanomial score and Elo with logistic error bars, and renders cumulative Elo progression charts; `tools/match.py` pairs openings by color and `ttest/worker.py` parses and forwards pair summaries (`e2795fc`).
- Trioxide Test network lineage metadata records parent network hashes, resolves ancestor chains across candidates and official networks, normalizes match result entries, exposes `/api/nnue/lineage/<sha256>`, and includes lineage in promoted manifests (`6a5f6c3`).
- Trioxide Test imports and compares `benchstats` search telemetry through `/api/admin/telemetry`, returning counter deltas and derived rates for comparing builds or runs (`6357666`).
- Trioxide Test supports ordered STC and LTC test stages with per-stage controls, SPRT bounds, game limits, stage history, and automatic transition after an accepted stage (`7a5f975`).
- Trioxide Test automatic regression bisection schedules midpoint tests against parent commits, tracks bounds and probe steps, reports the first bad commit, and supports cancellation (`d2e6e3b`).
- Trioxide Test workers report CPU model and benchmark NPS, chunk results accept node and elapsed-time counters, and test views expose NPS, NPS per core, and benchmark-normalized throughput (`ffa75ad`).
- Trioxide Test automatic NNUE tournaments schedule round-robin pairings as same-build tests, verify and download networks to workers for `EvalFile`, and compute standings from completed match results (`c2fd652`).
- Optional internal iterative reduction, adaptive null-move reduction, and transposition-aware LMR in shared search, exposed as `IIR Min Depth`, `Null Adaptive Margin`, and `TT LMR Weight` on Ratsbane, with tuning tests, a search parity test, and SPSA entries (`0ba34c8`).
- Optional pawn-conditioned move history and bounded multi-ply extensions in shared search, exposed as `Pawn History`, `Multi Extension Cap`, and `Multi Extension Budget` on Ratsbane, with tuning, legality, and parity tests, SPSA entries, and documented hash and budget formulas (`6922b4e`).
- Optional continuation correction history keyed by side, structural bucket, and previous move context, and fixed-point fractional late move reductions that accumulate unused hundredths of a ply along the search path, exposed as `Continuation Correction` and `LMR Fractional Weight` on Ratsbane, with tuning tests, search parity and determinism tests, and SPSA entries (`da09601`, `2693d6c`).
- Native C++ NNUE datagen executable under `tools/datagen/` linked against libtrioxide, with seeded self-play from startpos or opening files, depth and node budgets, quiet filtering, white-relative score and result output, first-four-FEN-field deduplication, text and binary formats, append merging, and worker threads; `build.sh` gains a `datagen` target and datagen tests (`86fb949`).

### Changed

- `python3 build.py net` downloads dataset shards in parallel with 32 threads instead of serially, writes each verified shard at its manifest offset, and keeps the incremental state and truncation behavior. A fresh 488-shard download of the 13,885,109-position dataset dropped from about 118 seconds to 8.7 seconds on the same connection and produced byte-identical output; `--jobs N` and `NET_JOBS=N` set the thread count (`7bdf74d`).
- Public dataset training on version 488 (13,885,109 unique positions, 488 shards): a v4 512 hidden network kept improving validation loss through 24 epochs and scored 59.8% (+68.6 Elo, 95% CI +19.7 to +117.6) over 200 depth-6 games against the embedded network. Contributor, Trioxide Test, and NNUE docs now recommend 24 superbatches for the current dataset instead of 10M to 20M training positions (`6320926`).
- Benchmarks of the 24-epoch public dataset network (`build/nnue/public_v4_512.nnue`): 59.2% (+65.0 Elo, 95% CI +16.2 to +113.9) over 200 depth-7 games against embedded, 67.2% (+125.0 Elo, 95% CI +73.9 to +176.1) over 200 games at 2+0.02, and 84.0% (+288.1 Elo) over 200 depth-7 games against Stockfish 19 depth 4, where embedded scored 77.8% (+217.3 Elo). `bench 8` median NPS rose from 3.03M to 3.71M single-threaded and from 17.7M to 21.7M with 8 threads, and a 1 s startpos search reached depth 15 from depth 14 (`8f2c3ee`).
- Kept the NNUE hidden-size cap at 1024 after training 512, 768, and 1024 hidden networks on 1,039,874 depth-4 self-play positions. In 400-game depth-7 matches, 1024 scored -12.2 Elo against 512 and -30.5 against 768; in 200-game 2+0.02 matches it scored -33.1 against 512 and +10.4 against 768, with every confidence interval crossing zero. `bench 8` NPS fell from 3.40M to 2.89M to 2.59M (`87d0f51`).
- NNUE training study on HCE self-play pools from 18,820 to 1,145,248 positions: data volume was the largest lever (cp MAE against deep HCE labels fell from 211.4 to 98.3, and depth-6 matches against HCE improved from -219.9 Elo at 99,547 positions to +98.1 Elo over 400 games at 1,145,248), depth 6 labels were the best cost and quality tradeoff, WDL 0.0 with eval scale 400 beat WDL blends and 271.5856 or 600, v4 128 to 768 hidden units stayed within about 1% cp MAE while v5 king buckets trailed, and 10M to 20M training positions was the sweet spot on 400k to 1.2M pools, contributor and Trioxide Test NNUE guides now use the same recipe (`f516684`, `60e42f2`), and the promoted 512-hidden v4 network beat Stockfish 19 at fixed depth by 72.0% (+164 Elo, 400 games, depth 5 vs depth 2), 56.2% (+44 Elo, 200 games, depth 5 vs depth 3), and 86.8% (+326 Elo, 200 games, depth 7 vs depth 2) (`69a577b`); README at-a-glance speed, depth, throughput, and Elo figures were refreshed on the promoted network build (`a9d1b13`), and the promoted network scored 71.5% (+160 Elo) in 200 depth-7 games against Stockfish 19 depth 4 (`a70dd0a`).
- NNUE dual output evaluation accumulates AVX2 sums in int32 lanes, uses AVX-VNNI dot products when the CPU supports them, skips v5 king bucket setup for v4 networks, and processes dual accumulator updates 32 columns at a time, with helper extraction for debug builds (`fc10713`, `a6942af`, `8f78191`, `dd2dce4`, `8c43d3d`). On `bench 8`, node count is unchanged at 1519533 and the median drops from 601 ms to 519 ms; a one-second startpos search reaches depth 14 at 3.09M nps against 2.63M nps before.
- Search move ordering uses a packed picker key and inlined move scoring, and quiescence capture generation uses bitboards and direct piece attacks (`e877dfb`, `f0e7314`, `8e995e9`). On `bench 12`, node count is unchanged at 14249644 and the median drops from 5832 ms to 5036 ms.
- Transposition table entries pack into 16-byte buckets with 48-bit key signatures while keeping the old entry capacity and search behavior (`45b6066`).

### Removed

- Trioxide Test distributed NNUE training was removed: the trainer worker, trainer approval, shard tasks and rounds, legacy `/worker/nnue_train.py` and `/worker/nnue_worker.py` routes, distributed admin controls, trainer tables, and `TTEST_NNUE_DISTRIBUTED` configuration are gone. Submissions are offline only and capped at 4 MiB (`0981635`).
- The Python NNUE trainer and `tools/nnue/train.py` wrapper were removed. `tools/nnue/arsenic_nnue.py` keeps `selfplay`, `inspect`, and `submit`, and `tools/nnue/requirements.txt` lists NumPy only (`5ecbfff`).

### Fixed

- NNUE docs now match the published manifest and the measured validation data. The official embedded network is the TROXNNUE v4 512-hidden network trained on 13,885,109 positions (803,904 bytes), and the older 20,000-position validation set shares 16,421 of its 19,984 normalized board keys with dataset v488, so the disjoint-set claim is removed. Fresh held-out measurements on dataset v811 (16,864 disjoint positions: 74.86 cp MAE for a 10-superbatch run against 78.87 for the promoted network, and 61.5% over 200 depth-6 games) and the dataset quality figures are recorded in `tools/nnue/README.md` and `CONTRIBUTING.md` (`d1090b6`).
- Trioxide Test worker script links now point at raw GitHub files under `TTEST_GITHUB_REPO` and `TTEST_GITHUB_REF` (default `main`), so updates to `worker.py`, `match.py`, `selfplay_worker.py`, `arsenic_nnue.py`, and `nnue_requirements.txt` do not require a server redeploy. The worker guide, self-play page, NNUE page, admin self-play page, `manifest.json` `worker_script_url`, and contributor docs use the raw URLs; legacy `/worker/...` routes still serve local copies. NNUE helper links use short filename anchor text so the long raw URLs do not widen mobile pages (`45b326d`, `a37fa0d`).
- The self-play worker now asks `datagen --build-info` for the binary's actual compile mode before falling back to `build/build.ninja`, and runs a private copy of the binary inside its work directory. A release build of another target after `build.py test` updated `build.ninja` while leaving the debug datagen binary in place, and a running worker also had its binary swapped by later test builds; the binary now reports debug, sanitizer, and native flags from the compile defines (worker 1.7, `3f32015`).
- The self-play worker checks `build/build.ninja` before reusing `build/datagen/datagen` and rebuilds with `--release --native` when the tree was configured for debug (`-O0`) or sanitizers. A leftover `-O0 -g3 -DDEBUG -fsanitize=address,undefined` datagen binary made batch #600 take 1857 seconds for 2000 games on 16 threads, while a release `--native` binary ran 100 games in 3.5 seconds; an explicit `--datagen` path now warns when the build is unoptimized (worker 1.6, `3383c39`).
- Datagen and the self-play worker accept Polyglot binary opening books such as Komodo's `.bin` file through `--openings` and `ARSENIC_OPENINGS`. Datagen detects the book by extension or binary content, samples a weighted line from the start position for each game with `--book-plies N` (default 8), and errors clearly on a bad size or a book with no move at the start. Worker 1.5 validates a local book, forwards `--book-plies`, and logs the opening source (`21efba4`, `3cf2fca`).
- The self-play worker now forwards datagen's stdout and stderr into the worker log, including progress lines such as `datagen 200/2000 games`, and the 30-second heartbeat reports the last datagen output instead of `0 bytes written`. Background workers previously discarded datagen output, so a healthy batch looked stalled until completion; the worker also restarts generation after 10 minutes with no datagen output (worker 1.4, `482225c`).
- The datagen and AXCP CLI test targets now depend on the binaries they run, so clean test-only builds find `build/datagen/datagen` and `build/axcp/axcp` and the CI debug test step passes (`bb91f98`, `974bbdf`).
- `arsenic-bullet` cosine learning-rate decay now steps every batch across the whole run instead of only between superbatches. The old schedule trained `--superbatches 1` at `final_lr` from the first batch: the 13.9M-position public dataset run reached loss 0.0579 and correlation 0.573, then 0.00363 and 0.973 after the fix. One-superbatch recipes in the Trioxide Test and contributor docs now train as written (`6cb969b`).
- The NNUE trainer uses AdamW and defaults `--weight-decay` to 0, preventing the coupled L2 penalty from collapsing feature weights under the small WDL gradients at initialization; the previous default produced a constant-predictor network (`d09b6db`).
- The NNUE build download sends `ArsenicNNUEBuild/1.0` as its User-Agent, so Cloudflare no longer rejects the manifest and network requests with HTTP 403 error 1010; the fetch errors include the underlying reason (`ae033d9`).
- Trioxide Test AXCP startup backfill skips accepted self-play batches whose AXCP shard files already exist, so canonical deduplication reducing stored positions relative to the text shard count no longer causes every restart to repack the whole public dataset (`620f795`).
- `tools/match.py` keys threefold repetition on the full board tuple instead of joining piece characters, which dropped empty squares and allowed different positions to collide (`d926202`).

## 0.4.1

Roadmap mini-goal 0.4.1: endgame knowledge, evaluation caching, opening book depth, and Lichess deployment fixes.

Verification: `./build.sh --check test` and `./build.sh --sanitizers test` pass, release binaries build with `--release --native`, and a scratch parity program confirms Arsenic and Ratsbane static evaluation match on five sample positions after Ratsbane baseline options are set. King and pawn versus king tests cover winning, drawing, and color-mirrored positions. The regenerated opening book verifies at 14657 entries and 234512 bytes. In a 800-game paired depth-5 self-play screen, `King Count Scale=50` scored 51.62% (+11.30 +/- 10.02 Elo), and in an 800-game 1+0.01 clock screen it scored 50.56% (+3.91 +/- 17.06 Elo). The deeper opening book scored 54.12% (+28.73 +/- 26.80 Elo) on seed 11 and 50.38% (+2.61 +/- 26.37 Elo) on seed 23 over 400-game 1+0.01 clock matches against the previous book, about +15 +/- 19 Elo over the pooled 800 games.

### Added

- Exact king-and-pawn-versus-king lookup table in `libtrioxide` with lazily generated retrograde results and evaluation tests for winning, drawing, and mirrored positions (`3118175`).
- Cached pawn-structure terms and per-phase tapered piece-square tables keyed by a parameter cache tag (`b9cf5ae`, `b0fc77a`).
- `King Count Scale`, `King Escape Scale`, and `Tapered PST` options on Ratsbane, plus time-management knobs for default moves, increment percent, increment moves, safety margin, and move overhead (`b9cf5ae`, `556bf3f`, `b0fc77a`).
- Coverage options on `tools/gen_book.py`: `--cover-depth`, `--curated-depth`, `--branch`, and `--margin` (`c37503d`).

### Changed

- Arsenic sets the attacker-count king danger table at 50 percent of the experimental scale, matching the Ratsbane baseline default (`b0fc77a`).
- Ratsbane now exposes the runtime `search::Tuning` policy fields and time management knobs for matched screening without rebuilding (`4008b9d`, `556bf3f`, `98232ec`).
- `tools/arsenic_book.bin` is regenerated with 14657 entries, covering five plies past the 400 opening positions instead of four (`a1f22c9`).
- `tools/lichess.sh` sets lichess-bot's `move_overhead` to 200 ms instead of the template's 2000 ms, enables pondering by default through `LICHESS_PONDER`, and supports `LICHESS_MOVE_OVERHEAD` (`e39255c`).

### Tried and not kept

- A tuned linear profile fitted to Stockfish static evaluations raised fixed-depth self-play scores but did not hold at 1+0.01 in clock screens, so it remains a Ratsbane selector rather than an Arsenic default.
- Overload penalties, exposure scaling, structure scaling, persistent history, history LMR, continued history, null-move reduction one, and LMR scale sweeps were neutral or negative at real clocks and stayed experimental or were removed.
- The extra bad bishop, quadratic mobility, and near-shield evaluation terms implemented during screening were removed after they did not improve matches.

## 0.4.0

Roadmap mini-goal 0.4.0: endgame tablebases, faster evaluation, and safer clock allocation.

Verification: `./build.sh --check test` and `./build.sh --sanitizers test` pass, release binaries build with `--release --native`, and `tools/tactics.py` passes 19/19 for both engines. Ratsbane single-threaded `bench 12` ran at 3.13M NPS against 2.87M for the 0.3.9 binary, about 9% faster with identical node counts (16,181,374). A live UCI probe with `UseTablebase=true` returned `f2e1` for `8/8/8/8/8/8/5K2/7k w - - 0 1` from `tablebase.lichess.ovh` and fell back to `tablebase.lichess.org` when the first endpoint was invalid. Ratsbane real-clock screening against 0.3.9 scored 54.17% (22 wins, 21 draws, 17 losses; +29.02 +/- 69.67 Elo) over 60 games at 10+0.1 and 58.6% (9 wins, 16 draws, 4 losses) over 29 games at 10+1. The Lichess setup now enables tablebase probing by default and accepts `LICHESS_TABLEBASE=0` to disable it.

### Added

- Lichess endgame tablebase module in `libtrioxide`: FEN encoding, report parsing, comma-separated endpoint fallback, and a bounded `curl` probe with unit tests (`edc6857`).
- UCI options `UseTablebase`, `TablebaseURL`, `TablebaseMaxPieces`, and `TablebaseTimeout` on both engines, with a low-clock guard and `info string tablebase move` output (`edc6857`).
- Shared evaluation attack context and a per-search static-evaluation cache (`b1c1776`).

### Changed

- Evaluation computes attack maps and pawn attack masks once per position and shares them across mobility, pawn threat, and hanging piece terms (`b1c1776`).
- The staged move picker selects the next scored move in place without sorting the full bucket (`b1c1776`).
- Arsenic and Ratsbane use a 50-move horizon for the default clock path instead of 30 (`799fe04`, `52e1a8c`).
- The Lichess bot config enables `UseTablebase` alongside the opening book, and `tools/lichess.sh` documents `LICHESS_TABLEBASE`.

### Tried and not kept

- Explicit SIMD was not added. The remaining hot paths are sparse bitboard loops and table lookups that do not reduce to dense vector operations, and `--native` already enables BMI2 PEXT and AVX2 code generation where the compiler can use it; NNUE remains the better SIMD target.

## 0.3.9

Roadmap mini-goal 0.3.9: search and evaluation screening, opening book tooling, and the first Ratsbane research experiments.

Verification: all tests pass in the debug and sanitizer builds, `tools/tactics.py` passes 19/19, and the release binaries build. Search screening kept one LMR change: non-improving nodes now add one ply of reduction on late quiet moves (`907e83a`), scoring +8.69 +/- 6.97 Elo over 800 games at depth 5 and +20.87 +/- 26.14 Elo over 400 games at 1+0.01. Evaluation screening kept trapped knight and bishop penalties with shared zero-default parameters (`18151b9`), scoring +16.52 +/- 17.92 Elo over 800 games at depth 5 and +22.62 +/- 24.74 Elo over 400 games at 1+0.01 with Hash 256 and Threads 4. The compact Polyglot book and generator landed in `08184d8`. In 400-game checks against the same binary without the book, the book scored +26.11 +/- 27.21 Elo at depth 5, +46.31 +/- 26.50 at 1+0.01, and +33.11 +/- 25.69 at 3+0.03; with Hash 256 and Threads 4 the 1+0.01 result was +7.82 +/- 25.69. The book stays optional and off by default. Against 0.3.8, the merged 0.3.9 tree scored +29.17 +/- 19.90 Elo over 800 games at depth 5 and 50.44% (about +3.04 Elo) over 800 games at 1+0.01 across two seeds.

### Added

- Option-space planner in `libtrioxide::plan`: outpost, open-file, passed-pawn, and king-ring options with shortest routes, blockers, and plan-advancing move queries (`8aac865`, `370f1f9`).
- Search Prophet feature extraction, `.sprp` model inference, PGN sampling, and GPU training tools (`dc8be73`, `81e3cfd`, `381f906`).
- Root move ordering bonus and root extension support in search, plus a UCI search-limit hook (`ea59a1f`, `6aade08`).
- Ratsbane options `Plan Bonus`, `Plan Extension`, `Plan Count`, `Plan Gain Only`, `Prophet Extra Percent`, and `Prophet Threshold` with `src/planning/` wiring (`2b22709`, `75fc7a0`, `124ed0d`).
- Compact Polyglot opening book `tools/arsenic_book.bin` (9,387 entries, 150,192 bytes) and reproducible generator `tools/gen_book.py` (`08184d8`).
- Trapped piece shared parameters with unit tests in `libtrioxide` (`18151b9`).

### Changed

- Arsenic enables trapped knight and bishop penalties; king exposure scales stay zero after real-clock screening rejected them.
- Search applies the non-improving LMR extension in `libtrioxide/search/search.cpp` (`907e83a`).
- Ratsbane README documents the planner, Search Prophet, and the first experiment results.
- The Lichess bot setup enables the verified opening book by default and accepts `LICHESS_BOOK` to override or disable it.

### Tried and not kept

- Plan ordering bonus alone scored -5.21 +/- 17.36 Elo over 400 games at depth 5 and was left off by default.
- Plan extension scored +37.93 +/- 20.37 Elo over 800 games at depth 5, but real-clock runs were mixed or negative (-6.95 +/- 24.94 at 1+0.01 for `Plan Count=2`, +10.43 +/- 24.57 for `Plan Count=1`, and -5.21 +/- 25.52 and -18.26 +/- 24.47 at 3+0.03 for counts 1 and 2), so the option defaults off. Restricting extensions to route-shortening moves with `Plan Gain Only=1` still scored +35.74 +/- 29.09 at depth 5 but -4.34 +/- 25.69 at 1+0.01.
- Search Prophet time scaling with `Prophet Extra Percent=50` and `Prophet Threshold=35` scored -2.61 +/- 26.15 Elo over 400 games at 1+0.01, so the option defaults off and the model needs stronger features or data.

## 0.3.8

Roadmap mini-goal 0.3.8: bullet feedback, mate depth completion, clock handling for fast increments, and opening book support.

Verification: all tests pass in debug, sanitizer, and release builds, and `tools/tactics.py` passes 19/19. Against 0.3.7 in fastchess at 1+0.01 on the 400-opening suite, Arsenic scored 49.12% (144 wins, 105 draws, 151 losses; -6.08 +/- 25.58 Elo) over 400 games with no timeouts. The small-increment time allocation measured +20.4 Elo over 800 games at 3+0.03 in component screening. Stronger king-danger evaluation and quiet-check search changes were tried during the Lichess PGN review; they gained at fixed depth but did not hold up at real clocks and were left out.

### Added

- Mate depth completion: iterative deepening continues until the nominal depth covers a found mate, with a search test (`205bdc4`).
- `time::Values::increment_moves` and an Arsenic horizon of 25 moves for clocks with a small positive increment, with time tests (`4761a9a`).
- Polyglot opening book loader with position hashing, legal move validation, deterministic and weighted selection, and `OwnBook` and `BookFile` UCI options, plus book and UCI tests (`0e5915a`, `e524861`).

### Changed

- Arsenic reserves a 25-move horizon for increment clocks up to 500 ms. Ratsbane is unchanged.
- Quiescence quiet checks, LMR quiet-check exemptions, and expanded king-danger evaluation were tested and reverted after time-control screens did not improve on 0.3.7 (`df4c2aa`, `9dbe2bb`, `49c8dcf`, `b01b205`, `9dc08ec`, `1903507`).

## 0.3.7

Roadmap mini-goal 0.3.7: smarter clock use, UCI output, and another move generation speed pass.

Verification: all tests pass in debug, sanitizer, thread sanitizer, and PGO release builds. Against 0.3.6 at 400 games on the 400-opening suite, Arsenic scored 58.38% (+58.75 Elo) at 3+0.03 seconds and 55.62% (+39.25 Elo) at 1+0.01 seconds, with no time forfeits or crashes. Perft reached 823M NPS at startpos depth 5 and 1140M NPS at kiwipete depth 4, about 2.24x and 2.58x over 0.3.6 on pinned CPU measurements. PGO added 3% to 5% on perft and 7% to 9% on the search bench.

An NNUE feasibility spike found a 768-input, `768 -> 128 -> 32 -> 1` network fit the current search without make/unmake, and incremental accumulators matched handcrafted evaluation speed. A small network trained on 256k self-play positions still lost strength, and a full-refresh adapter cost 15.5% NPS. The handcrafted evaluation stays the default until an incremental accumulator and a much larger labeled dataset exist.

### Added

- Soft and hard time budgets with a hard cap at twice the soft target, and soft stops scaled 0.6x to 1.5x by best-move stability, score change, and root move node share (`04bea40`, `188411a`, `42750a9`).
- Aggregated node counts from all SMP workers in search info and result totals (`466d225`).
- `UCI_ShowWDL` check option and `wdl <win> <draw> <loss>` info output using a logistic expected-score model (`32f4089`).
- Inline Zobrist key accessors, known-key tests, king safety via attack lookups and sniper rays, unrestricted legal generation without pin and check masks, and count-only legal generation for perft leaves (`60c73b6`, `6f16ae4`, `4df7d14`, `08b014f`, `f58bd99`, `d9d022f`).
- `--pgo` two-stage profile-guided optimization build option through `buildstd/pgo.sh`, training on the bench suite, perft positions, and a full rebuild (`7bc80e9`, `d4a0d9c`, `7234f7a`).

## 0.3.6

Roadmap mini-goal 0.3.6: modern search upgrades, lower board overhead, richer evaluation, and faster tuning tools.

Verification: all tests pass in debug, sanitizer, and thread sanitizer builds, and the tools suite passes 19 tests. Bench depth 7 and 8 ran at 3.18M NPS against 2.36M to 2.47M in 0.3.5. CPU-pinned perft gained another 11% to 18% (startpos depth 5 370M NPS, kiwipete depth 4 445M NPS). Combined 0.3.6 scored +28.7 Elo over 0.3.5 in 800 games at depth 5, +96.7 Elo in 800 games at depth 6, and +146.2 Elo in 400 games at 3+0.03 seconds. Against Stockfish 19 at depth 5, Arsenic scored 69.4% over 400 games against depth 2 (+142 Elo) and 59.8% over 200 games against depth 3 (+69 Elo). At depth 7 it scored 79.2% over 200 games against depth 2 (+233 Elo).

### Added

- ProbCut pruning at depth 5 with a margin of 185, improving and declining flags feeding reverse futility pruning, late move pruning, and null move pruning, and singular extensions from depth 5 (`1902f50`, `73f8910`, `91a5cba`).
- Staged move picking, replacing full per-node move sorting with phased selection (`861db0b`).
- Transposition table static evaluation, a nine-bit generation age, and a PV flag with 24-byte entries and a compact 19-bit move encoding (`6ece212`).
- Inline position accessors, inline attack and check queries with extern lookup tables, a BMI2 PEXT attack path with magic fallback, a key-free apply path for perft, and tests comparing cached state and keys against recomputation (`470ef22`, `06f0c02`, `e046b9b`, `5dcbfd2`, `692b8fc`).
- Shared zero-default hanging piece, pawn island, king front, tapered tempo, and evaluation scale parameters with unit tests (`e4f2eca`).
- `tools/openings_to_epd.py`, `tools/fastchess_ab.py`, and `tools/spsa.py`, with tests and documentation for fastchess conversion, paired matches, and config-driven SPSA tuning (`9a0653f`, `9c1838f`, `342005e`).

### Changed

- Arsenic uses safer rook and queen mobility weights, a passed pawn enemy king penalty, and penalties for undefended pieces after 3200 A/B games showing +40.8 Elo over 0.3.5 (`7b25c98`).

## 0.3.5

Roadmap mini-goal 0.3.5: parallel search, faster move generation, and another round of engine tuning.

Verification: all tests pass in debug, sanitizer, and thread sanitizer builds. Bench depth 8 with Hash 64 MB took 390 ms at Threads 1 and 191 ms at Threads 4. Perft startpos depth 5 ran at 340M NPS against 197M before (CPU-pinned median), and kiwipete depth 4 at 368M against 250M. Arsenic beat the 0.3.4 build by +16.3 Elo across 2404 games at depth 5. Ratsbane beat the 0.3.4 build by +50.7 Elo over 400 games at depth 5 and +66.8 Elo over 800 games at depth 6. Against Stockfish 19 at depth 5, Arsenic scored 67.5% over 400 games against depth 2 (+127 Elo) and 62.7% over 200 games against depth 3 (+91 Elo).

### Added

- Concurrent transposition table probes and stores with per-bucket spinlocks, atomic occupancy, and mutex-guarded lazy allocation, with a multithreaded stress test (`ff3a2cc`).
- Lazy SMP search workers sharing the table, selected through `Limits.threads`, with variation in starting depth and quiet-move ordering, prompt stop handling, and a `Threads` UCI option advertised as spin 1 to 256 default 1 (`c9d1e48`, `3a669bf`).
- Shared zero-default `pawn_storm_bonus` and `passed_pawn_blockade_penalty` evaluation terms with unit tests (`9f870fc`).
- Legality tests for en passant checks, pins, castling, promotions, and double checks, plus a startpos depth 5 perft test using the 4,865,609 node count (`0d1676d`).

### Changed

- Bitboard `lsb` and `square_bb` branch removal, combined magic attack entries with inlined table lookups, and cached board state with bitboard pawn generation in movegen, giving about 1.4x to 1.7x faster perft (`d8b1c0e`, `6144ecd`, `cc5e710`).
- Arsenic uses unscaled doubled and isolated pawn penalties and a larger bishop pair bonus after A/B matches (`2214745`).
- Ratsbane restores default placement and king-endgame tables, safe-mobility and passed-pawn scale, and adds a half-strength pawn threat term; time management values stay unchanged (`0e5d37f`).

## 0.3.4

Milestone 0.3 progress: incremental hashing, faster move generation, deeper search and evaluation, richer UCI, and measurement tooling.

Verification: all tests pass in debug and sanitizer builds. Combined Wave 4 changes scored +16.5 Elo over Wave 3 in 800 games at depth 5 on a 401-opening paired suite (95% CI -7.6 to +40.6). Against Stockfish 19, 0.3.4 scored 67.5% over 400 games at depth 5 against depth 2 (+127 Elo) and 59.2% over 200 games at depth 5 against depth 3 (+65 Elo).

### Added

- Incremental Zobrist key maintained by Position on every piece and state change, with `key()` and `refresh_key()`, plus exhaustive key equivalence tests (`6e0fbcc`, `3a402ea`).
- Check and pin aware legal move generation with evasion masks and dangerous-square handling for king moves; perft is about 2.35 times faster (`555793e`, `519f738`).
- Search upgrades: allocation-free per-ply buffers, static exchange evaluation, countermove ordering, killer and counter LMR exemptions, tuned late move reductions, TT probing at all depths and PV cutoffs, bloom-filtered repetition checks, 50-move and insufficient-material draws, and `evaluate_exchange` (`612ed8d`, `15170a6`, `66c671f`, `f1e6abf`, `ffedb84`, `a1c7794`, `f25a118`).
- Evaluation terms: rook open, semi-open, and seventh-rank files; knight and bishop outposts; king attack stacking; passed pawn king proximity and enemy king penalties; pawn threats; connected pawns; backward pawns; king open files; pawn-safe mobility; tempo; and engine-specific weights for Arsenic and Ratsbane (`c2c557b`, `17ff9bc`, `b10c2d3`, `e34a3c4`, `0d792c8`, `b5cd892`, `cf4a200`, `60cb0fc`).
- UCI `go mate`, synchronous `bench [depth]`, `go searchmoves`, `go perft`, `d`, richer `info` lines with seldepth, hashfull, and full PV, and safer command parsing and search handling (`22b2ab2`, `ea00c9d`, `a77c9a3`, `78bc82f`, `1882455`, `e5561f0`, `647157f`).
- Tools: parallel game execution with `--parallel`, Wilson score and Elo confidence intervals, SPRT early stopping, `tools/ab.py`, clock time controls, Stockfish auto-resolution including the En Croissant engine directory, 55 built-in openings, `tools/openings_random.txt` and `tools/gen_openings.py`, `tools/tactics.py`, `tools/test_tools.py`, and updated documentation (`a9ab583`, `ea812ba`, `ed46f9c`, `7a304a2`, `a61b7e6`, `1641aae`, `7bcdb8a`, `a8f299d`, `02d5392`).
- GitHub Actions CI workflow running warning checks, debug tests, sanitizer tests, and release builds (`7b290f5`).

## 0.2.7

Milestone 0.2: beat Stockfish at depth 2. Verified with 8 wins, 12 draws, and 0 losses (70%, +147 Elo) in 20 games at depth 7 against Stockfish 19 limited to depth 2.

### Added

- Transposition table module with 4-way buckets, exact/lower/upper bounds, depth-aware replacement, configurable size, clearing, and occupied permille reporting (`96351c1`).
- Search rewrite with principal variation search, aspiration windows, null-move pruning, late move reductions, check extensions, mate distance pruning, ordered quiescence with delta pruning, hash/MVV-LVA/killer/history move ordering, full PV, seldepth, and hashfull reporting (`e68ba13`, `2bcf1c6`).
- Search and transposition table tests for bounds, replacement, mate tactics, legal PV, determinism, and table controls (`2b4cb52`).
- Tapered evaluation with separate middlegame and endgame king tables, doubled/isolated/passed pawn terms, bishop pair, mobility, pawn shield, king attack pressure, and tempo, all tunable through zero-default `Parameters` fields (`192bb84`).
- Engine-specific evaluation tuning: Arsenic favors positional terms, Ratsbane favors passed pawns and king attacks (`e3670fc`, `e0eebff`).
- UCI options `Hash` and `Move Overhead` next to `Ponder`, `setoption` parsing, `go perft`, `d` for FEN output, and `info` lines with seldepth, hashfull, and a full principal variation (`00fb383`).
- `go searchmoves` root move restriction in the search `Limits` struct and UCI parser (`78bc82f`, `1882455`).
- Repetition awareness: the search tracks keys along its path and accepts game history keys from UCI, scoring repeated positions as draws (`e5561f0`).
- Per-engine time values with configurable move overhead, advertised and overridable through the UCI option (`3b01762`, `1882455`).
- Match harness `tools/match.py`, benchmark wrapper `tools/bench.sh`, and tools documentation (`a7ff2e2`, `5892d7f`).

### Changed

- Attack lookups use precomputed leaper tables and magic bitboards for sliders; perft is about 2.4 times faster in release builds (`1a59141`, `9da9e64`, `3b121f6`).
- Attack, movegen, and perft tests cover blockers, edges, colors, en passant pins, castling through check, promotions, check evasions, and deeper perft counts (`a174271`).
- README rewritten with the logo, strength results, UCI options, and harness usage (`211b0e8`).

## 0.1.8

### Added

- `Info` and `Result` include `nps`, and `search::Limits` has a `ponderhit_flag` that keeps a pondering search running until the flag is set or stop arrives (`6a47019`).
- UCI `info` lines include `nps`, `uci` advertises the `Ponder` option, `go ponder` waits for `ponderhit` or `stop`, and `bestmove` includes `ponder <move>` when a reply exists (`a7c6ff1`).
- Cooperative stop flag in `search::Limits` so a search can be interrupted between nodes and still return a legal move, with a test (`5303b3e`).
- Asynchronous UCI search that keeps reading input while thinking, answers `isready` during a search, handles `go infinite`, and stops promptly on `stop` with a legal `bestmove`, with tests (`69feeab`).
- `tools/lichess.sh` downloads lichess-bot, builds the chosen engine if needed, writes a private config from `LICHESS_API_KEY`, and runs the bot (`fce9ae0`).
- `tools/lichess.sh --setup-bot` checks the token's Lichess account, asks for confirmation, and upgrades it to a bot account through the Lichess API (`5b818e1`).
- `tools/lichess.sh` accepts `--bot=arsenic` or `--bot=ratsbane` to select the engine, with invalid values rejected (`22e22db`).

## 0.1.7

### Added

- Time allocation in `time.hpp` and `time/time.cpp` with `Clock`, configurable `Values`, and `allocate` covering fixed move time, remaining time, increment, and moves to go, with tests (`113e533`).
- Time limits in `search::Limits` using a monotonic clock, with early termination that keeps the last completed iteration's move and tests (`dfbe5c9`).
- UCI `go` parsing for `movetime`, `wtime`, `btime`, `winc`, `binc`, and `movestogo`, converting the side-to-move clock into a search time budget (`28a80f3`).

## 0.1.6

### Added

- Configurable evaluation parameters in `evaluation.hpp` and `evaluation/evaluation.cpp`: `Parameters` with piece values and piece-square tables, `make_table_from_view` for rank-8-first tables, mirrored black placement, and `default_parameters`, with tests (`4a7328d`).
- UCI `run` accepts an `EvalFunction` so engines pass their evaluation into search (`2ecff98`).
- Arsenic and Ratsbane evaluation modules with engine-specific piece values and piece-square tables, plus engine tests (`68d18f0`).

### Changed

- Engine test binaries link engine modules so tests can exercise engine evaluation code (`72686f1`).

## 0.1.5

### Added

- Material evaluation in `evaluation.hpp` and `evaluation/evaluation.cpp` with `evaluate` scoring from the side to move perspective, with tests (`5736914`).
- Iterative deepening alpha-beta search with quiescence in `search.hpp` and `search/search.cpp`, with depth and node limits, mate scoring, and tests for mate detection, captures, stalemate, node limits, and info callbacks (`14d91f8`).
- `go` runs the search and prints `info depth` lines with score and node counts, supporting `go depth N` and `go nodes N` (`7cc6667`).

## 0.1.4

### Added

- UCI move conversion in `uci.hpp` and `uci/uci.cpp` with `move_to_uci` and `parse_uci_move` for quiet moves, captures, castling, en passant, and promotions, with tests (`8453b68`).
- UCI command loop in `trioxide::uci::run` for `uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, and `quit`, with a legal `bestmove` reply and scripted session tests (`8453b68`).
- Arsenic and Ratsbane entry points now run the UCI loop (`a0449d8`).

## 0.1.3

### Added

- Attack lookups in `attack.hpp` and `attack/attack.cpp` for pawns, knights, kings, bishops, rooks, and queens, with `attackers_to`, `is_attacked`, and `is_in_check`, plus tests (`546770e`).
- `Position::apply_move` in `position/position.cpp` to update placement, castling rights, en passant square, and move clocks (`329b0fa`).
- Pseudo-legal and legal move generation in `movegen.hpp` and `movegen/movegen.cpp`, covering quiet moves, captures, castling, en passant, and promotions, with tests (`329b0fa`).
- Perft node counting in `perft.hpp` and `perft/perft.cpp`, validated against the start position, Kiwipete, and standard positions 3 through 6, with tests (`3ea2b3f`).

## 0.1.2

### Added

- Zobrist hashing in `zobrist.hpp` and `zobrist/zobrist.cpp` with piece, castling, en passant, and side keys plus `compute_key`, with tests (`a3e6978`).
- Packed `Move` encoding in `move.hpp` with from, to, promotion, and capture, en passant, castle, and double push flags, with tests (`a3e6978`).
- `split_fields` and `parse_unsigned` in `util.hpp` and `util/util.cpp`, with tests (`483ed53`).

### Changed

- libtrioxide APIs moved to subsystem namespaces under `trioxide::<subsystem>::*`; shared types live in `trioxide::types` (`483ed53`).

## 0.1.1

### Added

- `Piece` and `CastlingRight` types in `types.hpp` with color and type helpers (`05e219f`).
- `Position` in `position.hpp` for piece placement, occupancy, side to move, castling rights, en passant square, halfmove clock, and fullmove number (`05e219f`).
- FEN parser and writer in `fen.hpp` and `fen/fen.cpp` with `kStartFen`, input validation, and tests for the start position, Kiwipete, en passant, partial castling, short FENs, and invalid inputs (`05e219f`).

## 0.1.0

### Added

- Ninja build system driven by `build.sh` and component `sub-build.sh` scripts, with debug and release modes, sanitizers, native CPU tuning, single-engine targets, syntax checks, tests, and clean (`e6eacc6`).
- Job count subsystem in `buildstd/jobs.sh` for `-jN` and `--jobs=N` (`557a042`).
- Generated `compile_commands.json` for clangd (`480d67a`).
- Core types in `libtrioxide/include/trioxide/types.hpp` and bitboard mask and square helpers in `bitboard.hpp`, with `bitboard_test` (`2cc7f5c`).
- Bitboard membership and scan operations: `test`, `set`, `clear`, `toggle`, `empty`, `pop_msb`, `more_than_one`, `is_single` (`2290bf7`).
- Engine include directories and stub binaries for Arsenic and Ratsbane (`e6eacc6`).
- Project version variable at the top of `build.sh`, passed to C++ as `TRIOXIDE_VERSION` and shown at the top of the README (`5970118`).
- Component READMEs for libtrioxide, the engines, Arsenic, and Ratsbane (`c10c1cb`).
- Contributor docs: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `STYLEGUIDE.md`, `AGENTS.md`, and `ROADMAP.md` (`abd49b0`, `ed01b6c`, `5ac55da`, `dfb1e03`).
- Initial public repository with license and build scaffold (`e6eacc6`).

### Changed

- Default build mode is debug; release requires `--release`.
- Style guide gained rules and examples for functions, structs and classes, enums, and namespaces (`ed01b6c`).
- AGENTS.md carries the Humanizer writing rules and commit guidelines.
- `libtrioxide/README.md` lists the current bitboard operations (`11ba0c0`).
