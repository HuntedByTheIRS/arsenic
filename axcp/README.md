# AXCP position storage

AXCP is an append-only compressed container for labeled chess positions.
`axcp/SPEC.md` is the authoritative format specification. This directory holds
the C++ library, the `axcp` command line tool, tests, and the default models.

## Why

The datagen text format stores about 67 bytes per position as `FEN | score |
result`. Even gzipped text is about 24 bytes per position once a shuffled
dataset is compressed, and the current download flow expands shards into one
large text file. At a few billion positions that text file takes hundreds of
gigabytes.

AXCP (Arithmetic eXtended Continuation Pack) schema 4 stores each frame as one
arithmetic stream: the first record is an anchor position, and later
records are encoded as legal-move links of one to four canonical plies, with
predicted score residuals and chained results. The encoder picks the shortest
link that reaches the next record, so a filtered or deduplicated game still
links across dropped positions, while shuffled or unrelated positions fall back
to anchors. Mode models adapt inside each frame, so one model file works for
sequential, filtered, shuffled, and mixed data. Shards stay compressed and
immutable, and each frame decodes independently with constant memory.

Schema 4 replaces the schema 2 columnar codec as the default for new datasets.
Schema 1, 2, and 3 remain readable.

### Measured size and speed

The comparisons below use the same positions for both formats. Binpack files
came from Stockfish's `tools` branch `convert` command on the same data in its
plain format.

| Dataset | Positions | AXCP bytes/pos | Binpack bytes/pos | AXCP vs binpack |
|---|---:|---:|---:|---:|
| Sequential self-play, all plies | 134,556 | 1.49 | 2.26 | 34% smaller |
| Sequential self-play, 1.06M positions | 1,063,475 | 1.494 | 2.386 | 37% smaller |
| Sequential stream repeated 5x, 5.32M positions | 5,317,375 | 1.494 | 2.386 | 37% smaller |
| Quiet-filtered and deduplicated | 87,002 | 2.31 | 11.46 | 80% smaller |
| Half sequential, half shuffled | 134,556 | 6.40 | 18.09 | 65% smaller |
| Shuffled independent positions | 134,556 | 11.32 | 34.00 | 67% smaller |

The old schema 2 columnar codec measured 11.73 bytes per position on the
shuffled set and 11.57 on the filtered set. AXCP beats it there too because
anchors use a square-wise occupancy model with left and down neighbor context,
and because sequential datasets rarely pay for anchors.

On the 1.06M position set, `axcp decode --jobs 8` took 1.34 s (about 793,000
positions per second, 31 MB peak RSS), and `axcp pack --jobs 8` from canonical
text took 1.94 s (about 548,000 positions per second, 30 MB peak RSS). On a
5.32M position stream the same settings stayed flat: pack took 9.25 s (about
575,000 positions per second, 30 MB), decode took 6.54 s (about 813,000
positions per second, 38 MB), and the size remained 1.494 bytes per position.
Frames are 16,384 records and hold no cross-frame state, so workers parallelize
over frames, shards append without rewriting old shards, and memory stays
bounded as datasets grow.

At 1.49 bytes per position, a billion positions is about 1.49 GB and three
billion is about 4.5 GB. The model file adds 96,598 bytes once per dataset.

## Build and test

```bash
python3 build.py axcp            # builds build/axcp/axcp
python3 build.py test            # includes the axcp test executables
python3 build.py --check         # syntax and warnings for axcp as well
```

To rebuild and run only the AXCP tests after a build configuration exists:

```bash
python3 build.py axcp -j4
ninja -C build axcp-test
```

The Rust bindings live under `axcp/rust/`. They build the same C++ sources and
run with `cargo test`. The crate exposes high-level dataset and model
operations at the crate root and performance-oriented frame, shard, model, and
record operations in the `low` module. `axcp/rust/README.md` documents both
layers.

The tests cover the arithmetic coder, text canonicalization, model training and
roundtrip, legacy column frames, AXCP sequence frames in both forward and
reversed order, shard and manifest structure, dataset writer streaming and
deduplication, corruption rejection, and the CLI flow for pack, append, decode,
inspect, and verify, including parallel frame workers.

## Quick start

```bash
# Create a dataset from datagen text lines (FEN | score | result).
build/axcp/axcp pack --input build/nnue/selfplay.txt --dataset build/axcp-data

build/axcp/axcp inspect --dataset build/axcp-data
build/axcp/axcp verify --dataset build/axcp-data
build/axcp/axcp decode --dataset build/axcp-data --out build/nnue/selfplay.canon.txt

# Convert straight to 32-byte BulletFormat records without text intermediates.
build/axcp/axcp bullet --dataset build/axcp-data --output build/nnue/selfplay.data --shuffle-seed 1

# Append more positions: this seals a new shard and leaves old shards untouched.
build/axcp/axcp pack --input build/nnue/more.txt --dataset build/axcp-data
```

`axcp bullet` writes the same BulletFormat records as `bullet_data.py`
followed by `arsenic-bullet convert`. Two-column records without scores use
the same WDL-scale conversion as `bullet_data.py`. `--shuffle-seed N` shuffles
frame order and records within each frame deterministically using constant
memory, so it can replace a separate full-file shuffle copy. BulletFormat
stores a signed 16-bit score and clamps every label to `[-10000, 10000]`, so
raw mate scores near +/-30000 become exactly +/-10000 in `.data` files. Use
`axcp decode` text when validation needs the raw mate scores, or pass
`--bullet-labels` to `tools/nnue/validate.py` for BulletFormat-derived text.

`pack` accepts `-` as `--input` for standard input. `--frame-records N` sets
the records per frame (default 16384), and `--shard-bytes N` starts a new shard
once the current shard reaches that size (default 64 MiB, 0 for one shard per
run). `--dedup none|frame|shard` drops records whose canonical position key
(board, castling, and en passant) already appeared, keeping the first
occurrence; the default is frame scope, and shard scope covers all frames in
one sealed shard with a 128-bit in-memory key set. Duplicates across separate
pack invocations are not tracked globally. Each sealed shard is written to a
temporary path and renamed after its footer, model file, and manifest entry
are ready. `--preserve-fen` selects schema 3 and stores the original FEN side,
raw castling rights, raw en passant square, halfmove clock, and fullmove number
in column 6 for lossless `decode`; use `--dedup none` if records that differ
only in counters must all survive. `--jobs N` sets frame encoding or decoding
workers for `pack`, `decode`, and `verify` (default: hardware threads);
shard-scope dedup keeps pack single-threaded for identical shard boundaries.

## Native datagen output

`build/datagen/datagen --format axcp --out DIR` writes an AXCP dataset directly
from self-play games. `--out` is a dataset directory; if it already exists,
datagen appends a new shard rather than replacing old ones.

```bash
python3 build.py --release --native datagen
build/datagen/datagen --out build/nnue/selfplay.axcp --format axcp \
  --games 3200 --depth 4 --label-depth 6 --positions-per-game 32 \
  --workers 16 --eval handcrafted --openings tools/openings_random.txt
```

`--model FILE` overrides the default schema 4 model, `--frame-records N` sets
records per frame (default 16384), `--shard-bytes N` sets the shard size target
(default 64 MiB, 0 for one shard per run), and `--dedup none|frame|shard`
selects duplicate tracking within the new shard (default shard). Datagen streams
games in game-index order, so output does not depend on worker scheduling.
`tools/nnue/train_big.py` uses this path for its chunks, hardlinks shards into
a merged dataset, and runs `axcp bullet` to produce shuffled BulletFormat data.

## Models

Four models are committed. `axcp/models/default-v4.axcpm` (schema 4, SHA-256
`6818b9a5cca06cf2b96d259ce224e5a87a8d360d656fec316f78dc10c7857080`) is the
default for new datasets. It was trained on 331,002 sampled positions from
sequential self-play at depths 2 and 4, quiet-filtered play, and the older
Rudim candidate corpus. Schema 4 models are 96,598 bytes and carry the N,
occupancy, pieces, castling, en passant, score, result, mode, and result flag
tables. `axcp/models/default-v2.axcpm` (schema 2, SHA-256
`dea0436a1031de83750d5290e90c2bbfb56d435ceb14fe2aba72cd6f0cd5391c`) is the
default for schema 2 datasets and handles both three-column and two-column
records. It was trained on 487,508 sampled positions, with a quarter of them
stripped to two-column form. `axcp/models/default-v3.axcpm` (schema 3, SHA-256
`d33c312ff33a1ba85308b7431a3c7005428c9a99aa1b81302ecfb94e5aeecd28`) uses the
same frequency tables as schema 2 and adds the codec 2 original-FEN column; it
is selected automatically by `--preserve-fen`. `axcp/models/default-v1.axcpm`
(schema 1, SHA-256
`df1f2b4b42ebe20a8b0447feef053f3b105fbd2200629766cb33ccb0606f9c84`) stays
available for existing schema 1 datasets.

Train a new model on a sample of your corpus when the distribution changes (for
example different search depths or a different evaluator):

```bash
build/axcp/axcp model train --input build/nnue/selfplay.txt --output build/axcp-model.axcpm --limit 500000
build/axcp/axcp model inspect --model build/axcp-model.axcpm
build/axcp/axcp pack --input data.txt --dataset build/axcp-data --model build/axcp-model.axcpm
```

Schema 4 and schema 2 accept both `FEN | score | result` and `FEN | result`
input lines. Missing scores are stored as such and decoded back to two-column
lines. Use `model train --schema 1` when appending to an existing schema 1
dataset, which does not encode missing scores. A dataset keeps one schema id;
appending a shard from a different schema is rejected. Schema 4 does not carry
original-FEN metadata; `--preserve-fen` selects schema 3. Schema 3 accepts
two-column lines and carries the optional original-FEN metadata column. Metadata adds one
presence bit per record, seven fixed bits and two ULEB128 counters when
present, typically about three bytes per position; records without metadata
cost one bit. Canonical training fields and duplicate keys are unchanged, and
decoding a metadata record reproduces its original FEN, side, counters,
white-relative score, and result.

Shards reference their model by SHA-256, and a dataset can hold shards encoded
with different models of the same schema. `AXCP_MODEL` overrides the default
model path; the CLI also looks for the schema's default model relative to the
current directory or to the repository root above `build/axcp/`.

## Canonical records

AXCP records are evaluation keys, not reversible FENs. Black-to-move positions
are color-swapped and rank-flipped to white to move, with score and result
reflected. Halfmove and fullmove counters are dropped, castling rights that are
not possible from the piece placement are cleared, and en passant is kept only
when an adjacent pawn can capture. Decoding therefore emits positions with `w`
to move and `0 1` counters, keeping two-column records two-column. Feeding
decoded text back into `pack` reproduces the same canonical records.

## Layout

```
axcp/
  SPEC.md             format specification, updated before code changes
  README.md           this file
  sub-build.py        Ninja rules for the library, CLI, and tests
  include/axcp/       public headers
  src/                library sources and main.cpp
  tests/              core, container, and CLI tests
  models/             default-v1.axcpm through default-v4.axcpm
```

The library API is split by topic: `record` and `text` for canonicalization,
`model` for frequency tables and training, `sequence` for the schema 4 AXCP
planner and frame codec, `frame` for legacy column coding and schema dispatch,
`shard` for the container, `manifest` for dataset indexing, and `arithmetic`
for the coder. New codecs or columns should change `SPEC.md` first and bump the
schema or version in the specification and header constants together.
