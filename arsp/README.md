# ARSP position storage

ARSP is an append-only compressed container for labeled chess positions.
`arsp/SPEC.md` is the authoritative format specification. This directory holds
the C++ library, the `arsp` command line tool, tests, and the default model.

## Why

The datagen text format stores about 67 bytes per position as `FEN | score |
result`. Even gzipped text is about 24 bytes per position once a shuffled
dataset is compressed, and the current download flow expands shards into one
large text file. At a few billion positions that text file takes hundreds of
gigabytes.

ARSP stores canonical evaluation keys in columnar frames compressed with static
arithmetic models. It keeps shards compressed and immutable, so appending
writes a new shard and updates a small manifest, and reading decodes one frame
at a time with constant memory.

Measured on 200,000 shuffled positions from
`build/nnue/big/merged.txt` with `arsp/models/default-v2.arspm`, frame size
16384:

- 2,153,443 bytes total, 10.77 bytes per position.
- Pack from text: 2.41 s, about 83,000 positions per second, including FEN
  parsing, canonicalization, and compression.
- Decode to canonical text: 2.47 s, about 81,000 positions per second.
- Verification with full SHA-256 and decode: 2.29 s.

Frame workers parallelize the arithmetic coding while preserving frame order.
On a 200,000-line sample from the same file (199,987 positions after frame
deduplication), `--jobs 8` on a 20-thread machine changed pack from 2.45 s to
0.64 s, decode from 2.47 s to 0.44 s, and verify from 2.30 s to 0.41 s.
`--jobs 1` uses the single-thread path, and `--dedup shard` stays single-threaded
so shard boundaries keep the exact sequential deduplication scope.

At 10.8 bytes per position, a billion positions is about 10.8 GB and three
billion is about 32 GB. The model file adds 195,664 bytes once per dataset.

## Build and test

```bash
python3 build.py arsp            # builds build/arsp/arsp
python3 build.py test            # includes the arsp test executables
python3 build.py --check         # syntax and warnings for arsp as well
```

To rebuild and run only the ARSP tests after a build configuration exists:

```bash
python3 build.py arsp -j4
ninja -C build arsp-test
```

The tests cover the arithmetic coder, text canonicalization, model training and
roundtrip, frame roundtrip, shard and manifest structure, dataset writer
streaming and deduplication, corruption rejection, and the CLI flow for pack,
append, decode, inspect, and verify, including parallel frame workers.

## Quick start

```bash
# Create a dataset from datagen text lines (FEN | score | result).
build/arsp/arsp pack --input build/nnue/selfplay.txt --dataset build/arsp-data

build/arsp/arsp inspect --dataset build/arsp-data
build/arsp/arsp verify --dataset build/arsp-data
build/arsp/arsp decode --dataset build/arsp-data --out build/nnue/selfplay.canon.txt

# Convert straight to 32-byte BulletFormat records without text intermediates.
build/arsp/arsp bullet --dataset build/arsp-data --output build/nnue/selfplay.data --shuffle-seed 1

# Append more positions: this seals a new shard and leaves old shards untouched.
build/arsp/arsp pack --input build/nnue/more.txt --dataset build/arsp-data
```

`arsp bullet` writes the same BulletFormat records as `bullet_data.py`
followed by `arsenic-bullet convert`. Two-column records without scores use
the same WDL-scale conversion as `bullet_data.py`. `--shuffle-seed N` shuffles
frame order and records within each frame deterministically using constant
memory, so it can replace a separate full-file shuffle copy. BulletFormat
stores a signed 16-bit score and clamps every label to `[-10000, 10000]`, so
raw mate scores near +/-30000 become exactly +/-10000 in `.data` files. Use
`arsp decode` text when validation needs the raw mate scores, or pass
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

`build/datagen/datagen --format arsp --out DIR` writes an ARSP dataset directly
from self-play games. `--out` is a dataset directory; if it already exists,
datagen appends a new shard rather than replacing old ones.

```bash
python3 build.py --release --native datagen
build/datagen/datagen --out build/nnue/selfplay.arsp --format arsp \
  --games 3200 --depth 4 --label-depth 6 --positions-per-game 32 \
  --workers 16 --eval handcrafted --openings tools/openings_random.txt
```

`--model FILE` overrides the default schema 2 model, `--frame-records N` sets
records per frame (default 16384), `--shard-bytes N` sets the shard size target
(default 64 MiB, 0 for one shard per run), and `--dedup none|frame|shard`
selects duplicate tracking within the new shard (default shard). Datagen streams
games in game-index order, so output does not depend on worker scheduling.
`tools/nnue/train_big.py` uses this path for its chunks, hardlinks shards into
a merged dataset, and runs `arsp bullet` to produce shuffled BulletFormat data.

## Models

Three models are committed. `arsp/models/default-v2.arspm` (schema 2, SHA-256
`f16d10ee5dcc1a68a436532a94deeca3331dfb743087893ed312151170683854`) is the
default for new datasets and handles both three-column and two-column records.
It was trained on 487,508 sampled positions, with a quarter of them stripped
to two-column form. `arsp/models/default-v3.arspm` (schema 3, SHA-256
`19aa5338200e2e65d889ef84c6f966b5599f708fe5a511b268d6ae67a4fd393c`) uses the
same frequency tables as schema 2 and adds the codec 2 original-FEN column; it
is selected automatically by `--preserve-fen`. `arsp/models/default-v1.arspm`
(schema 1, SHA-256
`503cf78388a2ab499b86c617119a6e968fed21e61d04d29c63dd856d2964a17a`) stays
available for existing schema 1 datasets.

Train a new model on a sample of your corpus when the distribution changes (for
example different search depths or a different evaluator):

```bash
build/arsp/arsp model train --input build/nnue/selfplay.txt --output build/arsp-model.arspm --limit 500000
build/arsp/arsp model inspect --model build/arsp-model.arspm
build/arsp/arsp pack --input data.txt --dataset build/arsp-data --model build/arsp-model.arspm
```

Schema 2 accepts both `FEN | score | result` and `FEN | result` input lines.
Missing scores are stored as such and decoded back to two-column lines. Use
`model train --schema 1` when appending to an existing schema 1 dataset, which
does not encode missing scores. A dataset keeps one schema id; appending a
shard from a different schema is rejected. Schema 3 also accepts two-column
lines and carries the optional original-FEN metadata column. Metadata adds one
presence bit per record, seven fixed bits and two ULEB128 counters when
present, typically about three bytes per position; records without metadata
cost one bit. Canonical training fields and duplicate keys are unchanged, and
decoding a metadata record reproduces its original FEN, side, counters,
white-relative score, and result.

Shards reference their model by SHA-256, and a dataset can hold shards encoded
with different models of the same schema. `ARSP_MODEL` overrides the default
model path; the CLI also looks for the schema's default model relative to the
current directory or to the repository root above `build/arsp/`.

## Canonical records

ARSP records are evaluation keys, not reversible FENs. Black-to-move positions
are color-swapped and rank-flipped to white to move, with score and result
reflected. Halfmove and fullmove counters are dropped, castling rights that are
not possible from the piece placement are cleared, and en passant is kept only
when an adjacent pawn can capture. Decoding therefore emits positions with `w`
to move and `0 1` counters, keeping two-column records two-column. Feeding
decoded text back into `pack` reproduces the same canonical records.

## Layout

```
arsp/
  SPEC.md             format specification, updated before code changes
  README.md           this file
  sub-build.py        Ninja rules for the library, CLI, and tests
  include/arsp/       public headers
  src/                library sources and main.cpp
  tests/              core, container, and CLI tests
  models/             default-v1.arspm and default-v2.arspm
```

The library API is split by topic: `record` and `text` for canonicalization,
`model` for frequency tables and training, `frame` for column coding, `shard`
for the container, `manifest` for dataset indexing, and `arithmetic` for the
coder. New codecs or columns should change `SPEC.md` first and bump the schema
or version in the specification and header constants together.
