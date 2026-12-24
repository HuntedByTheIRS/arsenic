# ARSP data format specification

This document is the specification for ARSP, a compressed and append-only
container for labeled chess positions. The implementation in this directory
must follow it. Change this document before changing the implementation.

## Purpose

ARSP stores training positions for networks such as TROXNNUE without keeping a
decompressed text copy on disk. A dataset is a directory of immutable shard
files plus a small manifest. Appending trains or downloads writes new shards
and updates the manifest; existing shard files are never decoded, rewritten, or
deleted.

The format targets datasets of millions to billions of positions. Positions
are stored as canonical evaluation keys, not as reversible FEN records, so
fields that do not affect evaluation are removed and the remaining board is
normalized to white to move. Schemas 1 through 3 compress columns inside a
frame with static arithmetic models shared by the whole shard. Schema 4 adds
the AXCP representation (Arithmetic eXtended Continuation Pack), which encodes
each frame as one arithmetic stream. AXCP stores anchor positions with a
learned chess-grammar model and stores later records as canonical legal-move
chains of one to four plies, so sequential games, filtered games, deduplicated
games, and independent positions share one format.

All multi-byte integers are little-endian unless stated otherwise.

## Files

- `.arsp` shard: immutable sealed sequence of frames with a footer directory.
- `.arspm` model: static frequency tables used to encode and decode frames.
- `manifest.json`: dataset index written as UTF-8 JSON.

## Canonical record

A record contains a position key, an optional score label, and a result label.
Input lines are either:

```
FEN | score | result
FEN | result
```

The FEN must have at least four fields. When present, the score is a signed
32-bit integer in white-relative centipawns. Two-column input has no score.
The result is white-relative: `1-0`, `0-1`, `1/2-1/2`, `draw`, or a decimal in
`[0, 1]`.

### Normalization

1. Parse the FEN placement, side to move, castling rights, and en passant
   square. Halfmove and fullmove fields are ignored.
2. If the side to move is black, transform the board by swapping piece colors
   and flipping ranks (`square(file, rank)` moves to `square(file, 7 - rank)`).
   Negate the score when present. Reflect the result value (`1 - value`).
   Castling rights swap sides: white kingside becomes black kingside, white
   queenside becomes black queenside, and the reverse. The en passant file is
   unchanged. After this step the canonical side to move is white.
3. Compute the feasible castling mask from the canonical board:
   - bit 0 (`K`, value 1): white king on e1 and white rook on h1;
   - bit 1 (`Q`, value 2): white king on e1 and white rook on a1;
   - bit 2 (`k`, value 4): black king on e8 and black rook on h8;
   - bit 3 (`q`, value 8): black king on e8 and black rook on a8.
   The canonical castling field is the transformed rights AND the feasible
   mask. Rights that cannot be carried out from the placement are dropped.
4. Compute the en passant candidate mask from the canonical board. On a
   white-to-move board, bit `f` (`0` to `7`) is set when:
   - rank index 4 (rank 5), file `f` holds a black pawn;
   - rank index 5 (rank 6), file `f` is empty;
   - rank index 4 (rank 5) holds a white pawn on file `f - 1` or `f + 1` when
     that file exists.
   The canonical en passant file is the input file when the input has an en
   passant square and that bit is in the candidate mask, and none otherwise.
5. The canonical en passant field is therefore either none or a file `0` to
   `7`. It never carries a rank.

The canonical record is not a reversible FEN. Decoding produces a position
with white to move, the canonical score when it was present, canonical result,
feasible castling rights, a candidate en passant file if present, and `0 1`
counters. Two-column input decodes as two-column text without a score.

Schema 3 records may additionally carry original-FEN metadata: original side
to move, raw castling rights before feasibility filtering, raw en passant
square, halfmove clock, and fullmove number. Scores and results remain stored
relative to the canonical side; text output with metadata present reconstructs
the original FEN and converts the score and result back to the original
white-relative values. Canonical board, castling, en passant, and duplicate
keys are unchanged.

### Board codes

Squares are numbered `rank * 8 + file`, with a1 = 0 and h8 = 63. Rank 0 is
rank 1 and file 0 is file a. Each square holds a code: `0` is empty and
`1..12` are `P N B R Q K p n b r q k` in that order.

The pieces column uses piece symbols `0..11`, equal to the board code minus
one: `0` is a white pawn and `11` is a black king. The piece type of a symbol
is `symbol % 6` (`0` pawn, `1` knight, `2` bishop, `3` rook, `4` queen,
`5` king) and the color is `symbol < 6` for white.

A position must have at most 32 pieces (`N`, the occupancy popcount, in
`0..32`) and at most the following counts per side: pawn 8, knight 10, bishop
10, rook 10, queen 9, king 1. Positions outside those limits are rejected.

### Result values

A result is stored as one of:

- loss: basis points `0`, text `0-1`;
- draw: basis points `5000`, text `1/2-1/2`;
- win: basis points `10000`, text `1-0`;
- probability: basis points `1..4999` or `5001..9999`, stored as a
  probability with a text form such as `0.2500`.

Decimal input is rounded to the nearest basis point (`value * 10000`).
Reflecting a result replaces basis points `b` with `10000 - b`; loss and win
therefore swap and a draw stays a draw. Text output prints exact results with
the tokens above and probabilities with four decimal places.

### Duplicate records

The format permits duplicate records. The canonical key for exact
deduplication is the canonical board placement together with the canonical
castling mask and en passant file; score presence, score, and result are not
part of the key. Encoders may drop records with a duplicate canonical key,
keeping the first occurrence. Readers must not assume records are unique.

## Shard container

A shard file is laid out as a 64-byte header, one or more frames, a frame
directory, and a 32-byte trailer. Offsets are byte offsets from the start of
the file.

### Shard header (64 bytes)

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | magic `ARSP` |
| 4 | 2 | format version, `1` |
| 6 | 2 | header bytes, `64` |
| 8 | 2 | schema id, `1` or `2` |
| 10 | 2 | flags, `0` |
| 12 | 4 | nominal frame record count |
| 16 | 8 | shard id (opaque, nonzero) |
| 24 | 32 | SHA-256 of the model file used by every frame |
| 56 | 8 | reserved, `0` |

The nominal frame record count is informational. A reader must use the record
count stored in each frame directory entry and frame header. The shard schema
id must equal the schema id of the referenced model file.

### Frame

A frame is independently decodable in one pass with one model. Its layout is:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | frame bytes, including this header and all payloads |
| 4 | 4 | record count, at least 1 |
| 8 | 2 | column count, `1` for schema 4, `5` for schemas 1 and 2, `6` for schema 3 |
| 10 | 2 | flags, `0` |
| 12 | `8 * column_count` | column descriptors, 8 bytes each |
| `12 + 8 * column_count` | variable | column payloads in descriptor order |

Each column descriptor is:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 1 | column id |
| 1 | 1 | codec id |
| 2 | 2 | reserved, `0` |
| 4 | 4 | stored payload bytes |

Schemas 1 and 2 have exactly five columns, written and stored in this order:

| Column id | Name | Codec id |
|---:|---|---:|
| 1 | occupancy | 1 |
| 2 | pieces | 1 |
| 3 | meta | 1 |
| 4 | score | 1 |
| 5 | result | 1 |

Schema 3 has those five columns followed by:

| Column id | Name | Codec id |
|---:|---|---:|
| 6 | original FEN | 2 |

Schema 4 has one column:

| Column id | Name | Codec id |
|---:|---|---:|
| 1 | AXCP sequence stream | 3 |

The payloads follow the descriptors in the same order. A column with no
symbols may have a stored length of zero. `frame_bytes` must equal the frame
header size plus the sum of stored bytes.

Codec `1` is the static arithmetic codec described below. Codec `2` is the raw
metadata codec used only by schema 3 column 6. Codec `3` is the AXCP sequence
codec used only by schema 4 column 1. Any other codec id is unsupported in
version 1. Every schema 4 frame is independent: record 0 is an anchor, so a
game split across frames pays one anchor position at the start of each frame.

### Directory and trailer

After the last frame, the frame directory holds one 16-byte entry per frame in
file order:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | frame file offset |
| 8 | 4 | frame bytes |
| 12 | 4 | record count |

The 32-byte trailer follows the directory:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | total record count |
| 8 | 4 | frame count |
| 12 | 4 | flags, `0` |
| 16 | 8 | directory offset |
| 24 | 8 | end magic `ARSPEND\0` (bytes `41 52 53 50 45 4e 44 00`) |

A shard must contain at least one frame. The first frame starts at offset 64.
Frames are contiguous and appear in directory order. The directory offset is
`64 + sum(frame bytes)` and the file size is
`directory offset + 16 * frame count + 32`. A file without a valid trailer is
not a sealed shard and must be rejected.

### Shard integrity

The manifest stores the SHA-256 of each complete shard file. Verification
tools and downloaders check it before treating a shard as trusted. Decoders
validate the header, trailer, directory, model hash, and frame records without
rehashing whole files on the hot path.

Structural validation also checks every field above, including reserved
fields, sizes, frame offsets, and record totals.

## Model file

A model file carries the complete static frequency tables for one model and
schema. It is shared by any number of shards and is identified by the SHA-256
of its complete bytes.

### Header (64 bytes)

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | magic `ARSM` |
| 4 | 2 | model version, `1` for schema 1, `2` for schema 2, `3` for schema 3, `4` for schema 4 |
| 6 | 2 | schema id, `1`, `2`, `3`, or `4` |
| 8 | 2 | normalization total, `32768` |
| 10 | 2 | flags, `0` |
| 12 | 12 | six `uint16` material values for pawn, knight, bishop, rook, queen, king |
| 24 | 4 | table entry count, `97667` for schema 1, `97800` for schema 2 or 3, `48267` for schema 4 |
| 28 | 4 | reserved, `0` |
| 32 | 32 | reserved, all zero |

The default material values are `100, 320, 330, 500, 900, 0`. The sum of the
six material values must not exceed `65535`, which keeps every score residual
within 33 zigzag bits.

### Frequency tables

Schema 1 uses model version 1 and `97667` `uint16` frequencies in this fixed
order:

| Table | Rows | Symbols per row | Entry count |
|---|---:|---:|---:|
| N | 1 | 33 | 33 |
| occupancy | `8 * 33 = 264` | 256 | 67584 |
| pieces | `64 * 33 = 2112` | 12 | 25344 |
| castling | 16 | 16 | 256 |
| en passant | 256 | 9 | 2304 |
| score | 1 | 34 | 34 |
| result | `33 * 16 = 528` | 4 | 2112 |

Schema 2 uses model version 2 and `97800` `uint16` frequencies in this fixed
order:

| Table | Rows | Symbols per row | Entry count |
|---|---:|---:|---:|
| N | 1 | 33 | 33 |
| occupancy | `8 * 33 = 264` | 256 | 67584 |
| pieces | `64 * 33 = 2112` | 12 | 25344 |
| castling | 16 | 16 | 256 |
| en passant | 256 | 9 | 2304 |
| score | 1 | 35 | 35 |
| result | `33 * 17 = 561` | 4 | 2244 |

Schema 3 uses model version 3 with the same tables and entry count as schema
2, because column 6 uses codec 2 and reads no frequency rows.

Schema 4 uses model version 4 and `48267` `uint16` frequencies in this fixed
order:

| Table | Rows | Symbols per row | Entry count |
|---|---:|---:|---:|
| N | 1 | 33 | 33 |
| occupancy | `64 * 33 * 4 = 8448` | 2 | 16896 |
| pieces | `64 * 33 = 2112` | 12 | 25344 |
| castling | 16 | 16 | 256 |
| en passant | 256 | 9 | 2304 |
| score | `1 + 4 * 8 = 33` | 35 | 1155 |
| result | `33 * 17 = 561` | 4 | 2244 |
| mode | `5 * 5 = 25` | 5 | 25 |
| result flag | `5 * 2 = 10` | 2 | 10 |

Every row must sum exactly to `32768`, and every frequency must be at least
`1`. A schema 1 model file is exactly `64 + 97667 * 2 = 195398` bytes. Schema 2
and schema 3 model files are exactly `64 + 97800 * 2 = 195664` bytes. Schema 4
model files are exactly `64 + 48267 * 2 = 96598` bytes.

## Static arithmetic codec

Codec `1` encodes each column as one arithmetic-coded bitstream. It uses the
classic 32-bit arithmetic coder with bits emitted most significant first. The
model supplies a frequency row for every symbol. Allowed symbols can be
masked by the decoder state, in which case the encoder and decoder both
compute the cumulative totals over the allowed symbols only.

### Arithmetic coder

State is `low = 0`, `high = 0xFFFFFFFF`, and a pending underflow counter. For
a symbol with frequency `f`, cumulative frequency `c` among allowed symbols,
and allowed total `t`, with `0 <= c < c + f <= t <= 32768`:

```
range = high - low + 1
high = low + (range * (c + f)) / t - 1
low  = low + (range * c) / t
```

The coder then renormalizes until the interval does not fall entirely in one
half or straddle the middle quarter. With top bit 31, half `0x80000000`,
quarter `0x40000000`, and upper quarter `0xC0000000`:

- if `high < half`: emit bit `0` followed by pending bits `1`, then shift
  both bounds left one bit and set the low bit of `high` to 1;
- else if `low >= half`: emit bit `1` followed by pending bits `0`, subtract
  half from both bounds, shift left one bit, and set the low bit of `high` to
  1;
- else if `low >= quarter` and `high < 3 * quarter`: increment pending, subtract
  the quarter from both bounds, shift left one bit, and set the low bit of
  `high` to 1;
- otherwise stop.

The bounds stay within 32 bits. To finish, increment pending once and emit
bit `0` followed by pending `1` bits when `low < quarter`, otherwise emit bit
`1` followed by pending `0` bits. The final byte is padded with zero bits.

The decoder initializes its 32-bit `code` from the first 32 bits of the
stream, treating bits past the payload end as zero. To find a symbol it
computes:

```
value = ((code - low + 1) * t - 1) / (high - low + 1)
```

and picks the allowed symbol whose cumulative interval contains `value`. It
then applies the same interval update and renormalization as the encoder,
reading one bit into the bottom of `code` for each left shift.

Uniform raw bits are encoded with the same coder using total `2` and
cumulative intervals `[0, 1)` for bit 0 and `[1, 2)` for bit 1. Multi-bit
values are written most significant bit first.

### Symbol encoding rules

Every column encodes exactly `record_count` records in order. Columns are
decoded in column id order and later columns may depend on earlier ones.

#### Column 1, occupancy

For each record:

1. Let `N` be the occupancy popcount. Encode `N` with the N row, symbol
   `0..32`.
2. Set `remaining = N`. For rank `r = 0` to `7`:
   - let `byte` be occupancy bits for that rank, with file 0 in bit 0;
   - context row is `r * 33 + remaining`;
   - allowed symbols are bytes whose popcount is at most `remaining`;
   - encode `byte` with that row;
   - subtract `popcount(byte)` from `remaining`.

The decoder mirrors this, filling the occupancy bitboard. After rank 7,
`remaining` must be `0`.

#### Column 2, pieces

For each record, visit occupied squares in ascending square order `0..63`.
Maintain `used[12]` initialized to zero for the record. For each occupied
square:

- piece symbol is the board code minus one, `0..11`;
- context row is `square * 33 + N`;
- line item is allowed when `used[symbol]` is below the cap for that symbol:
  pawns (`0`, `6`) 8, knights (`1`, `7`) 10, bishops (`2`, `8`) 10, rooks
  (`3`, `9`) 10, queens (`4`, `10`) 9, kings (`5`, `11`) 1;
- encode the symbol with that row, then increment `used[symbol]`.

The decoder knows the occupied squares and `N` from column 1 and fills the
board.

#### Column 3, meta

For each record, after the board is known:

1. Compute the feasible castling mask `feasible` from the board. If
   `feasible` is zero, encode nothing and set castling to zero. Otherwise let
   `k = popcount(feasible)` and build the symbol by walking bits `0..3` in
   increasing order and keeping only feasible bits. The first kept bit is
   symbol bit 0, the next is symbol bit 1, and so on; a kept bit contributes
   the matching bit of the record's castling field. Allowed symbols are
   `0 .. (1 << k) - 1`. Encode with context row `feasible` in the castling
   table.
2. Compute the en passant candidate mask `mask`. If `mask` is zero, encode
   nothing and set en passant to none. Otherwise the symbol is `0` for none
   or `file + 1` for a candidate file. Allowed symbols are `0` and every
   `f + 1` whose bit `f` is set in `mask`. Encode with context row `mask` in
   the en passant table.

#### Column 4, score

For each record, after the board is known:

1. Compute `material`, the sum over occupied squares of white piece values
   minus black piece values from the model's material table. The king value
   is included in the table and is normally zero.
2. In schema 1 a score is always present. In schema 2 the score may be absent:
   encode symbol `34` with the score row and emit no further score symbols.
3. For a present score, let `residual = score - material` in 64-bit signed
   arithmetic. Map it to an unsigned zigzag value `z`: `2 * residual` when
   nonnegative, otherwise `-2 * residual - 1`.
4. Let `k` be the bit length of `z` (`0` when `z == 0`), in `0..33`. Encode `k`
   with the score row, symbol `0..33`.
5. When `k > 0`, encode the low `k - 1` bits of `z`, most significant bit
   first, using uniform raw bits. The leading one bit is implicit.

The decoder reconstructs `z`, unzigzags it, adds `material`, and rejects a
score outside the signed 32-bit range or a `k` outside `0..33`. Schema 1
always has a score, while schema 2 decodes symbol `34` as an absent score and
leaves no score on the record.

#### Column 5, result

For each record, after the score is known, compute the result context. For
schema 1 the score is always present: let `bucket` be
`clamp(floor(score / 128), -8, 7) + 8` in `0..15`, and use context row
`N * 16 + bucket`. For schema 2 the bucket is computed the same way when a
score is present, or is `16` when the score is absent; the context row is
`N * 17 + bucket` in `0..560`. Use floor division for negative scores. Encode
the result symbol: `0` loss, `1` draw, `2` win, `3` probability, using the
result table. When the symbol is `3`, encode the basis point value `1..9999`
as a 16-bit uniform raw value. The decoder rejects an escape value outside
`1..9999`.

#### Column 6, original FEN (schema 3, codec 2)

The payload is a raw bitstream written most significant bit first, padded with
zero bits to a byte boundary. It encodes records in order. A decoder rejects
truncated fields and consumes padding bits only after the last record.

For each record:

1. One presence bit. When zero, no further fields are written for that record
   and the record has no original-FEN metadata.
2. One side bit: `0` for white to move, `1` for black to move.
3. Four bits of the raw castling rights value, most significant bit first:
   bit 0 is `K`, bit 1 is `Q`, bit 2 is `k`, and bit 3 is `q`, matching the
   canonical castling bit assignment.
4. Seven bits: `0` for no en passant square, otherwise the original square
   index plus one (`1..64`).
5. Halfmove clock as an unsigned LEB128 varint: repeated bytes of seven
   little-endian payload bits plus a continuation bit in bit 7, least
   significant group first, at most five bytes for a 32-bit value.
6. Fullmove number in the same unsigned LEB128 form.

When decoding text, a record with metadata reconstructs the original board by
applying the canonical black-to-move transform again and emits its original
side, raw castling field, raw en passant square, halfmove clock, and fullmove
number. The score is negated and the result basis reflected back when the
original side was black. Records without metadata format as canonical records.

## Schema 4 AXCP sequence codec

Codec `3` encodes all records of a schema 4 frame in order into one arithmetic
stream using the 32-bit coder from codec `1`. Each record has a mode symbol,
a position payload, a score label, and a result label. The first record in a
frame is always an anchor and writes no mode symbol. Every later record writes
a mode symbol in `0..4`: `0` is an anchor, and `1..4` means the position is
reached from the previous record's canonical position by that many legal
canonical plies.

### Mode coding

Mode symbols use an adaptive five-symbol model per previous mode. There are
five context rows indexed by the previous record's mode. A row starts with
counts `max(1, frequency / 256)` using integer division of the model mode row.
A symbol is arithmetic coded with cumulative intervals over the current counts,
then its count is incremented. Whenever the row total exceeds `8192`, every
count is replaced with `max(1, count / 2)`. The row used for a record is the
mode of the previous record; after record 0 the previous mode is `0`. The mode
rows are initialized and updated identically by encoder and decoder, so frames
adapt to sequential, filtered, shuffled, or mixed data without changing the
model file.

### Anchor positions

An anchor encodes the canonical position exactly like schema 2's occupancy,
pieces, and meta columns, with a square-wise occupancy model:

1. Encode `N` with the N row, symbol `0..32`.
2. Set `remaining = N`. For square `s = 0` to `63`, while `remaining > 0`:
   - if `remaining == 64 - s`, the remaining squares are all occupied, so stop
     without writing symbols;
   - let `left` be 1 when `s` has a file above 0 and square `s - 1` is occupied,
     otherwise 0;
   - let `down` be 1 when `s >= 8` and square `s - 8` is occupied, otherwise 0;
   - context row index is `((s * 33 + remaining) * 4) + left * 2 + down`;
   - encode the occupancy bit with that two-symbol row and subtract it from
     `remaining`.
3. For each occupied square in ascending order, encode the piece symbol
   (`0..11`) with row `square * 33 + N`, masking symbols whose count already
   reached its cap: `8, 10, 10, 10, 9, 1` for pawn, knight, bishop, rook,
   queen, king.
4. Encode castling and en passant exactly as schema 2's meta column.

### Continuation links

A link applies canonical legal moves. For a canonical record `C` and a legal
move `m` of `C` (white to move, canonical castling and en passant), let
`O = apply(C, m)`, which has black to move. Define `T` as swap piece colors and
flip ranks: `next.board[s] = swap_color(O.board[s xor 56])`. Next castling is
the side-swapped castling rights of `O` intersected with the feasible castling
mask of `next.board`. Next en passant is `none`, except when `m` is a pawn
double push and the target file is set in `ep_candidate_mask(next.board)`, in
which case it is that file. The link transition `F(C, m)` is the record with
that board, castling, and en passant.

For a link of length `g` in `1..4`, the encoder writes `g` uniform move
indices. At each step it sorts the legal moves of the current canonical
position by the move's raw encoding ascending, then arithmetic codes the
chosen index as a uniform symbol over the legal move count using total `n` and
interval `[index, index + 1)`. The decoder regenerates the same sorted legal
moves and applies the indexed move to reach the next canonical state. The
encoder chooses the smallest `g` with a legal path whose final board, castling,
and en passant match the target record; if no path in `1..4` matches, it emits
an anchor. Move sequences are not stored as coordinates, so the decoder never
searches.

### Score labels

Let `mode` be the record's mode and `prev` the previous decoded record. The
score row index is `0` when `mode == 0` or `prev` has no score; otherwise it is
`1 + (mode - 1) * 8 + min(floor(abs(prev.score) / 256), 7)`.

A present score has prediction equal to `material_balance(board, material)`
when the row is `0`, `-prev.score` when `mode` is odd, and `prev.score` when
`mode` is even. The score symbol is the bit length `0..33` of the zigzag of
`score - prediction`, or `34` when the score is absent. When the bit length is
greater than `1`, the low `bit_length - 1` bits follow most significant bit
first using raw bits; higher bit lengths use the same leading-one convention
as codec `1`.

### Result labels

For an anchor, the result is encoded exactly as schema 2's result column: the
context is `N * 17 + bucket`, where `bucket` is the score bucket of the record
score or `16` when the score is absent, and symbols `0..3` mean loss, draw,
win, and probability with a 16-bit basis value in `1..9999`.

For a link of length `g`, the predicted result basis is `10000 - prev.basis`
when `g` is odd and `prev.basis` when `g` is even. Encode a two-symbol flag
with the result flag row for `g`: `0` means the predicted result, and `1` means
a full result follows using the anchor result rules above.

Decoders reject out-of-range modes, piece counts, piece usage, occupancy
counts, score bit lengths, scores outside signed 32-bit, result bases above
`10000`, and invalid probability escapes, and validate every decoded record
before returning it.

## Dataset manifest

A dataset is a directory containing `manifest.json` and the files it names.
Paths are relative to the dataset directory and use `/` separators.

Version 1 stores every shard entry inline:

```json
{
  "format": "arsp",
  "version": 1,
  "schema_id": 2,
  "models": [
    {
      "file": "models/<sha256>.arspm",
      "sha256": "<64 lowercase hex>",
      "bytes": 195664
    }
  ],
  "shards": [
    {
      "file": "shards/shard-<16 hex>.arsp",
      "sha256": "<64 lowercase hex>",
      "bytes": 73400320,
      "positions": 4900000,
      "frames": 300,
      "shard_id": "<16 lowercase hex>",
      "model": "<model sha256 hex>"
    }
  ],
  "positions": 4900000
}
```

Version 2 replaces the inline shard list with immutable shard pages. The
manifest carries a `shard_pages` array of page descriptors. Each descriptor
names a JSON page file relative to the dataset directory, its SHA-256 and byte
size, and the number of shards and positions the page holds:

```json
{
  "format": "arsp",
  "version": 2,
  "schema_id": 2,
  "models": [
    {
      "file": "models/<sha256>.arspm",
      "sha256": "<64 lowercase hex>",
      "bytes": 195664
    }
  ],
  "shard_pages": [
    {
      "file": "index/shard-page-000001.json",
      "sha256": "<64 lowercase hex>",
      "bytes": 42150,
      "shards": 128,
      "positions": 6400000
    }
  ],
  "positions": 6400000
}
```

A page file uses this layout:

```json
{
  "format": "arsp-shard-page",
  "version": 1,
  "schema_id": 2,
  "shards": [
    {
      "file": "shards/shard-<16 hex>.arsp",
      "sha256": "<64 lowercase hex>",
      "bytes": 73400320,
      "positions": 4900000,
      "frames": 300,
      "shard_id": "<16 lowercase hex>",
      "model": "<model sha256 hex>"
    }
  ],
  "positions": 4900000
}
```

Rules:

- `format` is `arsp`, `version` is `1` or `2`, and `schema_id` is one of the
  supported schema ids. Version 2 requires `shard_pages`; version 1 requires
  `shards`. Downloaders that build a local dataset directory write a version 1
  manifest by joining the pages.
- A manifest has one schema id, and every model and shard it names uses that
  schema. Model `bytes` is `195398` for schema 1, `195664` for schema 2 or 3,
  and `96598` for schema 4. Appending shards with a different schema requires a
  new dataset.
- Every shard names a model sha256 present in `models`. A dataset may hold
  shards produced with more than one model of the same schema; appending with a
  new model adds a model entry and leaves old shards untouched.
- Shard files are content-addressed by sha256 in the manifest. When merging
  two manifests, shard entries with the same sha256 refer to the same sealed
  file and are included once.
- `positions` equals the sum of shard `positions`, which equals the sum of
  frame record counts. In a version 2 page, `positions` equals the sum of its
  shard entries, and each page descriptor's `shards` and `positions` match the
  page file it names. Readers verify the page file SHA-256 and byte count.
- `shard_id` matches the shard header field when the entry is added.
- Writers update the manifest atomically by writing a temporary file and
  renaming it over `manifest.json`. Sealed page files are immutable; only the
  last page in a growing dataset may change. Readers ignore unknown JSON
  fields.

### Shard provenance metadata

Shard entries in a version 1 manifest and in a version 2 page may carry
optional provenance fields copied from the self-play batch that produced the
shard:

- `recipe_sha256`: lowercase hex SHA-256 of the canonical recipe JSON, or the
  empty string when unknown;
- `openings_sha256`: lowercase hex SHA-256 of the openings file, or the empty
  string when unknown;
- `worker_version`: contributor worker version string;
- `contributor`: contributor account name;
- `created_at`: numeric Unix timestamp for the completed batch, which may be
  fractional.

The fields are optional metadata. They do not change the shard binary, shard
identity, checksums of shard files, or the manifest version. Writers populate
them when the producing batch is known, including during a one-time index
rebuild of an older version 2 manifest that predates provenance. A rebuild may
rewrite page files to add the fields and update their page descriptors, but it
leaves shard files untouched. Readers ignore fields they do not recognize,
including these provenance fields.

## Workflow rules

### Appending

Adding positions never rewrites an existing shard. A writer creates new shard
files, seals them with a footer, copies the model file into the dataset if its
sha256 is not already present, and then appends manifest entries atomically.
If a process stops between sealing a shard and updating the manifest, the
sealed shard is simply unreferenced; no existing data is damaged. A partial
shard without a trailer is ignored.

### Downloading

Downloaders fetch the model files and sealed shards named by a manifest,
verify each SHA-256 and byte count, store them at their relative paths, and
write the manifest atomically. Shards already present with the matching hash
are skipped. No download step decompresses positions to disk.

### Reading

A shard can be read frame by frame through the footer directory. Decoding one
frame needs only the shard header's model and the frame bytes. Training tools
shuffle frame ids and records inside a frame without materializing a
decompressed copy of the dataset.

## Versioning

Format version 1 defines schema 1 (model version 1), schema 2 (model version
2), schema 3 (model version 3), schema 4 (model version 4), and codecs `1`,
`2`, and `3`. Schema 2 adds optional missing scores for two-column input.
Schema 3 adds an optional column 6 with codec 2 that preserves the original FEN
side, raw castling rights, raw en passant square, halfmove clock, and fullmove
number for records that need a lossless FEN, while canonical board, castling,
and en passant fields stay unchanged for evaluation and deduplication. Schema 4
is the AXCP sequence representation: it stores one arithmetic stream per frame
with adaptive modes, anchors, legal-move links of up to four canonical plies,
predicted score residuals, and chained results. New writers use schema 4 unless
`--preserve-fen` or a schema 3 model is requested; readers support all four
schemas. Readers reject any unknown format version, schema, model version,
codec id, or nonzero reserved field. Adding a codec, column, schema field, or
container field requires a specification change and a version or schema bump.
Schema 4 frames use column count `1` and codec `3`; the frame descriptor's
reserved fields remain available for future codecs after the specification is
updated.
