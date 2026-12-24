# axcp

Rust bindings for AXCP, the compressed append-only container used by Arsenic for labeled chess positions.

This crate wraps the C++ AXCP implementation and compiles it from source. It needs a C++23 compiler at build time.

## High-level operations

The root API and the `high` module provide dataset and model operations:

```rust
use axcp::{pack_lines, Dataset, Model, PackOptions, Schema};

fn main() -> axcp::Result<()> {
    let model = Model::default_for_schema(Schema::V4)?;
    let lines = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1 | -15 | 0-1",
    ];
    let stats = pack_lines("dataset", lines, &model, PackOptions::default())?;
    assert_eq!(stats.appended_positions, 2);

    let dataset = Dataset::open("dataset")?;
    let records = dataset.read_all()?;
    assert_eq!(records.len(), 2);
    dataset.verify()?;
    Ok(())
}
```

`ModelTrainer` builds a model from records or text lines. `DatasetWriter` appends records and text lines incrementally. `Dataset` loads a manifest, iterates records, writes decoded text, and verifies file checksums and frame contents.

## Low-level operations

The `low` module exposes the layer used for performance-sensitive work. Records are plain `#[repr(C)]` values and batches cross the FFI boundary once per call.

```rust
use axcp::low::{decode_frame, encode_frame, parse_line, Model, Schema};

fn main() -> axcp::Result<()> {
    let model = Model::default_for_schema(Schema::V4)?;
    let records: Vec<axcp::Record> = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1 | -15 | 0-1",
    ]
    .iter()
    .map(|line| parse_line(line))
    .collect::<axcp::Result<_>>()?;

    let frame = encode_frame(&records, &model)?;
    let decoded = decode_frame(&frame, &model)?;
    assert_eq!(decoded.len(), records.len());
    Ok(())
}
```

The low-level layer includes:

- `Record` parsing, formatting, validation, and BulletFormat conversion.
- Schema-dispatched and schema 4 sequence frame encoding and decoding.
- `ShardWriter` and `ShardReader` over sealed shard files.
- Shard header serialization and parsing.
- `Model` serialization, file loading, hashing, and model training.
- SHA-256 helpers.

## Model files

The four default models included in the repository are embedded in the crate, so `Model::default_for_schema` works without files on disk. `Model::from_file` and `Model::from_bytes` load custom models.

## Format details

`axcp/SPEC.md` in the repository is the format specification. Schema 4 is the default for new datasets. Schemas 1 through 3 remain readable.

## License

BSD-3-Clause. See `LICENSE`.
