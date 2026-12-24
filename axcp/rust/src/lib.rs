//! Rust bindings for AXCP, a compressed append-only container for labeled
//! chess positions.
//!
//! The crate exposes two layers:
//!
//! - High-level dataset and model operations at the crate root (also in
//!   [`high`]): packing text lines, reading and verifying datasets, training
//!   models, and working with [`Record`] values.
//! - Performance-oriented batch operations in [`low`]: frame encoding and
//!   decoding, shard readers and writers, model serialization, text
//!   canonicalization, BulletFormat conversion, and hashing.
//!
//! The crate compiles the C++ AXCP library from source and requires a C++23
//! compiler at build time. Default schema 1 through 4 models are embedded.

#[allow(dead_code)]
mod ffi;

mod dataset;
mod error;
mod frame;
mod hash;
mod manifest;
mod model;
mod record;
mod shard;

pub use error::{AxcpError, Result};

pub use high::*;

/// High-level dataset and model operations.
pub mod high {
    pub use crate::dataset::{
        decode_dataset, pack_lines, read_dataset, verify_dataset, Dataset, DatasetInfo,
        DatasetRecords, DatasetWriter, DedupMode, PackOptions, PackStats, VerifyReport,
        DEFAULT_FRAME_RECORDS, DEFAULT_SHARD_BYTES,
    };
    pub use crate::manifest::{Manifest, ModelEntry, ShardEntry};
    pub use crate::model::{Model, ModelTrainer, Schema};
    pub use crate::record::Record;
}

/// Low-level performance-oriented operations.
pub mod low {
    pub use crate::frame::{
        decode_frame, decode_frame_into, decode_sequence_frame, encode_frame, encode_frame_into,
        encode_sequence_frame, find_sequence_mode,
    };
    pub use crate::hash::{hex_encode, sha256, sha256_file};
    pub use crate::model::{Model, ModelTrainer, Schema};
    pub use crate::record::{
        encode_bullet_record, encode_bullet_records, format_fen, format_text_line, parse_line,
        record_supported_by_schema, validate_record, Record,
    };
    pub use crate::shard::{
        parse_shard_header, serialize_shard_header, FrameDirectoryEntry, ShardHeader, ShardReader,
        ShardWriter,
    };
}
