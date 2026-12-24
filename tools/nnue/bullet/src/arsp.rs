//! Native ARSP dataset loader for the Bullet trainer.
//!
//! The loader scans an ARSP dataset manifest, model files, and shard
//! directories once, then streams decoded `ChessBoard` records from worker
//! threads. Frame jobs are prefetched through bounded channels, and decoded
//! records pass through a bounded shuffle buffer before reaching Bullet.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use bullet_trainer::reader::DataReader;
use bulletformat::ChessBoard;

pub const DEFAULT_PREFETCH_FRAMES: usize = 32;
pub const DEFAULT_SHUFFLE_POSITIONS: usize = 1_000_000;
pub const DEFAULT_CHUNK_POSITIONS: usize = 65_536;
pub const DEFAULT_SHUFFLE_SEED: u64 = 20_261_222;

const SHARD_HEADER_BYTES: usize = 64;
const SHARD_TRAILER_BYTES: usize = 32;
const FRAME_HEADER_BYTES: usize = 52;
const FRAME_COLUMN_DESCRIPTOR_BYTES: usize = 8;
const MODEL_HEADER_BYTES: usize = 64;
const MODEL_NORMALIZE_TOTAL: u32 = 32_768;
const N_SYMBOLS: usize = 33;
const OCC_SYMBOLS: usize = 256;
const PIECE_SYMBOLS: usize = 12;
const CASTLING_SYMBOLS: usize = 16;
const EP_SYMBOLS: usize = 9;
const RESULT_SYMBOLS: usize = 4;
const PIECE_CAPS: [u32; 6] = [8, 10, 10, 10, 9, 1];
const MISSING_SCORE_SYMBOL: u32 = 34;
const SEQUENCE_OCC_CONTEXTS: usize = 64 * N_SYMBOLS * 4;
const SEQUENCE_OCC_SYMBOLS: usize = 2;
const SEQUENCE_SCORE_CONTEXTS: usize = 1 + 4 * 8;
const SEQUENCE_SCORE_SYMBOLS: usize = 35;
const SEQUENCE_MODE_SYMBOLS: usize = 5;
const SEQUENCE_RESULT_FLAG_SYMBOLS: usize = 2;
// ChessBoard.score is i16 and the fast kernel expects bounded scores. Raw
// ARSP mate scores near +/-30000 are clamped to this value; validation of
// BulletFormat-derived text must treat abs(score) >= 10000 as a mate label.
const BULLET_SCORE_CLIP: i32 = 10_000;
const ARSENIC_WDL_SCALE: f64 = 0.00368208;

#[derive(Clone, Copy, Debug)]
pub struct ArspConfig {
    pub threads: usize,
    pub prefetch_frames: usize,
    pub shuffle_positions: usize,
    pub chunk_positions: usize,
    pub seed: u64,
}

impl Default for ArspConfig {
    fn default() -> Self {
        Self {
            threads: 4,
            prefetch_frames: DEFAULT_PREFETCH_FRAMES,
            shuffle_positions: DEFAULT_SHUFFLE_POSITIONS,
            chunk_positions: DEFAULT_CHUNK_POSITIONS,
            seed: DEFAULT_SHUFFLE_SEED,
        }
    }
}

#[derive(Clone, Debug)]
struct FrameMeta {
    offset: u64,
    bytes: u32,
    record_count: u32,
}

struct Shard {
    path: PathBuf,
    model: Arc<Model>,
    frames: Vec<FrameMeta>,
}

#[derive(Clone)]
struct FrameJob {
    shard: Arc<Shard>,
    frame_index: usize,
}

struct Dataset {
    root: PathBuf,
    frames: Vec<FrameJob>,
    total_positions: u64,
    shards: usize,
    models: usize,
}

#[derive(Clone)]
pub struct ArspDataLoader {
    dataset: Arc<Dataset>,
    config: ArspConfig,
}

struct Model {
    schema_id: u16,
    material: [u16; 6],
    n_freq: Vec<u16>,
    occ_freq: Vec<u16>,
    piece_freq: Vec<u16>,
    castling_freq: Vec<u16>,
    ep_freq: Vec<u16>,
    score_freq: Vec<u16>,
    result_freq: Vec<u16>,
    mode_freq: Vec<u16>,
    result_flag_freq: Vec<u16>,
}

impl Model {
    fn n_row(&self) -> &[u16] {
        &self.n_freq[..N_SYMBOLS]
    }

    fn occ_row(&self, rank: u32, remaining: u32) -> &[u16] {
        let row = rank as usize * N_SYMBOLS + remaining as usize;
        let start = row * OCC_SYMBOLS;
        &self.occ_freq[start..start + OCC_SYMBOLS]
    }

    fn occ_context_row(
        &self,
        square: u32,
        remaining: u32,
        left: bool,
        down: bool,
    ) -> &[u16] {
        let context = (square as usize * N_SYMBOLS + remaining as usize) * 4
            + usize::from(left) * 2
            + usize::from(down);
        let start = context * SEQUENCE_OCC_SYMBOLS;
        &self.occ_freq[start..start + SEQUENCE_OCC_SYMBOLS]
    }

    fn piece_row(&self, square: usize, pieces: u32) -> &[u16] {
        let row = square * N_SYMBOLS + pieces as usize;
        let start = row * PIECE_SYMBOLS;
        &self.piece_freq[start..start + PIECE_SYMBOLS]
    }

    fn castling_row(&self, feasible: u32) -> &[u16] {
        let start = feasible as usize * CASTLING_SYMBOLS;
        &self.castling_freq[start..start + CASTLING_SYMBOLS]
    }

    fn ep_row(&self, mask: u32) -> &[u16] {
        let start = mask as usize * EP_SYMBOLS;
        &self.ep_freq[start..start + EP_SYMBOLS]
    }

    fn score_row(&self) -> &[u16] {
        &self.score_freq
    }

    fn score_row_at(&self, context: u32) -> &[u16] {
        let start = context as usize * SEQUENCE_SCORE_SYMBOLS;
        &self.score_freq[start..start + SEQUENCE_SCORE_SYMBOLS]
    }

    fn result_row(&self, context: u32) -> &[u16] {
        let start = context as usize * RESULT_SYMBOLS;
        &self.result_freq[start..start + RESULT_SYMBOLS]
    }

    fn mode_row(&self, previous_mode: u32) -> &[u16] {
        let start = previous_mode as usize * SEQUENCE_MODE_SYMBOLS;
        &self.mode_freq[start..start + SEQUENCE_MODE_SYMBOLS]
    }

    fn result_flag_row(&self, mode: u32) -> &[u16] {
        let start = mode as usize * SEQUENCE_RESULT_FLAG_SYMBOLS;
        &self.result_flag_freq[start..start + SEQUENCE_RESULT_FLAG_SYMBOLS]
    }

    fn score_symbols(&self) -> u32 {
        if self.schema_id == 1 { 34 } else { 35 }
    }

    fn result_buckets(&self) -> u32 {
        if self.schema_id == 1 { 16 } else { 17 }
    }
}

#[derive(Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        if state == 0 {
            state = 0x9E37_79B9_7F4A_7C15;
        }
        Self { state }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn index(&mut self, upper_exclusive: usize) -> usize {
        (self.next_u64() % upper_exclusive as u64) as usize
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for index in (1..items.len()).rev() {
            let other = self.index(index + 1);
            items.swap(index, other);
        }
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| "truncated u16 field".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| "truncated u32 field".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, String> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| "truncated u64 field".to_string())?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn hex_digest(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(64);
    for &byte in bytes {
        text.push(HEX[(byte >> 4) as usize] as char);
        text.push(HEX[(byte & 0x0F) as usize] as char);
    }
    text
}

fn valid_relative_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') {
        return false;
    }
    let path = Path::new(path);
    if path.is_absolute() {
        return false;
    }
    path.components()
        .all(|component| matches!(component, std::path::Component::Normal(_)))
}

fn parse_model_file(path: &Path) -> Result<Model, String> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if bytes.len() < MODEL_HEADER_BYTES {
        return Err(format!("{}: model header is truncated", path.display()));
    }
    if &bytes[..4] != b"ARSM" {
        return Err(format!("{}: invalid model magic", path.display()));
    }
    let version = read_u16(&bytes, 4)?;
    let schema_id = read_u16(&bytes, 6)?;
    let normalize = read_u16(&bytes, 8)?;
    let flags = read_u16(&bytes, 10)?;
    let expected_version = match schema_id {
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        _ => return Err(format!("{}: unsupported model schema {schema_id}", path.display())),
    };
    if version != expected_version {
        return Err(format!(
            "{}: model version {version} does not match schema {schema_id}",
            path.display()
        ));
    }
    if normalize as u32 != MODEL_NORMALIZE_TOTAL || flags != 0 {
        return Err(format!("{}: invalid model header fields", path.display()));
    }
    let mut material = [0u16; 6];
    for (index, slot) in material.iter_mut().enumerate() {
        *slot = read_u16(&bytes, 12 + index * 2)?;
    }
    let table_entries = read_u32(&bytes, 24)? as usize;
    let reserved = read_u32(&bytes, 28)?;
    let expected_entries = match schema_id {
        1 => 97_667,
        2 | 3 => 97_800,
        4 => 48_267,
        _ => unreachable!(),
    };
    if table_entries != expected_entries || reserved != 0 {
        return Err(format!("{}: invalid model table metadata", path.display()));
    }
    for &byte in &bytes[32..MODEL_HEADER_BYTES] {
        if byte != 0 {
            return Err(format!("{}: nonzero model reserved bytes", path.display()));
        }
    }
    if bytes.len() != MODEL_HEADER_BYTES + table_entries * 2 {
        return Err(format!("{}: model byte count does not match header", path.display()));
    }
    let mut offset = MODEL_HEADER_BYTES;
    let mut read_table = |rows: usize, alphabet: usize, name: &str| -> Result<Vec<u16>, String> {
        let mut table = vec![0u16; rows * alphabet];
        for row in 0..rows {
            let mut sum = 0u32;
            for symbol in 0..alphabet {
                let value = read_u16(&bytes, offset)
                    .map_err(|_| format!("{}: {name} table is truncated", path.display()))?;
                offset += 2;
                if value == 0 {
                    return Err(format!("{}: {name} table has a zero frequency", path.display()));
                }
                sum += value as u32;
                table[row * alphabet + symbol] = value;
            }
            if sum != MODEL_NORMALIZE_TOTAL {
                return Err(format!(
                    "{}: {name} row {row} sums to {sum}, expected {MODEL_NORMALIZE_TOTAL}",
                    path.display()
                ));
            }
        }
        Ok(table)
    };
    let n_freq = read_table(1, N_SYMBOLS, "N")?;
    let (occ_rows, occ_symbols) = if schema_id == 4 {
        (SEQUENCE_OCC_CONTEXTS, SEQUENCE_OCC_SYMBOLS)
    } else {
        (8 * N_SYMBOLS, OCC_SYMBOLS)
    };
    let occ_freq = read_table(occ_rows, occ_symbols, "occupancy")?;
    let piece_freq = read_table(64 * N_SYMBOLS, PIECE_SYMBOLS, "pieces")?;
    let castling_freq = read_table(16, CASTLING_SYMBOLS, "castling")?;
    let ep_freq = read_table(256, EP_SYMBOLS, "en passant")?;
    let score_symbols = if schema_id == 1 { 34 } else { 35 };
    let (score_rows, score_alphabet) = if schema_id == 4 {
        (SEQUENCE_SCORE_CONTEXTS, SEQUENCE_SCORE_SYMBOLS)
    } else {
        (1, score_symbols)
    };
    let score_freq = read_table(score_rows, score_alphabet, "score")?;
    let result_contexts = if schema_id == 1 { 33 * 16 } else { 33 * 17 };
    let result_freq = read_table(result_contexts, RESULT_SYMBOLS, "result")?;
    let mode_freq = if schema_id == 4 {
        read_table(SEQUENCE_MODE_SYMBOLS, SEQUENCE_MODE_SYMBOLS, "mode")?
    } else {
        Vec::new()
    };
    let result_flag_freq = if schema_id == 4 {
        read_table(
            SEQUENCE_MODE_SYMBOLS,
            SEQUENCE_RESULT_FLAG_SYMBOLS,
            "result flag",
        )?
    } else {
        Vec::new()
    };
    if offset != bytes.len() {
        return Err(format!("{}: trailing model bytes", path.display()));
    }
    Ok(Model {
        schema_id,
        material,
        n_freq,
        occ_freq,
        piece_freq,
        castling_freq,
        ep_freq,
        score_freq,
        result_freq,
        mode_freq,
        result_flag_freq,
    })
}

fn parse_manifest(dataset: &Path) -> Result<serde_json::Value, String> {
    let manifest_path = dataset.join("manifest.json");
    let bytes = fs::read(&manifest_path)
        .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
    if value.get("format").and_then(|v| v.as_str()) != Some("arsp") {
        return Err(format!("{}: not an ARSP manifest", manifest_path.display()));
    }
    if value.get("version").and_then(|v| v.as_u64()) != Some(1) {
        return Err(format!("{}: unsupported ARSP manifest version", manifest_path.display()));
    }
    Ok(value)
}

fn scan_shard(
    path: &Path,
    model: Arc<Model>,
    expected_model: &str,
    expected_positions: Option<u64>,
    expected_frames: Option<u32>,
) -> Result<Arc<Shard>, String> {
    let metadata = fs::metadata(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let file_len = metadata.len();
    if file_len < (SHARD_HEADER_BYTES + 16 + SHARD_TRAILER_BYTES) as u64 {
        return Err(format!("{}: shard file is too short", path.display()));
    }
    let mut file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut header = [0u8; SHARD_HEADER_BYTES];
    file.read_exact(&mut header)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if &header[..4] != b"ARSP" {
        return Err(format!("{}: invalid shard magic", path.display()));
    }
    let version = read_u16(&header, 4)?;
    let header_bytes = read_u16(&header, 6)? as usize;
    let schema_id = read_u16(&header, 8)?;
    let flags = read_u16(&header, 10)?;
    let nominal_frame_records = read_u32(&header, 12)?;
    let shard_id = read_u64(&header, 16)?;
    let mut model_sha = [0u8; 32];
    model_sha.copy_from_slice(&header[24..56]);
    let reserved = read_u64(&header, 56)?;
    if version != 1
        || header_bytes != SHARD_HEADER_BYTES
        || flags != 0
        || nominal_frame_records == 0
        || shard_id == 0
        || reserved != 0
    {
        return Err(format!("{}: invalid shard header fields", path.display()));
    }
    if schema_id != model.schema_id {
        return Err(format!(
            "{}: shard schema {schema_id} does not match model schema {}",
            path.display(),
            model.schema_id
        ));
    }
    if !hex_digest(&model_sha).eq_ignore_ascii_case(expected_model) {
        return Err(format!("{}: model hash does not match manifest", path.display()));
    }

    file.seek(SeekFrom::Start(file_len - SHARD_TRAILER_BYTES as u64))
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut trailer = [0u8; SHARD_TRAILER_BYTES];
    file.read_exact(&mut trailer)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if &trailer[24..32] != b"ARSPEND\0" {
        return Err(format!("{}: invalid shard end magic", path.display()));
    }
    let total_records = read_u64(&trailer, 0)?;
    let frame_count = read_u32(&trailer, 8)?;
    let trailer_flags = read_u32(&trailer, 12)?;
    let directory_offset = read_u64(&trailer, 16)?;
    if trailer_flags != 0 || frame_count == 0 {
        return Err(format!("{}: invalid shard trailer fields", path.display()));
    }
    if let Some(positions) = expected_positions {
        if positions != total_records {
            return Err(format!("{}: shard position total does not match manifest", path.display()));
        }
    }
    if let Some(frames) = expected_frames {
        if frames != frame_count {
            return Err(format!("{}: shard frame count does not match manifest", path.display()));
        }
    }
    let directory_bytes = frame_count as u64 * 16;
    if directory_offset < SHARD_HEADER_BYTES as u64
        || directory_offset + directory_bytes + SHARD_TRAILER_BYTES as u64 != file_len
    {
        return Err(format!("{}: shard directory layout is invalid", path.display()));
    }
    file.seek(SeekFrom::Start(directory_offset))
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut directory = vec![0u8; directory_bytes as usize];
    file.read_exact(&mut directory)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut frames = Vec::with_capacity(frame_count as usize);
    let mut expected_offset = SHARD_HEADER_BYTES as u64;
    let mut record_total = 0u64;
    let minimum_frame_bytes = if schema_id == 4 { 20 } else { FRAME_HEADER_BYTES };
    for index in 0..frame_count as usize {
        let base = index * 16;
        let offset = read_u64(&directory, base)?;
        let bytes = read_u32(&directory, base + 8)?;
        let record_count = read_u32(&directory, base + 12)?;
        if record_count == 0
            || bytes < minimum_frame_bytes as u32
            || offset != expected_offset
        {
            return Err(format!("{}: invalid frame directory entry {index}", path.display()));
        }
        if offset.checked_add(bytes as u64).is_none_or(|end| end > directory_offset) {
            return Err(format!("{}: frame {index} exceeds shard payload", path.display()));
        }
        expected_offset = offset + bytes as u64;
        record_total += record_count as u64;
        frames.push(FrameMeta { offset, bytes, record_count });
    }
    if expected_offset != directory_offset || record_total != total_records {
        return Err(format!("{}: shard frame totals do not match trailer", path.display()));
    }
    Ok(Arc::new(Shard { path: path.to_path_buf(), model, frames }))
}

fn scan_dataset(dataset: &Path) -> Result<Dataset, String> {
    let manifest = parse_manifest(dataset)?;
    let schema_id = manifest
        .get("schema_id")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "ARSP manifest is missing schema_id".to_string())? as u16;
    if !matches!(schema_id, 1 | 2 | 3 | 4) {
        return Err(format!("ARSP manifest has unsupported schema {schema_id}"));
    }
    let raw_models = manifest
        .get("models")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "ARSP manifest is missing models".to_string())?;
    let mut model_paths: HashMap<String, PathBuf> = HashMap::new();
    for raw in raw_models {
        let file = raw
            .get("file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "ARSP model entry is missing file".to_string())?;
        let sha = raw
            .get("sha256")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "ARSP model entry is missing sha256".to_string())?;
        if !valid_relative_path(file) || sha.len() != 64 {
            return Err("invalid ARSP model entry".to_string());
        }
        let path = dataset.join(file);
        if let Some(expected_bytes) = raw.get("bytes").and_then(|v| v.as_u64()) {
            let actual = fs::metadata(&path)
                .map_err(|error| format!("{}: {error}", path.display()))?
                .len();
            if actual != expected_bytes {
                return Err(format!("{}: model byte count does not match manifest", path.display()));
            }
        }
        model_paths.insert(sha.to_string(), path);
    }
    let raw_shards = manifest
        .get("shards")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "ARSP manifest is missing shards".to_string())?;
    let mut model_cache: HashMap<String, Arc<Model>> = HashMap::new();
    let mut frames: Vec<FrameJob> = Vec::new();
    let mut total_positions = 0u64;
    for raw in raw_shards {
        let file = raw
            .get("file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "ARSP shard entry is missing file".to_string())?;
        let model_sha = raw
            .get("model")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "ARSP shard entry is missing model".to_string())?;
        if !valid_relative_path(file) {
            return Err(format!("invalid ARSP shard path {file:?}"));
        }
        let model_path = model_paths
            .get(model_sha)
            .ok_or_else(|| format!("ARSP shard {file} references an unknown model"))?;
        let model = if let Some(model) = model_cache.get(model_sha) {
            model.clone()
        } else {
            let parsed = Arc::new(parse_model_file(model_path)?);
            if parsed.schema_id != schema_id {
                return Err(format!(
                    "{}: model schema {} does not match manifest schema {schema_id}",
                    model_path.display(),
                    parsed.schema_id
                ));
            }
            model_cache.insert(model_sha.to_string(), parsed.clone());
            parsed
        };
        let expected_positions = raw.get("positions").and_then(|v| v.as_u64());
        let expected_frames = raw.get("frames").and_then(|v| v.as_u64()).map(|v| v as u32);
        let shard = scan_shard(
            &dataset.join(file),
            model,
            model_sha,
            expected_positions,
            expected_frames,
        )?;
        for frame_index in 0..shard.frames.len() {
            total_positions += shard.frames[frame_index].record_count as u64;
            frames.push(FrameJob { shard: shard.clone(), frame_index });
        }
    }
    if frames.is_empty() || total_positions == 0 {
        return Err("ARSP dataset contains no frames".to_string());
    }
    if let Some(declared) = manifest.get("positions").and_then(|v| v.as_u64()) {
        if declared != total_positions {
            return Err(format!(
                "ARSP manifest position total {declared} does not match shards {total_positions}"
            ));
        }
    }
    Ok(Dataset {
        root: dataset.to_path_buf(),
        frames,
        total_positions,
        shards: raw_shards.len(),
        models: model_cache.len(),
    })
}

struct ArithmeticDecoder<'a> {
    bytes: &'a [u8],
    byte_index: usize,
    bit_index: u8,
    low: u32,
    high: u32,
    code: u32,
}

impl<'a> ArithmeticDecoder<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let mut decoder = Self {
            bytes,
            byte_index: 0,
            bit_index: 0,
            low: 0,
            high: u32::MAX,
            code: 0,
        };
        for _ in 0..32 {
            decoder.code = (decoder.code << 1) | u32::from(decoder.read_bit());
        }
        decoder
    }

    fn read_bit(&mut self) -> bool {
        if self.byte_index >= self.bytes.len() {
            return false;
        }
        let bit = ((self.bytes[self.byte_index] >> (7 - self.bit_index)) & 1) != 0;
        self.bit_index += 1;
        if self.bit_index == 8 {
            self.bit_index = 0;
            self.byte_index += 1;
        }
        bit
    }

    fn renormalize(&mut self) {
        const HALF: u32 = 0x8000_0000;
        const QUARTER: u32 = 0x4000_0000;
        const THREE_QUARTERS: u32 = 0xC000_0000;
        loop {
            if self.high < HALF {
                self.low <<= 1;
                self.high = (self.high << 1) | 1;
                self.code = (self.code << 1) | u32::from(self.read_bit());
            } else if self.low >= HALF {
                self.low = (self.low - HALF) << 1;
                self.high = ((self.high - HALF) << 1) | 1;
                self.code = ((self.code.wrapping_sub(HALF)) << 1) | u32::from(self.read_bit());
            } else if self.low >= QUARTER && self.high < THREE_QUARTERS {
                self.low = (self.low - QUARTER) << 1;
                self.high = ((self.high - QUARTER) << 1) | 1;
                self.code =
                    ((self.code.wrapping_sub(QUARTER)) << 1) | u32::from(self.read_bit());
            } else {
                break;
            }
        }
    }

    fn decode_target(&self, total: u32) -> u32 {
        let range = self.high as u64 - self.low as u64 + 1;
        let numerator = ((self.code.wrapping_sub(self.low) as u64) + 1) * total as u64 - 1;
        (numerator / range) as u32
    }

    fn consume(&mut self, cumulative_low: u32, cumulative_high: u32, total: u32) {
        let range = self.high as u64 - self.low as u64 + 1;
        self.high = (self.low as u64
            + range * cumulative_high as u64 / total as u64
            - 1) as u32;
        self.low = (self.low as u64 + range * cumulative_low as u64 / total as u64) as u32;
        self.renormalize();
    }

    fn decode_bits(&mut self, count: u32) -> u64 {
        let mut value = 0u64;
        for _ in 0..count {
            let bit = self.decode_target(2);
            self.consume(bit, bit + 1, 2);
            value = (value << 1) | bit as u64;
        }
        value
    }
}

fn decode_symbol(
    decoder: &mut ArithmeticDecoder<'_>,
    frequencies: &[u16],
    allowed: impl Fn(usize) -> bool,
) -> Result<u32, String> {
    let mut total = 0u32;
    for (candidate, &frequency) in frequencies.iter().enumerate() {
        if allowed(candidate) {
            total += frequency as u32;
        }
    }
    if total == 0 {
        return Err("empty allowed symbol alphabet".to_string());
    }
    let target = decoder.decode_target(total);
    let mut cumulative = 0u32;
    for (candidate, &frequency) in frequencies.iter().enumerate() {
        if !allowed(candidate) {
            continue;
        }
        let next = cumulative + frequency as u32;
        if target < next {
            decoder.consume(cumulative, next, total);
            return Ok(candidate as u32);
        }
        cumulative = next;
    }
    Err("arithmetic target exceeded symbol total".to_string())
}

fn popcount8(value: u8) -> u32 {
    value.count_ones()
}

fn material_balance(board: &[u8; 64], material: [u16; 6]) -> i64 {
    let mut total = 0i64;
    for &code in board {
        if code == 0 {
            continue;
        }
        let symbol = (code - 1) as usize;
        let value = material[symbol % 6] as i64;
        if symbol < 6 {
            total += value;
        } else {
            total -= value;
        }
    }
    total
}

fn score_bucket(score: i32) -> u32 {
    let extended = score as i64;
    let quotient = if extended >= 0 {
        extended / 128
    } else {
        -((-extended + 127) / 128)
    };
    (quotient.clamp(-8, 7) + 8) as u32
}

fn unzigzag_value(value: u64) -> i64 {
    if (value & 1) == 0 {
        (value >> 1) as i64
    } else {
        -(((value + 1) >> 1) as i64)
    }
}

fn score_from_probability(basis_points: u16) -> i16 {
    let mut probability = basis_points as f64 / 10_000.0;
    probability = probability.clamp(1e-4, 1.0 - 1e-4);
    let value = (probability / (1.0 - probability)).ln() / ARSENIC_WDL_SCALE;
    let rounded = value.round() as i64;
    rounded.clamp(-(BULLET_SCORE_CLIP as i64), BULLET_SCORE_CLIP as i64) as i16
}

fn bullet_result(basis_points: u16) -> u8 {
    if basis_points >= 7500 {
        2
    } else if basis_points <= 2500 {
        0
    } else {
        1
    }
}

fn encode_bullet_record(
    board: &[u8; 64],
    has_score: bool,
    score: i32,
    result_basis: u16,
) -> Result<ChessBoard, String> {
    let mut occupancy = 0u64;
    let mut pieces = [0u8; 16];
    let mut piece_index = 0usize;
    let mut own_king = 0u8;
    let mut opponent_king = 0u8;
    for (square, &code) in board.iter().enumerate() {
        if code == 0 {
            continue;
        }
        if code > 12 {
            return Err("board code out of range".to_string());
        }
        if piece_index >= 32 {
            return Err("position has more than 32 pieces".to_string());
        }
        let model_symbol = code - 1;
        let bullet_code = ((model_symbol / 6) << 3) | (model_symbol % 6);
        if bullet_code == 5 {
            own_king = square as u8;
        } else if bullet_code == 13 {
            opponent_king = (square as u8) ^ 56;
        }
        occupancy |= 1u64 << square;
        pieces[piece_index / 2] |= bullet_code << (4 * (piece_index & 1));
        piece_index += 1;
    }
    let (bullet_score, result) = if has_score {
        (
            score.clamp(-BULLET_SCORE_CLIP, BULLET_SCORE_CLIP) as i16,
            bullet_result(result_basis),
        )
    } else {
        (score_from_probability(result_basis), 1)
    };
    Ok(ChessBoard {
        occ: occupancy,
        pcs: pieces,
        score: bullet_score,
        result,
        ksq: own_king,
        opp_ksq: opponent_king,
        extra: [0; 3],
    })
}

const MOVE_CAPTURE: u8 = 1;
const MOVE_EN_PASSANT: u8 = 2;
const MOVE_CASTLE: u8 = 4;
const MOVE_DOUBLE_PUSH: u8 = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
struct CanonMove {
    from: u8,
    to: u8,
    promo: u8,
    flags: u8,
}

impl CanonMove {
    fn raw(self) -> u32 {
        self.from as u32
            | (self.to as u32) << 6
            | (self.promo as u32) << 12
            | (self.flags as u32) << 16
    }
}

fn swap_color_code(code: u8) -> u8 {
    if code == 0 {
        0
    } else if code <= 6 {
        code + 6
    } else {
        code - 6
    }
}

fn feasible_castling_mask(board: &[u8; 64]) -> u8 {
    let mut mask = 0u8;
    if board[4] == 6 && board[7] == 4 {
        mask |= 1;
    }
    if board[4] == 6 && board[0] == 4 {
        mask |= 2;
    }
    if board[60] == 12 && board[63] == 10 {
        mask |= 4;
    }
    if board[60] == 12 && board[56] == 10 {
        mask |= 8;
    }
    mask
}

fn ep_candidate_mask(board: &[u8; 64]) -> u8 {
    let mut mask = 0u8;
    for file in 0..8usize {
        if board[4 * 8 + file] != 7 || board[5 * 8 + file] != 0 {
            continue;
        }
        let left = file > 0 && board[4 * 8 + file - 1] == 1;
        let right = file < 7 && board[4 * 8 + file + 1] == 1;
        if left || right {
            mask |= 1 << file;
        }
    }
    mask
}

fn expand_castling_symbol(symbol: u8, feasible: u8) -> u8 {
    let mut actual = 0u8;
    let mut index = 0u8;
    for bit in 0..4u8 {
        if (feasible & (1 << bit)) == 0 {
            continue;
        }
        if (symbol & (1 << index)) != 0 {
            actual |= 1 << bit;
        }
        index += 1;
    }
    actual
}

fn is_attacked_by_black(board: &[u8; 64], square: usize) -> bool {
    let rank = (square / 8) as i32;
    let file = (square % 8) as i32;
    if rank < 7 {
        for df in [-1i32, 1] {
            let pf = file + df;
            if (0..8).contains(&pf) && board[((rank + 1) * 8 + pf) as usize] == 7 {
                return true;
            }
        }
    }
    for (dr, df) in [
        (-2i32, -1i32),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
        (2, -1),
        (2, 1),
    ] {
        let r = rank + dr;
        let f = file + df;
        if (0..8).contains(&r)
            && (0..8).contains(&f)
            && board[(r * 8 + f) as usize] == 8
        {
            return true;
        }
    }
    for dr in -1i32..=1 {
        for df in -1i32..=1 {
            if dr == 0 && df == 0 {
                continue;
            }
            let r = rank + dr;
            let f = file + df;
            if (0..8).contains(&r)
                && (0..8).contains(&f)
                && board[(r * 8 + f) as usize] == 12
            {
                return true;
            }
        }
    }
    for (dr, df) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
        let mut r = rank + dr;
        let mut f = file + df;
        while (0..8).contains(&r) && (0..8).contains(&f) {
            let code = board[(r * 8 + f) as usize];
            if code != 0 {
                if code == 10 || code == 11 {
                    return true;
                }
                break;
            }
            r += dr;
            f += df;
        }
    }
    for (dr, df) in [(1i32, 1i32), (1, -1), (-1, 1), (-1, -1)] {
        let mut r = rank + dr;
        let mut f = file + df;
        while (0..8).contains(&r) && (0..8).contains(&f) {
            let code = board[(r * 8 + f) as usize];
            if code != 0 {
                if code == 9 || code == 11 {
                    return true;
                }
                break;
            }
            r += dr;
            f += df;
        }
    }
    false
}

fn apply_white_raw(board: &[u8; 64], mv: CanonMove) -> [u8; 64] {
    let mut out = *board;
    let moved = board[mv.from as usize];
    if (mv.flags & MOVE_EN_PASSANT) != 0 {
        let captured_square = mv.to as i32 - 8;
        if captured_square >= 0 {
            out[captured_square as usize] = 0;
        }
    }
    if (mv.flags & MOVE_CASTLE) != 0 {
        if mv.to == 6 {
            out[7] = 0;
            out[5] = 4;
        } else if mv.to == 2 {
            out[0] = 0;
            out[3] = 4;
        }
    }
    out[mv.from as usize] = 0;
    let placed = if mv.promo != 0 { mv.promo + 1 } else { moved };
    out[mv.to as usize] = placed;
    out
}

fn canonical_after_white_move(
    board: &[u8; 64],
    castling: u8,
    mv: CanonMove,
) -> ([u8; 64], u8, i8) {
    let moved = board[mv.from as usize];
    let captured = board[mv.to as usize];
    let after = apply_white_raw(board, mv);
    let mut rights = castling;
    if moved == 6 {
        rights &= !0b0011;
    } else if moved == 4 {
        if mv.from == 0 {
            rights &= !0b0010;
        } else if mv.from == 7 {
            rights &= !0b0001;
        }
    }
    if captured == 10 {
        if mv.to == 56 {
            rights &= !0b1000;
        } else if mv.to == 63 {
            rights &= !0b0100;
        }
    }
    let mut next = [0u8; 64];
    for square in 0..64usize {
        next[square] = swap_color_code(after[square ^ 56]);
    }
    let swapped = ((rights & 0b0011) << 2) | ((rights & 0b1100) >> 2);
    let next_castling = swapped & feasible_castling_mask(&next);
    let mut next_ep = -1i8;
    if moved == 1 {
        let from_rank = (mv.from / 8) as i32;
        let to_rank = (mv.to / 8) as i32;
        if (to_rank - from_rank).abs() == 2 {
            let file = mv.to % 8;
            let mask = ep_candidate_mask(&next);
            if (mask & (1 << file)) != 0 {
                next_ep = file as i8;
            }
        }
    }
    (next, next_castling, next_ep)
}

fn push_pseudo(board: &[u8; 64], moves: &mut Vec<CanonMove>, from: usize, to: usize, promo: u8) {
    let target = board[to];
    if target != 0 && target <= 6 {
        return;
    }
    let flags = if target >= 7 { MOVE_CAPTURE } else { 0 };
    moves.push(CanonMove {
        from: from as u8,
        to: to as u8,
        promo,
        flags,
    });
}

fn push_pawn_move(board: &[u8; 64], moves: &mut Vec<CanonMove>, from: usize, to: usize, promo: u8, flags: u8) {
    let _ = board;
    moves.push(CanonMove {
        from: from as u8,
        to: to as u8,
        promo,
        flags,
    });
}

fn generate_legal_moves(board: &[u8; 64], castling: u8, ep_file: i8) -> Vec<CanonMove> {
    let mut moves = Vec::with_capacity(48);
    let ep_square = if ep_file >= 0 {
        Some(5 * 8 + ep_file as usize)
    } else {
        None
    };
    for square in 0..64usize {
        let code = board[square];
        let rank = (square / 8) as i32;
        let file = (square % 8) as i32;
        match code {
            1 => {
                let one = square + 8;
                if one < 64 && board[one] == 0 {
                    if rank == 6 {
                        for promo in 1..=4u8 {
                            push_pawn_move(board, &mut moves, square, one, promo, 0);
                        }
                    } else {
                        push_pawn_move(board, &mut moves, square, one, 0, 0);
                        if rank == 1 {
                            let two = square + 16;
                            if board[two] == 0 {
                                push_pawn_move(
                                    board,
                                    &mut moves,
                                    square,
                                    two,
                                    0,
                                    MOVE_DOUBLE_PUSH,
                                );
                            }
                        }
                    }
                }
                for df in [-1i32, 1] {
                    let nf = file + df;
                    if !(0..8).contains(&nf) || rank >= 7 {
                        continue;
                    }
                    let to = ((rank + 1) * 8 + nf) as usize;
                    let target = board[to];
                    if target >= 7 {
                        if rank == 6 {
                            for promo in 1..=4u8 {
                                push_pawn_move(
                                    board,
                                    &mut moves,
                                    square,
                                    to,
                                    promo,
                                    MOVE_CAPTURE,
                                );
                            }
                        } else {
                            push_pawn_move(
                                board,
                                &mut moves,
                                square,
                                to,
                                0,
                                MOVE_CAPTURE,
                            );
                        }
                    } else if target == 0 && Some(to) == ep_square {
                        push_pawn_move(
                            board,
                            &mut moves,
                            square,
                            to,
                            0,
                            MOVE_CAPTURE | MOVE_EN_PASSANT,
                        );
                    }
                }
            }
            2 => {
                for (dr, df) in [
                    (-2i32, -1i32),
                    (-2, 1),
                    (-1, -2),
                    (-1, 2),
                    (1, -2),
                    (1, 2),
                    (2, -1),
                    (2, 1),
                ] {
                    let r = rank + dr;
                    let f = file + df;
                    if (0..8).contains(&r) && (0..8).contains(&f) {
                        push_pseudo(board, &mut moves, square, (r * 8 + f) as usize, 0);
                    }
                }
            }
            3 | 4 | 5 => {
                let directions: &[(i32, i32)] = match code {
                    3 => &[(1, 1), (1, -1), (-1, 1), (-1, -1)],
                    4 => &[(1, 0), (-1, 0), (0, 1), (0, -1)],
                    _ => &[
                        (1, 1),
                        (1, -1),
                        (-1, 1),
                        (-1, -1),
                        (1, 0),
                        (-1, 0),
                        (0, 1),
                        (0, -1),
                    ],
                };
                for &(dr, df) in directions {
                    let mut r = rank + dr;
                    let mut f = file + df;
                    while (0..8).contains(&r) && (0..8).contains(&f) {
                        let to = (r * 8 + f) as usize;
                        let target = board[to];
                        if target == 0 {
                            push_pseudo(board, &mut moves, square, to, 0);
                        } else {
                            if target >= 7 {
                                push_pseudo(board, &mut moves, square, to, 0);
                            }
                            break;
                        }
                        r += dr;
                        f += df;
                    }
                }
            }
            6 => {
                for dr in -1i32..=1 {
                    for df in -1i32..=1 {
                        if dr == 0 && df == 0 {
                            continue;
                        }
                        let r = rank + dr;
                        let f = file + df;
                        if (0..8).contains(&r) && (0..8).contains(&f) {
                            push_pseudo(board, &mut moves, square, (r * 8 + f) as usize, 0);
                        }
                    }
                }
                if square == 4 {
                    if (castling & 1) != 0
                        && board[7] == 4
                        && board[5] == 0
                        && board[6] == 0
                        && !is_attacked_by_black(board, 4)
                        && !is_attacked_by_black(board, 5)
                        && !is_attacked_by_black(board, 6)
                    {
                        moves.push(CanonMove {
                            from: 4,
                            to: 6,
                            promo: 0,
                            flags: MOVE_CASTLE,
                        });
                    }
                    if (castling & 2) != 0
                        && board[0] == 4
                        && board[1] == 0
                        && board[2] == 0
                        && board[3] == 0
                        && !is_attacked_by_black(board, 4)
                        && !is_attacked_by_black(board, 3)
                        && !is_attacked_by_black(board, 2)
                    {
                        moves.push(CanonMove {
                            from: 4,
                            to: 2,
                            promo: 0,
                            flags: MOVE_CASTLE,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    let mut legal = Vec::with_capacity(moves.len());
    for mv in moves {
        let after = apply_white_raw(board, mv);
        let king = after.iter().position(|&code| code == 6);
        if let Some(king) = king {
            if !is_attacked_by_black(&after, king) {
                legal.push(mv);
            }
        }
    }
    legal.sort_unstable_by_key(|mv| mv.raw());
    legal
}

fn decode_uniform(decoder: &mut ArithmeticDecoder<'_>, alphabet: u32) -> u32 {
    if alphabet <= 1 {
        return 0;
    }
    let symbol = decoder.decode_target(alphabet);
    decoder.consume(symbol, symbol + 1, alphabet);
    symbol
}

fn adaptive_symbol_counts(frequencies: &[u16]) -> Vec<u32> {
    frequencies
        .iter()
        .map(|&value| (value as u32 / 256).max(1))
        .collect()
}

fn decode_adaptive_symbol(
    decoder: &mut ArithmeticDecoder<'_>,
    counts: &mut [u32],
) -> Result<u32, String> {
    let total: u32 = counts.iter().sum();
    let target = decoder.decode_target(total);
    let mut cumulative = 0u32;
    for (index, &count) in counts.iter().enumerate() {
        let next = cumulative + count;
        if target < next {
            decoder.consume(cumulative, next, total);
            counts[index] += 1;
            if counts.iter().sum::<u32>() > 8192 {
                for count in counts.iter_mut() {
                    *count = (*count / 2).max(1);
                }
            }
            return Ok(index as u32);
        }
        cumulative = next;
    }
    Err("adaptive arithmetic target exceeded symbol total".to_string())
}

fn decode_sequence_anchor(
    decoder: &mut ArithmeticDecoder<'_>,
    model: &Model,
    board: &mut [u8; 64],
    castling: &mut u8,
    ep_file: &mut i8,
) -> Result<(), String> {
    let pieces = decode_symbol(decoder, model.n_row(), |_| true)?;
    if pieces > 32 {
        return Err("decoded piece count is too large".to_string());
    }
    let mut occupancy = 0u64;
    let mut remaining = pieces;
    for square in 0..64u32 {
        if remaining == 0 {
            break;
        }
        let squares_left = 64 - square;
        if remaining > squares_left {
            return Err("decoded occupancy exceeds board size".to_string());
        }
        if remaining == squares_left {
            occupancy |= (!0u64) << square;
            remaining = 0;
            break;
        }
        let left = square % 8 != 0 && ((occupancy >> (square - 1)) & 1) != 0;
        let down = square >= 8 && ((occupancy >> (square - 8)) & 1) != 0;
        let bit = decode_symbol(
            decoder,
            model.occ_context_row(square, remaining, left, down),
            |_| true,
        )?;
        if bit > 1 {
            return Err("decoded occupancy bit is out of range".to_string());
        }
        if bit == 1 {
            occupancy |= 1u64 << square;
            remaining -= 1;
        }
    }
    if remaining != 0 || occupancy.count_ones() != pieces {
        return Err("decoded occupancy does not match the piece count".to_string());
    }
    board.fill(0);
    let mut used = [0u32; PIECE_SYMBOLS];
    for square in 0..64usize {
        if (occupancy & (1u64 << square)) == 0 {
            continue;
        }
        let symbol = decode_symbol(decoder, model.piece_row(square, pieces), |candidate| {
            used[candidate] < PIECE_CAPS[candidate % 6]
        })?;
        used[symbol as usize] += 1;
        board[square] = symbol as u8 + 1;
    }
    let feasible = feasible_castling_mask(board) as u32;
    *castling = 0;
    if feasible != 0 {
        let bits = feasible.count_ones();
        let allowed_count = 1u32 << bits;
        let symbol = decode_symbol(decoder, model.castling_row(feasible), |candidate| {
            candidate < allowed_count as usize
        })?;
        *castling = expand_castling_symbol(symbol as u8, feasible as u8);
    }
    let ep_mask = ep_candidate_mask(board) as u32;
    *ep_file = -1;
    if ep_mask != 0 {
        let symbol = decode_symbol(decoder, model.ep_row(ep_mask), |candidate| {
            candidate == 0
                || (candidate >= 1
                    && candidate <= 8
                    && (ep_mask & (1u32 << (candidate - 1))) != 0)
        })?;
        if symbol != 0 {
            *ep_file = (symbol - 1) as i8;
        }
    }
    Ok(())
}

fn sequence_score_row(mode: u8, has_score: bool, score: i32) -> Result<u32, String> {
    if mode == 0 || !has_score {
        return Ok(0);
    }
    let magnitude = (score as i64).unsigned_abs();
    let bucket = (magnitude / 256).min(7) as u32;
    Ok(1 + (mode as u32 - 1) * 8 + bucket)
}

fn decode_sequence_full_result(
    decoder: &mut ArithmeticDecoder<'_>,
    model: &Model,
    pieces: u32,
    has_score: bool,
    score: i32,
) -> Result<u16, String> {
    let bucket = if has_score { score_bucket(score) } else { 16 };
    let context = pieces * model.result_buckets() + bucket;
    let symbol = decode_symbol(decoder, model.result_row(context), |_| true)?;
    match symbol {
        0 => Ok(0),
        1 => Ok(5000),
        2 => Ok(10000),
        3 => {
            let basis = decoder.decode_bits(16);
            if basis == 0 || basis == 5000 || basis == 10000 || basis > 10000 {
                return Err("decoded probability result is out of range".to_string());
            }
            Ok(basis as u16)
        }
        _ => Err("decoded result symbol is out of range".to_string()),
    }
}

fn decode_sequence_frame(bytes: &[u8], model: &Model) -> Result<Vec<ChessBoard>, String> {
    if bytes.len() < 20 {
        return Err("sequence frame header is truncated".to_string());
    }
    let frame_bytes = read_u32(bytes, 0)? as usize;
    let record_count = read_u32(bytes, 4)? as usize;
    let column_count = read_u16(bytes, 8)?;
    let flags = read_u16(bytes, 10)?;
    if frame_bytes != bytes.len()
        || record_count == 0
        || column_count != 1
        || flags != 0
    {
        return Err("invalid sequence frame header".to_string());
    }
    let column_id = bytes[12];
    let codec = bytes[13];
    let reserved = read_u16(bytes, 14)?;
    let stored = read_u32(bytes, 16)? as usize;
    if column_id != 1
        || codec != 3
        || reserved != 0
        || 20 + stored != bytes.len()
    {
        return Err("invalid sequence frame column descriptor".to_string());
    }
    let mut decoder = ArithmeticDecoder::new(&bytes[20..20 + stored]);
    let mut mode_counts: Vec<Vec<u32>> = (0..SEQUENCE_MODE_SYMBOLS as u32)
        .map(|mode| adaptive_symbol_counts(model.mode_row(mode)))
        .collect();
    let mut previous_board = [0u8; 64];
    let mut previous_castling = 0u8;
    let mut previous_ep = -1i8;
    let mut previous_has_score = false;
    let mut previous_score = 0i32;
    let mut previous_basis = 5000u16;
    let mut previous_mode = 0u8;
    let mut has_previous = false;
    let mut output = Vec::with_capacity(record_count);
    for _ in 0..record_count {
        let mode = if has_previous {
            let symbol = decode_adaptive_symbol(
                &mut decoder,
                &mut mode_counts[previous_mode as usize],
            )?;
            if symbol > 4 {
                return Err("decoded sequence mode is out of range".to_string());
            }
            symbol as u8
        } else {
            0
        };
        let mut board = [0u8; 64];
        let mut castling = 0u8;
        let mut ep_file = -1i8;
        if mode == 0 {
            decode_sequence_anchor(
                &mut decoder,
                model,
                &mut board,
                &mut castling,
                &mut ep_file,
            )?;
        } else {
            let mut walk_board = previous_board;
            let mut walk_castling = previous_castling;
            let mut walk_ep = previous_ep;
            for _ in 0..mode {
                let moves = generate_legal_moves(&walk_board, walk_castling, walk_ep);
                if moves.is_empty() {
                    return Err("decoded link has no legal moves".to_string());
                }
                let choice = decode_uniform(&mut decoder, moves.len() as u32) as usize;
                if choice >= moves.len() {
                    return Err("decoded move index is out of range".to_string());
                }
                let (next_board, next_castling, next_ep) =
                    canonical_after_white_move(&walk_board, walk_castling, moves[choice]);
                walk_board = next_board;
                walk_castling = next_castling;
                walk_ep = next_ep;
            }
            board = walk_board;
            castling = walk_castling;
            ep_file = walk_ep;
        }
        let row = sequence_score_row(mode, previous_has_score, previous_score)?;
        let symbol = decode_symbol(&mut decoder, model.score_row_at(row), |_| true)?;
        let (has_score, score) = if symbol == MISSING_SCORE_SYMBOL {
            (false, 0i32)
        } else {
            if symbol > 33 {
                return Err("decoded score bit length is out of range".to_string());
            }
            let value = if symbol > 0 {
                let low = decoder.decode_bits(symbol - 1);
                (1u64 << (symbol - 1)) | low
            } else {
                0
            };
            let residual = unzigzag_value(value);
            let prediction = if mode == 0 || !previous_has_score {
                material_balance(&board, model.material)
            } else if (mode & 1) != 0 {
                -(previous_score as i64)
            } else {
                previous_score as i64
            };
            let score = residual + prediction;
            if score < i32::MIN as i64 || score > i32::MAX as i64 {
                return Err("decoded score is outside int32".to_string());
            }
            (true, score as i32)
        };
        let pieces = board.iter().filter(|&&code| code != 0).count() as u32;
        let basis = if mode == 0 {
            decode_sequence_full_result(&mut decoder, model, pieces, has_score, score)?
        } else {
            let predicted = if (mode & 1) != 0 {
                10000u16 - previous_basis
            } else {
                previous_basis
            };
            let flag = decode_symbol(
                &mut decoder,
                model.result_flag_row(mode as u32),
                |_| true,
            )?;
            if flag == 0 {
                predicted
            } else {
                decode_sequence_full_result(&mut decoder, model, pieces, has_score, score)?
            }
        };
        output.push(encode_bullet_record(&board, has_score, score, basis)?);
        previous_board = board;
        previous_castling = castling;
        previous_ep = ep_file;
        previous_has_score = has_score;
        previous_score = score;
        previous_basis = basis;
        previous_mode = mode;
        has_previous = true;
    }
    Ok(output)
}

fn decode_frame(bytes: &[u8], model: &Model) -> Result<Vec<ChessBoard>, String> {
    if model.schema_id == 4 {
        return decode_sequence_frame(bytes, model);
    }
    if bytes.len() < 12 {
        return Err("frame header is truncated".to_string());
    }
    let frame_bytes = read_u32(bytes, 0)? as usize;
    let record_count = read_u32(bytes, 4)? as usize;
    let column_count = read_u16(bytes, 8)? as usize;
    let flags = read_u16(bytes, 10)?;
    let expected_columns = if model.schema_id == 3 { 6 } else { 5 };
    if flags != 0 || record_count == 0 || column_count != expected_columns {
        return Err("invalid frame header fields".to_string());
    }
    if frame_bytes != bytes.len() {
        return Err("frame byte count does not match the encoded frame".to_string());
    }
    let header_bytes = 12 + column_count * FRAME_COLUMN_DESCRIPTOR_BYTES;
    if bytes.len() < header_bytes {
        return Err("frame header is truncated".to_string());
    }
    let mut payloads: Vec<(usize, usize)> = Vec::with_capacity(column_count);
    let mut total_payload = 0usize;
    let mut offset = 12usize;
    for index in 0..column_count {
        let id = bytes[offset];
        let codec = bytes[offset + 1];
        let reserved = read_u16(bytes, offset + 2)?;
        let stored = read_u32(bytes, offset + 4)? as usize;
        offset += FRAME_COLUMN_DESCRIPTOR_BYTES;
        let expected_codec = if index < 5 { 1 } else { 2 };
        if id != (index + 1) as u8 || codec != expected_codec || reserved != 0 {
            return Err("unsupported or invalid column descriptor".to_string());
        }
        payloads.push((header_bytes + total_payload, stored));
        total_payload += stored;
    }
    if header_bytes + total_payload != bytes.len() {
        return Err("frame payload sizes do not add up".to_string());
    }
    let payload = |index: usize| -> Result<&[u8], String> {
        let (start, length) = payloads[index];
        bytes
            .get(start..start + length)
            .ok_or_else(|| "column payload is truncated".to_string())
    };

    let mut occupancies = Vec::with_capacity(record_count);
    let mut piece_counts = Vec::with_capacity(record_count);
    {
        let mut decoder = ArithmeticDecoder::new(payload(0)?);
        for _ in 0..record_count {
            let pieces = decode_symbol(&mut decoder, model.n_row(), |_| true)?;
            if pieces > 32 {
                return Err("decoded piece count is too large".to_string());
            }
            let mut remaining = pieces;
            let mut occupancy = 0u64;
            for rank in 0..8u32 {
                let byte = decode_symbol(&mut decoder, model.occ_row(rank, remaining), |candidate| {
                    popcount8(candidate as u8) <= remaining
                })?;
                occupancy |= (byte as u64) << (rank * 8);
                remaining -= popcount8(byte as u8);
            }
            if remaining != 0 || occupancy.count_ones() != pieces {
                return Err("decoded occupancy does not match the piece count".to_string());
            }
            occupancies.push(occupancy);
            piece_counts.push(pieces);
        }
    }

    let mut boards: Vec<[u8; 64]> = Vec::with_capacity(record_count);
    {
        let mut decoder = ArithmeticDecoder::new(payload(1)?);
        for index in 0..record_count {
            let mut board = [0u8; 64];
            let mut used = [0u32; PIECE_SYMBOLS];
            let occupancy = occupancies[index];
            for square in 0..64usize {
                if (occupancy & (1u64 << square)) == 0 {
                    continue;
                }
                let symbol = decode_symbol(
                    &mut decoder,
                    model.piece_row(square, piece_counts[index]),
                    |candidate| used[candidate] < PIECE_CAPS[candidate % 6],
                )?;
                used[symbol as usize] += 1;
                board[square] = symbol as u8 + 1;
            }
            boards.push(board);
        }
    }

    let score_symbols = model.score_symbols();
    let mut has_scores = Vec::with_capacity(record_count);
    let mut scores = Vec::with_capacity(record_count);
    {
        let mut decoder = ArithmeticDecoder::new(payload(3)?);
        for index in 0..record_count {
            let bit_length = decode_symbol(&mut decoder, model.score_row(), |_| true)?;
            if bit_length > 33 && bit_length != MISSING_SCORE_SYMBOL {
                return Err("decoded score bit length is out of range".to_string());
            }
            if bit_length == MISSING_SCORE_SYMBOL && model.schema_id == 1 {
                return Err("missing score symbol in schema 1 frame".to_string());
            }
            if bit_length == MISSING_SCORE_SYMBOL {
                if score_symbols <= MISSING_SCORE_SYMBOL {
                    return Err("missing score symbol in unsupported schema".to_string());
                }
                has_scores.push(false);
                scores.push(0);
                continue;
            }
            let value = if bit_length > 0 {
                let low = decoder.decode_bits(bit_length - 1);
                (1u64 << (bit_length - 1)) | low
            } else {
                0
            };
            let residual = unzigzag_value(value);
            let material = material_balance(&boards[index], model.material);
            let score = residual + material;
            if score < i32::MIN as i64 || score > i32::MAX as i64 {
                return Err("decoded score is outside int32".to_string());
            }
            has_scores.push(true);
            scores.push(score as i32);
        }
    }

    let buckets = model.result_buckets();
    let mut bases = Vec::with_capacity(record_count);
    {
        let mut decoder = ArithmeticDecoder::new(payload(4)?);
        for index in 0..record_count {
            let bucket = if has_scores[index] {
                score_bucket(scores[index])
            } else {
                16
            };
            let context = piece_counts[index] * buckets + bucket;
            let symbol = decode_symbol(&mut decoder, model.result_row(context), |_| true)?;
            let basis = match symbol {
                0 => 0u16,
                1 => 5000u16,
                2 => 10000u16,
                3 => {
                    let basis = decoder.decode_bits(16);
                    if basis == 0 || basis == 5000 || basis == 10000 || basis > 10000 {
                        return Err("decoded probability result is out of range".to_string());
                    }
                    basis as u16
                }
                _ => return Err("decoded result symbol is out of range".to_string()),
            };
            bases.push(basis);
        }
    }

    let mut output = Vec::with_capacity(record_count);
    for index in 0..record_count {
        output.push(encode_bullet_record(
            &boards[index],
            has_scores[index],
            scores[index],
            bases[index],
        )?);
    }
    Ok(output)
}

fn decode_job(job: &FrameJob) -> Result<Vec<ChessBoard>, String> {
    let shard = &job.shard;
    let frame = &shard.frames[job.frame_index];
    let mut file = File::open(&shard.path)
        .map_err(|error| format!("{}: {error}", shard.path.display()))?;
    file.seek(SeekFrom::Start(frame.offset))
        .map_err(|error| format!("{}: {error}", shard.path.display()))?;
    let mut bytes = vec![0u8; frame.bytes as usize];
    file.read_exact(&mut bytes)
        .map_err(|error| format!("{}: {error}", shard.path.display()))?;
    let records = decode_frame(&bytes, &shard.model)?;
    if records.len() != frame.record_count as usize {
        return Err("decoded record count does not match shard directory".to_string());
    }
    Ok(records)
}

impl ArspDataLoader {
    pub fn new(dataset: &Path, config: ArspConfig) -> Result<Self, String> {
        let scan = scan_dataset(dataset)?;
        Ok(Self {
            dataset: Arc::new(scan),
            config: ArspConfig {
                threads: config.threads.max(1),
                prefetch_frames: config.prefetch_frames.max(1),
                shuffle_positions: config.shuffle_positions.max(1),
                chunk_positions: config.chunk_positions.max(1),
                seed: config.seed,
            },
        })
    }

    pub fn positions(&self) -> u64 {
        self.dataset.total_positions
    }

    pub fn summary(&self) -> String {
        format!(
            "ARSP dataset {}: {} positions, {} frames, {} shards, {} model(s), {} decode thread(s), prefetch {} frame(s), shuffle buffer {} positions, chunk {} positions, seed {}",
            self.dataset.root.display(),
            self.dataset.total_positions,
            self.dataset.frames.len(),
            self.dataset.shards,
            self.dataset.models,
            self.config.threads,
            self.config.prefetch_frames,
            self.effective_shuffle_capacity(),
            self.config.chunk_positions,
            self.config.seed,
        )
    }

    fn effective_shuffle_capacity(&self) -> usize {
        let total = self.dataset.total_positions.min(usize::MAX as u64) as usize;
        self.config.shuffle_positions.min(total.max(1)).max(1)
    }

    /// Decode each frame in manifest order once and write the BulletFormat
    /// ChessBoard bytes to `output`. Used by the `arsp-export` verification
    /// command; training uses the asynchronous streaming loader directly.
    pub fn export_once(&self, output: &Path, limit: Option<usize>) -> Result<usize, String> {
        let file = File::create(output).map_err(|error| format!("{}: {error}", output.display()))?;
        let mut writer = BufWriter::new(file);
        let mut written = 0usize;
        for job in &self.dataset.frames {
            if limit.is_some_and(|limit| written >= limit) {
                break;
            }
            let records = decode_job(job)?;
            let remaining = limit.map(|limit| limit - written).unwrap_or(records.len());
            let take = remaining.min(records.len());
            let slice = &records[..take];
            let bytes = unsafe {
                std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
            };
            use std::io::Write;
            writer
                .write_all(bytes)
                .map_err(|error| format!("{}: {error}", output.display()))?;
            written += take;
            if limit.is_some_and(|limit| written >= limit) {
                break;
            }
        }
        use std::io::Write;
        writer.flush().map_err(|error| format!("{}: {error}", output.display()))?;
        Ok(written)
    }
}

fn send_bounded(
    sender: &SyncSender<Vec<ChessBoard>>,
    chunk: Vec<ChessBoard>,
    stop: &AtomicBool,
) -> bool {
    let mut pending = chunk;
    loop {
        match sender.try_send(pending) {
            Ok(()) => return true,
            Err(TrySendError::Full(item)) => {
                if stop.load(Ordering::Relaxed) {
                    return false;
                }
                pending = item;
                thread::sleep(Duration::from_micros(200));
            }
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
}

fn shuffle_worker(
    decoded_rx: Receiver<Result<Vec<ChessBoard>, String>>,
    chunk_tx: SyncSender<Vec<ChessBoard>>,
    capacity: usize,
    chunk_positions: usize,
    seed: u64,
    stop: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
) {
    let mut rng = Rng::new(seed);
    let mut buffer: Vec<ChessBoard> = Vec::with_capacity(capacity);
    loop {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let decoded = match decoded_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(decoded) => decoded,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let records = match decoded {
            Ok(records) => records,
            Err(message) => {
                let mut slot = error.lock().unwrap();
                if slot.is_none() {
                    *slot = Some(message);
                }
                stop.store(true, Ordering::Relaxed);
                return;
            }
        };
        for record in records {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            buffer.push(record);
            if buffer.len() >= capacity {
                rng.shuffle(&mut buffer);
                let chunk_size = chunk_positions.min(buffer.len()).max(1);
                let mut start = 0;
                while start < buffer.len() {
                    let end = (start + chunk_size).min(buffer.len());
                    let chunk = buffer[start..end].to_vec();
                    if !send_bounded(&chunk_tx, chunk, &stop) {
                        return;
                    }
                    start = end;
                }
                buffer.clear();
            }
        }
    }
}

impl DataReader<ChessBoard> for ArspDataLoader {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _skip_count: usize, mut f: F) {
        let config = self.config;
        let capacity = self.effective_shuffle_capacity();
        let stop = Arc::new(AtomicBool::new(false));
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let prefetch = config.prefetch_frames;
        let (job_tx, job_rx) = mpsc::sync_channel::<FrameJob>(prefetch);
        let (decoded_tx, decoded_rx) =
            mpsc::sync_channel::<Result<Vec<ChessBoard>, String>>(prefetch);
        let (chunk_tx, chunk_rx) = mpsc::sync_channel::<Vec<ChessBoard>>(2);

        let dispatcher = {
            let dataset = self.dataset.clone();
            let stop = stop.clone();
            thread::spawn(move || {
                let mut rng = Rng::new(config.seed ^ 0xA5A5_5A5A_1234_5678);
                let mut order: Vec<usize> = (0..dataset.frames.len()).collect();
                'epochs: loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    rng.shuffle(&mut order);
                    for &index in &order {
                        if stop.load(Ordering::Relaxed) {
                            break 'epochs;
                        }
                        let mut pending = Some(dataset.frames[index].clone());
                        loop {
                            match job_tx.try_send(pending.take().unwrap()) {
                                Ok(()) => break,
                                Err(TrySendError::Full(job)) => {
                                    if stop.load(Ordering::Relaxed) {
                                        break 'epochs;
                                    }
                                    pending = Some(job);
                                    thread::sleep(Duration::from_micros(200));
                                }
                                Err(TrySendError::Disconnected(_)) => break 'epochs,
                            }
                        }
                    }
                }
            })
        };

        let job_rx = Arc::new(Mutex::new(job_rx));
        let mut workers = Vec::with_capacity(config.threads);
        for _ in 0..config.threads {
            let job_rx = Arc::clone(&job_rx);
            let decoded_tx = decoded_tx.clone();
            let stop = stop.clone();
            let error = error.clone();
            workers.push(thread::spawn(move || {
                loop {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let job = {
                        let receiver = job_rx.lock().unwrap();
                        match receiver.recv_timeout(Duration::from_millis(50)) {
                            Ok(job) => Some(job),
                            Err(mpsc::RecvTimeoutError::Timeout) => None,
                            Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                    };
                    let Some(job) = job else {
                        continue;
                    };
                    let decoded = decode_job(&job);
                    if let Err(message) = &decoded {
                        let mut slot = error.lock().unwrap();
                        if slot.is_none() {
                            *slot = Some(message.clone());
                        }
                        stop.store(true, Ordering::Relaxed);
                        let _ = decoded_tx.try_send(Err(message.clone()));
                        return;
                    }
                    let mut pending = Some(decoded);
                    loop {
                        match decoded_tx.try_send(pending.take().unwrap()) {
                            Ok(()) => break,
                            Err(TrySendError::Full(item)) => {
                                if stop.load(Ordering::Relaxed) {
                                    return;
                                }
                                pending = Some(item);
                                thread::sleep(Duration::from_micros(200));
                            }
                            Err(TrySendError::Disconnected(_)) => return,
                        }
                    }
                }
            }));
        }
        drop(decoded_tx);

        let shuffler = {
            let stop = stop.clone();
            let error = error.clone();
            thread::spawn(move || {
                shuffle_worker(
                    decoded_rx,
                    chunk_tx,
                    capacity,
                    config.chunk_positions,
                    config.seed,
                    stop,
                    error,
                );
            })
        };

        loop {
            match chunk_rx.recv() {
                Ok(chunk) => {
                    if f(&chunk) {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        stop.store(true, Ordering::Relaxed);
        drop(chunk_rx);
        drop(job_rx);
        let _ = dispatcher.join();
        for worker in workers {
            let _ = worker.join();
        }
        let _ = shuffler.join();
        if let Some(message) = error.lock().unwrap().take() {
            panic!("ARSP loader failed: {message}");
        }
    }
}
