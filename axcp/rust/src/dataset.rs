use std::collections::HashMap;
use std::ffi::c_char;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::ptr;

use crate::error::{AxcpError, Result};
use crate::ffi;
use crate::hash::{hex_encode, sha256_file};
use crate::manifest::Manifest;
use crate::model::{Model, Schema};
use crate::record::Record;
use crate::shard::{validate_shard_against_entry, ShardReader};

pub const DEFAULT_FRAME_RECORDS: u32 = 16_384;
pub const DEFAULT_SHARD_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DedupMode {
    None = 0,
    Frame = 1,
    Shard = 2,
}

impl DedupMode {
    pub const fn id(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackOptions {
    pub frame_records: u32,
    pub shard_bytes: u64,
    pub dedup: DedupMode,
    pub preserve_fen: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            frame_records: DEFAULT_FRAME_RECORDS,
            shard_bytes: DEFAULT_SHARD_BYTES,
            dedup: DedupMode::Frame,
            preserve_fen: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackStats {
    pub input_positions: u64,
    pub appended_positions: u64,
    pub appended_bytes: u64,
    pub skipped_duplicates: u64,
    pub appended_shards: u32,
}

impl From<ffi::RawDatasetStats> for PackStats {
    fn from(stats: ffi::RawDatasetStats) -> Self {
        Self {
            input_positions: stats.input_positions,
            appended_positions: stats.appended_positions,
            appended_bytes: stats.appended_bytes,
            skipped_duplicates: stats.skipped_duplicates,
            appended_shards: stats.appended_shards,
        }
    }
}

/// Streaming append-only dataset writer.
pub struct DatasetWriter {
    ptr: ptr::NonNull<std::ffi::c_void>,
    options: PackOptions,
    schema: Schema,
}

// SAFETY: DatasetWriter methods require &mut self, so moving it between threads
// does not permit shared access.
unsafe impl Send for DatasetWriter {}

impl DatasetWriter {
    pub fn open(directory: impl AsRef<Path>, model: &Model, options: PackOptions) -> Result<Self> {
        let directory = ffi::path_to_c_string(directory.as_ref())?;
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: the bridge allocates a dataset writer and reports failures.
        let handle = unsafe { ffi::axcp_dataset_writer_new(&mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let ptr = unsafe { ffi::check_handle(handle, error, "cannot create dataset writer")? };
        let writer = Self {
            ptr,
            options,
            schema: model.schema(),
        };
        let raw = ffi::RawDatasetOptions {
            frame_records: options.frame_records,
            shard_bytes: options.shard_bytes,
            dedup: options.dedup.id(),
        };
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: the writer is live, `directory` is a C string, and the model
        // and options are valid for the duration of the call.
        let code = unsafe {
            ffi::axcp_dataset_writer_open(
                writer.ptr.as_ptr(),
                directory.as_ptr(),
                model.as_ptr(),
                &raw,
                &mut error,
            )
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot open dataset writer")? };
        Ok(writer)
    }

    pub fn add_record(&mut self, record: &Record) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `record` is readable.
        let code = unsafe { ffi::axcp_dataset_writer_add(self.ptr.as_ptr(), record, &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot add dataset record") }
    }

    pub fn add_records(&mut self, records: &[Record]) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `records` is readable for its length.
        let code = unsafe {
            ffi::axcp_dataset_writer_add_many(
                self.ptr.as_ptr(),
                records.as_ptr(),
                records.len(),
                &mut error,
            )
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot add dataset records") }
    }

    pub fn add_text_line(&mut self, line: &str) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `line` is readable for its length.
        let code = unsafe {
            ffi::axcp_dataset_writer_add_text(
                self.ptr.as_ptr(),
                line.as_ptr(),
                line.len(),
                u8::from(self.options.preserve_fen),
                &mut error,
            )
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot add dataset text line") }
    }

    pub fn finish(self) -> Result<PackStats> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is a live writer owned by this object.
        let code = unsafe { ffi::axcp_dataset_writer_finish(self.ptr.as_ptr(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot finish dataset writer")? };
        let mut raw = ffi::RawDatasetStats::default();
        // SAFETY: `self.ptr` is live and `raw` is a valid output.
        unsafe { ffi::axcp_dataset_writer_stats(self.ptr.as_ptr(), &mut raw) };
        Ok(raw.into())
    }

    pub fn stats(&self) -> PackStats {
        let mut raw = ffi::RawDatasetStats::default();
        // SAFETY: `self.ptr` is live and `raw` is a valid output.
        unsafe { ffi::axcp_dataset_writer_stats(self.ptr.as_ptr(), &mut raw) };
        raw.into()
    }

    pub fn dataset_positions(&self) -> u64 {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_dataset_writer_dataset_positions(self.ptr.as_ptr()) }
    }

    pub fn schema(&self) -> Schema {
        self.schema
    }
}

impl Drop for DatasetWriter {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is exclusively owned and was created by the bridge.
        unsafe { ffi::axcp_dataset_writer_free(self.ptr.as_ptr()) };
    }
}

/// Packs text lines into a dataset. Blank lines and lines starting with `#` are skipped.
pub fn pack_lines<I, S>(
    directory: impl AsRef<Path>,
    lines: I,
    model: &Model,
    options: PackOptions,
) -> Result<PackStats>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut writer = DatasetWriter::open(directory, model, options)?;
    for (index, line) in lines.into_iter().enumerate() {
        let line = line.as_ref().trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        writer
            .add_text_line(line)
            .map_err(|error| AxcpError::new(format!("line {}: {error}", index + 1)))?;
    }
    writer.finish()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetInfo {
    pub schema: Schema,
    pub positions: u64,
    pub models: usize,
    pub shards: usize,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyReport {
    pub models: usize,
    pub shards: usize,
    pub positions: u64,
    pub bytes: u64,
}

/// A readable AXCP dataset directory.
pub struct Dataset {
    dir: PathBuf,
    manifest: Manifest,
}

impl Dataset {
    pub fn open(directory: impl AsRef<Path>) -> Result<Self> {
        let dir = directory.as_ref().to_path_buf();
        let manifest = Manifest::load(dir.join("manifest.json"))?;
        Ok(Self { dir, manifest })
    }

    pub fn directory(&self) -> &Path {
        &self.dir
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn info(&self) -> DatasetInfo {
        DatasetInfo {
            schema: self.manifest.schema_id,
            positions: self.manifest.positions,
            models: self.manifest.models.len(),
            shards: self.manifest.shards.len(),
            bytes: self.manifest.shards.iter().map(|shard| shard.bytes).sum(),
        }
    }

    pub fn records(&self) -> DatasetRecords<'_> {
        DatasetRecords {
            dataset: self,
            models: HashMap::new(),
            shard_index: 0,
            reader: None,
            frame_index: 0,
            current: Vec::new().into_iter(),
            done: false,
        }
    }

    pub fn read_all(&self) -> Result<Vec<Record>> {
        let mut records = Vec::new();
        for record in self.records() {
            records.push(record?);
        }
        Ok(records)
    }

    pub fn decode_text(&self) -> Result<String> {
        let mut text = String::new();
        for record in self.records() {
            text.push_str(&record?.to_text()?);
            text.push('\n');
        }
        Ok(text)
    }

    pub fn write_text<W: Write>(&self, writer: &mut W, limit: Option<u64>) -> Result<u64> {
        let mut written = 0u64;
        for record in self.records() {
            if limit.is_some_and(|limit| written >= limit) {
                break;
            }
            let line = record?.to_text()?;
            writeln!(writer, "{line}")
                .map_err(|error| AxcpError::new(format!("cannot write decoded text: {error}")))?;
            written += 1;
        }
        Ok(written)
    }

    pub fn verify(&self) -> Result<VerifyReport> {
        let mut models = HashMap::new();
        for entry in &self.manifest.models {
            let path = self.dir.join(&entry.file);
            let digest = sha256_file(&path)
                .map_err(|error| AxcpError::new(format!("{}: {error}", path.display())))?;
            let actual = hex_encode(&digest);
            if actual != entry.sha256 {
                return Err(AxcpError::new(format!(
                    "{}: model SHA-256 does not match manifest",
                    path.display()
                )));
            }
            let metadata = fs::metadata(&path)
                .map_err(|error| AxcpError::new(format!("{}: {error}", path.display())))?;
            if metadata.len() != entry.bytes {
                return Err(AxcpError::new(format!(
                    "{}: model size does not match manifest",
                    path.display()
                )));
            }
            let model = Model::from_file(&path)
                .map_err(|error| AxcpError::new(format!("{}: {error}", path.display())))?;
            if model.schema() != self.manifest.schema_id {
                return Err(AxcpError::new(format!(
                    "{}: model schema does not match manifest",
                    path.display()
                )));
            }
            models.insert(entry.sha256.clone(), model);
        }

        let mut total_positions = 0u64;
        let mut total_bytes = 0u64;
        for entry in &self.manifest.shards {
            let path = self.dir.join(&entry.file);
            let digest = sha256_file(&path)
                .map_err(|error| AxcpError::new(format!("{}: {error}", path.display())))?;
            if hex_encode(&digest) != entry.sha256 {
                return Err(AxcpError::new(format!(
                    "{}: shard SHA-256 does not match manifest",
                    path.display()
                )));
            }
            let model = models.get(&entry.model).ok_or_else(|| {
                AxcpError::new(format!(
                    "{}: shard model {} is missing from the manifest",
                    path.display(),
                    entry.model
                ))
            })?;
            let mut reader = ShardReader::new()?;
            reader.open(&path)?;
            validate_shard_against_entry(
                &reader,
                self.manifest.schema_id,
                &entry.model,
                entry.positions,
                entry.frames,
                entry.bytes,
                entry.shard_id,
            )
            .map_err(|error| AxcpError::new(format!("{}: {error}", path.display())))?;
            let mut decoded = 0u64;
            for frame in 0..reader.frame_count() {
                let records = reader.read_frame(frame, model)?;
                decoded += records.len() as u64;
            }
            if decoded != entry.positions {
                return Err(AxcpError::new(format!(
                    "{}: decoded position count does not match manifest",
                    path.display()
                )));
            }
            total_positions += entry.positions;
            total_bytes += entry.bytes;
        }
        if total_positions != self.manifest.positions {
            return Err(AxcpError::new(
                "manifest position total does not match shards",
            ));
        }
        Ok(VerifyReport {
            models: self.manifest.models.len(),
            shards: self.manifest.shards.len(),
            positions: total_positions,
            bytes: total_bytes,
        })
    }
}

pub struct DatasetRecords<'a> {
    dataset: &'a Dataset,
    models: HashMap<String, Model>,
    shard_index: usize,
    reader: Option<ShardReader>,
    frame_index: u32,
    current: std::vec::IntoIter<Record>,
    done: bool,
}

impl DatasetRecords<'_> {
    fn fail(&mut self, error: AxcpError) -> Option<Result<Record>> {
        self.done = true;
        Some(Err(error))
    }
}

impl Iterator for DatasetRecords<'_> {
    type Item = Result<Record>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(record) = self.current.next() {
                return Some(Ok(record));
            }
            if self.done {
                return None;
            }
            if self.reader.is_some() {
                let entry = match self.dataset.manifest.shards.get(self.shard_index) {
                    Some(entry) => entry.clone(),
                    None => {
                        self.done = true;
                        return None;
                    }
                };
                let frame_count = self
                    .reader
                    .as_ref()
                    .map(ShardReader::frame_count)
                    .unwrap_or(0);
                if self.frame_index < frame_count {
                    let frame = self.frame_index;
                    self.frame_index += 1;
                    let Some(model) = self.models.get(&entry.model) else {
                        let error = AxcpError::new(format!("model {} is not loaded", entry.model));
                        return self.fail(error);
                    };
                    let result = match self.reader.as_mut() {
                        Some(reader) => reader.read_frame(frame, model),
                        None => {
                            let error = AxcpError::new("shard reader is not open");
                            return self.fail(error);
                        }
                    };
                    match result {
                        Ok(records) => {
                            self.current = records.into_iter();
                            continue;
                        }
                        Err(error) => return self.fail(error),
                    }
                }
                self.reader = None;
                self.shard_index += 1;
            }

            if self.shard_index >= self.dataset.manifest.shards.len() {
                self.done = true;
                return None;
            }
            let entry = self.dataset.manifest.shards[self.shard_index].clone();
            if !self.models.contains_key(&entry.model) {
                let model_entry = match self
                    .dataset
                    .manifest
                    .models
                    .iter()
                    .find(|model| model.sha256 == entry.model)
                {
                    Some(model) => model.clone(),
                    None => {
                        let error = AxcpError::new(format!(
                            "shard model {} is missing from the manifest",
                            entry.model
                        ));
                        return self.fail(error);
                    }
                };
                let model_path = self.dataset.dir.join(&model_entry.file);
                let model = match Model::from_file(&model_path) {
                    Ok(model) => model,
                    Err(error) => {
                        return self
                            .fail(AxcpError::new(format!("{}: {error}", model_path.display())))
                    }
                };
                if model.schema() != self.dataset.manifest.schema_id {
                    return self.fail(AxcpError::new(format!(
                        "{}: model schema does not match manifest",
                        model_path.display()
                    )));
                }
                match model.sha256_hex() {
                    Ok(digest) if digest == entry.model => {}
                    Ok(_) => {
                        return self.fail(AxcpError::new(format!(
                            "{}: model SHA-256 does not match manifest",
                            model_path.display()
                        )))
                    }
                    Err(error) => {
                        return self
                            .fail(AxcpError::new(format!("{}: {error}", model_path.display())))
                    }
                }
                self.models.insert(entry.model.clone(), model);
            }
            let shard_path = self.dataset.dir.join(&entry.file);
            let mut reader = match ShardReader::new() {
                Ok(reader) => reader,
                Err(error) => return self.fail(error),
            };
            if let Err(error) = reader.open(&shard_path) {
                return self.fail(AxcpError::new(format!("{}: {error}", shard_path.display())));
            }
            if let Err(error) = validate_shard_against_entry(
                &reader,
                self.dataset.manifest.schema_id,
                &entry.model,
                entry.positions,
                entry.frames,
                entry.bytes,
                entry.shard_id,
            ) {
                return self.fail(AxcpError::new(format!("{}: {error}", shard_path.display())));
            }
            self.reader = Some(reader);
            self.frame_index = 0;
        }
    }
}

pub fn read_dataset(directory: impl AsRef<Path>) -> Result<Vec<Record>> {
    Dataset::open(directory)?.read_all()
}

pub fn decode_dataset(directory: impl AsRef<Path>) -> Result<String> {
    Dataset::open(directory)?.decode_text()
}

pub fn verify_dataset(directory: impl AsRef<Path>) -> Result<VerifyReport> {
    Dataset::open(directory)?.verify()
}
