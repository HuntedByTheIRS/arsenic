use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::ptr;

use crate::error::{AxcpError, Result};
use crate::ffi;
use crate::model::Schema;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEntry {
    pub file: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardEntry {
    pub file: String,
    pub sha256: String,
    pub bytes: u64,
    pub positions: u64,
    pub frames: u32,
    pub shard_id: u64,
    pub model: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub format: String,
    pub version: u16,
    pub schema_id: Schema,
    pub models: Vec<ModelEntry>,
    pub shards: Vec<ShardEntry>,
    pub positions: u64,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            format: "axcp".to_owned(),
            version: 1,
            schema_id: Schema::CURRENT,
            models: Vec::new(),
            shards: Vec::new(),
            positions: 0,
        }
    }
}

impl Manifest {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = ffi::path_to_c_string(path.as_ref())?;
        let mut raw = ffi::RawManifest::default();
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `path` is a C string and `raw` is a zeroed output record.
        let code = unsafe { ffi::axcp_manifest_load(path.as_ptr(), &mut raw, &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let status = unsafe { ffi::check_status(code, error, "cannot load manifest") };
        let result = match status {
            Ok(()) => {
                // SAFETY: a successful load leaves `raw` populated until free.
                let manifest = unsafe { manifest_from_raw(&raw) };
                Ok(manifest)
            }
            Err(error) => Err(error),
        };
        // SAFETY: `raw` is either zeroed or populated by axcp_manifest_load.
        unsafe { ffi::axcp_manifest_free(&mut raw) };
        result
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = ffi::path_to_c_string(path.as_ref())?;
        let format = CString::new(self.format.as_str())
            .map_err(|_| AxcpError::new("manifest format contains a NUL byte"))?;

        let mut model_strings = Vec::with_capacity(self.models.len());
        for model in &self.models {
            let file = CString::new(model.file.as_str())
                .map_err(|_| AxcpError::new("model file contains a NUL byte"))?;
            let sha256 = CString::new(model.sha256.as_str())
                .map_err(|_| AxcpError::new("model SHA-256 contains a NUL byte"))?;
            model_strings.push((file, sha256));
        }
        let mut shard_strings = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            let file = CString::new(shard.file.as_str())
                .map_err(|_| AxcpError::new("shard file contains a NUL byte"))?;
            let sha256 = CString::new(shard.sha256.as_str())
                .map_err(|_| AxcpError::new("shard SHA-256 contains a NUL byte"))?;
            let model = CString::new(shard.model.as_str())
                .map_err(|_| AxcpError::new("shard model contains a NUL byte"))?;
            shard_strings.push((file, sha256, model));
        }

        let raw_models: Vec<ffi::RawModelEntry> = self
            .models
            .iter()
            .zip(model_strings.iter())
            .map(|(model, strings)| ffi::RawModelEntry {
                file: strings.0.as_ptr().cast_mut(),
                sha256: strings.1.as_ptr().cast_mut(),
                bytes: model.bytes,
            })
            .collect();
        let raw_shards: Vec<ffi::RawShardEntry> = self
            .shards
            .iter()
            .zip(shard_strings.iter())
            .map(|(shard, strings)| ffi::RawShardEntry {
                file: strings.0.as_ptr().cast_mut(),
                sha256: strings.1.as_ptr().cast_mut(),
                bytes: shard.bytes,
                positions: shard.positions,
                frames: shard.frames,
                shard_id: shard.shard_id,
                model: strings.2.as_ptr().cast_mut(),
            })
            .collect();
        let raw = ffi::RawManifest {
            format: format.as_ptr().cast_mut(),
            version: self.version,
            schema_id: self.schema_id.id(),
            positions: self.positions,
            models: if raw_models.is_empty() {
                ptr::null_mut()
            } else {
                raw_models.as_ptr().cast_mut()
            },
            model_count: raw_models.len(),
            shards: if raw_shards.is_empty() {
                ptr::null_mut()
            } else {
                raw_shards.as_ptr().cast_mut()
            },
            shard_count: raw_shards.len(),
        };
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: all C strings and entry arrays outlive the call.
        let code = unsafe { ffi::axcp_manifest_save(path.as_ptr(), &raw, &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot save manifest") }
    }

    pub fn recompute_positions(&mut self) {
        self.positions = self.shards.iter().map(|shard| shard.positions).sum();
    }
}

/// # Safety
///
/// `raw` must be a manifest returned by `axcp_manifest_load` and still alive.
unsafe fn manifest_from_raw(raw: &ffi::RawManifest) -> Manifest {
    // SAFETY: load guarantees `format` is a NUL-terminated string or null.
    let format = unsafe { read_string(raw.format) };
    let schema_id = Schema::from_id(raw.schema_id).unwrap_or(Schema::CURRENT);
    let mut models = Vec::with_capacity(raw.model_count);
    if !raw.models.is_null() && raw.model_count != 0 {
        // SAFETY: load provides `model_count` entries at `models`.
        let entries = unsafe { std::slice::from_raw_parts(raw.models, raw.model_count) };
        for entry in entries {
            // SAFETY: each model entry owns two NUL-terminated strings.
            let file = unsafe { read_string(entry.file) };
            // SAFETY: same field guarantee for sha256.
            let sha256 = unsafe { read_string(entry.sha256) };
            models.push(ModelEntry {
                file,
                sha256,
                bytes: entry.bytes,
            });
        }
    }
    let mut shards = Vec::with_capacity(raw.shard_count);
    if !raw.shards.is_null() && raw.shard_count != 0 {
        // SAFETY: load provides `shard_count` entries at `shards`.
        let entries = unsafe { std::slice::from_raw_parts(raw.shards, raw.shard_count) };
        for entry in entries {
            // SAFETY: each shard entry owns three NUL-terminated strings.
            let file = unsafe { read_string(entry.file) };
            // SAFETY: same field guarantee for sha256.
            let sha256 = unsafe { read_string(entry.sha256) };
            // SAFETY: same field guarantee for model.
            let model = unsafe { read_string(entry.model) };
            shards.push(ShardEntry {
                file,
                sha256,
                bytes: entry.bytes,
                positions: entry.positions,
                frames: entry.frames,
                shard_id: entry.shard_id,
                model,
            });
        }
    }
    Manifest {
        format,
        version: raw.version,
        schema_id,
        models,
        shards,
        positions: raw.positions,
    }
}

/// # Safety
///
/// `pointer` must be null or point to a NUL-terminated string owned by the manifest.
unsafe fn read_string(pointer: *const c_char) -> String {
    if pointer.is_null() {
        return String::new();
    }
    // SAFETY: the caller guarantees a valid NUL-terminated string.
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}
