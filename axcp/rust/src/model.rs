use std::ffi::{c_char, c_void};
use std::fmt;
use std::fs;
use std::path::Path;
use std::ptr;

use crate::error::{AxcpError, Result};
use crate::ffi;
use crate::hash::hex_encode;
use crate::record::Record;

const DEFAULT_V1: &[u8] = include_bytes!("../../models/default-v1.axcpm");
const DEFAULT_V2: &[u8] = include_bytes!("../../models/default-v2.axcpm");
const DEFAULT_V3: &[u8] = include_bytes!("../../models/default-v3.axcpm");
const DEFAULT_V4: &[u8] = include_bytes!("../../models/default-v4.axcpm");

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Schema {
    V1 = 1,
    V2 = 2,
    V3 = 3,
    V4 = 4,
}

impl Schema {
    pub const CURRENT: Self = Self::V4;

    pub const fn id(self) -> u16 {
        self as u16
    }

    pub fn from_id(id: u16) -> Result<Self> {
        match id {
            1 => Ok(Self::V1),
            2 => Ok(Self::V2),
            3 => Ok(Self::V3),
            4 => Ok(Self::V4),
            _ => Err(AxcpError::new(format!("unsupported schema id {id}"))),
        }
    }
}

impl fmt::Display for Schema {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.id())
    }
}

/// A parsed AXCP frequency model.
pub struct Model {
    ptr: ptr::NonNull<c_void>,
}

// SAFETY: Every bridge function that accepts a Model only reads it through a
// const reference, and Model has no mutating methods in the Rust API.
unsafe impl Send for Model {}
// SAFETY: The same immutable-read-only contract makes shared references safe.
unsafe impl Sync for Model {}

impl Model {
    pub fn new(schema: Schema) -> Result<Self> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: the bridge allocates a new Model and writes an error on failure.
        let handle = unsafe { ffi::axcp_model_new(schema.id(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let ptr = unsafe { ffi::check_handle(handle, error, "cannot create model")? };
        Ok(Self { ptr })
    }

    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `bytes` is readable for its length and the output slot is valid.
        let handle = unsafe { ffi::axcp_model_parse(bytes.as_ptr(), bytes.len(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let ptr = unsafe { ffi::check_handle(handle, error, "cannot parse model")? };
        Ok(Self { ptr })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| AxcpError::new(format!("cannot read {}: {error}", path.display())))?;
        Self::parse_bytes(&bytes)
    }

    pub fn default_for_schema(schema: Schema) -> Result<Self> {
        let bytes = match schema {
            Schema::V1 => DEFAULT_V1,
            Schema::V2 => DEFAULT_V2,
            Schema::V3 => DEFAULT_V3,
            Schema::V4 => DEFAULT_V4,
        };
        Self::parse_bytes(bytes)
    }

    pub fn default_v4() -> Result<Self> {
        Self::default_for_schema(Schema::V4)
    }

    pub fn schema_id(&self) -> u16 {
        // SAFETY: `self.ptr` is a live model pointer owned by this object.
        unsafe { ffi::axcp_model_schema(self.ptr.as_ptr()) }
    }

    pub fn schema(&self) -> Schema {
        Schema::from_id(self.schema_id()).unwrap_or(Schema::CURRENT)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut data: *mut u8 = ptr::null_mut();
        let mut length = 0usize;
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and the output slots are initialized.
        let code = unsafe {
            ffi::axcp_model_serialize(self.ptr.as_ptr(), &mut data, &mut length, &mut error)
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot serialize model")? };
        // SAFETY: on success the bridge returned a malloc block of `length` bytes.
        Ok(unsafe { ffi::take_bytes(data, length) })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = ffi::path_to_c_string(path.as_ref())?;
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `path` is a valid C string.
        let code = unsafe { ffi::axcp_model_save(self.ptr.as_ptr(), path.as_ptr(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot save model") }
    }

    pub fn sha256(&self) -> Result<[u8; 32]> {
        let mut out = [0u8; 32];
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `out` has 32 writable bytes.
        let code =
            unsafe { ffi::axcp_model_sha256(self.ptr.as_ptr(), out.as_mut_ptr(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot hash model")? };
        Ok(out)
    }

    pub fn sha256_hex(&self) -> Result<String> {
        Ok(hex_encode(&self.sha256()?))
    }

    pub fn try_clone(&self) -> Result<Self> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and the bridge copies the C++ model.
        let handle = unsafe { ffi::axcp_model_clone(self.ptr.as_ptr(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let ptr = unsafe { ffi::check_handle(handle, error, "cannot clone model")? };
        Ok(Self { ptr })
    }

    pub(crate) fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr()
    }

    /// # Safety
    ///
    /// `ptr` must be a non-null model handle returned by the bridge and not
    /// owned by another Rust wrapper.
    pub(crate) unsafe fn from_raw(ptr: *mut c_void) -> Self {
        // SAFETY: the caller guarantees `ptr` is non-null and uniquely owned.
        Self {
            ptr: unsafe { ptr::NonNull::new_unchecked(ptr) },
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is exclusively owned and was created by the bridge.
        unsafe { ffi::axcp_model_free(self.ptr.as_ptr()) };
    }
}

/// Accumulates records and produces a model.
pub struct ModelTrainer {
    ptr: ptr::NonNull<c_void>,
}

// SAFETY: ModelTrainer methods require &mut self, so moving it to another
// thread does not create shared access.
unsafe impl Send for ModelTrainer {}

impl ModelTrainer {
    pub fn new(schema: Schema) -> Result<Self> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: the bridge allocates a trainer and reports construction errors.
        let handle = unsafe { ffi::axcp_trainer_new(schema.id(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let ptr = unsafe { ffi::check_handle(handle, error, "cannot create model trainer")? };
        Ok(Self { ptr })
    }

    pub fn add_record(&mut self, record: &Record) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `record` is readable.
        let code = unsafe { ffi::axcp_trainer_add(self.ptr.as_ptr(), record, &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot add training record") }
    }

    pub fn add_records(&mut self, records: &[Record]) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `records` is readable for its length.
        let code = unsafe {
            ffi::axcp_trainer_add_many(
                self.ptr.as_ptr(),
                records.as_ptr(),
                records.len(),
                &mut error,
            )
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot add training records") }
    }

    pub fn add_text_line(&mut self, line: &str) -> Result<()> {
        let record = Record::parse_line(line)?;
        self.add_record(&record)
    }

    pub fn finish(self) -> Result<Model> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live; the bridge creates an independent Model.
        let handle = unsafe { ffi::axcp_trainer_finish(self.ptr.as_ptr(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let ptr = unsafe { ffi::check_handle(handle, error, "cannot finish model training")? };
        // SAFETY: the bridge returned a uniquely owned model handle.
        Ok(unsafe { Model::from_raw(ptr.as_ptr()) })
    }

    pub fn train_lines<I, S>(schema: Schema, lines: I) -> Result<Model>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut trainer = Self::new(schema)?;
        for (index, line) in lines.into_iter().enumerate() {
            let line = line.as_ref().trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            trainer
                .add_text_line(line)
                .map_err(|error| AxcpError::new(format!("line {}: {error}", index + 1)))?;
        }
        trainer.finish()
    }
}

impl Drop for ModelTrainer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is exclusively owned and was created by the bridge.
        unsafe { ffi::axcp_trainer_free(self.ptr.as_ptr()) };
    }
}
