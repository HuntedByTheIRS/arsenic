use std::ffi::{c_char, c_void};
use std::path::Path;
use std::ptr;

use crate::error::{AxcpError, Result};
use crate::ffi;
use crate::model::{Model, Schema};
use crate::record::Record;

/// Header stored at the start of a sealed shard file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardHeader {
    pub version: u16,
    pub schema: Schema,
    pub flags: u16,
    pub nominal_frame_records: u32,
    pub shard_id: u64,
    pub model_sha256: [u8; 32],
}

impl Default for ShardHeader {
    fn default() -> Self {
        Self {
            version: 1,
            schema: Schema::CURRENT,
            flags: 0,
            nominal_frame_records: 16_384,
            shard_id: 0,
            model_sha256: [0; 32],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameDirectoryEntry {
    pub frame_offset: u64,
    pub frame_bytes: u32,
    pub record_count: u32,
}

fn to_raw_header(header: &ShardHeader) -> ffi::RawShardHeader {
    ffi::RawShardHeader {
        version: header.version,
        schema_id: header.schema.id(),
        flags: header.flags,
        nominal_frame_records: header.nominal_frame_records,
        shard_id: header.shard_id,
        model_sha256: header.model_sha256,
    }
}

fn from_raw_header(header: &ffi::RawShardHeader) -> Result<ShardHeader> {
    Ok(ShardHeader {
        version: header.version,
        schema: Schema::from_id(header.schema_id)?,
        flags: header.flags,
        nominal_frame_records: header.nominal_frame_records,
        shard_id: header.shard_id,
        model_sha256: header.model_sha256,
    })
}

pub fn serialize_shard_header(header: &ShardHeader) -> Result<[u8; 64]> {
    let raw = to_raw_header(header);
    let mut out = [0u8; 64];
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: `raw` is a valid header value and `out` has 64 writable bytes.
    let code = unsafe { ffi::axcp_serialize_shard_header(&raw, out.as_mut_ptr(), &mut error) };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "cannot serialize shard header")? };
    Ok(out)
}

pub fn parse_shard_header(bytes: &[u8]) -> Result<ShardHeader> {
    let mut raw = ffi::RawShardHeader {
        version: 0,
        schema_id: 0,
        flags: 0,
        nominal_frame_records: 0,
        shard_id: 0,
        model_sha256: [0; 32],
    };
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: `bytes` is readable for its length and `raw` is a valid output.
    let code =
        unsafe { ffi::axcp_parse_shard_header(bytes.as_ptr(), bytes.len(), &mut raw, &mut error) };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "cannot parse shard header")? };
    from_raw_header(&raw)
}

pub struct ShardWriter {
    ptr: ptr::NonNull<c_void>,
}

// SAFETY: ShardWriter methods require &mut self, so moving it between threads
// does not permit shared access.
unsafe impl Send for ShardWriter {}

impl ShardWriter {
    pub fn new() -> Result<Self> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: the bridge allocates a shard writer and reports failures.
        let handle = unsafe { ffi::axcp_shard_writer_new(&mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let ptr = unsafe { ffi::check_handle(handle, error, "cannot create shard writer")? };
        Ok(Self { ptr })
    }

    pub fn open(&mut self, path: impl AsRef<Path>, header: &ShardHeader) -> Result<()> {
        let path = ffi::path_to_c_string(path.as_ref())?;
        let raw = to_raw_header(header);
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live, `path` is a C string, and `raw` is valid.
        let code = unsafe {
            ffi::axcp_shard_writer_open(self.ptr.as_ptr(), path.as_ptr(), &raw, &mut error)
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot open shard writer") }
    }

    pub fn write_frame(&mut self, records: &[Record], model: &Model) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: all pointers are live for the duration of the call.
        let code = unsafe {
            ffi::axcp_shard_writer_write_frame(
                self.ptr.as_ptr(),
                records.as_ptr(),
                records.len(),
                model.as_ptr(),
                &mut error,
            )
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot write shard frame") }
    }

    pub fn write_encoded_frame(&mut self, bytes: &[u8], record_count: u32) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `bytes` is readable for its length.
        let code = unsafe {
            ffi::axcp_shard_writer_write_encoded_frame(
                self.ptr.as_ptr(),
                bytes.as_ptr(),
                bytes.len(),
                record_count,
                &mut error,
            )
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot write encoded shard frame") }
    }

    pub fn finish(&mut self) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is a live writer owned by this object.
        let code = unsafe { ffi::axcp_shard_writer_finish(self.ptr.as_ptr(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot finish shard writer") }
    }

    pub fn is_open(&self) -> bool {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_shard_writer_is_open(self.ptr.as_ptr()) != 0 }
    }

    pub fn is_finished(&self) -> bool {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_shard_writer_is_finished(self.ptr.as_ptr()) != 0 }
    }

    pub fn frame_count(&self) -> u32 {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_shard_writer_frame_count(self.ptr.as_ptr()) }
    }

    pub fn record_count(&self) -> u64 {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_shard_writer_record_count(self.ptr.as_ptr()) }
    }

    pub fn bytes_written(&self) -> u64 {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_shard_writer_bytes_written(self.ptr.as_ptr()) }
    }
}

impl Drop for ShardWriter {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is exclusively owned and was created by the bridge.
        unsafe { ffi::axcp_shard_writer_free(self.ptr.as_ptr()) };
    }
}

pub struct ShardReader {
    ptr: ptr::NonNull<c_void>,
}

// SAFETY: ShardReader methods that touch the file require &mut self; no shared
// access is possible after moving it to another thread.
unsafe impl Send for ShardReader {}

impl ShardReader {
    pub fn new() -> Result<Self> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: the bridge allocates a shard reader and reports failures.
        let handle = unsafe { ffi::axcp_shard_reader_new(&mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        let ptr = unsafe { ffi::check_handle(handle, error, "cannot create shard reader")? };
        Ok(Self { ptr })
    }

    pub fn open(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = ffi::path_to_c_string(path.as_ref())?;
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and `path` is a valid C string.
        let code =
            unsafe { ffi::axcp_shard_reader_open(self.ptr.as_ptr(), path.as_ptr(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot open shard reader") }
    }

    pub fn header(&self) -> Result<ShardHeader> {
        let mut raw = ffi::RawShardHeader {
            version: 0,
            schema_id: 0,
            flags: 0,
            nominal_frame_records: 0,
            shard_id: 0,
            model_sha256: [0; 32],
        };
        // SAFETY: `self.ptr` is live and `raw` is a valid output.
        unsafe { ffi::axcp_shard_reader_header(self.ptr.as_ptr(), &mut raw) };
        from_raw_header(&raw)
    }

    pub fn record_count(&self) -> u64 {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_shard_reader_record_count(self.ptr.as_ptr()) }
    }

    pub fn frame_count(&self) -> u32 {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_shard_reader_frame_count(self.ptr.as_ptr()) }
    }

    pub fn file_size(&self) -> u64 {
        // SAFETY: `self.ptr` is live for the lifetime of self.
        unsafe { ffi::axcp_shard_reader_file_size(self.ptr.as_ptr()) }
    }

    pub fn directory(&self) -> Result<Vec<FrameDirectoryEntry>> {
        let mut data: *mut ffi::RawFrameDirectoryEntry = ptr::null_mut();
        let mut length = 0usize;
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` is live and the output slots are initialized.
        let code = unsafe {
            ffi::axcp_shard_reader_directory(self.ptr.as_ptr(), &mut data, &mut length, &mut error)
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot read shard directory")? };
        // SAFETY: on success the bridge returned `length` entries.
        Ok(unsafe { ffi::take_directory(data, length) })
    }

    pub fn read_frame(&mut self, index: u32, model: &Model) -> Result<Vec<Record>> {
        let mut records: *mut Record = ptr::null_mut();
        let mut count = 0usize;
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self.ptr` and `model` are live for the duration of the call.
        let code = unsafe {
            ffi::axcp_shard_reader_read_frame(
                self.ptr.as_ptr(),
                index,
                model.as_ptr(),
                &mut records,
                &mut count,
                &mut error,
            )
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot read shard frame")? };
        // SAFETY: on success the bridge returned `count` initialized records.
        Ok(unsafe { ffi::take_records(records, count) })
    }

    pub fn read_frame_into(
        &mut self,
        index: u32,
        model: &Model,
        out: &mut Vec<Record>,
    ) -> Result<()> {
        let records = self.read_frame(index, model)?;
        out.clear();
        out.extend(records);
        Ok(())
    }
}

impl Drop for ShardReader {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is exclusively owned and was created by the bridge.
        unsafe { ffi::axcp_shard_reader_free(self.ptr.as_ptr()) };
    }
}

pub(crate) fn validate_shard_against_entry(
    reader: &ShardReader,
    schema: Schema,
    model_hash: &str,
    positions: u64,
    frames: u32,
    bytes: u64,
    shard_id: u64,
) -> Result<()> {
    let header = reader.header()?;
    let actual_hash = crate::hash::hex_encode(&header.model_sha256);
    if header.schema != schema {
        return Err(AxcpError::new("shard schema does not match manifest"));
    }
    if actual_hash != model_hash {
        return Err(AxcpError::new("shard model hash does not match manifest"));
    }
    if reader.record_count() != positions {
        return Err(AxcpError::new(
            "shard position count does not match manifest",
        ));
    }
    if reader.frame_count() != frames {
        return Err(AxcpError::new("shard frame count does not match manifest"));
    }
    if reader.file_size() != bytes {
        return Err(AxcpError::new("shard file size does not match manifest"));
    }
    if header.shard_id != shard_id {
        return Err(AxcpError::new("shard id does not match manifest"));
    }
    Ok(())
}
