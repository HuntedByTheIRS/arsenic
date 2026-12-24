use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::ptr;
use std::slice;

use crate::error::{AxcpError, Result};
use crate::record::Record;

pub(crate) type Handle = *mut c_void;
pub(crate) type Status = c_int;

#[repr(C)]
pub(crate) struct RawShardHeader {
    pub version: u16,
    pub schema_id: u16,
    pub flags: u16,
    pub nominal_frame_records: u32,
    pub shard_id: u64,
    pub model_sha256: [u8; 32],
}

#[repr(C)]
pub(crate) struct RawDatasetOptions {
    pub frame_records: u32,
    pub shard_bytes: u64,
    pub dedup: u8,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct RawDatasetStats {
    pub input_positions: u64,
    pub appended_positions: u64,
    pub appended_bytes: u64,
    pub skipped_duplicates: u64,
    pub appended_shards: u32,
}

#[repr(C)]
pub(crate) struct RawModelEntry {
    pub file: *mut c_char,
    pub sha256: *mut c_char,
    pub bytes: u64,
}

#[repr(C)]
pub(crate) struct RawShardEntry {
    pub file: *mut c_char,
    pub sha256: *mut c_char,
    pub bytes: u64,
    pub positions: u64,
    pub frames: u32,
    pub shard_id: u64,
    pub model: *mut c_char,
}

#[repr(C)]
pub(crate) struct RawManifest {
    pub format: *mut c_char,
    pub version: u16,
    pub schema_id: u16,
    pub positions: u64,
    pub models: *mut RawModelEntry,
    pub model_count: usize,
    pub shards: *mut RawShardEntry,
    pub shard_count: usize,
}

impl Default for RawManifest {
    fn default() -> Self {
        Self {
            format: ptr::null_mut(),
            version: 0,
            schema_id: 0,
            positions: 0,
            models: ptr::null_mut(),
            model_count: 0,
            shards: ptr::null_mut(),
            shard_count: 0,
        }
    }
}

extern "C" {
    pub(crate) fn axcp_free(pointer: *mut c_void);
    pub(crate) fn axcp_error_free(pointer: *mut c_char);

    pub(crate) fn axcp_model_new(schema: u16, error: *mut *mut c_char) -> Handle;
    pub(crate) fn axcp_model_parse(
        data: *const u8,
        length: usize,
        error: *mut *mut c_char,
    ) -> Handle;
    pub(crate) fn axcp_model_clone(model: *const c_void, error: *mut *mut c_char) -> Handle;
    pub(crate) fn axcp_model_free(model: Handle);
    pub(crate) fn axcp_model_schema(model: *const c_void) -> u16;
    pub(crate) fn axcp_model_serialize(
        model: *const c_void,
        out: *mut *mut u8,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_model_save(
        model: *const c_void,
        path: *const c_char,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_model_sha256(
        model: *const c_void,
        out: *mut u8,
        error: *mut *mut c_char,
    ) -> Status;

    pub(crate) fn axcp_trainer_new(schema: u16, error: *mut *mut c_char) -> Handle;
    pub(crate) fn axcp_trainer_free(trainer: Handle);
    pub(crate) fn axcp_trainer_add(
        trainer: Handle,
        record: *const Record,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_trainer_add_many(
        trainer: Handle,
        records: *const Record,
        count: usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_trainer_finish(trainer: Handle, error: *mut *mut c_char) -> Handle;

    pub(crate) fn axcp_record_parse(
        line: *const u8,
        length: usize,
        preserve: u8,
        out: *mut Record,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_record_validate(record: *const Record, error: *mut *mut c_char) -> Status;
    pub(crate) fn axcp_record_supported(record: *const Record, schema: u16) -> u8;
    pub(crate) fn axcp_record_format_fen(
        record: *const Record,
        out: *mut *mut u8,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_record_format_text(
        record: *const Record,
        out: *mut *mut u8,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;

    pub(crate) fn axcp_encode_frame(
        records: *const Record,
        count: usize,
        model: *const c_void,
        out: *mut *mut u8,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_decode_frame(
        data: *const u8,
        length: usize,
        model: *const c_void,
        out: *mut *mut Record,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_encode_sequence_frame(
        records: *const Record,
        count: usize,
        model: *const c_void,
        out: *mut *mut u8,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_decode_sequence_frame(
        data: *const u8,
        length: usize,
        model: *const c_void,
        out: *mut *mut Record,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_find_sequence_mode(previous: *const Record, target: *const Record) -> u8;
    pub(crate) fn axcp_encode_bullet(
        record: *const Record,
        out: *mut u8,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_encode_bullet_many(
        records: *const Record,
        count: usize,
        out: *mut *mut u8,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;

    pub(crate) fn axcp_serialize_shard_header(
        header: *const RawShardHeader,
        out: *mut u8,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_parse_shard_header(
        bytes: *const u8,
        length: usize,
        out: *mut RawShardHeader,
        error: *mut *mut c_char,
    ) -> Status;

    pub(crate) fn axcp_shard_writer_new(error: *mut *mut c_char) -> Handle;
    pub(crate) fn axcp_shard_writer_free(writer: Handle);
    pub(crate) fn axcp_shard_writer_open(
        writer: Handle,
        path: *const c_char,
        header: *const RawShardHeader,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_shard_writer_write_frame(
        writer: Handle,
        records: *const Record,
        count: usize,
        model: *const c_void,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_shard_writer_write_encoded_frame(
        writer: Handle,
        bytes: *const u8,
        length: usize,
        record_count: u32,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_shard_writer_finish(writer: Handle, error: *mut *mut c_char) -> Status;
    pub(crate) fn axcp_shard_writer_is_open(writer: *const c_void) -> u8;
    pub(crate) fn axcp_shard_writer_is_finished(writer: *const c_void) -> u8;
    pub(crate) fn axcp_shard_writer_frame_count(writer: *const c_void) -> u32;
    pub(crate) fn axcp_shard_writer_record_count(writer: *const c_void) -> u64;
    pub(crate) fn axcp_shard_writer_bytes_written(writer: *const c_void) -> u64;

    pub(crate) fn axcp_shard_reader_new(error: *mut *mut c_char) -> Handle;
    pub(crate) fn axcp_shard_reader_free(reader: Handle);
    pub(crate) fn axcp_shard_reader_open(
        reader: Handle,
        path: *const c_char,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_shard_reader_header(reader: *const c_void, out: *mut RawShardHeader);
    pub(crate) fn axcp_shard_reader_record_count(reader: *const c_void) -> u64;
    pub(crate) fn axcp_shard_reader_frame_count(reader: *const c_void) -> u32;
    pub(crate) fn axcp_shard_reader_file_size(reader: *const c_void) -> u64;
    pub(crate) fn axcp_shard_reader_directory(
        reader: *const c_void,
        out: *mut *mut RawFrameDirectoryEntry,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_shard_reader_read_frame(
        reader: Handle,
        index: u32,
        model: *const c_void,
        out: *mut *mut Record,
        out_len: *mut usize,
        error: *mut *mut c_char,
    ) -> Status;

    pub(crate) fn axcp_dataset_writer_new(error: *mut *mut c_char) -> Handle;
    pub(crate) fn axcp_dataset_writer_free(writer: Handle);
    pub(crate) fn axcp_dataset_writer_open(
        writer: Handle,
        directory: *const c_char,
        model: *const c_void,
        options: *const RawDatasetOptions,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_dataset_writer_add(
        writer: Handle,
        record: *const Record,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_dataset_writer_add_many(
        writer: Handle,
        records: *const Record,
        count: usize,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_dataset_writer_add_text(
        writer: Handle,
        line: *const u8,
        length: usize,
        preserve: u8,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_dataset_writer_finish(writer: Handle, error: *mut *mut c_char) -> Status;
    pub(crate) fn axcp_dataset_writer_stats(writer: *const c_void, out: *mut RawDatasetStats);
    pub(crate) fn axcp_dataset_writer_dataset_positions(writer: *const c_void) -> u64;
    pub(crate) fn axcp_dataset_writer_schema(writer: *const c_void) -> u16;

    pub(crate) fn axcp_manifest_load(
        path: *const c_char,
        out: *mut RawManifest,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_manifest_save(
        path: *const c_char,
        manifest: *const RawManifest,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_manifest_free(manifest: *mut RawManifest);

    pub(crate) fn axcp_sha256_bytes(
        data: *const u8,
        length: usize,
        out: *mut u8,
        error: *mut *mut c_char,
    ) -> Status;
    pub(crate) fn axcp_sha256_file(
        path: *const c_char,
        out: *mut u8,
        error: *mut *mut c_char,
    ) -> Status;
}

#[repr(C)]
pub(crate) struct RawFrameDirectoryEntry {
    pub frame_offset: u64,
    pub frame_bytes: u32,
    pub record_count: u32,
}

/// Reads an error object produced by a bridge call and frees its C buffer.
///
/// # Safety
///
/// `error` is either null or a pointer returned by `set_error` in the bridge.
pub(crate) unsafe fn take_error(error: *mut c_char, fallback: &str) -> AxcpError {
    if error.is_null() {
        return AxcpError::new(fallback);
    }
    // SAFETY: the bridge returns a NUL-terminated string allocated with malloc.
    let message = unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: `error` came from axcp_error_free's matching allocator in the bridge.
    unsafe { axcp_error_free(error) };
    AxcpError::new(if message.is_empty() {
        fallback.to_owned()
    } else {
        message
    })
}

/// Converts a bridge status code into a Result and consumes the error string.
///
/// # Safety
///
/// `error` must be the error slot passed to the bridge call that produced `code`.
pub(crate) unsafe fn check_status(code: Status, error: *mut c_char, context: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        // SAFETY: the bridge initialized the error slot on failure.
        Err(unsafe { take_error(error, context) })
    }
}

/// Converts a bridge handle into a Result and consumes the error string.
///
/// # Safety
///
/// `error` must be the error slot passed to the bridge call that produced `handle`.
pub(crate) unsafe fn check_handle(
    handle: Handle,
    error: *mut c_char,
    context: &str,
) -> Result<std::ptr::NonNull<c_void>> {
    if handle.is_null() {
        // SAFETY: the bridge initialized the error slot on failure.
        Err(unsafe { take_error(error, context) })
    } else {
        // SAFETY: the null case returned above.
        Ok(unsafe { std::ptr::NonNull::new_unchecked(handle) })
    }
}

/// Takes ownership of a bridge-allocated byte buffer and copies it into a Vec.
///
/// # Safety
///
/// `pointer` is null or was allocated by the bridge and is not used again.
pub(crate) unsafe fn take_bytes(pointer: *mut u8, length: usize) -> Vec<u8> {
    if pointer.is_null() {
        return Vec::new();
    }
    if length == 0 {
        // SAFETY: freeing a non-null bridge allocation once is valid.
        unsafe { axcp_free(pointer.cast()) };
        return Vec::new();
    }
    // SAFETY: the bridge allocated `length` readable bytes at `pointer`.
    let bytes = unsafe { slice::from_raw_parts(pointer, length) }.to_vec();
    // SAFETY: `pointer` came from malloc in the bridge and ownership transfers here.
    unsafe { axcp_free(pointer.cast()) };
    bytes
}

/// Takes ownership of bridge-allocated UTF-8 bytes and frees the C buffer.
///
/// # Safety
///
/// `pointer` is null or was allocated by the bridge and is not used again.
pub(crate) unsafe fn take_string(pointer: *mut u8, length: usize) -> String {
    // SAFETY: forwarded to take_bytes with the same allocation contract.
    let bytes = unsafe { take_bytes(pointer, length) };
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Takes ownership of a bridge-allocated record array and copies it into a Vec.
///
/// # Safety
///
/// `pointer` is null or points to `length` initialized `Record` values allocated
/// by the bridge.
pub(crate) unsafe fn take_records(pointer: *mut Record, length: usize) -> Vec<Record> {
    if pointer.is_null() {
        return Vec::new();
    }
    if length == 0 {
        // SAFETY: freeing a non-null bridge allocation once is valid.
        unsafe { axcp_free(pointer.cast()) };
        return Vec::new();
    }
    // SAFETY: the bridge returns `length` initialized records in the shared layout.
    let records = unsafe { slice::from_raw_parts(pointer, length) }.to_vec();
    // SAFETY: `pointer` came from malloc in the bridge and ownership transfers here.
    unsafe { axcp_free(pointer.cast()) };
    records
}

/// Takes ownership of a bridge-allocated directory array and frees the C buffer.
///
/// # Safety
///
/// `pointer` is null or points to `length` initialized entries allocated by the bridge.
pub(crate) unsafe fn take_directory(
    pointer: *mut RawFrameDirectoryEntry,
    length: usize,
) -> Vec<crate::shard::FrameDirectoryEntry> {
    if pointer.is_null() {
        return Vec::new();
    }
    if length == 0 {
        // SAFETY: freeing a non-null bridge allocation once is valid.
        unsafe { axcp_free(pointer.cast()) };
        return Vec::new();
    }
    // SAFETY: the bridge returns `length` initialized entries with this layout.
    let entries = unsafe { slice::from_raw_parts(pointer, length) }
        .iter()
        .map(|entry| crate::shard::FrameDirectoryEntry {
            frame_offset: entry.frame_offset,
            frame_bytes: entry.frame_bytes,
            record_count: entry.record_count,
        })
        .collect();
    // SAFETY: `pointer` came from malloc in the bridge and ownership transfers here.
    unsafe { axcp_free(pointer.cast()) };
    entries
}

pub(crate) fn path_to_c_string(path: &Path) -> Result<CString> {
    #[cfg(unix)]
    let bytes = {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    };
    #[cfg(not(unix))]
    let bytes = path
        .to_str()
        .ok_or_else(|| AxcpError::new(format!("path is not valid UTF-8: {}", path.display())))?
        .as_bytes()
        .to_vec();
    CString::new(bytes)
        .map_err(|_| AxcpError::new(format!("path contains a NUL byte: {}", path.display())))
}
