use std::ffi::c_char;
use std::ptr;

use crate::error::Result;
use crate::ffi;
use crate::model::Model;
use crate::record::Record;

/// Encodes a frame with the schema selected by the model.
pub fn encode_frame(records: &[Record], model: &Model) -> Result<Vec<u8>> {
    let mut data: *mut u8 = ptr::null_mut();
    let mut length = 0usize;
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: `records` is readable for its length and `model` is a live model.
    let code = unsafe {
        ffi::axcp_encode_frame(
            records.as_ptr(),
            records.len(),
            model.as_ptr(),
            &mut data,
            &mut length,
            &mut error,
        )
    };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "frame encoding failed")? };
    // SAFETY: on success the bridge returned a malloc block of `length` bytes.
    Ok(unsafe { ffi::take_bytes(data, length) })
}

/// Encodes a frame and reuses the caller's buffer for the returned bytes.
pub fn encode_frame_into(records: &[Record], model: &Model, out: &mut Vec<u8>) -> Result<()> {
    let bytes = encode_frame(records, model)?;
    out.clear();
    out.extend_from_slice(&bytes);
    Ok(())
}

/// Decodes a frame using the schema selected by the model.
pub fn decode_frame(bytes: &[u8], model: &Model) -> Result<Vec<Record>> {
    let mut records: *mut Record = ptr::null_mut();
    let mut count = 0usize;
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: `bytes` is readable for its length and `model` is a live model.
    let code = unsafe {
        ffi::axcp_decode_frame(
            bytes.as_ptr(),
            bytes.len(),
            model.as_ptr(),
            &mut records,
            &mut count,
            &mut error,
        )
    };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "frame decoding failed")? };
    // SAFETY: on success the bridge returned `count` initialized records.
    Ok(unsafe { ffi::take_records(records, count) })
}

/// Decodes a frame and reuses the caller's vector for the returned records.
pub fn decode_frame_into(bytes: &[u8], model: &Model, out: &mut Vec<Record>) -> Result<()> {
    let records = decode_frame(bytes, model)?;
    out.clear();
    out.extend(records);
    Ok(())
}

/// Encodes a schema 4 sequence frame.
pub fn encode_sequence_frame(records: &[Record], model: &Model) -> Result<Vec<u8>> {
    let mut data: *mut u8 = ptr::null_mut();
    let mut length = 0usize;
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: `records` is readable for its length and `model` is a live model.
    let code = unsafe {
        ffi::axcp_encode_sequence_frame(
            records.as_ptr(),
            records.len(),
            model.as_ptr(),
            &mut data,
            &mut length,
            &mut error,
        )
    };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "sequence frame encoding failed")? };
    // SAFETY: on success the bridge returned a malloc block of `length` bytes.
    Ok(unsafe { ffi::take_bytes(data, length) })
}

/// Decodes a schema 4 sequence frame.
pub fn decode_sequence_frame(bytes: &[u8], model: &Model) -> Result<Vec<Record>> {
    let mut records: *mut Record = ptr::null_mut();
    let mut count = 0usize;
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: `bytes` is readable for its length and `model` is a live model.
    let code = unsafe {
        ffi::axcp_decode_sequence_frame(
            bytes.as_ptr(),
            bytes.len(),
            model.as_ptr(),
            &mut records,
            &mut count,
            &mut error,
        )
    };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "sequence frame decoding failed")? };
    // SAFETY: on success the bridge returned `count` initialized records.
    Ok(unsafe { ffi::take_records(records, count) })
}

/// Returns the canonical link length between two records, or 0 for an anchor.
pub fn find_sequence_mode(previous: &Record, target: &Record) -> u8 {
    // SAFETY: both records are live values with the shared C layout.
    unsafe { ffi::axcp_find_sequence_mode(previous, target) }
}
