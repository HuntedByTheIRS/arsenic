use std::path::Path;
use std::ptr;

use crate::error::Result;
use crate::ffi;

pub fn sha256(data: &[u8]) -> Result<[u8; 32]> {
    let mut out = [0u8; 32];
    let mut error: *mut std::ffi::c_char = ptr::null_mut();
    // SAFETY: the slice pointer and length describe readable bytes; `out` has 32 bytes.
    let code =
        unsafe { ffi::axcp_sha256_bytes(data.as_ptr(), data.len(), out.as_mut_ptr(), &mut error) };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "SHA-256 failed")? };
    Ok(out)
}

pub fn sha256_file(path: impl AsRef<Path>) -> Result<[u8; 32]> {
    let path = ffi::path_to_c_string(path.as_ref())?;
    let mut out = [0u8; 32];
    let mut error: *mut std::ffi::c_char = ptr::null_mut();
    // SAFETY: `path` is a valid NUL-terminated string and `out` has 32 bytes.
    let code = unsafe { ffi::axcp_sha256_file(path.as_ptr(), out.as_mut_ptr(), &mut error) };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "SHA-256 failed")? };
    Ok(out)
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        text.push(DIGITS[(byte >> 4) as usize] as char);
        text.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    text
}
