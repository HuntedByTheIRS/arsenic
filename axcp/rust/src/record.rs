use std::ffi::c_char;
use std::ptr;

use crate::error::Result;
use crate::ffi;
use crate::model::Schema;

/// A canonical AXCP evaluation key.
///
/// Board codes are 0 for an empty square and 1 through 12 for P N B R Q K p n b
/// r q k. Score and result are relative to the side to move, with white to move
/// after canonicalization. Castling bits are K=1, Q=2, k=4, q=8. `ep_file` is
/// -1 or a file index 0 through 7.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Record {
    pub board: [u8; 64],
    pub has_score: bool,
    pub score: i32,
    pub result_basis: u16,
    pub castling: u8,
    pub ep_file: i8,
    pub has_original_fen: bool,
    pub original_black_to_move: bool,
    pub original_castling: u8,
    pub original_ep: u8,
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
}

impl Default for Record {
    fn default() -> Self {
        Self {
            board: [0; 64],
            has_score: true,
            score: 0,
            result_basis: 5000,
            castling: 0,
            ep_file: -1,
            has_original_fen: false,
            original_black_to_move: false,
            original_castling: 0,
            original_ep: 0,
            halfmove_clock: 0,
            fullmove_number: 1,
        }
    }
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<Record>() == 88);
    assert!(offset_of!(Record, board) == 0);
    assert!(offset_of!(Record, has_score) == 64);
    assert!(offset_of!(Record, score) == 68);
    assert!(offset_of!(Record, result_basis) == 72);
    assert!(offset_of!(Record, castling) == 74);
    assert!(offset_of!(Record, ep_file) == 75);
    assert!(offset_of!(Record, has_original_fen) == 76);
    assert!(offset_of!(Record, original_black_to_move) == 77);
    assert!(offset_of!(Record, original_castling) == 78);
    assert!(offset_of!(Record, original_ep) == 79);
    assert!(offset_of!(Record, halfmove_clock) == 80);
    assert!(offset_of!(Record, fullmove_number) == 84);
};

impl Record {
    /// Parses `FEN | score | result` or `FEN | result` and canonicalizes it.
    pub fn parse_line(line: &str) -> Result<Self> {
        Self::parse_line_with_preserve(line, false)
    }

    /// Parses a line and keeps schema 3 original-FEN metadata in the record.
    pub fn parse_line_with_preserve(line: &str, preserve_fen: bool) -> Result<Self> {
        let mut record = Self::default();
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `line` is readable for its length and `record` is a valid output.
        let code = unsafe {
            ffi::axcp_record_parse(
                line.as_ptr(),
                line.len(),
                u8::from(preserve_fen),
                &mut record,
                &mut error,
            )
        };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "invalid text line")? };
        Ok(record)
    }

    pub fn validate(&self) -> Result<()> {
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self` is a live record with the shared C layout.
        let code = unsafe { ffi::axcp_record_validate(self, &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "invalid record") }
    }

    pub fn supported_by_schema(&self, schema: Schema) -> bool {
        // SAFETY: `self` is a live record with the shared C layout.
        unsafe { ffi::axcp_record_supported(self, schema.id()) != 0 }
    }

    /// Formats the canonical placement with white to move and `0 1` counters.
    pub fn to_fen(&self) -> Result<String> {
        let mut data: *mut u8 = ptr::null_mut();
        let mut length = 0usize;
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self` is valid and the output pointers are initialized.
        let code = unsafe { ffi::axcp_record_format_fen(self, &mut data, &mut length, &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot format FEN")? };
        // SAFETY: on success the bridge returned a malloc block of `length` bytes.
        Ok(unsafe { ffi::take_string(data, length) })
    }

    /// Formats `canonical FEN | score | result`.
    pub fn to_text(&self) -> Result<String> {
        let mut data: *mut u8 = ptr::null_mut();
        let mut length = 0usize;
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self` is valid and the output pointers are initialized.
        let code =
            unsafe { ffi::axcp_record_format_text(self, &mut data, &mut length, &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot format record")? };
        // SAFETY: on success the bridge returned a malloc block of `length` bytes.
        Ok(unsafe { ffi::take_string(data, length) })
    }

    /// Encodes this record as a 32-byte BulletFormat ChessBoard record.
    pub fn to_bullet(&self) -> Result<[u8; 32]> {
        let mut out = [0u8; 32];
        let mut error: *mut c_char = ptr::null_mut();
        // SAFETY: `self` is valid and `out` has 32 writable bytes.
        let code = unsafe { ffi::axcp_encode_bullet(self, out.as_mut_ptr(), &mut error) };
        // SAFETY: `error` is the slot passed to the call above.
        unsafe { ffi::check_status(code, error, "cannot encode BulletFormat record")? };
        Ok(out)
    }
}

pub fn parse_line(line: &str) -> Result<Record> {
    Record::parse_line(line)
}

pub fn format_fen(record: &Record) -> Result<String> {
    record.to_fen()
}

pub fn format_text_line(record: &Record) -> Result<String> {
    record.to_text()
}

pub fn validate_record(record: &Record) -> Result<()> {
    record.validate()
}

pub fn record_supported_by_schema(record: &Record, schema: Schema) -> bool {
    record.supported_by_schema(schema)
}

pub fn encode_bullet_record(record: &Record) -> Result<[u8; 32]> {
    record.to_bullet()
}

/// Encodes a batch of records in one FFI call and returns 32-byte records.
pub fn encode_bullet_records(records: &[Record]) -> Result<Vec<[u8; 32]>> {
    let mut data: *mut u8 = ptr::null_mut();
    let mut length = 0usize;
    let mut error: *mut c_char = ptr::null_mut();
    // SAFETY: `records` is readable for its length; pointers are initialized.
    let code = unsafe {
        ffi::axcp_encode_bullet_many(
            records.as_ptr(),
            records.len(),
            &mut data,
            &mut length,
            &mut error,
        )
    };
    // SAFETY: `error` is the slot passed to the call above.
    unsafe { ffi::check_status(code, error, "cannot encode BulletFormat records")? };
    if records.is_empty() {
        return Ok(Vec::new());
    }
    // SAFETY: on success the bridge returned `records.len() * 32` bytes.
    let bytes = unsafe { ffi::take_bytes(data, length) };
    if bytes.len() != records.len() * 32 {
        return Err(crate::error::AxcpError::new(
            "BulletFormat encoder returned an unexpected byte count",
        ));
    }
    let mut out = Vec::with_capacity(records.len());
    for chunk in bytes.chunks_exact(32) {
        let mut record = [0u8; 32];
        record.copy_from_slice(chunk);
        out.push(record);
    }
    Ok(out)
}
