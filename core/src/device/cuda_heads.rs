//! Shared status decoding and integer conversion for CUDA span and relation
//! head FFI modules.

use std::ffi::c_int;

use crate::status::{DEVICE_NOT_FOUND, Error, INVALID_ARGUMENT, OUT_OF_MEMORY, RUNTIME, Result};

const HEAD_NOT_FINITE: c_int = 1;
const HEAD_NO_DEVICE: c_int = 2;
const HEAD_NO_MEMORY: c_int = 3;

pub(super) fn decode_status(op: &str, non_finite_msg: &str, code: c_int, msg: &[u8]) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    if code == HEAD_NOT_FINITE {
        return Err(Error::new(INVALID_ARGUMENT, non_finite_msg));
    }
    let end = msg.iter().position(|&b| b == 0).unwrap_or(msg.len());
    let detail = format!("{op} on CUDA: {}", String::from_utf8_lossy(&msg[..end]));
    match code {
        HEAD_NO_DEVICE => Err(Error::new(DEVICE_NOT_FOUND, detail)),
        HEAD_NO_MEMORY => Err(Error::new(OUT_OF_MEMORY, detail)),
        _ => Err(Error::new(RUNTIME, detail)),
    }
}

pub(super) fn to_i32(op: &str, field: &str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::new(INVALID_ARGUMENT, format!("{op} on CUDA: {field} {value} exceeds i32")))
}

pub(super) fn to_ordinal(op: &str, ordinal: u32) -> Result<i32> {
    i32::try_from(ordinal).map_err(|_| Error::new(DEVICE_NOT_FOUND, format!("{op}: no such CUDA ordinal")))
}
