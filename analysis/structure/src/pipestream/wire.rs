//! Zero-dependency proto3 binary wire reader for `ai.pipestream.document.v1`.

use super::PipestreamError;

pub(super) const WIRE_VARINT: u8 = 0;
pub(super) const WIRE_FIXED64: u8 = 1;
pub(super) const WIRE_BYTES: u8 = 2;
pub(super) const WIRE_START_GROUP: u8 = 3;
pub(super) const WIRE_END_GROUP: u8 = 4;
pub(super) const WIRE_FIXED32: u8 = 5;

const MAX_FIELD_NUMBER: u64 = (1 << 29) - 1;
pub(super) const MAX_WIRE_DEPTH: usize = 64;

fn err(msg: impl Into<String>) -> PipestreamError {
    PipestreamError::Wire(msg.into())
}

/// Forward cursor over a slice of binary protobuf wire bytes.
#[derive(Clone, Copy, Debug)]
pub(super) struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> WireReader<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0, depth: 0 }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    pub(super) fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_raw_varint(&mut self) -> Result<u64, PipestreamError> {
        let mut value = 0u64;
        let mut shift = 0u32;
        loop {
            let Some(&byte) = self.buf.get(self.pos) else {
                return Err(err("unexpected EOF while reading protobuf varint"));
            };
            self.pos += 1;
            if shift == 63 && byte > 1 {
                return Err(err("protobuf varint overflows 64 bits"));
            }
            value |= u64::from(byte & 0x7F) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
        }
    }

    /// Reads the next `(field_number, wire_type)` tag, or `Ok(None)` at EOF.
    pub(super) fn next_tag(&mut self) -> Result<Option<(u32, u8)>, PipestreamError> {
        if self.is_empty() {
            return Ok(None);
        }
        let key = self.read_raw_varint()?;
        let wire_type = (key & 0x07) as u8;
        let field_number = key >> 3;
        if field_number == 0 || field_number > MAX_FIELD_NUMBER {
            return Err(err(format!("invalid protobuf field number {field_number}")));
        }
        if wire_type > WIRE_FIXED32 {
            return Err(err(format!("invalid protobuf wire type {wire_type} on field {field_number}")));
        }
        Ok(Some((field_number as u32, wire_type)))
    }

    fn expect_wire(actual: u8, expected: u8, field: u32) -> Result<(), PipestreamError> {
        if actual != expected {
            return Err(err(format!("field {field}: expected wire type {expected}, got {actual}")));
        }
        Ok(())
    }

    pub(super) fn read_uint64(&mut self, wire_type: u8, field: u32) -> Result<u64, PipestreamError> {
        Self::expect_wire(wire_type, WIRE_VARINT, field)?;
        self.read_raw_varint()
    }

    pub(super) fn read_int32(&mut self, wire_type: u8, field: u32) -> Result<i32, PipestreamError> {
        let v = self.read_uint64(wire_type, field)?;
        let valid_pos = v <= i32::MAX as u64;
        let valid_neg32 = v <= u32::MAX as u64;
        let valid_neg64 = (v as i64) >= i64::from(i32::MIN) && (v as i64) < 0;
        if !(valid_pos || valid_neg32 || valid_neg64) {
            return Err(err(format!("field {field}: int32 varint {v} out of range")));
        }
        Ok(v as i32)
    }

    pub(super) fn read_bool(&mut self, wire_type: u8, field: u32) -> Result<bool, PipestreamError> {
        Ok(self.read_uint64(wire_type, field)? != 0)
    }

    pub(super) fn read_f64(&mut self, wire_type: u8, field: u32) -> Result<f64, PipestreamError> {
        Self::expect_wire(wire_type, WIRE_FIXED64, field)?;
        if self.remaining() < 8 {
            return Err(err(format!("field {field}: truncated 64-bit value")));
        }
        let bytes: [u8; 8] = self.buf[self.pos..self.pos + 8].try_into().expect("8 bytes");
        self.pos += 8;
        Ok(f64::from_le_bytes(bytes))
    }

    pub(super) fn read_bytes(&mut self, wire_type: u8, field: u32) -> Result<&'a [u8], PipestreamError> {
        Self::expect_wire(wire_type, WIRE_BYTES, field)?;
        let len_u64 = self.read_raw_varint()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| err(format!("field {field}: length {len_u64} exceeds address space")))?;
        if len > self.remaining() {
            return Err(err(format!(
                "field {field}: truncated length-delimited payload (need {len} bytes, have {})",
                self.remaining()
            )));
        }
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    pub(super) fn read_string(&mut self, wire_type: u8, field: u32) -> Result<String, PipestreamError> {
        let bytes = self.read_bytes(wire_type, field)?;
        let s = std::str::from_utf8(bytes)
            .map_err(|e| err(format!("field {field}: invalid UTF-8 string payload ({e})")))?;
        Ok(s.to_owned())
    }

    pub(super) fn read_nested(&mut self, wire_type: u8, field: u32) -> Result<WireReader<'a>, PipestreamError> {
        if self.depth >= MAX_WIRE_DEPTH {
            return Err(err(format!("field {field}: protobuf message nesting exceeds {MAX_WIRE_DEPTH}")));
        }
        let bytes = self.read_bytes(wire_type, field)?;
        Ok(WireReader { buf: bytes, pos: 0, depth: self.depth + 1 })
    }

    /// Skips an unknown or unused field according to standard protobuf wire framing.
    pub(super) fn skip_field(&mut self, wire_type: u8, field: u32) -> Result<(), PipestreamError> {
        match wire_type {
            WIRE_VARINT => {
                let _ = self.read_raw_varint()?;
                Ok(())
            }
            WIRE_FIXED64 => {
                if self.remaining() < 8 {
                    return Err(err(format!("field {field}: truncated 64-bit skipped field")));
                }
                self.pos += 8;
                Ok(())
            }
            WIRE_BYTES => {
                let _ = self.read_bytes(wire_type, field)?;
                Ok(())
            }
            WIRE_START_GROUP => self.skip_group(field),
            WIRE_END_GROUP => Err(err(format!("field {field}: unexpected end-group wire tag"))),
            WIRE_FIXED32 => {
                if self.remaining() < 4 {
                    return Err(err(format!("field {field}: truncated 32-bit skipped field")));
                }
                self.pos += 4;
                Ok(())
            }
            _ => Err(err(format!("field {field}: unsupported wire type {wire_type}"))),
        }
    }

    fn skip_group(&mut self, open_field: u32) -> Result<(), PipestreamError> {
        if self.depth >= MAX_WIRE_DEPTH {
            return Err(err(format!("field {open_field}: group nesting exceeds {MAX_WIRE_DEPTH}")));
        }
        self.depth += 1;
        loop {
            let Some((field, wire_type)) = self.next_tag()? else {
                self.depth -= 1;
                return Err(err(format!("field {open_field}: unclosed protobuf group")));
            };
            if wire_type == WIRE_END_GROUP {
                self.depth -= 1;
                if field != open_field {
                    return Err(err(format!("mismatched protobuf end-group tag {field} for group {open_field}")));
                }
                return Ok(());
            }
            self.skip_field(wire_type, field)?;
        }
    }
}
