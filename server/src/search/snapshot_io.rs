//! Length-prefixed little-endian fields of the search index snapshot
//! (`#1221`).

use std::collections::BTreeMap;

use prost::Message;

use crate::api::Result;
use crate::search::registry::corrupt_snapshot;

pub(super) fn write_bytes(b: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

pub(super) fn write_str(s: &str, out: &mut Vec<u8>) {
    write_bytes(s.as_bytes(), out);
}

pub(super) fn write_map(m: &BTreeMap<String, String>, out: &mut Vec<u8>) {
    out.extend_from_slice(&(m.len() as u32).to_le_bytes());
    for (k, v) in m {
        write_str(k, out);
        write_str(v, out);
    }
}

pub(super) struct SnapReader<'a>(pub(super) &'a [u8]);

impl<'a> SnapReader<'a> {
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            return Err(corrupt_snapshot("truncated search index snapshot"));
        }
        let (h, t) = self.0.split_at(n);
        self.0 = t;
        Ok(h)
    }

    pub(super) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub(super) fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub(super) fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    pub(super) fn bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.u32()? as usize;
        self.take(len)
    }

    pub(super) fn str(&mut self) -> Result<String> {
        let b = self.bytes()?;
        std::str::from_utf8(b).map(str::to_owned).map_err(|_| corrupt_snapshot("invalid UTF-8 in snapshot"))
    }

    pub(super) fn map(&mut self) -> Result<BTreeMap<String, String>> {
        let n = self.u32()? as usize;
        if n > self.0.len() / 8 {
            return Err(corrupt_snapshot("snapshot map entry count exceeds remaining bytes"));
        }
        let mut out = BTreeMap::new();
        for _ in 0..n {
            out.insert(self.str()?, self.str()?);
        }
        Ok(out)
    }

    /// A count, then that many chunk row numbers, each refused unless it
    /// names one of the snapshot's `n_chunks` chunks, since a search looks
    /// every row up in the chunk table.
    pub(super) fn chunk_rows(&mut self, what: &str, n_chunks: usize) -> Result<Vec<u32>> {
        let n = self.u32()? as usize;
        if n > self.0.len() / 4 {
            return Err(corrupt_snapshot(format!("snapshot {what} count exceeds remaining bytes")));
        }
        let mut rows = Vec::with_capacity(n);
        for _ in 0..n {
            let row = self.u32()?;
            if row as usize >= n_chunks {
                return Err(corrupt_snapshot(format!(
                    "snapshot {what} row {row} is past the snapshot's {n_chunks} chunks"
                )));
            }
            rows.push(row);
        }
        Ok(rows)
    }

    /// A count, then that many length-prefixed protobuf messages.
    pub(super) fn messages<M: Message + Default>(&mut self, what: &str) -> Result<Vec<M>> {
        let n = self.u32()? as usize;
        if n > self.0.len() / 4 {
            return Err(corrupt_snapshot(format!("snapshot {what} count exceeds remaining bytes")));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(M::decode(self.bytes()?).map_err(|e| corrupt_snapshot(format!("decode {what}: {e}")))?);
        }
        Ok(out)
    }
}

/// A count, then each message length-prefixed.
pub(super) fn write_messages<M: Message>(items: &[M], out: &mut Vec<u8>) {
    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for m in items {
        write_bytes(&m.encode_to_vec(), out);
    }
}
