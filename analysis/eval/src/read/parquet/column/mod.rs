//! Decoding one column chunk's pages into values: dictionary pages, data
//! pages of both versions, repetition and definition levels in the RLE
//! and bit packed hybrid, and values PLAIN or as dictionary indices.

#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::io::Read;

use flate2::read::MultiGzDecoder;

use super::meta::{Codec, ColumnMeta, Encoding, PageHeader, PageKind, Physical};
use super::snappy;
use crate::Result;

/// The values of one column, row by row, nulls included.
pub struct Values {
    pub kind: Kind,
    /// Whether each row is null.
    pub nulls: Vec<bool>,
}

pub enum Kind {
    /// BYTE_ARRAY values one after another in `data`; value `i` ends at
    /// `ends[i]` and starts where value `i - 1` ends. A null is empty.
    Bytes { data: Vec<u8>, ends: Vec<usize> },
    /// INT32 and INT64 values, as i64. A null is 0.
    Ints(Vec<i64>),
}

impl Values {
    pub fn new(physical: Physical) -> Result<Values> {
        let kind = match physical {
            Physical::ByteArray => Kind::Bytes { data: Vec::new(), ends: Vec::new() },
            Physical::Int32 | Physical::Int64 => Kind::Ints(Vec::new()),
            p => return Err(format!("{p} columns are not read")),
        };
        Ok(Values { kind, nulls: Vec::new() })
    }

    pub fn len(&self) -> usize {
        self.nulls.len()
    }

    pub(super) fn push_null(&mut self) {
        match &mut self.kind {
            Kind::Bytes { data, ends } => ends.push(data.len()),
            Kind::Ints(v) => v.push(0),
        }
        self.nulls.push(true);
    }

    /// Value `i` of a dictionary, appended.
    pub(super) fn push_from(&mut self, dict: &Values, i: usize) -> Result<()> {
        if i >= dict.len() {
            return Err(format!("dictionary index {i} past the dictionary's {} values", dict.len()));
        }
        match (&mut self.kind, &dict.kind) {
            (Kind::Bytes { data, ends }, Kind::Bytes { data: d, ends: e }) => {
                let start = if i == 0 { 0 } else { e[i - 1] };
                data.extend_from_slice(&d[start..e[i]]);
                ends.push(data.len());
            }
            (Kind::Ints(v), Kind::Ints(d)) => v.push(d[i]),
            _ => unreachable!("a dictionary has its column's type"),
        }
        self.nulls.push(false);
        Ok(())
    }
}

/// PLAIN values of one physical type read one at a time.
struct Plain<'a> {
    physical: Physical,
    buf: &'a [u8],
    pos: usize,
}

impl Plain<'_> {
    fn push_next(&mut self, out: &mut Values) -> Result<()> {
        let need = |n: usize, pos: usize, len: usize| {
            if pos.checked_add(n).is_none_or(|end| end > len) {
                Err("PLAIN values end before the page's value count".to_owned())
            } else {
                Ok(())
            }
        };
        match (self.physical, &mut out.kind) {
            (Physical::ByteArray, Kind::Bytes { data, ends }) => {
                need(4, self.pos, self.buf.len())?;
                let b = &self.buf[self.pos..self.pos + 4];
                let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
                self.pos += 4;
                need(n, self.pos, self.buf.len())?;
                data.extend_from_slice(&self.buf[self.pos..self.pos + n]);
                ends.push(data.len());
                self.pos += n;
            }
            (Physical::Int32, Kind::Ints(v)) => {
                need(4, self.pos, self.buf.len())?;
                let b = &self.buf[self.pos..self.pos + 4];
                v.push(i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])));
                self.pos += 4;
            }
            (Physical::Int64, Kind::Ints(v)) => {
                need(8, self.pos, self.buf.len())?;
                let mut b = [0u8; 8];
                b.copy_from_slice(&self.buf[self.pos..self.pos + 8]);
                v.push(i64::from_le_bytes(b));
                self.pos += 8;
            }
            _ => unreachable!("values are made for their column's type"),
        }
        out.nulls.push(false);
        Ok(())
    }
}

/// `count` values of the RLE and bit packed hybrid, each `width` bits.
pub fn rle_hybrid(buf: &[u8], width: u32, count: usize) -> Result<Vec<u32>> {
    if width > 32 {
        return Err(format!("a bit width of {width}"));
    }
    // A run can stand for many values, so the count is not trusted for
    // the allocation beyond what the bytes could hold bit packed.
    let mut out = Vec::with_capacity(count.min(buf.len().saturating_mul(8)));
    let mut pos = 0;
    let bytes = width.div_ceil(8) as usize;
    let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
    while out.len() < count {
        let mut header = 0u64;
        for shift in (0..35).step_by(7) {
            let b = *buf.get(pos).ok_or("levels or indices end early")?;
            pos += 1;
            header |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                break;
            }
            if shift == 28 {
                return Err("a run header longer than 5 bytes".into());
            }
        }
        if header & 1 == 0 {
            let run = usize::try_from(header >> 1).map_err(|_| "a run header past usize::MAX")?;
            if run == 0 {
                return Err("an empty run".into());
            }
            let b = pos.checked_add(bytes).and_then(|end| buf.get(pos..end)).ok_or("levels or indices end early")?;
            pos += bytes;
            let v = b.iter().rev().fold(0u32, |a, &x| a << 8 | u32::from(x));
            if v > mask {
                return Err(format!("a run of {v}, wider than {width} bits"));
            }
            out.extend(std::iter::repeat_n(v, run.min(count - out.len())));
        } else {
            let groups = usize::try_from(header >> 1).map_err(|_| "a run header past usize::MAX")?;
            if groups == 0 {
                continue;
            }
            let len = groups.checked_mul(width as usize).ok_or("bit-packed group length overflows")?;
            let packed = pos.checked_add(len).and_then(|end| buf.get(pos..end)).ok_or("levels or indices end early")?;
            pos += len;
            let total = groups.checked_mul(8).ok_or("bit-packed group count overflows")?.min(count - out.len());
            for i in 0..total {
                let bit = i * width as usize;
                let mut v = 0u64;
                for (k, &b) in packed[bit / 8..packed.len().min(bit / 8 + 5)].iter().enumerate() {
                    v |= u64::from(b) << (8 * k);
                }
                out.push((v >> (bit % 8)) as u32 & mask);
            }
        }
    }
    Ok(out)
}

/// The most deflate expands its input, per byte (about 1032:1), and a
/// little room for the gzip header and trailer. Snappy's limit is in
/// [`snappy`].
const DEFLATE_MAX_RATIO: usize = 1032;
const EXPANSION_SLACK: usize = 1024;

/// `src` expanded to `want` bytes. A size past what the codec can expand
/// `src` to is refused before anything is allocated.
fn decompress(codec: Codec, src: &[u8], want: usize) -> Result<Cow<'_, [u8]>> {
    // parquet-java writes a version 2 page whose values are all null with
    // an empty values area, which is not a valid SNAPPY, GZIP or ZSTD
    // stream. Arrow reads it as no values without decompressing, and so
    // does this, whatever the codec.
    if want == 0 && src.is_empty() {
        return Ok(Cow::Borrowed(src));
    }
    let out = match codec {
        Codec::Uncompressed => Cow::Borrowed(src),
        Codec::Snappy => Cow::Owned(snappy::decompress(src, want)?),
        Codec::Gzip => {
            if want > src.len().saturating_mul(DEFLATE_MAX_RATIO).saturating_add(EXPANSION_SLACK) {
                return Err(format!("a page of {} bytes cannot inflate to the {want} its header says", src.len()));
            }
            let mut out = Vec::with_capacity(want);
            // One byte past the size is enough to tell a page that is too
            // long, without inflating the rest of it.
            MultiGzDecoder::new(src).take(want as u64 + 1).read_to_end(&mut out).map_err(|e| format!("gzip: {e}"))?;
            Cow::Owned(out)
        }
        // turbo_zstd reads the frame and block headers first and refuses a
        // size past what they allow (the content sizes the frames give,
        // or what their blocks can hold) before it allocates the output.
        // What it returns is exactly `want` bytes.
        Codec::Zstd => Cow::Owned(turbo_zstd::decompress(src, want).map_err(|e| format!("zstd: {e}"))?),
        c => return Err(format!("the {c} codec is not read; SNAPPY, GZIP, ZSTD and UNCOMPRESSED are")),
    };
    if out.len() != want {
        return Err(format!("a page expands to {} bytes, its header says {want}", out.len()));
    }
    Ok(out)
}

/// The highest repetition and definition levels of a column: 0 and 0
/// for a required top level column, 0 and 1 for an optional one, and 1
/// and 1 to 3 for a list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Levels {
    pub max_rep: u32,
    pub max_def: u32,
}

impl Levels {
    /// The bits a level up to `max` takes in the RLE and bit packed hybrid.
    pub(super) fn width(max: u32) -> u32 {
        32 - max.leading_zeros()
    }
}

/// The repetition and definition level of every value of a repeated
/// column, in order, nulls and empty lists included.
#[derive(Debug, Default)]
pub struct LevelLog {
    pub reps: Vec<u32>,
    pub defs: Vec<u32>,
}

/// Appends the values of the column chunk `meta` in `file` to `out`.
/// `optional` says whether the column has definition levels (a top level
/// optional column, maximum level 1).
pub fn read_chunk(file: &[u8], meta: &ColumnMeta, optional: bool, out: &mut Values) -> Result<()> {
    read_levels(file, meta, Levels { max_rep: 0, max_def: u32::from(optional) }, out, &mut LevelLog::default())
}

/// The levels of one page, the hybrid runs at the start of `buf` after
/// their length in 4 bytes, as a version 1 page has them; and the bytes
/// after them.
fn prefixed<'a>(buf: &'a [u8], max: u32, count: usize, what: &str) -> Result<(Vec<u32>, &'a [u8])> {
    let n = buf.get(..4).ok_or_else(|| format!("no {what} levels"))?;
    let n = u32::from_le_bytes([n[0], n[1], n[2], n[3]]) as usize;
    let end = 4usize.checked_add(n).ok_or_else(|| format!("{what} levels run past the page"))?;
    let levels = buf.get(4..end).ok_or_else(|| format!("{what} levels run past the page"))?;
    Ok((rle_hybrid(levels, Levels::width(max), count)?, &buf[end..]))
}

/// Appends one page's levels to `log` and its values to `out`. A flat
/// column's values go in as they are, a null wherever the definition
/// level is 0. A repeated column's go in one for each level, a null
/// standing in wherever the level is below the maximum, and `log` keeps
/// the levels that tell null lists, empty lists and null elements apart.
#[allow(clippy::too_many_arguments)]
fn page_levels(
    levels: Levels,
    reps: Option<Vec<u32>>,
    defs: Option<Vec<u32>>,
    meta: &ColumnMeta,
    encoding: Encoding,
    num_values: usize,
    values: &[u8],
    dict: Option<&Values>,
    out: &mut Values,
    log: &mut LevelLog,
) -> Result<()> {
    if levels.max_rep == 0 {
        return page_values(meta.physical, encoding, defs, num_values, values, dict, out);
    }
    let reps = reps.ok_or("no repetition levels")?;
    let defs = defs.ok_or("no definition levels")?;
    if let Some(l) = reps.iter().find(|&&l| l > levels.max_rep) {
        return Err(format!("a repetition level of {l} in a column whose maximum is {}", levels.max_rep));
    }
    if let Some(l) = defs.iter().find(|&&l| l > levels.max_def) {
        return Err(format!("a definition level of {l} in a column whose maximum is {}", levels.max_def));
    }
    let present = defs.iter().map(|&l| u32::from(l == levels.max_def)).collect();
    page_values(meta.physical, encoding, Some(present), num_values, values, dict, out)?;
    log.reps.extend(reps);
    log.defs.extend(defs);
    Ok(())
}

/// Appends the values of the column chunk `meta` in `file` to `out`, and
/// for a repeated column its levels to `log`.
pub fn read_levels(file: &[u8], meta: &ColumnMeta, levels: Levels, out: &mut Values, log: &mut LevelLog) -> Result<()> {
    if levels.max_rep == 0 && levels.max_def > 1 {
        return Err(format!("a flat column with a maximum definition level of {}", levels.max_def));
    }
    let start = match meta.dictionary_page_offset {
        Some(d) if d > 0 && d < meta.data_page_offset => d,
        _ => meta.data_page_offset,
    };
    let end = start.checked_add(meta.total_compressed_size).filter(|&e| e <= file.len() as u64);
    let end = end.ok_or("the column chunk runs past the end of the file")? as usize;
    let mut pos = start as usize;
    let mut dict: Option<Values> = None;
    let mut seen: u64 = 0;
    while seen < meta.num_values {
        if pos >= end {
            return Err(format!("the column chunk ends after {seen} of {} values", meta.num_values));
        }
        let at = pos;
        let page = |e: String| format!("page at byte {at}: {e}");
        let h = PageHeader::read(&file[pos..end]).map_err(page)?;
        let body_start = pos.checked_add(h.header_len).ok_or_else(|| page("runs past its column chunk".into()))?;
        let body_end = body_start.checked_add(h.compressed_size).filter(|&e| e <= end);
        let body =
            body_end.and_then(|e| file.get(body_start..e)).ok_or_else(|| page("runs past its column chunk".into()))?;
        pos = body_end.unwrap();
        let left = meta.num_values - seen;
        let check_count = |n: usize| {
            if n as u64 > left {
                Err(page(format!("{n} values where the column chunk has {left} left")))
            } else {
                Ok(())
            }
        };
        match h.kind {
            PageKind::Dictionary { num_values, encoding } => {
                if dict.is_some() {
                    return Err(page("a second dictionary page".into()));
                }
                if !matches!(encoding, Encoding::Plain | Encoding::PlainDictionary) {
                    return Err(page(format!("a dictionary in {encoding}")));
                }
                let raw = decompress(meta.codec, body, h.uncompressed_size).map_err(page)?;
                let mut d = Values::new(meta.physical)?;
                let mut plain = Plain { physical: meta.physical, buf: &raw, pos: 0 };
                for _ in 0..num_values {
                    plain.push_next(&mut d).map_err(page)?;
                }
                dict = Some(d);
            }
            PageKind::Data { num_values, encoding, def_encoding, rep_encoding } => {
                check_count(num_values)?;
                let raw = decompress(meta.codec, body, h.uncompressed_size).map_err(page)?;
                let mut rest = &raw[..];
                let mut reps = None;
                if levels.max_rep > 0 {
                    if rep_encoding != Encoding::Rle {
                        return Err(page(format!("repetition levels in {rep_encoding}")));
                    }
                    let (l, r) = prefixed(rest, levels.max_rep, num_values, "repetition").map_err(page)?;
                    (reps, rest) = (Some(l), r);
                }
                let mut defs = None;
                if levels.max_def > 0 {
                    if def_encoding != Encoding::Rle {
                        return Err(page(format!("definition levels in {def_encoding}")));
                    }
                    let (l, r) = prefixed(rest, levels.max_def, num_values, "definition").map_err(page)?;
                    (defs, rest) = (Some(l), r);
                }
                page_levels(levels, reps, defs, meta, encoding, num_values, rest, dict.as_ref(), out, log)
                    .map_err(page)?;
                seen += num_values as u64;
            }
            PageKind::DataV2 { num_values, encoding, def_len, rep_len, compressed } => {
                check_count(num_values)?;
                if levels.max_rep == 0 && rep_len != 0 {
                    return Err(page("repetition levels in a flat column".into()));
                }
                if levels.max_def == 0 && def_len != 0 {
                    return Err(page("definition levels in a required column".into()));
                }
                let past = || page("levels run past the page".into());
                let levels_end = rep_len.checked_add(def_len).ok_or_else(past)?;
                let rep_bytes = body.get(..rep_len).ok_or_else(past)?;
                let def_bytes = body.get(rep_len..levels_end).ok_or_else(past)?;
                let hybrid = |b: &[u8], max: u32| rle_hybrid(b, Levels::width(max), num_values).map_err(page);
                let reps = if levels.max_rep > 0 { Some(hybrid(rep_bytes, levels.max_rep)?) } else { None };
                let defs = if levels.max_def > 0 { Some(hybrid(def_bytes, levels.max_def)?) } else { None };
                let rest = &body[levels_end..];
                let want =
                    h.uncompressed_size.checked_sub(levels_end).ok_or_else(|| page("levels past its size".into()))?;
                let raw = if compressed {
                    decompress(meta.codec, rest, want).map_err(page)?
                } else if rest.len() == want {
                    Cow::Borrowed(rest)
                } else {
                    return Err(page(format!("an uncompressed page of {} bytes, its header says {want}", rest.len())));
                };
                page_levels(levels, reps, defs, meta, encoding, num_values, &raw, dict.as_ref(), out, log)
                    .map_err(page)?;
                seen += num_values as u64;
            }
            PageKind::Skipped => {}
        }
    }
    if seen != meta.num_values {
        return Err(format!("the column chunk holds {seen} values, its metadata says {}", meta.num_values));
    }
    Ok(())
}

/// Appends one data page's values, a null wherever `defs` has level 0.
fn page_values(
    physical: Physical,
    encoding: Encoding,
    defs: Option<Vec<u32>>,
    num_values: usize,
    buf: &[u8],
    dict: Option<&Values>,
    out: &mut Values,
) -> Result<()> {
    if let Some(l) = defs.as_ref().and_then(|d| d.iter().find(|&&l| l > 1)) {
        return Err(format!("a definition level of {l} in a column whose maximum is 1"));
    }
    let present = defs.as_ref().map_or(num_values, |d| d.iter().filter(|&&l| l == 1).count());
    let is_present = |i: usize| defs.as_ref().is_none_or(|d| d[i] == 1);
    match encoding {
        Encoding::Plain => {
            let mut plain = Plain { physical, buf, pos: 0 };
            for i in 0..num_values {
                if is_present(i) { plain.push_next(out)? } else { out.push_null() }
            }
        }
        Encoding::RleDictionary | Encoding::PlainDictionary => {
            let dict = dict.ok_or("dictionary indices before a dictionary page")?;
            if present == 0 && buf.is_empty() {
                for _ in 0..num_values {
                    out.push_null();
                }
                return Ok(());
            }
            let width = u32::from(*buf.first().ok_or("no bit width")?);
            let idx = rle_hybrid(&buf[1..], width, present)?;
            let mut next = idx.iter();
            for i in 0..num_values {
                if is_present(i) {
                    let &k = next.next().ok_or("fewer indices than values")?;
                    out.push_from(dict, k as usize)?;
                } else {
                    out.push_null();
                }
            }
        }
        e => return Err(format!("values in {e}; PLAIN and dictionary pages are read")),
    }
    Ok(())
}
