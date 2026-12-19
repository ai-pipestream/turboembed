//! The numeric, C-order subset of NumPy's file format used by GLiNER.
//! Parse the three header fields as data, without evaluating Python.
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "expected a C-order numeric .npy file with nonzero dimensions")
}

fn field(text: &mut &str, prefix: &str) -> io::Result<()> {
    *text = text.trim_start().strip_prefix(prefix).ok_or_else(invalid)?;
    Ok(())
}

fn quoted<'a>(text: &mut &'a str) -> io::Result<&'a str> {
    let quote = text.trim_start().chars().next().filter(|c| matches!(c, '\'' | '"')).ok_or_else(invalid)?;
    let (value, rest) = text.trim_start()[1..].split_once(quote).ok_or_else(invalid)?;
    *text = rest;
    Ok(value)
}

fn header(mut text: &str) -> io::Result<(&str, Vec<usize>)> {
    field(&mut text, "{")?;
    let (mut dtype, mut order, mut shape) = (None, false, None);
    while !text.trim_start().starts_with('}') {
        let key = quoted(&mut text)?;
        field(&mut text, ":")?;
        match key {
            "descr" if dtype.is_none() => dtype = Some(quoted(&mut text)?),
            "fortran_order" if !order => {
                field(&mut text, "False")?;
                order = true;
            }
            "shape" if shape.is_none() => {
                field(&mut text, "(")?;
                let (dims, rest) = text.split_once(')').ok_or_else(invalid)?;
                text = rest;
                let dims = dims
                    .trim()
                    .trim_end_matches(',')
                    .split(',')
                    .map(|dim| dim.trim().parse::<usize>().ok().filter(|&n| n != 0).ok_or_else(invalid))
                    .collect::<io::Result<Vec<_>>>()?;
                shape = Some(dims);
            }
            _ => return Err(invalid()),
        }
        if !text.trim_start().starts_with('}') {
            field(&mut text, ",")?;
        }
    }
    if !order || text.trim() != "}" {
        return Err(invalid());
    }
    Ok((dtype.ok_or_else(invalid)?, shape.ok_or_else(invalid)?))
}

pub struct Array {
    pub shape: Vec<usize>,
    pub dtype: String,
    file: BufReader<File>,
}

impl Array {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = BufReader::new(File::open(path)?);
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        if &prefix[..6] != b"\x93NUMPY" || prefix[7] != 0 {
            return Err(invalid());
        }
        let n = match prefix[6] {
            1 => 2,
            2 | 3 => 4,
            _ => return Err(invalid()),
        };
        let mut len = [0; 4];
        file.read_exact(&mut len[..n])?;
        let len = u32::from_le_bytes(len) as usize;
        if len > 65536 {
            return Err(invalid());
        }
        let mut bytes = vec![0; len];
        file.read_exact(&mut bytes)?;
        let (dtype, shape) = header(std::str::from_utf8(&bytes).map_err(|_| invalid())?)?;
        let size = match dtype {
            "|b1" | "|u1" | "|i1" => 1,
            "<u2" | "<i2" => 2,
            "<u4" | "<i4" | "<f4" => 4,
            "<u8" | "<i8" | "<f8" => 8,
            _ => return Err(invalid()),
        };
        let payload = shape.iter().try_fold(size, |a: usize, &b| a.checked_mul(b)).ok_or_else(invalid)?;
        if payload.checked_add(8 + n + len).map(|x| x as u64) != Some(file.get_ref().metadata()?.len()) {
            return Err(invalid());
        }
        Ok(Self { shape, dtype: dtype.into(), file })
    }

    pub fn rows(&mut self, values: &mut [f32]) -> io::Result<()> {
        for x in values {
            let mut bytes = [0; 4];
            self.file.read_exact(&mut bytes)?;
            *x = f32::from_le_bytes(bytes);
        }
        Ok(())
    }

    pub fn mask(&mut self, values: &mut [u8]) -> io::Result<()> {
        let size = (self.dtype.as_bytes()[2] - b'0') as usize;
        for x in values.iter_mut() {
            let mut bytes = [0; 8];
            self.file.read_exact(&mut bytes[..size])?;
            let v = match self.dtype.as_str() {
                "<f4" => f32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
                "<f8" => f64::from_le_bytes(bytes),
                _ => u64::from_le_bytes(bytes) as f64,
            };
            if v != 0. && v != 1. {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "mask must be binary"));
            }
            *x = v as u8;
        }
        if !values.contains(&1) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "empty mask frame"));
        }
        Ok(())
    }
}

pub fn write_header(mut out: impl Write, shape: &[usize]) -> io::Result<()> {
    let dims = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ");
    let mut text = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({dims}), }}");
    let pad = 64 - (10 + text.len() + 1) % 64;
    text.extend(std::iter::repeat_n(' ', pad));
    text.push('\n');
    out.write_all(b"\x93NUMPY\x01\x00")?;
    out.write_all(&(text.len() as u16).to_le_bytes())?;
    out.write_all(text.as_bytes())
}
