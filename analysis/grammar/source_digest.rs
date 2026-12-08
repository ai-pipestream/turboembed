//! The digest of a crate's source files that serves as a time annotator's
//! version (#3368). The build scripts of `turbo-grammar` and `turbo-query`
//! include this file to set the versions, and their tests include it to
//! check them, so both sides always hash the same way.
//!
//! The digest is FNV-1a over 64 bits. For each root in order, every file
//! under it (names starting with `.` skipped) is hashed in the byte order
//! of its `/`-separated path relative to that root: the path, a zero
//! byte, the file's bytes with every carriage return dropped, and a zero
//! byte. Dropping carriage returns gives a Windows checkout with
//! `core.autocrlf` the same digest as a Linux one.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const PRIME: u64 = 0x0000_0100_0000_01b3;

/// The digest of every file under `roots`, as 16 lowercase hex digits.
pub fn digest(roots: &[PathBuf]) -> io::Result<String> {
    let mut hash = OFFSET;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(PRIME);
        }
    };
    for root in roots {
        let mut files = Vec::new();
        collect(root, root, &mut files)?;
        files.sort();
        for (relative, path) in files {
            let mut bytes = fs::read(&path)?;
            bytes.retain(|&b| b != b'\r');
            eat(relative.as_bytes());
            eat(&[0]);
            eat(&bytes);
            eat(&[0]);
        }
        // A root boundary, so moving a file between roots changes it.
        eat(&[0xff]);
    }
    Ok(format!("{hash:016x}"))
}

/// Every file under `dir` as its `/`-separated path relative to `root`.
fn collect(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            collect(root, &path, out)?;
        } else {
            let relative = path.strip_prefix(root).unwrap_or(&path);
            let parts: Vec<_> = relative.components().map(|c| c.as_os_str().to_string_lossy()).collect();
            out.push((parts.join("/"), path));
        }
    }
    Ok(())
}
