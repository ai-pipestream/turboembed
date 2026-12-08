//! Source fingerprints for the grammar and query time annotators.
//!
//! The digest is FNV-1a over 64 bits, starting with the prefix, if supplied.
//! For each root in order, every file
//! under it (names starting with `.` skipped) is hashed in the byte order
//! of its `/`-separated path relative to that root: the path, a zero
//! byte, the file's bytes with every carriage return dropped, and a zero
//! byte. Dropping carriage returns gives a Windows checkout with
//! `core.autocrlf` the same digest as a Linux one.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use turbo_analysis::hash::Fnv1a;

/// Source trees that supply the grammar rules and Unicode classification.
pub fn grammar_roots(grammar: &Path) -> [PathBuf; 2] {
    [grammar.join("src"), grammar.join("../unicode/src")]
}

/// The digest of a prefix and the files under `roots`, as 16 lowercase hex digits.
pub fn digest(prefix: &str, roots: &[PathBuf]) -> io::Result<String> {
    let mut hash = Fnv1a::new();
    hash.bytes(prefix.as_bytes());
    for root in roots {
        let mut files = Vec::new();
        collect(root, root, &mut files)?;
        files.sort();
        for (relative, path) in files {
            let mut bytes = fs::read(&path)?;
            bytes.retain(|&b| b != b'\r');
            hash.bytes(relative.as_bytes()).u8(0).bytes(&bytes).u8(0);
        }
        // A root boundary, so moving a file between roots changes it.
        hash.u8(0xff);
    }
    Ok(format!("{:016x}", hash.finish()))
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
