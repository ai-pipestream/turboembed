//! The source fingerprint that serves as a time annotator's version. The
//! build scripts of `turbo-grammar` and `turbo-query` include this file to
//! set the versions, and their tests include it to check them, so both
//! sides always hash the same way.
//!
//! The fingerprint covers the `src` tree of a crate and of every crate it
//! depends on by path, transitively ([`dependency_roots`]). It does not
//! cover the Rust toolchain or anything outside those trees. A change to a
//! covered file gives a new version, short of a 64-bit hash collision.
//!
//! The hash is FNV-1a over 64 bits. For each root in order it takes the
//! root's name and a zero byte, then every file under it (names starting
//! with `.` skipped) in byte order of its `/`-separated path relative to
//! the root: the path, a zero byte, the file's bytes with every carriage
//! return dropped, and a zero byte. Dropping carriage returns gives a
//! Windows checkout with `core.autocrlf` the same fingerprint as a Linux
//! one.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const PRIME: u64 = 0x0000_0100_0000_01b3;

/// A source tree to hash: a stable name (the crate's directory name) and
/// the tree's path.
pub type Root = (String, PathBuf);

/// The fingerprint of every file under `roots`, as 16 lowercase hex digits.
pub fn digest(roots: &[Root]) -> io::Result<String> {
    let mut hash = OFFSET;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(PRIME);
        }
    };
    for (name, root) in roots {
        eat(name.as_bytes());
        eat(&[0]);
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
        eat(&[0xff]);
    }
    Ok(format!("{hash:016x}"))
}

/// The `src` trees of the crate at `manifest_dir` and of every crate it
/// depends on by path, transitively, in breadth-first order of the
/// manifests' `[dependencies]` tables (target-specific ones included,
/// dev- and build-dependencies not). Also returns every manifest read, for
/// a build script's `rerun-if-changed`.
pub fn dependency_roots(manifest_dir: &Path) -> io::Result<(Vec<Root>, Vec<PathBuf>)> {
    let mut seen = vec![fs::canonicalize(manifest_dir)?];
    let mut manifests = Vec::new();
    let mut next = 0;
    while next < seen.len() {
        let dir = seen[next].clone();
        next += 1;
        let manifest = dir.join("Cargo.toml");
        for path in path_dependencies(&fs::read_to_string(&manifest)?) {
            let dep = fs::canonicalize(dir.join(path))?;
            if !seen.contains(&dep) {
                seen.push(dep);
            }
        }
        manifests.push(manifest);
    }
    let roots = seen.iter().map(|dir| (name(dir), dir.join("src"))).collect();
    Ok((roots, manifests))
}

/// The `path = "..."` values in a manifest's dependency tables.
fn path_dependencies(manifest: &str) -> Vec<&str> {
    let mut in_dependencies = false;
    let mut out = Vec::new();
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            let table = line.trim_matches(|c| c == '[' || c == ']');
            let named = |t: &str| t == "dependencies" || t.ends_with(".dependencies");
            // `[dependencies.name]` puts one dependency's keys on lines of their own.
            in_dependencies = named(table) || table.rsplit_once('.').is_some_and(|(head, _)| named(head));
            continue;
        }
        if !in_dependencies || line.starts_with('#') {
            continue;
        }
        out.extend(path_value(line));
    }
    out
}

/// The quoted value of a `path` key on one manifest line, if any.
fn path_value(line: &str) -> Option<&str> {
    let mut from = 0;
    while let Some(at) = line[from..].find("path").map(|i| from + i) {
        from = at + 4;
        let before = line[..at].chars().next_back();
        if before.is_some_and(|c| c.is_alphanumeric() || c == '-' || c == '_') {
            continue;
        }
        let rest = line[from..].trim_start();
        let Some(rest) = rest.strip_prefix('=') else { continue };
        let Some(rest) = rest.trim_start().strip_prefix('"') else { continue };
        return rest.find('"').map(|end| &rest[..end]);
    }
    None
}

fn name(dir: &Path) -> String {
    dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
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
