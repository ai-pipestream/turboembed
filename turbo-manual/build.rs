//! Lists the files under `manual/` so the library can carry them.
//!
//! Writes `embedded.rs` into the build directory: one `(path, bytes)`
//! entry per file, sorted by path, each read with `include_bytes!`. The
//! lessons a binary shows are then the lessons it was built with.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn main() {
    let manual = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../manual");
    println!("cargo:rerun-if-changed={}", manual.display());
    let mut files = Vec::new();
    walk(&manual, &mut files);
    files.sort();
    let mut out = String::from("pub(crate) static FILES: &[(&str, &[u8])] = &[\n");
    for file in &files {
        let name = file.strip_prefix(&manual).unwrap().to_str().expect("a UTF-8 file name").replace('\\', "/");
        let path = file.canonicalize().unwrap();
        writeln!(out, "    ({name:?}, include_bytes!({:?})),", path.to_str().expect("a UTF-8 path")).unwrap();
    }
    out.push_str("];\n");
    let to = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("embedded.rs");
    std::fs::write(to, out).unwrap();
}

/// Every file under `dir`. A link or anything else that is not a plain
/// file or folder stops the build, as `files_in` refuses it: a linked
/// folder could loop, and a pipe would never finish reading.
fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries {
        let entry = entry.unwrap();
        let path = entry.path();
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            walk(&path, files);
        } else if kind.is_file() {
            files.push(path);
        } else {
            panic!("{} is not a plain file or folder, and a manual holds its own files", path.display());
        }
    }
}
