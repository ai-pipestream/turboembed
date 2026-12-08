//! Sets `TURBO_TIME_GRAMMAR_DIGEST`, which `TimeAnnotator` reports as its
//! version: the source fingerprint (`source_digest.rs`) of this crate and
//! of every crate it depends on by path. A change to any of those sources
//! gives a new version without anyone editing a version line.

#[path = "source_digest.rs"]
mod source_digest;

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let (roots, manifests) = source_digest::dependency_roots(&root).expect("the grammar's manifests are readable");
    println!("cargo::rerun-if-changed=source_digest.rs");
    for path in manifests.iter().chain(roots.iter().map(|(_, src)| src)) {
        println!("cargo::rerun-if-changed={}", path.display());
    }
    let digest = source_digest::digest(&roots).expect("the grammar's sources are readable");
    println!("cargo::rustc-env=TURBO_TIME_GRAMMAR_DIGEST={digest}");
}
