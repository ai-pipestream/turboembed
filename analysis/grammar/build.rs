//! Sets `TURBO_TIME_GRAMMAR_DIGEST`, which `TimeAnnotator` reports as its
//! version: the digest of this crate's `src` tree (`source_digest.rs`).
//! Any change to the grammar gives a new version, two different grammars
//! never share one, and no pull request edits a shared version line
//! (#3368).

#[path = "source_digest.rs"]
mod source_digest;

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    println!("cargo::rerun-if-changed=src");
    println!("cargo::rerun-if-changed=source_digest.rs");
    let digest = source_digest::digest(&[root.join("src")]).expect("the grammar sources are readable");
    println!("cargo::rustc-env=TURBO_TIME_GRAMMAR_DIGEST={digest}");
}
