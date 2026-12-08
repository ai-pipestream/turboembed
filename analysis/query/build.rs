//! Sets the query time version from the grammar fingerprint and query sources.

#[path = "../grammar/source_digest.rs"]
mod source_digest;

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    println!("cargo::rerun-if-changed=src");
    let roots = source_digest::grammar_roots(&root.join("../grammar"));
    for path in &roots {
        println!("cargo::rerun-if-changed={}", path.display());
    }
    println!("cargo::rerun-if-changed=../grammar/source_digest.rs");
    let grammar = source_digest::digest("", &roots).expect("the grammar and Unicode sources are readable");
    let digest = source_digest::digest(&grammar, &[root.join("src")]).expect("the query sources are readable");
    println!("cargo::rustc-env=TURBO_QUERY_TIME_DIGEST={digest}");
}
