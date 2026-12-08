//! Sets the time annotator version from the grammar and Unicode source trees.

#[path = "source_digest.rs"]
mod source_digest;

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let roots = source_digest::grammar_roots(&root);
    for path in &roots {
        println!("cargo::rerun-if-changed={}", path.display());
    }
    println!("cargo::rerun-if-changed=source_digest.rs");
    let digest = source_digest::digest("", &roots).expect("the grammar and Unicode sources are readable");
    println!("cargo::rustc-env=TURBO_TIME_GRAMMAR_DIGEST={digest}");
}
