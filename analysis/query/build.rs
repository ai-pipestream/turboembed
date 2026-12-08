//! Sets `TURBO_QUERY_TIME_DIGEST`, which `QueryTimeAnnotator` reports as
//! its version: the source fingerprint (`../grammar/source_digest.rs`) of
//! `turbo-grammar` and the crates it depends on by path, then of this
//! crate's own sources. It moves when the wrapped time grammar or the
//! query time window changes, without anyone editing a version line.

#[path = "../grammar/source_digest.rs"]
mod source_digest;

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let grammar = root.join("../grammar");
    let (mut roots, manifests) =
        source_digest::dependency_roots(&grammar).expect("the grammar's manifests are readable");
    roots.push(("query".to_owned(), root.join("src")));
    println!("cargo::rerun-if-changed=../grammar/source_digest.rs");
    for path in manifests.iter().chain(roots.iter().map(|(_, src)| src)) {
        println!("cargo::rerun-if-changed={}", path.display());
    }
    let digest = source_digest::digest(&roots).expect("the grammar's and query's sources are readable");
    println!("cargo::rustc-env=TURBO_QUERY_TIME_DIGEST={digest}");
}
