//! Sets `TURBO_QUERY_TIME_DIGEST`, which `QueryTimeAnnotator` reports as
//! its version: the digest of `turbo-grammar`'s `src` tree and then this
//! crate's (`../grammar/source_digest.rs`). It moves when either the
//! wrapped time grammar or the query time window changes, so query-only
//! changes no longer edit the grammar's version line (#3368).

#[path = "../grammar/source_digest.rs"]
mod source_digest;

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    println!("cargo::rerun-if-changed=src");
    println!("cargo::rerun-if-changed=../grammar/src");
    println!("cargo::rerun-if-changed=../grammar/source_digest.rs");
    let roots = [root.join("../grammar/src"), root.join("src")];
    let digest = source_digest::digest(&roots).expect("the grammar and query sources are readable");
    println!("cargo::rustc-env=TURBO_QUERY_TIME_DIGEST={digest}");
}
