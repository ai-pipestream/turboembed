//! Hermetic `rustdoc` verification for `turbo-bundle`: builds public and
//! private-item crate documentation with ambient color, target, and
//! `RUSTDOCFLAGS` overrides stripped so crate-level `rustdoc` lint denies
//! enforce link and HTML-tag hygiene under `cargo test`.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use turbo_scratch::Scratch;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

const STRIPPED_ENV: &[&str] = &[
    "CARGO_TERM_QUIET",
    "CLICOLOR_FORCE",
    "FORCE_COLOR",
    "CARGO_BUILD_TARGET",
    "CARGO_BUILD_TARGET_DIR",
    "RUSTDOCFLAGS",
    "CARGO_ENCODED_RUSTDOCFLAGS",
    "CARGO_BUILD_RUSTDOCFLAGS",
];

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, extra_args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_TERM_COLOR", "never")
        .args(["doc", "--color", "never", "--locked", "--offline", "--no-deps", "-p", "turbo-bundle"])
        .args(extra_args);
    for var in STRIPPED_ENV {
        cmd.env_remove(var);
    }
    cmd.output().expect("cargo doc executes")
}

fn assert_clean_doc(output: &Output, mode: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cargo doc ({mode}) failed:\n{stderr}");
    assert!(!stderr.contains("warning:"), "cargo doc ({mode}) emitted warnings:\n{stderr}");
}

#[test]
fn rustdoc_builds_cleanly_for_public_and_private_items() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("bundle-rustdoc-{}-{run_id}", std::process::id())),
    );

    let public_out = run_cargo_doc(&workspace_root, target_dir.path(), &[]);
    assert_clean_doc(&public_out, "public");

    let doc_root = target_dir.join("doc/turbo_bundle");
    let distill_html = fs::read_to_string(doc_root.join("distill/index.html")).expect("distill/index.html generated");
    assert!(
        distill_html.contains("(<code>[CLS]</code>, <code>[SEP]</code>, <code>[MASK]</code>: every"),
        "distill/index.html missing backticked BERT token spans"
    );

    let private_out = run_cargo_doc(&workspace_root, target_dir.path(), &["--document-private-items"]);
    assert_clean_doc(&private_out, "document-private-items");

    let safetensors_html = fs::read_to_string(doc_root.join("static_reference/fn.safetensors_file.html"))
        .expect("static_reference/fn.safetensors_file.html generated");
    for shape in ["<code>[n, width]</code>", "<code>[n]</code>", "<code>[n, dim]</code>"] {
        assert!(safetensors_html.contains(shape), "fn.safetensors_file.html missing {shape}");
    }
}
