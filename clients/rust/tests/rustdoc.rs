//! Hermetic `rustdoc` verification for `turbo-client`: builds public and
//! private-item crate documentation across optional (`local-core`, `grpc`,
//! `server-stubs`, `tls`) and minimal (`--no-default-features`) feature sets
//! with ambient color, target, and `RUSTDOCFLAGS` overrides stripped so
//! crate-level `rustdoc` lint denies enforce link and HTML-tag hygiene under
//! `cargo test`.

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

const INDEX_ANCHORS: &[&str] = &[
    r#"href="fingerprint/struct.AnalysisFingerprint.html""#,
    r#"href="fingerprint/struct.BundleScoringFingerprint.html""#,
];

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, extra_args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_TERM_COLOR", "never")
        .args(["doc", "--color", "never", "--locked", "--offline", "--no-deps", "-p", "turbo-client"])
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
fn rustdoc_builds_cleanly_across_feature_sets_and_proto_stubs() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("client-rustdoc-{}-{run_id}", std::process::id())),
    );
    let doc_root = target_dir.join("doc/turbo_client");

    let full_public = run_cargo_doc(&workspace_root, target_dir.path(), &["--features", "server-stubs,tls"]);
    assert_clean_doc(&full_public, "server-stubs-and-tls-public");

    let index_html = fs::read_to_string(doc_root.join("index.html")).expect("index.html generated");
    for anchor in INDEX_ANCHORS {
        assert!(index_html.contains(anchor), "index.html missing {anchor}");
    }
    assert!(doc_root.join("remote/struct.RemoteTlsConfig.html").is_file(), "RemoteTlsConfig docs generated");
    assert!(doc_root.join("remote/proto/result/index.html").is_file(), "result proto docs generated");
    assert!(doc_root.join("remote/proto/training/index.html").is_file(), "training proto docs generated");
    assert!(
        doc_root.join("remote/proto/result/v1/analysis_service_server/index.html").is_file(),
        "server-stubs proto docs generated"
    );

    let full_private = run_cargo_doc(
        &workspace_root,
        target_dir.path(),
        &["--features", "server-stubs,tls", "--document-private-items"],
    );
    assert_clean_doc(&full_private, "server-stubs-and-tls-private");

    let minimal_private =
        run_cargo_doc(&workspace_root, target_dir.path(), &["--no-default-features", "--document-private-items"]);
    assert_clean_doc(&minimal_private, "no-default-features-private");
}
