//! Hermetic `rustdoc` verification for `turbo-zoo-remote`: builds crate
//! documentation across default features and `--no-default-features` with
//! ambient color, target, and `RUSTDOCFLAGS` overrides stripped so crate-level
//! `rustdoc` lint denies enforce link and HTML-tag hygiene under `cargo test`.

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

const DEFAULT_INDEX_ANCHORS: &[&str] = &[
    r#"href="struct.ZooServer.html""#,
    r#"href="struct.S3Bucket.html""#,
    r#"href="struct.GoogleDrive.html""#,
    r#"href="fn.sources.html""#,
    r#"href="struct.Registry.html""#,
    r#"href="trait.Kind.html""#,
    r#"href="struct.Registry.html#method.sources""#,
    r#"href="struct.Holders.html""#,
];

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, extra_args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_TERM_COLOR", "never")
        .args(["doc", "--color", "never", "--locked", "--offline", "--no-deps", "-p", "turbo-zoo-remote"])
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
fn public_rustdoc_builds_cleanly_across_feature_sets_and_resolves_links() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("zoo-remote-rustdoc-{}-{run_id}", std::process::id())),
    );

    let default_out = run_cargo_doc(&workspace_root, target_dir.path(), &[]);
    assert_clean_doc(&default_out, "default-features");

    let doc_root = target_dir.join("doc/turbo_zoo_remote");
    let index_html = fs::read_to_string(doc_root.join("index.html")).expect("index.html generated");
    for anchor in DEFAULT_INDEX_ANCHORS {
        assert!(index_html.contains(anchor), "index.html missing {anchor}");
    }

    let zoo_server_html =
        fs::read_to_string(doc_root.join("struct.ZooServer.html")).expect("struct.ZooServer.html generated");
    assert!(
        zoo_server_html.contains("place of <code>STALL</code>;"),
        "struct.ZooServer.html missing plain code span for private STALL"
    );
    assert!(
        !zoo_server_html.contains("[<code>STALL</code>]"),
        "struct.ZooServer.html contains unresolved [STALL] bracket"
    );
    assert!(!doc_root.join("constant.STALL.html").exists(), "STALL must remain crate-private");

    let s3_kind_html = fs::read_to_string(doc_root.join("struct.S3Kind.html")).expect("struct.S3Kind.html generated");
    assert!(
        s3_kind_html.contains(r#"href="struct.S3Bucket.html#method.signed_in""#),
        "struct.S3Kind.html missing S3Bucket::signed_in link"
    );

    let sources_html = fs::read_to_string(doc_root.join("fn.sources.html")).expect("fn.sources.html generated");
    for anchor in [r#"href="struct.S3Bucket.html#method.new""#, r#"href="struct.GoogleDrive.html#method.new""#] {
        assert!(sources_html.contains(anchor), "fn.sources.html missing {anchor}");
    }

    assert!(doc_root.join("proto/index.html").is_file(), "proto/index.html generated");

    let minimal_out = run_cargo_doc(&workspace_root, target_dir.path(), &["--no-default-features"]);
    assert_clean_doc(&minimal_out, "no-default-features");

    let minimal_index = fs::read_to_string(doc_root.join("index.html")).expect("minimal index.html generated");
    for span in ["<li><code>S3Bucket</code>", "<li><code>GoogleDrive</code>"] {
        assert!(minimal_index.contains(span), "no-default-features index.html missing {span}");
    }
}
