//! Hermetic `rustdoc` verification for `turbo-client`: builds public and
//! `--document-private-items` crate documentation across minimal
//! (`--no-default-features`) unconditionally and across default (`local-core`,
//! `grpc`) plus full portable (`server-stubs`, `tls`) feature sets when default
//! features are enabled, stripping ambient color, target, and `RUSTDOCFLAGS`
//! overrides so crate-level `rustdoc` lint denies enforce link and HTML-tag
//! hygiene under `cargo test`.

use std::fs;
use std::path::{Path, PathBuf};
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
    "CARGO_BUILD_RUSTDOCFLAGS",
];

const INDEX_TOP_DOC_ANCHORS: &[&str] = &[
    r#"<a href="fingerprint/struct.AnalysisFingerprint.html" title="struct turbo_client::fingerprint::AnalysisFingerprint"><code>AnalysisFingerprint</code></a>"#,
    r#"<a href="fingerprint/struct.BundleScoringFingerprint.html" title="struct turbo_client::fingerprint::BundleScoringFingerprint"><code>BundleScoringFingerprint</code></a>"#,
];

const REMOTE_TOP_DOC_ANCHOR: &str = r#"<a href="../fingerprint/struct.BundleScoringFingerprint.html" title="struct turbo_client::fingerprint::BundleScoringFingerprint"><code>BundleScoringFingerprint</code></a>"#;

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, extra_args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_TERM_COLOR", "never")
        // Cargo merges flag lists from config files; an explicit encoded list takes precedence.
        .env("CARGO_ENCODED_RUSTDOCFLAGS", "")
        .args([
            "doc",
            "--color",
            "never",
            "--config",
            "term.quiet=false",
            "--locked",
            "--offline",
            "--no-deps",
            "--target-dir",
        ])
        .arg(target_dir)
        .args(["-p", "turbo-client"])
        .args(extra_args);
    for var in STRIPPED_ENV {
        cmd.env_remove(var);
    }
    cmd.output().expect("cargo doc executes")
}

/// Locates the generated crate documentation directory in `target_dir`, matching
/// `<target_dir>/doc/<crate_dir>` when no Cargo target triple is configured and
/// `<target_dir>/<triple>/doc/<crate_dir>` when `[build] target` is set in TOML.
fn resolve_crate_doc_root(target_dir: &Path, crate_dir: &str) -> PathBuf {
    let mut roots = Vec::new();
    let host_crate_doc = target_dir.join("doc").join(crate_dir);
    if host_crate_doc.join("index.html").is_file() {
        roots.push(host_crate_doc);
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(target_dir)
        .unwrap_or_else(|e| panic!("read scratch target_dir {}: {e}", target_dir.display()))
        .map(|entry| entry.expect("scratch target_dir entry").path())
        .collect();
    entries.sort();
    for entry in entries {
        if entry.file_name().is_some_and(|name| name != "doc") && entry.is_dir() {
            let target_crate_doc = entry.join("doc").join(crate_dir);
            if target_crate_doc.join("index.html").is_file() {
                roots.push(target_crate_doc);
            }
        }
    }
    assert_eq!(
        roots.len(),
        1,
        "expected one generated doc root for {crate_dir} under {}, found {roots:?}",
        target_dir.display()
    );
    roots.pop().unwrap()
}

fn assert_clean_doc(output: &Output, mode: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cargo doc ({mode}) failed:\n{stderr}");
    assert!(!stderr.contains("warning:"), "cargo doc ({mode}) emitted warnings:\n{stderr}");
}

fn top_docblock<'a>(html: &'a str, page: &str) -> &'a str {
    let start_marker = r#"<details class="toggle top-doc" open>"#;
    let end_marker = "</div></details>";
    let rest = &html[html.find(start_marker).unwrap_or_else(|| panic!("{page} missing top-doc block"))..];
    let doc_start = rest.find(r#"<div class="docblock">"#).unwrap_or_else(|| panic!("{page} missing docblock div"));
    let doc_rest = &rest[doc_start..];
    let doc_end = doc_rest.find(end_marker).unwrap_or_else(|| panic!("{page} missing top-doc closing tag"));
    &doc_rest[..doc_end]
}

fn assert_index_top_doc(doc_root: &Path, mode: &str) {
    let index_html = fs::read_to_string(doc_root.join("index.html")).expect("index.html generated");
    let doc = top_docblock(&index_html, "index.html");
    for &anchor in INDEX_TOP_DOC_ANCHORS {
        assert!(doc.contains(anchor), "({mode}) index.html top-doc missing {anchor}");
    }
}

fn assert_minimal_public_docs(doc_root: &Path) {
    assert_index_top_doc(doc_root, "no-default-features-public");
    for gated in ["local/index.html", "remote/index.html", "coalesce/index.html", "remote_auth/index.html"] {
        assert!(!doc_root.join(gated).exists(), "{gated} must not exist under --no-default-features");
    }
}

fn assert_default_public_docs(doc_root: &Path) {
    assert_index_top_doc(doc_root, "default-public");
    assert!(doc_root.join("local/index.html").is_file(), "local docs generated under default features");
    assert!(doc_root.join("remote/index.html").is_file(), "remote docs generated under default features");
    assert!(
        !doc_root.join("remote/struct.RemoteTlsConfig.html").exists(),
        "RemoteTlsConfig must not exist without tls feature"
    );
    assert!(
        !doc_root.join("remote/proto/result/v1/analysis_service_server/index.html").exists(),
        "server-stubs must not exist without server-stubs feature"
    );
    assert!(!doc_root.join("remote_auth/index.html").exists(), "remote_auth must remain private in public docs");
}

fn assert_full_public_docs(doc_root: &Path) {
    assert_index_top_doc(doc_root, "server-stubs-and-tls-public");
    let remote_html = fs::read_to_string(doc_root.join("remote/index.html")).expect("remote/index.html generated");
    assert!(
        top_docblock(&remote_html, "remote/index.html").contains(REMOTE_TOP_DOC_ANCHOR),
        "remote/index.html top-doc missing BundleScoringFingerprint anchor"
    );
    assert!(doc_root.join("local/index.html").is_file(), "local docs generated");
    assert!(doc_root.join("remote/struct.RemoteTlsConfig.html").is_file(), "RemoteTlsConfig docs generated");
    assert!(doc_root.join("remote/proto/result/v1/index.html").is_file(), "result.v1 proto docs generated");
    assert!(doc_root.join("remote/proto/training/v1/index.html").is_file(), "training.v1 proto docs generated");
    assert!(
        doc_root.join("remote/proto/result/v1/analysis_service_server/index.html").is_file(),
        "server-stubs proto docs generated"
    );
    assert!(!doc_root.join("remote_auth/index.html").exists(), "remote_auth must remain private in public docs");
}

fn enabled_non_default_subset() -> Option<String> {
    let mut features = Vec::new();
    for (enabled, name) in [
        (cfg!(feature = "local-core"), "local-core"),
        (cfg!(feature = "grpc"), "grpc"),
        (cfg!(feature = "server-stubs"), "server-stubs"),
        (cfg!(feature = "tls"), "tls"),
    ] {
        if enabled {
            features.push(name);
        }
    }
    (!features.is_empty()).then(|| features.join(","))
}

#[test]
fn rustdoc_builds_cleanly_across_feature_sets_and_proto_stubs() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("client-rustdoc-{}-{run_id}", std::process::id())),
    );

    let minimal_public = run_cargo_doc(&workspace_root, target_dir.path(), &["--no-default-features"]);
    assert_clean_doc(&minimal_public, "no-default-features-public");
    let doc_root = resolve_crate_doc_root(target_dir.path(), "turbo_client");
    assert_minimal_public_docs(&doc_root);

    let minimal_private =
        run_cargo_doc(&workspace_root, target_dir.path(), &["--no-default-features", "--document-private-items"]);
    assert_clean_doc(&minimal_private, "no-default-features-private");
    assert!(!doc_root.join("remote_auth/index.html").exists(), "remote_auth gated out without grpc feature");

    if cfg!(all(feature = "local-core", feature = "grpc")) {
        fs::remove_dir_all(&doc_root).expect("clear minimal doc_root before default-features pass");
        let default_public = run_cargo_doc(&workspace_root, target_dir.path(), &[]);
        assert_clean_doc(&default_public, "default-public");
        assert_default_public_docs(&doc_root);

        let default_private = run_cargo_doc(&workspace_root, target_dir.path(), &["--document-private-items"]);
        assert_clean_doc(&default_private, "default-private");
        assert!(doc_root.join("remote_auth/index.html").is_file(), "remote_auth documented under default private");

        fs::remove_dir_all(&doc_root).expect("clear default doc_root before full-features pass");
        let full_public = run_cargo_doc(&workspace_root, target_dir.path(), &["--features", "server-stubs,tls"]);
        assert_clean_doc(&full_public, "server-stubs-and-tls-public");
        assert_full_public_docs(&doc_root);

        let full_private = run_cargo_doc(
            &workspace_root,
            target_dir.path(),
            &["--features", "server-stubs,tls", "--document-private-items"],
        );
        assert_clean_doc(&full_private, "server-stubs-and-tls-private");
        assert!(doc_root.join("remote_auth/index.html").is_file(), "remote_auth documented under private items");
    } else if let Some(subset) = enabled_non_default_subset() {
        fs::remove_dir_all(&doc_root).expect("clear minimal doc_root before subset pass");
        let subset_public =
            run_cargo_doc(&workspace_root, target_dir.path(), &["--no-default-features", "--features", &subset]);
        assert_clean_doc(&subset_public, "subset-public");
        assert_index_top_doc(&doc_root, "subset-public");

        let subset_private = run_cargo_doc(
            &workspace_root,
            target_dir.path(),
            &["--no-default-features", "--features", &subset, "--document-private-items"],
        );
        assert_clean_doc(&subset_private, "subset-private");
    }
}
