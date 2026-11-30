//! Hermetic `rustdoc` verification for `turbo-formats`: builds public and
//! `--document-private-items` crate documentation with ambient color, target,
//! and `RUSTDOCFLAGS` overrides stripped so crate-level `rustdoc` lint denies
//! enforce intra-doc link and HTML-tag hygiene under `cargo test`.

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

const PUBLIC_ANCHORS: &[(&str, &[&str])] = &[
    ("index.html", &[r#"href="sample/index.html""#, r#"href="ad/index.html""#, r#"href="fn.write_samples.html""#]),
    (
        "doc_export/index.html",
        &[r#"href="trait.DocumentFormatter.html""#, r#"href="enum.ExportOffsetMode.html""#, "<code>OffsetTable</code>"],
    ),
    ("doc_export/enum.ExportOffsetMode.html", &[r#"href="enum.ExportOffsetMode.html""#, "<code>OffsetTable</code>"]),
    ("ad/index.html", &[r#"href="../convert/struct.ToTokenSamples.html""#, r#"href="struct.AdNameReader.html""#]),
    ("sample/index.html", &[r#"href="../source/struct.Field.html""#]),
];

const PRIVATE_ANCHORS: &[(&str, &[&str])] = &[(
    "masc/chunks/index.html",
    &[r#"href="../struct.MascChunkReader.html""#, r#"href="../struct.MascDocument.html#method.add_chunks""#],
)];

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, extra_args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_TERM_COLOR", "never")
        .args(["doc", "--color", "never", "--locked", "--offline", "--no-deps", "-p", "turbo-formats"])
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

fn assert_anchors(doc_root: &Path, expected: &[(&str, &[&str])]) {
    for &(rel_path, anchors) in expected {
        let html_path = doc_root.join(rel_path);
        let html = fs::read_to_string(&html_path)
            .unwrap_or_else(|e| panic!("expected generated doc page {}: {e}", html_path.display()));
        for &anchor in anchors {
            assert!(html.contains(anchor), "{rel_path} missing expected snippet {anchor}");
        }
        assert!(
            !html.contains("[<code>OffsetTable</code>]"),
            "{rel_path} contains unresolved [OffsetTable] intra-doc link"
        );
    }
}

#[test]
fn rustdoc_builds_cleanly_for_public_and_private_items_and_resolves_links() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("formats-rustdoc-{}-{run_id}", std::process::id())),
    );
    let doc_root = target_dir.join("doc/turbo_formats");

    let public_out = run_cargo_doc(&workspace_root, target_dir.path(), &[]);
    assert_clean_doc(&public_out, "public");
    assert_anchors(&doc_root, PUBLIC_ANCHORS);
    assert!(!doc_root.join("masc/chunks/index.html").exists(), "masc::chunks must remain private in public docs");

    let private_out = run_cargo_doc(&workspace_root, target_dir.path(), &["--document-private-items"]);
    assert_clean_doc(&private_out, "document-private-items");
    assert_anchors(&doc_root, PRIVATE_ANCHORS);
}
