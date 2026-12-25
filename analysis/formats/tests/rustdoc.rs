//! Hermetic `rustdoc` verification for `turbo-formats`: documents
//! `turbo-analysis` in a scratch target so cross-crate `OffsetTable` links
//! resolve to concrete HTML pages, then builds `turbo-formats` across public,
//! feature-matrix, and `--document-private-items` modes with ambient color,
//! target, and `RUSTDOCFLAGS` overrides stripped.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use turbo_scratch::Scratch;

#[path = "../../layers/tests/private_docs/mod.rs"]
mod private_docs;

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
        &[
            r#"<a href="trait.DocumentFormatter.html" title="trait turbo_formats::doc_export::DocumentFormatter"><code>DocumentFormatter</code></a>"#,
            r#"<a href="enum.ExportOffsetMode.html" title="enum turbo_formats::doc_export::ExportOffsetMode"><code>ExportOffsetMode</code></a>"#,
            r#"<a href="../../turbo_analysis/offsets/struct.OffsetTable.html" title="struct turbo_analysis::offsets::OffsetTable"><code>OffsetTable</code></a>"#,
        ],
    ),
    (
        "doc_export/enum.ExportOffsetMode.html",
        &[
            r#"<a href="../../turbo_analysis/offsets/struct.OffsetTable.html" title="struct turbo_analysis::offsets::OffsetTable"><code>OffsetTable</code></a>"#,
        ],
    ),
    (
        "ad/index.html",
        &[
            r#"<a href="../convert/struct.ToTokenSamples.html" title="struct turbo_formats::convert::ToTokenSamples"><code>ToTokenSamples</code></a>"#,
            r#"<a href="struct.AdNameReader.html" title="struct turbo_formats::ad::AdNameReader"><code>AdNameReader</code></a>"#,
        ],
    ),
    (
        "sample/index.html",
        &[
            r#"<a href="../source/struct.Field.html" title="struct turbo_formats::source::Field"><code>Field</code></a>"#,
        ],
    ),
];

const PRIVATE_ANCHORS: &[(&str, &[&str])] = &[(
    "masc/chunks/index.html",
    &[
        r#"<a href="../struct.MascChunkReader.html" title="struct turbo_formats::masc::MascChunkReader"><code>MascChunkReader</code></a>"#,
        r#"<a href="../struct.MascDocument.html#method.add_chunks" title="method turbo_formats::masc::MascDocument::add_chunks"><code>MascDocument::add_chunks</code></a>"#,
    ],
)];

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, package: &str, extra_args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_TERM_COLOR", "never")
        .args(["doc", "--color", "never", "--locked", "--offline", "--no-deps", "-p", package])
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

fn assert_anchors(doc_root: &Path, expected: &[(&str, &[&str])], mode: &str) {
    for &(rel_path, anchors) in expected {
        let html_path = doc_root.join(rel_path);
        let html = fs::read_to_string(&html_path)
            .unwrap_or_else(|e| panic!("({mode}) expected generated doc page {}: {e}", html_path.display()));
        for &anchor in anchors {
            assert!(html.contains(anchor), "({mode}) {rel_path} missing expected snippet {anchor}");
        }
        assert!(
            !html.contains("[<code>OffsetTable</code>]"),
            "({mode}) {rel_path} contains unresolved [OffsetTable] intra-doc link"
        );
    }
}

fn assert_private_anchors(doc_root: &Path, expected: &[(&str, &[&str])]) {
    for &(rel_path, anchors) in expected {
        let html = private_docs::page(doc_root, rel_path);
        for anchor in anchors {
            let expected = private_docs::snippet(doc_root, rel_path, anchor);
            assert!(
                html.contains(&expected),
                "(document-private-items) {rel_path} missing expected snippet {expected}"
            );
        }
        assert!(
            !html.contains("[<code>OffsetTable</code>]"),
            "(document-private-items) {rel_path} contains unresolved [OffsetTable] intra-doc link"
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
    let analysis_doc_out = run_cargo_doc(&workspace_root, target_dir.path(), "turbo-analysis", &[]);
    assert!(
        analysis_doc_out.status.success(),
        "cargo doc (turbo-analysis prerequisite) failed:\n{}",
        String::from_utf8_lossy(&analysis_doc_out.stderr)
    );
    assert!(
        target_dir.join("doc/turbo_analysis/offsets/struct.OffsetTable.html").is_file(),
        "missing generated turbo_analysis OffsetTable page"
    );

    let doc_root = target_dir.join("doc/turbo_formats");

    let public_out = run_cargo_doc(&workspace_root, target_dir.path(), "turbo-formats", &[]);
    assert_clean_doc(&public_out, "public");
    assert_anchors(&doc_root, PUBLIC_ANCHORS, "public");
    assert!(doc_root.join("convert/struct.ToTokenSamples.html").is_file());
    assert!(doc_root.join("source/struct.Field.html").is_file());
    assert!(!doc_root.join("masc/chunks/index.html").exists(), "masc::chunks must remain private in public docs");

    for (mode, args) in
        [("no-default-features", &["--no-default-features"][..]), ("all-features", &["--all-features"][..])]
    {
        let out = run_cargo_doc(&workspace_root, target_dir.path(), "turbo-formats", args);
        assert_clean_doc(&out, mode);
    }

    let private_out = run_cargo_doc(
        &workspace_root,
        target_dir.path(),
        "turbo-formats",
        &["--all-features", "--document-private-items"],
    );
    assert_clean_doc(&private_out, "document-private-items");
    assert_private_anchors(&doc_root, PUBLIC_ANCHORS);
    assert_private_anchors(&doc_root, PRIVATE_ANCHORS);
}
