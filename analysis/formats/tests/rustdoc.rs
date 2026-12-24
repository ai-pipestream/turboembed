//! Hermetic `rustdoc` verification for `turbo-formats`: documents
//! `turbo-analysis` in a scratch target so cross-crate `OffsetTable` links
//! resolve to concrete HTML pages, then builds `turbo-formats` across public,
//! feature-matrix, and `--document-private-items` modes with ambient color,
//! target, and `RUSTDOCFLAGS` overrides stripped.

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

/// Every `<a href="...">` on a page, as (href, link text).
fn links(html: &str) -> Vec<(&str, &str)> {
    let mut found = Vec::new();
    let mut rest = html;
    while let Some(start) = rest.find("<a href=\"") {
        rest = &rest[start + "<a href=\"".len()..];
        let Some(href_end) = rest.find('"') else { break };
        let href = &rest[..href_end];
        let Some(tag_end) = rest.find('>') else { break };
        let Some(text_end) = rest[tag_end..].find("</a>") else { break };
        found.push((href, &rest[tag_end + 1..tag_end + text_end]));
        rest = &rest[tag_end..];
    }
    found
}

/// The link text of an expected `<a ...>text</a>` snippet, or the target of
/// an expected `href="..."` snippet.
fn expected_link(anchor: &str) -> (Option<&str>, Option<&str>) {
    if let Some(href) = anchor.strip_prefix("href=\"").and_then(|a| a.strip_suffix('"')) {
        return (Some(href), None);
    }
    let text_start = anchor.find('>').expect("expected snippet is an <a> element") + 1;
    let text_end = anchor.rfind("</a>").expect("expected snippet is an <a> element");
    (None, Some(&anchor[text_start..text_end]))
}

/// The generated page a link on `page` points to, when that file exists.
fn resolved(page: &Path, href: &str) -> Option<PathBuf> {
    let target = page.parent()?.join(href.split('#').next()?);
    target.is_file().then_some(target)
}

/// With private items documented, rustdoc releases differ in which path a
/// re-exported item is linked at (Rust 1.101 links the private module that
/// defines it). Each expected link is therefore checked by its text or
/// target, and must lead to a page rustdoc generated.
fn assert_links_resolve(page: &Path, anchors: &[&str], mode: &str) {
    let html = fs::read_to_string(page)
        .unwrap_or_else(|e| panic!("({mode}) expected generated doc page {}: {e}", page.display()));
    let found = links(&html);
    for &anchor in anchors {
        let (href, text) = expected_link(anchor);
        let ok = found.iter().any(|&(h, t)| {
            href.is_none_or(|want| want == h) && text.is_none_or(|want| want == t) && resolved(page, h).is_some()
        });
        assert!(ok, "({mode}) {} has no resolving link for {anchor}", page.display());
    }
    assert!(
        !html.contains("[<code>OffsetTable</code>]"),
        "({mode}) {} contains unresolved [OffsetTable] intra-doc link",
        page.display()
    );
}

/// The page that `index`'s link with `text` leads to.
fn linked_page(index: &Path, text: &str, mode: &str) -> PathBuf {
    let html = fs::read_to_string(index).unwrap();
    links(&html)
        .into_iter()
        .find_map(|(h, t)| (t == text).then(|| resolved(index, h)).flatten())
        .unwrap_or_else(|| panic!("({mode}) {} has no resolving link for {text}", index.display()))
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
    let mode = "document-private-items";
    for &(rel_path, anchors) in PUBLIC_ANCHORS.iter().chain(PRIVATE_ANCHORS) {
        if rel_path.ends_with("index.html") {
            assert_links_resolve(&doc_root.join(rel_path), anchors, mode);
        }
    }
    // The enum's own page is wherever doc_export's index links it.
    let offset_mode = linked_page(&doc_root.join("doc_export/index.html"), "<code>ExportOffsetMode</code>", mode);
    assert_links_resolve(&offset_mode, &["<a><code>OffsetTable</code></a>"], mode);
}
