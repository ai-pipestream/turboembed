//! Hermetic `rustdoc` verification for `turbo-analysis-layers`: exercises
//! crate-level `rustdoc` lints in public and private documentation builds.
//! Each build uses the host target and empty rustdoc flags. The test verifies
//! links in the rendered docblocks and checks their destination fragments.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

mod doc_links;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

const PACKAGE: &str = "turbo-analysis-layers";
const CRATE_DOC_DIR: &str = "turbo_analysis_layers";

const STRIPPED_ENV: &[&str] = &[
    "CARGO_TERM_QUIET",
    "CLICOLOR_FORCE",
    "FORCE_COLOR",
    "CARGO_BUILD_TARGET",
    "CARGO_BUILD_TARGET_DIR",
    "RUSTDOCFLAGS",
    "CARGO_BUILD_RUSTDOCFLAGS",
];

const PUBLIC_TOP_DOC_ANCHORS: &[(&str, &[&str])] = &[
    (
        "enum.PiiKind.html",
        &[
            r#"<a href="enum.PiiKind.html#method.builtin_id" title="method turbo_analysis_layers::PiiKind::builtin_id"><code>PiiKind::builtin_id</code></a>"#,
            r#"<a href="struct.KindRow.html#structfield.id" title="field turbo_analysis_layers::KindRow::id"><code>KindRow::id</code></a>"#,
            r#"<a href="enum.PiiKind.html#method.priority" title="method turbo_analysis_layers::PiiKind::priority"><code>PiiKind::priority</code></a>"#,
        ],
    ),
    (
        "unit/index.html",
        &[
            r#"<a href="constant.DEFAULT_UNITS.html" title="constant turbo_analysis_layers::unit::DEFAULT_UNITS"><code>DEFAULT_UNITS</code></a>"#,
            r#"<a href="enum.Unit.html#method.from_symbol" title="associated function turbo_analysis_layers::unit::Unit::from_symbol"><code>Unit::from_symbol</code></a>"#,
            r#"<a href="enum.Unit.html#method.base_unit" title="method turbo_analysis_layers::unit::Unit::base_unit"><code>Unit::base_unit</code></a>"#,
            r#"<a href="enum.Unit.html#method.conversion_factor" title="method turbo_analysis_layers::unit::Unit::conversion_factor"><code>Unit::conversion_factor</code></a>"#,
            r#"<a href="enum.Unit.html#method.normalize" title="method turbo_analysis_layers::unit::Unit::normalize"><code>Unit::normalize</code></a>"#,
        ],
    ),
];

const PRIVATE_TOP_DOC_ANCHORS: &[(&str, &[&str])] = &[(
    "unit/convert/index.html",
    &[r#"<a href="../enum.Length.html" title="enum turbo_analysis_layers::unit::Length"><code>Length</code></a>"#],
)];

const TARGET_FRAGMENTS: &[(&str, &[&str])] = &[
    ("enum.PiiKind.html", &[r#"id="method.builtin_id""#, r#"id="method.priority""#]),
    ("struct.KindRow.html", &[r#"id="structfield.id""#]),
    ("unit/constant.DEFAULT_UNITS.html", &["DEFAULT_UNITS"]),
    (
        "unit/enum.Unit.html",
        &[
            r#"id="method.from_symbol""#,
            r#"id="method.base_unit""#,
            r#"id="method.conversion_factor""#,
            r#"id="method.normalize""#,
        ],
    ),
];

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create rustdoc scratch directory");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct DocBuildConfig<'a> {
    workspace_root: &'a Path,
    target_dir: &'a Path,
    host_triple: &'a str,
}

impl DocBuildConfig<'_> {
    fn doc_root(&self) -> PathBuf {
        self.target_dir.join(self.host_triple).join("doc").join(CRATE_DOC_DIR)
    }

    fn run(&self, extra_args: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO"));
        cmd.current_dir(self.workspace_root)
            .env("CARGO_TARGET_DIR", self.target_dir)
            .env("CARGO_TERM_COLOR", "never")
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
            .arg(self.target_dir)
            .args(["--target", self.host_triple, "-p", PACKAGE])
            .args(extra_args);
        for var in STRIPPED_ENV {
            cmd.env_remove(var);
        }
        cmd.output().expect("cargo doc executes")
    }
}

fn host_target() -> String {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
    let output = Command::new(rustc).arg("-vV").output().expect("rustc -vV executes");
    assert!(output.status.success(), "rustc -vV failed:\n{}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8(output.stdout).expect("rustc -vV writes UTF-8");
    stdout
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .map(str::trim)
        .filter(|triple| !triple.is_empty())
        .expect("rustc -vV reports host target triple")
        .to_owned()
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

fn assert_top_doc_anchors(doc_root: &Path, expected: &[(&str, &[&str])], mode: &str) {
    for &(rel_path, anchors) in expected {
        let html_path = doc_root.join(rel_path);
        let html = fs::read_to_string(&html_path)
            .unwrap_or_else(|e| panic!("({mode}) expected generated doc page {}: {e}", html_path.display()));
        let doc = top_docblock(&html, rel_path);
        for &anchor in anchors {
            assert!(doc.contains(anchor), "({mode}) {rel_path} top-doc missing {anchor}");
        }
        assert!(
            !doc.contains("[<code>convert</code>]"),
            "({mode}) {rel_path} top-doc contains unresolved [convert] bracket"
        );
    }
}

/// The same with private items documented, where the pages and the links
/// between them may stand in the private modules.
fn assert_private_top_doc_anchors(doc_root: &Path, expected: &[(&str, &[&str])], mode: &str) {
    for &(rel_path, anchors) in expected {
        let page = doc_links::private_page(doc_root, rel_path);
        let html = fs::read_to_string(&page).unwrap_or_else(|e| panic!("({mode}) {}: {e}", page.display()));
        let doc = top_docblock(&html, rel_path);
        for &anchor in anchors {
            doc_links::assert_text_and_links(&page, doc, anchor, mode);
        }
        assert!(
            !doc.contains("[<code>convert</code>]"),
            "({mode}) {rel_path} top-doc contains unresolved [convert] bracket"
        );
    }
}

fn assert_target_fragments(doc_root: &Path, mode: &str) {
    for &(rel_path, fragments) in TARGET_FRAGMENTS {
        let html_path = doc_root.join(rel_path);
        let html = fs::read_to_string(&html_path)
            .unwrap_or_else(|e| panic!("({mode}) expected target page {}: {e}", html_path.display()));
        for &fragment in fragments {
            assert!(html.contains(fragment), "({mode}) {rel_path} missing target fragment {fragment}");
        }
    }
}

#[test]
fn public_rustdoc_builds_cleanly_and_resolves_intra_doc_links() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).expect("workspace root");
    let host_triple = host_target();
    let scratch = ScratchDir::new("layers-rustdoc");
    let cfg = DocBuildConfig { workspace_root, target_dir: scratch.path(), host_triple: &host_triple };
    let doc_root = cfg.doc_root();

    let public_out = cfg.run(&[]);
    assert_clean_doc(&public_out, "public-default");
    assert_top_doc_anchors(&doc_root, PUBLIC_TOP_DOC_ANCHORS, "public-default");
    assert_target_fragments(&doc_root, "public-default");
    for unexposed in ["unit/convert/index.html", "pii/index.html"] {
        assert!(!doc_root.join(unexposed).exists(), "public-default unexpectedly exposed {unexposed}");
    }

    for (mode, args) in
        [("no-default-features", &["--no-default-features"][..]), ("all-features", &["--all-features"][..])]
    {
        let out = cfg.run(args);
        assert_clean_doc(&out, mode);
    }

    let private_out = cfg.run(&["--all-features", "--document-private-items"]);
    assert_clean_doc(&private_out, "document-private-items");
    assert_private_top_doc_anchors(&doc_root, PUBLIC_TOP_DOC_ANCHORS, "document-private-items");
    assert_top_doc_anchors(&doc_root, PRIVATE_TOP_DOC_ANCHORS, "document-private-items");
}
