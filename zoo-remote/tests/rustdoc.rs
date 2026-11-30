//! Hermetic `rustdoc` verification for `turbo-zoo-remote`: builds public and
//! `--document-private-items` crate documentation across `--no-default-features`
//! and any enabled backend features with ambient color, target, and
//! `RUSTDOCFLAGS` overrides stripped so crate-level `rustdoc` lint denies
//! enforce link and HTML-tag hygiene under `cargo test`.

use std::ffi::OsString;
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

const DEFAULT_INDEX_DOCBLOCK_ANCHORS: &[&str] = &[
    r#"<a href="struct.ZooServer.html" title="struct turbo_zoo_remote::ZooServer"><code>ZooServer</code></a>"#,
    r#"<a href="struct.S3Bucket.html" title="struct turbo_zoo_remote::S3Bucket"><code>S3Bucket</code></a>"#,
    r#"<a href="struct.GoogleDrive.html" title="struct turbo_zoo_remote::GoogleDrive"><code>GoogleDrive</code></a>"#,
    r#"<a href="fn.sources.html" title="fn turbo_zoo_remote::sources"><code>sources</code></a>"#,
    r#"<a href="struct.Registry.html" title="struct turbo_zoo_remote::Registry"><code>Registry</code></a>"#,
    r#"<a href="trait.Kind.html" title="trait turbo_zoo_remote::Kind"><code>Kind</code></a>"#,
    r#"<a href="struct.Registry.html#method.sources" title="method turbo_zoo_remote::Registry::sources"><code>Registry::sources</code></a>"#,
    r#"<a href="struct.Holders.html" title="struct turbo_zoo_remote::Holders"><code>Holders</code></a>"#,
];

struct DocBuild<'a> {
    workspace_root: &'a Path,
    target_dir: &'a Path,
    host_triple: &'a str,
}

impl DocBuild<'_> {
    fn doc_root(&self) -> PathBuf {
        self.target_dir.join(self.host_triple).join("doc/turbo_zoo_remote")
    }

    fn run(&self, extra_args: &[&str]) -> Output {
        let target_rustdocflags = format!("target.{}.rustdocflags=[]", self.host_triple);
        let mut cmd = Command::new(env!("CARGO"));
        cmd.current_dir(self.workspace_root)
            .env("CARGO_TARGET_DIR", self.target_dir)
            .env("CARGO_TERM_COLOR", "never")
            .args([
                "doc",
                "--color",
                "never",
                "--config",
                "term.quiet=false",
                "--config",
                "build.rustdocflags=[]",
                "--config",
                &target_rustdocflags,
                "--locked",
                "--offline",
                "--no-deps",
                "--target-dir",
            ])
            .arg(self.target_dir)
            .args(["--target", self.host_triple, "-p", "turbo-zoo-remote"])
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

fn assert_zoo_server_stall_span(doc_root: &Path) {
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
    assert!(!doc_root.join("server/constant.STALL.html").exists(), "mod server must remain private in public docs");
}

fn assert_private_stall_doc(doc_root: &Path) {
    let stall_html =
        fs::read_to_string(doc_root.join("server/constant.STALL.html")).expect("server/constant.STALL.html generated");
    assert!(
        top_docblock(&stall_html, "server/constant.STALL.html").contains("How long a read waits for"),
        "server/constant.STALL.html docblock missing STALL description"
    );
}

fn assert_default_public_docs(doc_root: &Path) {
    let index_html = fs::read_to_string(doc_root.join("index.html")).expect("index.html generated");
    let index_doc = top_docblock(&index_html, "index.html");
    for anchor in DEFAULT_INDEX_DOCBLOCK_ANCHORS {
        assert!(index_doc.contains(anchor), "index.html docblock missing {anchor}");
    }
    assert_zoo_server_stall_span(doc_root);

    let s3_kind_html = fs::read_to_string(doc_root.join("struct.S3Kind.html")).expect("struct.S3Kind.html generated");
    assert!(
        top_docblock(&s3_kind_html, "struct.S3Kind.html").contains(
            r#"<a href="struct.S3Bucket.html#method.signed_in" title="associated function turbo_zoo_remote::S3Bucket::signed_in"><code>crate::S3Bucket::signed_in</code></a>"#
        ),
        "struct.S3Kind.html docblock missing S3Bucket::signed_in link"
    );

    let sources_html = fs::read_to_string(doc_root.join("fn.sources.html")).expect("fn.sources.html generated");
    let sources_doc = top_docblock(&sources_html, "fn.sources.html");
    for anchor in [
        r#"<a href="struct.S3Bucket.html#method.new" title="associated function turbo_zoo_remote::S3Bucket::new"><code>crate::S3Bucket::new</code></a>"#,
        r#"<a href="struct.GoogleDrive.html#method.new" title="associated function turbo_zoo_remote::GoogleDrive::new"><code>crate::GoogleDrive::new</code></a>"#,
    ] {
        assert!(sources_doc.contains(anchor), "fn.sources.html docblock missing {anchor}");
    }
    assert!(doc_root.join("proto/index.html").is_file(), "proto/index.html generated");
}

fn assert_minimal_public_docs(doc_root: &Path) {
    assert!(!doc_root.join("struct.S3Bucket.html").exists(), "S3Bucket must not exist without s3 feature");
    assert!(!doc_root.join("struct.GoogleDrive.html").exists(), "GoogleDrive must not exist without gdrive feature");
    assert_zoo_server_stall_span(doc_root);

    let minimal_index = fs::read_to_string(doc_root.join("index.html")).expect("minimal index.html generated");
    let minimal_index_doc = top_docblock(&minimal_index, "minimal index.html");
    for span in ["<li><code>S3Bucket</code>", "<li><code>GoogleDrive</code>"] {
        assert!(minimal_index_doc.contains(span), "no-default-features index.html docblock missing {span}");
    }
    let minimal_s3_kind = fs::read_to_string(doc_root.join("struct.S3Kind.html")).expect("minimal struct.S3Kind.html");
    assert!(
        top_docblock(&minimal_s3_kind, "minimal struct.S3Kind.html").contains("(<code>S3Bucket::signed_in</code>)."),
        "no-default-features struct.S3Kind.html docblock missing plain code span"
    );
    let minimal_sources = fs::read_to_string(doc_root.join("fn.sources.html")).expect("minimal fn.sources.html");
    let minimal_sources_doc = top_docblock(&minimal_sources, "minimal fn.sources.html");
    for span in ["(<code>S3Bucket::new</code>);", "(<code>GoogleDrive::new</code>);"] {
        assert!(minimal_sources_doc.contains(span), "no-default-features fn.sources.html docblock missing {span}");
    }
    assert!(doc_root.join("proto/index.html").is_file(), "proto/index.html generated");
}

fn enabled_non_default_subset() -> Option<String> {
    let mut features = Vec::new();
    if cfg!(feature = "tls") {
        features.push("tls");
    }
    if cfg!(feature = "s3") {
        features.push("s3");
    }
    if cfg!(feature = "gdrive") {
        features.push("gdrive");
    }
    (!features.is_empty() && features.len() < 3).then(|| features.join(","))
}

#[test]
fn rustdoc_builds_cleanly_for_public_and_private_items_across_feature_sets() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").canonicalize().unwrap();
    let host_triple = host_target();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("zoo-remote-rustdoc-{}-{run_id}", std::process::id())),
    );
    let cfg = DocBuild { workspace_root: &workspace_root, target_dir: target_dir.path(), host_triple: &host_triple };
    let doc_root = cfg.doc_root();

    let minimal_out = cfg.run(&["--no-default-features"]);
    assert_clean_doc(&minimal_out, "no-default-features-public");
    assert_minimal_public_docs(&doc_root);

    let minimal_private_out = cfg.run(&["--no-default-features", "--document-private-items"]);
    assert_clean_doc(&minimal_private_out, "no-default-features-document-private-items");
    assert_private_stall_doc(&doc_root);

    if cfg!(all(feature = "tls", feature = "s3", feature = "gdrive")) {
        fs::remove_dir_all(&doc_root).expect("remove minimal doc_root before default pass");
        let default_out = cfg.run(&[]);
        assert_clean_doc(&default_out, "default-public");
        assert_default_public_docs(&doc_root);

        let default_private_out = cfg.run(&["--document-private-items"]);
        assert_clean_doc(&default_private_out, "default-document-private-items");
        assert_private_stall_doc(&doc_root);
    } else if let Some(subset) = enabled_non_default_subset() {
        fs::remove_dir_all(&doc_root).expect("remove minimal doc_root before subset pass");
        let subset_out = cfg.run(&["--no-default-features", "--features", &subset]);
        assert_clean_doc(&subset_out, "subset-public");

        let subset_private_out = cfg.run(&["--no-default-features", "--features", &subset, "--document-private-items"]);
        assert_clean_doc(&subset_private_out, "subset-document-private-items");
    }
}
