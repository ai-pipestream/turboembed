//! Public `rustdoc` verification for `turbo-analysis-layers`: builds crate
//! documentation with `RUSTDOCFLAGS` cleared so crate-level `rustdoc` lint
//! attributes enforce link validity under `cargo test`, and checks that public
//! intra-doc links in `PiiKind` and `unit` resolve to real HTML anchors.

use std::fs;
use std::path::Path;
use std::process::Command;

const PII_KIND_ANCHORS: &[&str] = &[
    r#"href="enum.PiiKind.html#method.builtin_id""#,
    r#"href="struct.KindRow.html#structfield.id""#,
    r#"href="enum.PiiKind.html#method.priority""#,
];

const UNIT_ANCHORS: &[&str] = &[
    r#"href="constant.DEFAULT_UNITS.html""#,
    r#"href="enum.Unit.html#method.from_symbol""#,
    r#"href="enum.Unit.html#method.base_unit""#,
    r#"href="enum.Unit.html#method.conversion_factor""#,
    r#"href="enum.Unit.html#method.normalize""#,
];

#[test]
fn public_rustdoc_builds_cleanly_and_resolves_intra_doc_links() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let target_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("layers-rustdoc-{}", std::process::id()));
    let _ = fs::remove_dir_all(&target_dir);

    let output = Command::new(env!("CARGO"))
        .current_dir(&workspace_root)
        .env("CARGO_TARGET_DIR", &target_dir)
        .env("CARGO_TERM_COLOR", "never")
        .env_remove("CARGO_TERM_QUIET")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("FORCE_COLOR")
        .env_remove("CARGO_BUILD_TARGET")
        .env_remove("CARGO_BUILD_TARGET_DIR")
        .env_remove("RUSTDOCFLAGS")
        .env_remove("CARGO_ENCODED_RUSTDOCFLAGS")
        .env_remove("CARGO_BUILD_RUSTDOCFLAGS")
        .args(["doc", "--color", "never", "--locked", "--offline", "--no-deps", "-p", "turbo-analysis-layers"])
        .output()
        .expect("cargo doc executes");

    let doc_root = target_dir.join("doc/turbo_analysis_layers");
    let pii_kind_html = fs::read_to_string(doc_root.join("enum.PiiKind.html")).ok();
    let unit_html = fs::read_to_string(doc_root.join("unit/index.html")).ok();
    let _ = fs::remove_dir_all(&target_dir);

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cargo doc failed:\n{stderr}");
    assert!(!stderr.contains("warning:"), "cargo doc emitted warnings:\n{stderr}");

    let pii_kind_html = pii_kind_html.expect("enum.PiiKind.html generated");
    for anchor in PII_KIND_ANCHORS {
        assert!(pii_kind_html.contains(anchor), "enum.PiiKind.html missing {anchor}");
    }

    let unit_html = unit_html.expect("unit/index.html generated");
    for anchor in UNIT_ANCHORS {
        assert!(unit_html.contains(anchor), "unit/index.html missing {anchor}");
    }
    assert!(!unit_html.contains("[<code>convert</code>]"), "unit/index.html contains unresolved [convert] bracket");
}
