//! Hermetic `rustdoc` verification for `turbo-bundle`: builds library and
//! binary crate documentation across public, `--document-private-items`, and
//! `--no-default-features` modes with ambient color, target, and `RUSTDOCFLAGS`
//! overrides stripped so crate-level `rustdoc` lint denies enforce link and
//! HTML-tag hygiene under `cargo test`.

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

fn assert_clean_doc(output: &Output, mode: &str, allow_bin_collision: bool) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cargo doc ({mode}) failed:\n{stderr}");
    let filtered: String = stderr
        .lines()
        .filter(|line| !(allow_bin_collision && line.starts_with("warning: output filename collision at ")))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!filtered.contains("warning:"), "cargo doc ({mode}) emitted warnings:\n{stderr}");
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

#[test]
fn rustdoc_builds_cleanly_for_lib_and_bin_across_public_and_private_items() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("bundle-rustdoc-{}-{run_id}", std::process::id())),
    );
    let doc_root = target_dir.join("doc/turbo_bundle");

    let public_lib = run_cargo_doc(&workspace_root, target_dir.path(), &["--lib"]);
    assert_clean_doc(&public_lib, "lib-public", false);

    let distill_html = fs::read_to_string(doc_root.join("distill/index.html")).expect("distill/index.html generated");
    let distill_doc = top_docblock(&distill_html, "distill/index.html");
    assert!(
        distill_doc.contains("(<code>[CLS]</code>, <code>[SEP]</code>, <code>[MASK]</code>: every"),
        "distill/index.html docblock missing backticked BERT token spans"
    );
    assert!(
        !doc_root.join("static_reference/fn.safetensors_file.html").exists(),
        "safetensors_file must remain private in public lib docs"
    );

    let private_lib = run_cargo_doc(&workspace_root, target_dir.path(), &["--lib", "--document-private-items"]);
    assert_clean_doc(&private_lib, "lib-document-private-items", false);

    let safetensors_html = fs::read_to_string(doc_root.join("static_reference/fn.safetensors_file.html"))
        .expect("static_reference/fn.safetensors_file.html generated");
    let safetensors_doc = top_docblock(&safetensors_html, "static_reference/fn.safetensors_file.html");
    for shape in ["<code>[n, width]</code>", "<code>[n]</code>", "<code>[n, dim]</code>"] {
        assert!(safetensors_doc.contains(shape), "fn.safetensors_file.html docblock missing {shape}");
    }

    let minimal_lib = run_cargo_doc(
        &workspace_root,
        target_dir.path(),
        &["--lib", "--no-default-features", "--document-private-items"],
    );
    assert_clean_doc(&minimal_lib, "lib-no-default-features-private", false);

    // Cargo documents binary targets with private items enabled by default.
    fs::remove_dir_all(&doc_root).expect("remove lib doc_root before bin doc pass");
    let bin_out = run_cargo_doc(&workspace_root, target_dir.path(), &["--bins"]);
    assert_clean_doc(&bin_out, "bins", true);

    let bin_index = fs::read_to_string(doc_root.join("index.html")).expect("bin index.html generated");
    assert!(
        top_docblock(&bin_index, "bin index.html").contains("<p>turbo-bundle: make and check model bundles.</p>"),
        "bin index.html docblock missing crate header"
    );
    for page in ["constant.USAGE.html", "fn.main.html", "fn.run.html"] {
        assert!(doc_root.join(page).is_file(), "bin docs missing {page}");
    }
}
