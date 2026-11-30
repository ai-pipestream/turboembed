//! Hermetic `rustdoc` verification for `turbo-analysis`, `turbo-tokenize`,
//! `turbo-sentdetect`, `turbo-grammar`, `turbo-chunker`, and
//! `turbo-train-recipes`: builds public, private-item, and binary crate
//! documentation with ambient color, target, and `RUSTDOCFLAGS` overrides
//! stripped so crate-level `rustdoc` lint denies enforce link and HTML-tag
//! hygiene under `cargo test`.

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

const PACKAGES: &[&str] =
    &["turbo-analysis", "turbo-tokenize", "turbo-sentdetect", "turbo-grammar", "turbo-chunker", "turbo-train-recipes"];

const EXTRA_BINS: &[&str] = &["turbo-langid-flores", "turbo-langid-train", "turbo-sentence-eval"];

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_TERM_COLOR", "never")
        .args(["doc", "--color", "never", "--locked", "--offline", "--no-deps"])
        .args(args);
    for var in STRIPPED_ENV {
        cmd.env_remove(var);
    }
    cmd.output().expect("cargo doc executes")
}

fn package_args(extra: &[&'static str]) -> Vec<&'static str> {
    let mut args = Vec::with_capacity(PACKAGES.len() * 2 + extra.len());
    for &pkg in PACKAGES {
        args.push("-p");
        args.push(pkg);
    }
    args.extend_from_slice(extra);
    args
}

fn assert_clean_doc(output: &Output, mode: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cargo doc ({mode}) failed:\n{stderr}");
    assert!(!stderr.contains("warning:"), "cargo doc ({mode}) emitted warnings:\n{stderr}");
}

fn assert_contains(doc_root: &Path, rel_path: &str, expected: &[&str]) {
    let html = fs::read_to_string(doc_root.join(rel_path)).unwrap_or_else(|e| panic!("{rel_path}: {e}"));
    for &needle in expected {
        assert!(html.contains(needle), "{rel_path} missing {needle:?}");
    }
}

fn assert_public_anchors(doc_root: &Path) {
    assert_contains(doc_root, "turbo_analysis/markup/index.html", &[r#"href="../text/struct.Alignment.html""#]);
    assert_contains(
        doc_root,
        "turbo_analysis/span/struct.TextSpans.html",
        &[r#"href="struct.Spans.html""#, r#"href="struct.Spans.html#method.text_spans""#],
    );

    assert_contains(doc_root, "turbo_tokenize/index.html", &[r#"href="unit/index.html""#]);
    assert_contains(doc_root, "turbo_tokenize/uax29/index.html", &[r#"href="word_type/index.html""#]);
    assert_contains(
        doc_root,
        "turbo_tokenize/struct.TokenizerOptions.html",
        &["over <code>WHITESPACE_DEFINITION</code>"],
    );
    assert_contains(doc_root, "turbo_tokenize/complex/index.html", &["<li><code>zerotrie</code>:"]);
    assert_contains(doc_root, "turbo_tokenize/complex/dictionary/index.html", &["stored in a <code>zerotrie</code>"]);

    assert_contains(doc_root, "turbo_grammar/index.html", &[r#"href="unit/index.html""#]);
    assert_contains(doc_root, "turbo_grammar/time/index.html", &[r#"href="resolve/index.html""#]);
    assert_contains(doc_root, "turbo_grammar/time/spec/index.html", &[r#"href="../resolve/fn.resolve.html""#]);
    assert_contains(doc_root, "turbo_grammar/lang/es/index.html", &["(<code>split</code>)"]);
    assert_contains(doc_root, "turbo_grammar/lang/nl/index.html", &["(<code>split</code>)"]);

    assert_contains(doc_root, "turbo_chunker/strategy/index.html", &[r#"href="../struct.StructureBoundaries.html""#]);
    assert_contains(
        doc_root,
        "turbo_chunker/terms/posting/struct.Bm25PostingIndex.html",
        &["capped at <code>MAX_PHRASE_SLOP</code>)"],
    );
    assert_contains(doc_root, "turbo_chunker/fn.sentiment_shift.html", &[r#"href="fn.drift.html""#]);
    assert_contains(
        doc_root,
        "turbo_chunker/projection/struct.BoundaryDriftCurve.html",
        &[r#"href="../fn.drift.html""#],
    );

    assert_contains(
        doc_root,
        "turbo_train_recipes/langdetect_web/struct.WebLanguageCard.html",
        &[r#"href="fn.write_web_language_dir.html""#],
    );
    assert_contains(
        doc_root,
        "turbo_train_recipes/struct.Trained.html",
        &["<code>chunk::MAX_SKIPPED_SENTENCES</code>", "<code>chunk::chunk_counts</code>"],
    );
    assert_contains(doc_root, "turbo_train_recipes/card/struct.ChunksCard.html", &["<code>chunk::chunk_counts</code>"]);
    assert_contains(
        doc_root,
        "turbo_train_recipes/error/enum.Error.html",
        &["<code>chunk::RECORDED_SKIPPED_SENTENCES</code>"],
    );
    assert_contains(
        doc_root,
        "turbo_train_recipes/depparse/index.html",
        &[
            r#"href="../../turbo_depparse/graph/struct.DependencyGraph.html#method.projectivize""#,
            r#"href="../../turbo_depparse/graph/struct.DependencyGraph.html#method.deprojectivize""#,
        ],
    );
    assert_contains(
        doc_root,
        "turbo_train_recipes/namefind/index.html",
        &[
            r#"href="../../turbo_formats/masc/document/struct.MascSentence.html#method.entities""#,
            r#"href="../../turbo_formats/masc/document/struct.MascDocument.html#method.unplaced_entities""#,
        ],
    );
}

fn assert_public_encapsulation(doc_root: &Path) {
    assert!(!doc_root.join("turbo_tokenize/constant.WHITESPACE_DEFINITION.html").exists());
    assert!(!doc_root.join("turbo_tokenize/complex/zerotrie/index.html").exists());
    assert!(!doc_root.join("turbo_grammar/lang/es/split/index.html").exists());
    assert!(!doc_root.join("turbo_grammar/lang/nl/split/index.html").exists());
    assert!(!doc_root.join("turbo_chunker/terms/posting/constant.MAX_PHRASE_SLOP.html").exists());
}

fn assert_private_anchors(doc_root: &Path) {
    assert_contains(
        doc_root,
        "turbo_sentdetect/rules/fallback/index.html",
        &[r#"href="../struct.RuleSplitter.html""#, r#"href="../struct.RuleSentenceDetector.html""#],
    );
    assert_contains(
        doc_root,
        "turbo_grammar/lang/en/time/index.html",
        &[r#"href="../../../time/resolve/fn.resolve.html""#],
    );
}

#[test]
fn rustdoc_builds_cleanly_for_public_private_and_binary_targets() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("analysis-rustdoc-{}-{run_id}", std::process::id())),
    );
    let doc_root = target_dir.join("doc");

    let prereq_out =
        run_cargo_doc(&workspace_root, target_dir.path(), &["-p", "turbo-depparse", "-p", "turbo-formats"]);
    assert!(
        prereq_out.status.success(),
        "cargo doc (cross-crate prerequisites) failed:\n{}",
        String::from_utf8_lossy(&prereq_out.stderr)
    );
    assert!(doc_root.join("turbo_depparse/graph/struct.DependencyGraph.html").is_file());
    assert!(doc_root.join("turbo_formats/masc/document/struct.MascSentence.html").is_file());
    assert!(doc_root.join("turbo_formats/masc/document/struct.MascDocument.html").is_file());

    let public_out = run_cargo_doc(&workspace_root, target_dir.path(), &package_args(&[]));
    assert_clean_doc(&public_out, "public");
    assert_public_anchors(&doc_root);
    assert_public_encapsulation(&doc_root);

    let private_out = run_cargo_doc(&workspace_root, target_dir.path(), &package_args(&["--document-private-items"]));
    assert_clean_doc(&private_out, "document-private-items");
    assert_public_anchors(&doc_root);
    assert_private_anchors(&doc_root);

    for &bin in EXTRA_BINS {
        let bin_out = run_cargo_doc(
            &workspace_root,
            target_dir.path(),
            &["-p", "turbo-train-recipes", "--bin", bin, "--document-private-items"],
        );
        assert_clean_doc(&bin_out, bin);
        assert!(doc_root.join(format!("{}/index.html", bin.replace('-', "_"))).is_file(), "{bin} index.html generated");
    }
}
