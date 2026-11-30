//! Hermetic `rustdoc` verification for `turbo-bundle`: builds library and
//! binary crate documentation across public and `--document-private-items`
//! modes while stripping ambient color, target, and `RUSTDOCFLAGS` overrides.
//! Runs `--no-default-features` unconditionally so standalone minimal builds
//! succeed offline without `ureq` cached, and additionally gates default `http`
//! documentation whenever the `http` feature is enabled on the test target.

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

struct DocBuild<'a> {
    workspace_root: &'a Path,
    target_dir: &'a Path,
    host_triple: &'a str,
}

impl DocBuild<'_> {
    fn doc_root(&self) -> PathBuf {
        self.target_dir.join(self.host_triple).join("doc/turbo_bundle")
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
            .args(["--target", self.host_triple, "-p", "turbo-bundle"])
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

fn verify_feature_set(cfg: &DocBuild<'_>, doc_root: &Path, label: &str, feature_args: &[&str]) {
    let mut lib_public_args = vec!["--lib"];
    lib_public_args.extend_from_slice(feature_args);
    let public_lib = cfg.run(&lib_public_args);
    assert_clean_doc(&public_lib, &format!("{label}-lib-public"), false);

    let distill_html = fs::read_to_string(doc_root.join("distill/index.html")).expect("distill/index.html generated");
    assert!(
        top_docblock(&distill_html, "distill/index.html")
            .contains("(<code>[CLS]</code>, <code>[SEP]</code>, <code>[MASK]</code>: every"),
        "{label}: distill/index.html docblock missing backticked BERT token spans"
    );
    assert!(
        !doc_root.join("static_reference/fn.safetensors_file.html").exists(),
        "{label}: safetensors_file must remain private in public lib docs"
    );

    let mut lib_private_args = vec!["--lib", "--document-private-items"];
    lib_private_args.extend_from_slice(feature_args);
    let private_lib = cfg.run(&lib_private_args);
    assert_clean_doc(&private_lib, &format!("{label}-lib-document-private-items"), false);

    let safetensors_html = fs::read_to_string(doc_root.join("static_reference/fn.safetensors_file.html"))
        .expect("static_reference/fn.safetensors_file.html generated");
    let safetensors_doc = top_docblock(&safetensors_html, "static_reference/fn.safetensors_file.html");
    for shape in ["<code>[n, width]</code>", "<code>[n]</code>", "<code>[n, dim]</code>"] {
        assert!(safetensors_doc.contains(shape), "{label}: fn.safetensors_file.html docblock missing {shape}");
    }

    // Cargo documents binary targets with private items enabled by default.
    fs::remove_dir_all(doc_root).expect("remove lib doc_root before bin doc pass");
    let mut bin_args = vec!["--bins"];
    bin_args.extend_from_slice(feature_args);
    let bin_out = cfg.run(&bin_args);
    assert_clean_doc(&bin_out, &format!("{label}-bins"), true);

    let bin_index = fs::read_to_string(doc_root.join("index.html")).expect("bin index.html generated");
    assert!(
        top_docblock(&bin_index, "bin index.html").contains("<p>turbo-bundle: make and check model bundles.</p>"),
        "{label}: bin index.html docblock missing crate header"
    );
    for page in ["constant.USAGE.html", "fn.main.html", "fn.run.html"] {
        assert!(doc_root.join(page).is_file(), "{label}: bin docs missing {page}");
    }
}

#[test]
fn rustdoc_builds_cleanly_for_lib_and_bin_across_public_and_private_items() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").canonicalize().unwrap();
    let host_triple = host_target();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("bundle-rustdoc-{}-{run_id}", std::process::id())),
    );
    let cfg = DocBuild { workspace_root: &workspace_root, target_dir: target_dir.path(), host_triple: &host_triple };
    let doc_root = cfg.doc_root();

    verify_feature_set(&cfg, &doc_root, "no-default-features", &["--no-default-features"]);

    if cfg!(feature = "http") {
        fs::remove_dir_all(&doc_root).expect("clear minimal doc_root before default-features pass");
        verify_feature_set(&cfg, &doc_root, "default-features", &[]);
    }
}
