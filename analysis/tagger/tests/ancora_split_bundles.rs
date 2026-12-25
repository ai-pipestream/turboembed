//! The Spanish and Catalan AnCora token split heads as the zoo lists them
//! (#1802): the second #1705 run over `FacebookAI/xlm-roberta-base`,
//! assembled with its encoder by `turbo-train-head assemble`.
//!
//! The bundles are over a gigabyte each, so the test is env-gated as the
//! other bundle tests are: `TURBO_ANCORA_SPLIT_BUNDLES` names a directory
//! with the assembled bundles in `es` and `ca`, each pinned by the zoo
//! entry that lists it. Without it the test says so and passes.

use std::path::{Path, PathBuf};

use turbo_analysis_embed::EncoderOptions;
use turbo_tagger::WordSplitter;

fn bundles() -> Option<PathBuf> {
    match std::env::var("TURBO_ANCORA_SPLIT_BUNDLES") {
        Ok(dir) => Some(turbo_pins::require_in(PathBuf::from(dir), &["es", "ca"])),
        Err(_) => {
            eprintln!("TURBO_ANCORA_SPLIT_BUNDLES is not set: no AnCora split bundles to open");
            None
        }
    }
}

/// Opens the one split head of the bundle at `dir` and splits `sentence`.
fn split(dir: &Path, sentence: &[&str]) -> Vec<Vec<String>> {
    let splitter =
        WordSplitter::open(dir, None, &EncoderOptions::default()).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut out = splitter.split(&[sentence.to_vec()]).unwrap();
    assert_eq!(out.len(), 1);
    out.remove(0)
}

#[test]
fn the_spanish_head_cuts_the_clitic_and_the_contraction() {
    let Some(root) = bundles() else { return };
    let words = split(&root.join("es"), &["Quiere", "hacerse", "cargo", "del", "asunto", "."]);
    assert_eq!(words[1], ["hacer", "se"]);
    assert_eq!(words[3], ["de", "el"]);
    for (i, w) in [(0, "Quiere"), (2, "cargo"), (4, "asunto"), (5, ".")] {
        assert_eq!(words[i], [w], "{w} stays one word");
    }
}

#[test]
fn the_catalan_head_cuts_the_contractions() {
    let Some(root) = bundles() else { return };
    let words = split(&root.join("ca"), &["Va", "anar", "al", "mercat", "del", "poble", "."]);
    assert_eq!(words[2], ["a", "el"]);
    assert_eq!(words[4], ["de", "el"]);
    for (i, w) in [(0, "Va"), (1, "anar"), (3, "mercat"), (5, "poble"), (6, ".")] {
        assert_eq!(words[i], [w], "{w} stays one word");
    }
}
